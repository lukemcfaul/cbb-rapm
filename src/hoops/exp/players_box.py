"""Box-score impact ratings (BPM / SPM lineage) and the two harness models.

What a player is worth, per 100 possessions, read off his box line - and what
knowing *who is actually available tonight* is worth on top of it.

    cd src
    python3 -m hoops.exp.harness run pbox_blind      # leak-free twin
    python3 -m hoops.exp.harness run pbox_fore       # MODEL_FORESIGHT = True
    python3 -m hoops.exp.players_box ratings         # ratings_box.parquet
    python3 -m hoops.exp.players_box analysis        # every number in the report
    python3 -m hoops.exp.players_box dev             # ablation on {2016,2019,2023}

The chain
---------
1. **Team truth, per 100 possessions.** `per100_ridge` fits each team's offence
   and defence as deviations from the league level, from game scores weighted by
   the game's possessions, including guarantee games against one shared non-D1
   pseudo-team. Everything in the lane is per-possession; the `players` lane's
   report lists "pace is only handled implicitly" as its negative 3 and this is
   the fix.

2. **The box map.** A possession-weighted ridge at **team-season** level maps a
   per-100 box profile (13 counting rates + minutes per game, starter share,
   strength of opposition both ways, pace) onto that team's adjusted offence and
   defence, fitted on the `LOOKBACK` *completed* seasons before the test season.
   Applied one player at a time it gives his impact, because a team's per-100
   profile is exactly the possession-weighted mean of its players' profiles.
   Output is put on the **BPM scale** (`/5`): points per 100 above league average
   for one of the five slots on the floor, so

       team offence above league = sum_i (minutes_i / 40) * o_impact_i

3. **As-of accumulation.** A player's profile at date D is the season-decayed sum
   of his box lines from games strictly before D - current season at weight 1,
   the one before at `DECAY`, and so on - shrunk toward the league rate line with
   `PSEUDO` possessions of league-average production. Carryover from his own
   earlier seasons is allowed; nothing else is.

4. **The game.** For each team, project minutes over the trailing rotation, sum
   `(minutes/40) * impact` over the roster, and add the team's own **residual**:
   the part of its adjusted rating its season-average lineup does not explain,
   blended with the carried prior-season rating.

       off_team = sum_i (min_i/40) * o_i  +  ro_team
       ro_team  = [ n * (off_ridge - roster_season_off) + K0 * off_prev_carried ]
                  / (n + K0)

   Written that way the residual is *constant* with respect to tonight's lineup,
   so the availability response is one-for-one: take a player out and the
   projection moves by exactly his rating times the minutes he loses, plus the
   ratings of whoever absorbs them. That is the quantity this phase exists to
   measure. At `n = 0` the roster sum is empty and the projection collapses to
   the carried prior-season rating, which is the right week-one answer: the
   `players` lane measured prior-season player values at *known* minutes as a
   worse predictor (corr 0.73-0.78) than last season's team number (0.80-0.83).

5. **Scores.** `poss = pace_home * pace_away / league_pace`,
   `home_p100 = level + hca(week)/2 + off_home - dfn_away`,
   `pred_home = home_p100 * poss / 100`.

The two channels
----------------
`pbox_blind` is **leak-free**: minutes come from `foresight.rotation_arrays_before`
and the only absence information is a forecast built from the same leak-free
feed - a rotation player with no minutes in the team's last `OUT_GAMES` games is
projected out. `pbox_fore` sets `MODEL_FORESIGHT = True` and replaces that
forecast with `foresight.dressed(game_id)`: the players who actually appeared.
Minutes are **re-weighted, not re-rated** - the trailing rotation is zeroed for
whoever did not dress and water-filled back to 200 among the rest. Actual minutes
played are deliberately *not* used: they carry in-game information (foul trouble,
blowout benchings, an ejection) that is not availability.

Data honesty
------------
The lane reads `data/mbb/exp/player_games.parquet` directly rather than
`store.player_box_before`, because it needs 18 seasons of box lines in a tidy
frame and the parquet is exactly that. Every row of it is filtered on
`date < store.now` before it enters any accumulator, which is the same guarantee
`store.player_box_before` gives; `tests/test_exp_pbox.py` pins that a future row
cannot change an as-of rating.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import foresight as F
from . import games as G
from . import metrics as M
from . import players_box_helpers as H
from .players_box_helpers import NOND1_ID, PROFILE_COLS, RATE_STATS

RATINGS_PATH = G.EXP / "ratings_box.parquet"
ANALYSIS_PATH = G.EXP / "pbox_analysis.json"

_PG_BOX_COLS = ["game_id", "date", "season", "team_id", "opponent_id", "athlete_id",
                "home", "played", "starter", "minutes", "team_minutes", "pts", "pos",
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
                "ast", "stl", "blk", "tov", "pf"]
_PG_THIN_COLS = ["game_id", "date", "season", "team_id", "athlete_id",
                 "played", "minutes", "spine"]

#: the infra's scalar minute-share rule (foresight-infra.md Sec 4.3)
SCALAR_SLOPE_LINE = -5.94


def _pair_key(season, team) -> np.ndarray:
    return np.asarray(season, np.int64) * (1 << 32) + np.asarray(team, np.int64)


# ============================================================ shared data layer


class _Lake:
    """Everything the lane reads, built once per process and shared by both models.

    Nothing here is clocked - the clock is applied by `BoxEngine` when it slices
    these arrays. Holding them at module level means the 3.07 M-row player-game
    log is read once for a 13-season walk-forward instead of 270 times.
    """

    def __init__(self, player_games_path: Path = F.PLAYER_GAMES_PATH,
                 games: pd.DataFrame | None = None, verbose: bool = False):
        t0 = time.time()
        self.games = G.load() if games is None else games
        self.games = self.games.assign(date=pd.to_datetime(self.games["date"]))
        self.pg_path = Path(player_games_path)

        thin = pd.read_parquet(self.pg_path, columns=_PG_THIN_COLS)
        self.fs = F.Foresight(player_games=thin)
        self.d1 = {int(s): set(int(x) for x in
                               set(g["home_id"]) | set(g["away_id"]))
                   for s, g in self.games.groupby("season")}
        self._d1_keys = np.sort(np.concatenate(
            [_pair_key(np.full(len(v), s), sorted(v)) for s, v in self.d1.items()]))

        box = pd.read_parquet(self.pg_path, columns=_PG_BOX_COLS)
        box = box[box["played"].to_numpy(bool)].reset_index(drop=True)
        self._build_rows(box)
        self._build_game_rows(box)
        del box

        self._final: dict[int, H.TeamFit] = {}
        self._ptab: dict[int, pd.DataFrame] = {}
        self._hca_shape: dict[int, pd.Series] = {}
        if verbose:
            print(f"[pbox] lake built in {time.time() - t0:.0f}s "
                  f"({self.n_rows:,} played rows, {len(self.gr):,} game rows)")

    def _is_d1(self, season, team) -> np.ndarray:
        k = _pair_key(season, team)
        i = np.searchsorted(self._d1_keys, k)
        i = np.minimum(i, len(self._d1_keys) - 1)
        return self._d1_keys[i] == k

    # ----------------------------------------------------------- row arrays

    def _build_rows(self, box: pd.DataFrame) -> None:
        """Played player-games as date-sorted numpy arrays - the accumulator feed."""
        b = box.sort_values(["date", "game_id", "athlete_id"], kind="mergesort")
        tm = b["team_minutes"].to_numpy(float)
        mins = b["minutes"].to_numpy(float)

        fga = b["fga"].to_numpy(float)
        fta = b["fta"].to_numpy(float)
        oreb = b["oreb"].to_numpy(float)
        tov = b["tov"].to_numpy(float)
        p_poss = fga - oreb + tov + 0.44 * fta
        tpos = (pd.Series(p_poss)
                .groupby([b["game_id"].to_numpy(), b["team_id"].to_numpy()])
                .transform("sum").to_numpy())

        self.ath = np.sort(b["athlete_id"].unique())
        self.teams = np.sort(np.unique(np.concatenate(
            [b["team_id"].to_numpy(), b["opponent_id"].to_numpy(),
             np.array([NOND1_ID])])))
        ai = np.searchsorted(self.ath, b["athlete_id"].to_numpy())
        ti = np.searchsorted(self.teams, b["team_id"].to_numpy())
        oi = np.searchsorted(self.teams, b["opponent_id"].to_numpy())

        fgm = b["fgm"].to_numpy(float)
        fg3m = b["fg3m"].to_numpy(float)
        fg3a = b["fg3a"].to_numpy(float)
        cols = {"fg2m": fgm - fg3m, "fg2a": fga - fg3a, "fg3m": fg3m, "fg3a": fg3a,
                "ftm": b["ftm"].to_numpy(float), "fta": fta, "oreb": oreb,
                "dreb": b["dreb"].to_numpy(float), "ast": b["ast"].to_numpy(float),
                "stl": b["stl"].to_numpy(float), "blk": b["blk"].to_numpy(float),
                "tov": tov, "pf": b["pf"].to_numpy(float)}
        stats = np.empty((len(b), len(RATE_STATS)), dtype=np.float32)
        for j, c in enumerate(RATE_STATS):
            stats[:, j] = cols[c]

        season = b["season"].to_numpy(np.int64)
        keep = (self._is_d1(season, b["team_id"].to_numpy())
                & np.isfinite(mins) & (mins > 0))
        self.r = {
            "ai": ai[keep].astype(np.int32),
            "ti": ti[keep].astype(np.int32),
            "oi": oi[keep].astype(np.int32),
            "season": season[keep].astype(np.int16),
            "date": b["date"].to_numpy("datetime64[ns]")[keep],
            "minutes": mins[keep].astype(np.float32),
            "poss": (mins * tpos / np.where(tm > 0, tm, H.TEAM_MINUTES))[keep]
                    .astype(np.float32),
            "gpace": tpos[keep].astype(np.float32),
            "starter": b["starter"].to_numpy(bool)[keep],
            "stats": stats[keep],
        }
        # Position group per athlete (modal listing over his career), used as the
        # box map's role block: a guard with three defensive rebounds per 100 is a
        # normal guard, and a centre with three is a bad centre.
        pg = (b["pos"].astype(str).str[0]
              .map({"G": 0, "F": 1, "C": 2}).fillna(1).astype(np.int8).to_numpy())
        mode = (pd.DataFrame({"a": ai, "p": pg, "m": np.nan_to_num(mins)})
                .groupby(["a", "p"], as_index=False)["m"].sum()
                .sort_values("m").drop_duplicates("a", keep="last"))
        self.posg = np.ones(len(self.ath), dtype=np.int64)
        self.posg[mode["a"].to_numpy()] = mode["p"].to_numpy()

        self.n_rows = int(keep.sum())
        sea = self.r["season"]
        self._season_lo = {int(s): int(np.searchsorted(sea, s, side="left"))
                           for s in np.unique(sea)}
        self._season_hi = {int(s): int(np.searchsorted(sea, s, side="right"))
                           for s in np.unique(sea)}

    def _build_game_rows(self, box: pd.DataFrame) -> None:
        """One row per game for the score ridge: scores, possessions, orientation.

        Spine games take their scores from `games.parquet` (authoritative); the
        7,226 guarantee games take theirs from the box score, with the non-D1
        side collapsed onto `NOND1_ID`.
        """
        p_poss = (box["fga"] - box["oreb"] + box["tov"]
                  + 0.44 * box["fta"]).to_numpy(float)
        tg = (pd.DataFrame({"game_id": box["game_id"].to_numpy(),
                            "team_id": box["team_id"].to_numpy(),
                            "opponent_id": box["opponent_id"].to_numpy(),
                            "date": box["date"].to_numpy(),
                            "season": box["season"].to_numpy(),
                            "home": box["home"].to_numpy(bool),
                            "pts": box["pts"].to_numpy(float),
                            "poss": p_poss})
              .groupby(["game_id", "team_id"], as_index=False)
              .agg(opponent_id=("opponent_id", "first"), date=("date", "first"),
                   season=("season", "first"), home=("home", "first"),
                   pts=("pts", "sum"), poss=("poss", "sum")))
        gposs = tg.groupby("game_id")["poss"].mean().rename("gposs")

        sp = self.games.merge(gposs, on="game_id", how="inner")
        spine = pd.DataFrame({
            "game_id": sp["game_id"].to_numpy(), "date": sp["date"].to_numpy(),
            "season": sp["season"].to_numpy(),
            "home_id": sp["home_id"].to_numpy(), "away_id": sp["away_id"].to_numpy(),
            "home_pts": sp["home_score"].to_numpy(float),
            "away_pts": sp["away_score"].to_numpy(float),
            "poss": sp["gposs"].to_numpy(float),
            "neutral": sp["neutral"].to_numpy(bool), "spine": True})

        gg = tg[~tg["game_id"].isin(set(self.games["game_id"]))].copy()
        own = self._is_d1(gg["season"].to_numpy(), gg["team_id"].to_numpy())
        opp = self._is_d1(gg["season"].to_numpy(), gg["opponent_id"].to_numpy())
        gg = gg[own & ~opp]
        opp_pts = (tg.set_index(["game_id", "team_id"])["pts"]
                     .reindex(pd.MultiIndex.from_arrays(
                         [gg["game_id"], gg["opponent_id"]])).to_numpy())
        home = gg["home"].to_numpy(bool)
        tid = gg["team_id"].to_numpy()
        tpts = gg["pts"].to_numpy(float)
        guar = pd.DataFrame({
            "game_id": gg["game_id"].to_numpy(), "date": gg["date"].to_numpy(),
            "season": gg["season"].to_numpy(),
            "home_id": np.where(home, tid, NOND1_ID),
            "away_id": np.where(home, NOND1_ID, tid),
            "home_pts": np.where(home, tpts, opp_pts),
            "away_pts": np.where(home, opp_pts, tpts),
            "poss": gg["game_id"].map(gposs).to_numpy(float),
            "neutral": False, "spine": False})
        guar = guar[np.isfinite(guar["home_pts"]) & np.isfinite(guar["away_pts"])
                    & np.isfinite(guar["poss"])]

        gr = pd.concat([spine, guar], ignore_index=True)
        gr["poss"] = gr["poss"].clip(lower=40.0)
        gr["home_p100"] = 100.0 * gr["home_pts"] / gr["poss"]
        gr["away_p100"] = 100.0 * gr["away_pts"] / gr["poss"]
        gr["w"] = gr["poss"] / 100.0
        self.gr = gr.sort_values(["date", "game_id"], ignore_index=True)
        self._gr_idx = {int(s): v for s, v in self.gr.groupby("season").indices.items()}
        self._gr_date = {s: self.gr["date"].to_numpy("datetime64[ns]")[v]
                         for s, v in self._gr_idx.items()}

    # -------------------------------------------------- completed-season fits

    def gr_season(self, season: int) -> pd.DataFrame:
        idx = self._gr_idx.get(int(season))
        return self.gr.iloc[idx] if idx is not None else self.gr.iloc[:0]

    def gr_before(self, season: int, now) -> pd.DataFrame:
        """That season's game rows strictly before `now` - the as-of training feed."""
        s = int(season)
        idx = self._gr_idx.get(s)
        if idx is None:
            return self.gr.iloc[:0]
        d = self._gr_date[s]
        k = int(np.searchsorted(d, np.datetime64(pd.Timestamp(now).normalize()),
                                side="left"))
        return self.gr.iloc[idx[:k]]

    def final_fit(self, season: int, lam: float = 4.0) -> H.TeamFit:
        """Full-season per-100 team effects for a **completed** season (cached)."""
        s = int(season)
        if s not in self._final:
            self._final[s] = H.per100_ridge(self.gr_season(s), lam=lam)
        return self._final[s]

    def opp_arrays(self, season: int) -> tuple[np.ndarray, np.ndarray]:
        """`(off, dfn)` indexed by the global team index for a completed season,
        with non-D1 teams scored at the shared pseudo-team's value."""
        fit = self.final_fit(season)
        nd_o = fit.off.get(NOND1_ID, -12.0)
        nd_d = fit.dfn.get(NOND1_ID, -12.0)
        o = pd.Series(fit.off, dtype=float).reindex(self.teams).fillna(nd_o).to_numpy()
        d = pd.Series(fit.dfn, dtype=float).reindex(self.teams).fillna(nd_d).to_numpy()
        return o, d

    def season_player_table(self, season: int) -> pd.DataFrame:
        """One row per (athlete, team) for a completed season: the unshrunk per-100
        profile the box map is fitted on."""
        s = int(season)
        if s in self._ptab:
            return self._ptab[s]
        lo, hi = self._season_lo.get(s), self._season_hi.get(s)
        if lo is None:
            self._ptab[s] = pd.DataFrame(
                columns=list(PROFILE_COLS) + ["athlete_id", "team_id", "poss",
                                              "minutes", "games"])
            return self._ptab[s]
        sl = slice(lo, hi)
        oo, od = self.opp_arrays(s)
        r = self.r
        df = pd.DataFrame({"athlete_id": self.ath[r["ai"][sl]],
                           "team_id": self.teams[r["ti"][sl]],
                           "minutes": r["minutes"][sl].astype(float),
                           "poss": r["poss"][sl].astype(float),
                           "starter": r["starter"][sl].astype(float),
                           "mo": r["minutes"][sl].astype(float) * oo[r["oi"][sl]],
                           "md": r["minutes"][sl].astype(float) * od[r["oi"][sl]],
                           "pacew": r["poss"][sl].astype(float)
                                    * r["gpace"][sl].astype(float)})
        for j, c in enumerate(RATE_STATS):
            df[c] = r["stats"][sl, j].astype(float)
        sums = list(RATE_STATS) + ["minutes", "poss", "starter", "mo", "md", "pacew"]
        out = df.groupby(["athlete_id", "team_id"], as_index=False).agg(
            games=("minutes", "size"), **{c: (c, "sum") for c in sums})
        pos = out["poss"].to_numpy()
        for c in RATE_STATS:
            out[c] = 100.0 * out[c] / np.where(pos > 0, pos, 1.0)
        gmz = out["games"].clip(lower=1)
        out["mpg"] = out["minutes"] / gmz
        out["start"] = out["starter"] / gmz
        out["sos_o"] = out["mo"] / out["minutes"].clip(lower=1e-6)
        out["sos_d"] = out["md"] / out["minutes"].clip(lower=1e-6)
        out["pace"] = out["pacew"] / np.where(pos > 0, pos, 1.0)
        self._ptab[s] = out
        return out

    def hca_week_shape(self, upto: int, lookback: int = 6,
                       shrink: float = 600.0) -> pd.Series:
        """Per-100 home-edge **deviation** by week of season, from completed seasons.

        Measured against each completed season's own full-season ridge, so it is
        the home edge itself and not rating error, then centred on its
        games-weighted mean so the level stays with the in-season ridge's own
        `hca`. The `players` lane found the same shape in points per game (4.4 in
        opening week, 3.0 by January).
        """
        key = int(upto)
        if key in self._hca_shape:
            return self._hca_shape[key]
        rows = []
        for s in range(max(2010, upto - lookback), upto):
            g = self.gr_season(s)
            g = g[g["spine"].to_numpy(bool) & ~g["neutral"].to_numpy(bool)]
            if not len(g):
                continue
            fit = self.final_fit(s)
            off = pd.Series(fit.off, dtype=float)
            dfn = pd.Series(fit.dfn, dtype=float)
            pm = ((off.reindex(g["home_id"]).to_numpy()
                   - dfn.reindex(g["away_id"]).to_numpy())
                  - (off.reindex(g["away_id"]).to_numpy()
                     - dfn.reindex(g["home_id"]).to_numpy()))
            am = (g["home_p100"] - g["away_p100"]).to_numpy(float)
            ok = np.isfinite(pm) & np.isfinite(am)
            rows.append(pd.DataFrame({
                "wk": H.week_of_season(g["date"].to_numpy()[ok], g["date"].min()),
                "r": (am - pm)[ok]}))
        if not rows:
            out = pd.Series(0.0, index=range(11))
        else:
            df = pd.concat(rows, ignore_index=True)
            base = float(df["r"].mean())
            gb = df.groupby("wk")["r"].agg(["mean", "size"])
            sh = ((gb["mean"] * gb["size"] + base * shrink) / (gb["size"] + shrink))
            sh = sh.reindex(range(11)).fillna(base)
            w = gb["size"].reindex(range(11)).fillna(0.0)
            out = sh - float(np.average(sh, weights=np.where(w > 0, w, 1e-9)))
        self._hca_shape[key] = out
        return out


_LAKE: _Lake | None = None


def lake(**kw) -> _Lake:
    """Process-wide `_Lake` singleton (both harness models share one)."""
    global _LAKE
    if _LAKE is None:
        _LAKE = _Lake(**kw)
    return _LAKE


# ================================================================ accumulators


class _Acc:
    """Season-decayable sums of a player's box production."""

    FIELDS = ("poss", "minutes", "games", "starts", "mo", "md", "pacew")

    def __init__(self, n: int):
        self.stats = np.zeros((n, len(RATE_STATS)))
        for f in self.FIELDS:
            setattr(self, f, np.zeros(n))

    def reset(self) -> None:
        self.stats[:] = 0.0
        for f in self.FIELDS:
            getattr(self, f)[:] = 0.0

    def scale(self, k: float) -> None:
        self.stats *= k
        for f in self.FIELDS:
            getattr(self, f)[:] *= k

    def add_rows(self, r: dict, sl: slice, oo: np.ndarray, od: np.ndarray) -> None:
        ai = r["ai"][sl]
        if not len(ai):
            return
        mins = r["minutes"][sl].astype(float)
        pos = r["poss"][sl].astype(float)
        oi = r["oi"][sl]
        np.add.at(self.stats, ai, r["stats"][sl].astype(float))
        np.add.at(self.poss, ai, pos)
        np.add.at(self.minutes, ai, mins)
        np.add.at(self.games, ai, 1.0)
        np.add.at(self.starts, ai, r["starter"][sl].astype(float))
        np.add.at(self.mo, ai, mins * oo[oi])
        np.add.at(self.md, ai, mins * od[oi])
        np.add.at(self.pacew, ai, pos * r["gpace"][sl].astype(float))

    def total_with(self, other: "_Acc") -> "_Acc":
        out = _Acc.__new__(_Acc)
        out.stats = self.stats + other.stats
        for f in _Acc.FIELDS:
            setattr(out, f, getattr(self, f) + getattr(other, f))
        return out


# ===================================================================== engine


class BoxEngine:
    """Walk-forward box-impact ratings and the team projection built on them.

    One engine per model instance. `fit_season` runs at the start of each test
    season (the harness's `fit` hook), `advance` at each window start, `predict`
    per window. Everything it reads is sliced on `date < now`.
    """

    # --- knobs (overridable per instance for ablation) ---------------------
    LAM = 2.0            # in-season per-100 ridge penalty on team deviations
    PREV_LAM = 4.0       # completed-season ridge penalty
    CARRY = 0.90         # prev-season rating carried as the in-season prior mean
    K0 = 2.0             # pseudo-games of prior in the team-level blend
    ROSTER_W = 0.0       # weight on the roster-turnover delta in the prior
    LINEUP_W = 1.0       # weight on tonight's lineup vs the season-average one
    PSEUDO = 250.0       # possessions of league-average production in a rate line
    PSEUDO_G = 3.0       # pseudo-games in mpg / starter share
    PSEUDO_SOS = 120.0   # pseudo-minutes in strength of opposition
    DECAY = 0.50         # per-season decay on a player's own history
    LOOKBACK = 4         # completed seasons the box map is fitted on
    ALPHA = 12.0         # offence box-map ridge penalty
    ALPHA_D = 12.0       # defence box-map ridge penalty (see DFN_FEATS)
    N_BLOCKS = 3         # role blocks in the box map (1 = none)
    BLOCK_BY = "pos"     # "pos" (G/F/C) or "mpg" - what the blocks split on
    RECENT_W = 0.60      # weight on the 8-game rotation vs season-to-date
    RECENT_GAMES = 8
    OUT_GAMES = 3        # blind absence forecast horizon
    MAX_MIN = 34.0       # a cap on one player's projected minutes (40 never happens)
    ABS_MIN_SHARE = 0.05  # only a player projected above this share can be marked out
    W_PACE = 8.0         # pseudo-games of prev-season pace
    W_LGPACE = 3.0       # pseudo-games of league pace
    HCA_W = 1200.0         # pseudo-observations pulling hca to its prior
    W_LEVEL = 200.0      # pseudo-games of prev-season league level
    W_GUAR = 0.3         # weight on guarantee games in the per-100 ridge
    MARGIN_PACE_W = 1.0  # how much of the game's projected pace scales the margin
    W_PREVG = 0.0        # weight on last season's games inside the in-season ridge
    #: Offence may be read off the whole box line - makes against attempts *is*
    #: scoring efficiency. Defence may not: fitted on all 18 features the team-level
    #: ridge prices "takes threes, grabs no offensive rebounds" as bad defence,
    #: because guard-heavy teams happened to defend worse in the training seasons,
    #: and the resulting player ratings put every team's biggest minute-eater at
    #: -3.3 defensive impact. Restricting the defensive map to stats that are
    #: actually defensive costs team-level R2 (0.78 -> ~0.4) and is the honest
    #: answer: the box score cannot see most of defence, and the team residual
    #: picks up what it misses.
    OFF_FEATS = PROFILE_COLS
    DFN_FEATS = ("dreb", "stl", "blk", "pf", "sos_d", "pace")
    OPP_BLEND = 4.0      # pseudo-games before an opponent's in-season rating is used
    CAL_MIN = 60         # spine games needed before the as-of calibrations switch on

    def __init__(self, foresight_mode: bool = False, **kw):
        for k, v in kw.items():
            if not hasattr(type(self), k):
                raise AttributeError(f"unknown knob {k!r}")
            setattr(self, k, v)
        self.foresight = bool(foresight_mode)
        self.L = lake()
        self.fs = self.L.fs
        n = len(self.L.ath)
        self.H = _Acc(n)          # decayed prior seasons
        self.C = _Acc(n)          # the current season, as of the clock
        self._tot = self.H
        self._hist_through: int | None = None
        self.season: int | None = None
        self.now: pd.Timestamp | None = None
        self.cursor = 0
        self.map_o = H.BoxMap(self.OFF_FEATS, n_blocks=self.N_BLOCKS,
                              alpha=self.ALPHA)
        self.map_d = H.BoxMap(self.DFN_FEATS, n_blocks=self.N_BLOCKS,
                              alpha=self.ALPHA_D)
        self._o_imp = np.zeros(n)
        self._d_imp = np.zeros(n)
        self._rated = np.zeros(n, dtype=bool)
        self._min_cache: dict = {}

    # ------------------------------------------------------------ per season

    def fit_season(self, season: int) -> None:
        s = int(season)
        self.season = s
        self._fold_history(s)
        self._fit_map(s)
        prev = self.L.final_fit(s - 1, lam=self.PREV_LAM) if s - 1 >= 2010 else None
        self.prev_off = {} if prev is None else prev.off
        self.prev_dfn = {} if prev is None else prev.dfn
        self.prev_level = 100.0 if prev is None else prev.level
        self.prev_hca = 3.0 if prev is None else prev.hca
        self.prev_pace = self._season_pace(s - 1)
        self.hca_shape = self.L.hca_week_shape(s)
        gs = self.L.gr_season(s)
        self.first_date = pd.Timestamp(gs["date"].min()) if len(gs) else None
        self.C.reset()
        self.cursor = int(np.searchsorted(self.L.r["date"],
                                          np.datetime64(f"{s - 1}-07-01")))
        self._opp_o, self._opp_d = self._carry_opp_arrays()
        self.now = None
        self._ratings()
        self._prev_roster = self._prev_roster_weights(s)

    def _prev_roster_weights(self, s: int) -> dict:
        """Each team's **previous** season roster as (athlete index, minutes/40).

        Used to turn the carried prior-season team rating into a prior-season
        *residual*: `off_prev - roster_prev` is the part of last season's rating
        its own roster does not explain, and that is what carries forward. Adding
        `off_prev` to this season's roster sum instead would count the roster
        twice.
        """
        out = {}
        if s - 1 < 2010:
            return out
        asof = pd.Timestamp(f"{s - 1}-07-01")
        for t in self.L.d1.get(s, set()) | self.L.d1.get(s - 1, set()):
            r = self.fs.rotation_arrays_before(int(t), asof, window_games=0,
                                               season=s - 1)
            if len(r["athlete_id"]):
                out[int(t)] = (self._ath_index(r["athlete_id"]),
                               r["min_share"] * H.TEAM_MINUTES / 40.0)
        return out

    def _fold_history(self, s: int) -> None:
        """`H` = sum over seasons t < s of DECAY**(s-1-t) * that season's totals."""
        if self._hist_through == s - 2:
            self.H.scale(self.DECAY)
            self._add_season(self.H, s - 1)
        else:
            self.H.reset()
            for t in range(2010, s):
                self.H.scale(self.DECAY)
                self._add_season(self.H, t)
        self._hist_through = s - 1

    def _add_season(self, acc: _Acc, t: int) -> None:
        lo = self.L._season_lo.get(int(t))
        if lo is None:
            return
        oo, od = self.L.opp_arrays(t)
        acc.add_rows(self.L.r, slice(lo, self.L._season_hi[int(t)]), oo, od)

    def _season_pace(self, s: int) -> tuple[dict, float]:
        g = self.L.gr_season(s)
        if not len(g):
            return {}, 68.0
        poss = g["poss"].to_numpy(float)
        ids = np.concatenate([g["home_id"].to_numpy(), g["away_id"].to_numpy()])
        df = pd.DataFrame({"t": ids, "p": np.concatenate([poss, poss])})
        return df.groupby("t")["p"].mean().to_dict(), float(poss.mean())

    def _carry_opp_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Opponent off/dfn while the in-season ridge has nothing to say yet."""
        nd_o = self.prev_off.get(NOND1_ID, -12.0)
        nd_d = self.prev_dfn.get(NOND1_ID, -12.0)
        o = self.CARRY * pd.Series(self.prev_off, dtype=float) \
            .reindex(self.L.teams).fillna(nd_o).to_numpy()
        d = self.CARRY * pd.Series(self.prev_dfn, dtype=float) \
            .reindex(self.L.teams).fillna(nd_d).to_numpy()
        return o, d

    def _fit_map(self, s: int) -> None:
        """Fit the box map on the `LOOKBACK` completed seasons before `s`."""
        X, w, role, grp, yo, yd, tw = [], [], [], [], {}, {}, {}
        for t in range(max(2010, s - self.LOOKBACK), s):
            tab = self.L.season_player_table(t)
            if not len(tab):
                continue
            fit = self.L.final_fit(t, lam=self.PREV_LAM)
            tab = tab[tab["team_id"].isin(self.L.d1.get(t, set()))]
            if not len(tab):
                continue
            tot = tab.groupby("team_id")["poss"].transform("sum").to_numpy()
            X.append(tab[list(PROFILE_COLS)])
            w.append(tab["poss"].to_numpy() / np.where(tot > 0, tot, 1.0))
            role.append(self._role(tab["athlete_id"].to_numpy(),
                                    tab["mpg"].to_numpy()))
            key = np.array([f"{t}:{int(v)}" for v in tab["team_id"]], dtype=object)
            grp.append(key)
            for k, tid, p in zip(key, tab["team_id"].to_numpy(), tot):
                yo[k] = fit.off.get(int(tid), np.nan)
                yd[k] = fit.dfn.get(int(tid), np.nan)
                tw[k] = float(p)
        self.map_o = H.BoxMap(self.OFF_FEATS, n_blocks=self.N_BLOCKS,
                              alpha=self.ALPHA)
        self.map_d = H.BoxMap(self.DFN_FEATS, n_blocks=self.N_BLOCKS,
                              alpha=self.ALPHA_D)
        if X:
            XX = pd.concat(X, ignore_index=True)
            args = (XX, np.concatenate(w), np.concatenate(role), np.concatenate(grp),
                    pd.Series(yo), pd.Series(yd))
            self.map_o.fit(*args, weight=pd.Series(tw))
            self.map_d.fit(*args, weight=pd.Series(tw))

    # ------------------------------------------------------------ per window

    def advance(self, now) -> None:
        """Move the clock to `now`: accumulate every player-game strictly before it,
        recompute the player ratings, then the team state."""
        now = pd.Timestamp(now).normalize()
        if self.now is not None and now < self.now:
            raise ValueError("the clock only moves forward")
        self.now = now
        hi = int(np.searchsorted(self.L.r["date"], np.datetime64(now), side="left"))
        if hi > self.cursor:
            self.C.add_rows(self.L.r, slice(self.cursor, hi),
                            self._opp_o, self._opp_d)
            self.cursor = hi
        self._min_cache = {}
        self._ratings()          # ratings first: the team residual uses them
        self._team_state()

    def _role(self, athlete_id, mpg) -> np.ndarray:
        """The box map's role block: position group (G/F/C) by default."""
        if self.N_BLOCKS <= 1:
            return np.zeros(len(mpg), dtype=np.int64)
        if self.BLOCK_BY == "pos":
            return self.L.posg[self._ath_index(np.asarray(athlete_id))]
        return H.role_of(mpg, self.N_BLOCKS)

    def _profile(self, T: "_Acc", m: np.ndarray) -> pd.DataFrame:
        """The shrunk per-100 profile of every player in the mask."""
        pos = T.poss[m]
        lg_rate = 100.0 * T.stats[m].sum(0) / max(pos.sum(), 1.0)
        X = pd.DataFrame(H.shrink_rates(T.stats[m], pos, lg_rate, self.PSEUDO),
                         columns=list(RATE_STATS))
        gm, mn = T.games[m], T.minutes[m]
        lg_mpg = mn.sum() / max(gm.sum(), 1.0)
        lg_start = T.starts[m].sum() / max(gm.sum(), 1.0)
        lg_so = T.mo[m].sum() / max(mn.sum(), 1.0)
        lg_sd = T.md[m].sum() / max(mn.sum(), 1.0)
        lg_pc = T.pacew[m].sum() / max(pos.sum(), 1.0)
        X["mpg"] = (mn + self.PSEUDO_G * lg_mpg) / (gm + self.PSEUDO_G)
        X["start"] = (T.starts[m] + self.PSEUDO_G * lg_start) / (gm + self.PSEUDO_G)
        X["sos_o"] = (T.mo[m] + self.PSEUDO_SOS * lg_so) / (mn + self.PSEUDO_SOS)
        X["sos_d"] = (T.md[m] + self.PSEUDO_SOS * lg_sd) / (mn + self.PSEUDO_SOS)
        X["pace"] = (T.pacew[m] + self.PSEUDO * lg_pc) / (pos + self.PSEUDO)
        return X

    def _impacts(self, T: "_Acc", m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """`(o_impact, d_impact)` on the BPM scale for the players in the mask."""
        X = self._profile(T, m)
        role = self._role(self.L.ath[m], X["mpg"].to_numpy())
        return (self.map_o.player_values(X, role)[0] / 5.0,
                self.map_d.player_values(X, role)[1] / 5.0)

    def _ratings(self) -> None:
        T = self.H.total_with(self.C)
        self._tot = T
        m = T.poss > 0
        self._o_imp[:] = 0.0
        self._d_imp[:] = 0.0
        self._rated[:] = m
        if not m.any() or not self.map_o.ok:
            return
        self._o_imp[m], self._d_imp[m] = self._impacts(T, m)

    def season_impacts(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The same ratings computed from **this season's games only**.

        The headline rating carries a player's own earlier seasons at `DECAY` per
        season, which makes consecutive-season ratings mechanically correlated -
        about half of the season-s rating is still in the season-(s+1) one. The
        season-only rating is the honest input to a year-over-year stability
        question, and it is what the ratings file's `*_season` columns hold.
        """
        m = self.C.poss > 0
        if not m.any() or not self.map_o.ok:
            return m, np.zeros(0), np.zeros(0)
        o, d = self._impacts(self.C, m)
        return m, o, d

    def _team_state(self) -> None:
        s, now = self.season, self.now
        g = self.L.gr_before(s, now)
        prior_o = {t: self.CARRY * v for t, v in self.prev_off.items()}
        prior_d = {t: self.CARRY * v for t, v in self.prev_dfn.items()}
        if len(g):
            lvl_cur = float(np.average(
                np.concatenate([g["home_p100"].to_numpy(), g["away_p100"].to_numpy()]),
                weights=np.tile(g["w"].to_numpy(float), 2)))
            level = (len(g) * lvl_cur + self.W_LEVEL * self.prev_level) \
                / (len(g) + self.W_LEVEL)
        else:
            level = self.prev_level
        if self.W_GUAR != 1.0 and len(g):
            g = g.assign(w=g["w"] * np.where(g["spine"].to_numpy(bool),
                                             1.0, self.W_GUAR))
        self.n_cur = pd.Series(np.concatenate(
            [g["home_id"].to_numpy(), g["away_id"].to_numpy()])).value_counts().to_dict() \
            if len(g) else {}
        if self.W_PREVG > 0:
            pg = self.L.gr_season(s - 1)
            if len(pg):
                pg = pg.assign(w=pg["w"] * self.W_PREVG
                               * np.where(pg["spine"].to_numpy(bool), 1.0, self.W_GUAR))
                g = pd.concat([g, pg], ignore_index=True)
        self.fit = H.per100_ridge(g, lam=self.LAM, prior_o=prior_o, prior_d=prior_d,
                                  level=level, hca0=self.prev_hca, hca_w=self.HCA_W)
        self.level = level
        self._pace_state(g)
        self._opp_state()
        self._team_resid()
        self._calibrate(g)

    def _calibrate(self, g: pd.DataFrame) -> None:
        """Three as-of calibrations against the games already played.

        The ridge is fitted on *all* of a team's games, guarantee games included,
        which is right for the team effects and wrong for three scalars:

        * the **level** is the pooled per-100 average, and D1-vs-D1 scoring runs
          about a point above it;
        * the **league pace** has to be the number that makes
          `pace_h * pace_a / lg_pace` reproduce an average D1 game's
          possessions, which the raw mean does not once each team's pace has been
          shrunk toward last season's;
        * the ridge's **home coefficient** is nearly collinear with the non-D1
          pseudo-team (a guarantee game is a home game), and comes out near 5.9
          per 100 against a realised 4.5.

        Each is re-estimated from the season's completed **spine** games only -
        strictly past information, no free parameters - against the *model's own*
        team ratings at season-average minutes, so the three scalars are
        consistent with the formula they are used in. They fall back to the prior
        season's values while there are fewer than `CAL_MIN` spine games.
        """
        self.hca = float(self.prev_hca)
        sp = g[g["spine"].to_numpy(bool)]
        if len(sp) < self.CAL_MIN:
            return
        rt = {t: (self.off_hat.get(t, 0.0), self.dfn_hat.get(t, 0.0))
              for t in self.roster_season}
        h, a = sp["home_id"].to_numpy(), sp["away_id"].to_numpy()
        ok = np.fromiter((int(x) in rt and int(y) in rt for x, y in zip(h, a)),
                         bool, len(sp))
        if ok.sum() < self.CAL_MIN:
            return
        h, a, sp = h[ok], a[ok], sp[ok]
        oh = np.array([rt[int(t)][0] for t in h])
        dh = np.array([rt[int(t)][1] for t in h])
        oa = np.array([rt[int(t)][0] for t in a])
        da = np.array([rt[int(t)][1] for t in a])

        act_t = (sp["home_p100"] + sp["away_p100"]).to_numpy(float)
        self.level += float(np.mean(act_t - (2 * self.level + oh - da + oa - dh))) / 2.0

        ph = np.array([self.pace.get(int(x), self.lg_pace) for x in h])
        pa = np.array([self.pace.get(int(x), self.lg_pace) for x in a])
        mp = float(sp["poss"].to_numpy(float).mean())
        if mp > 1.0:
            self.lg_pace = float((ph * pa).mean() / mp)

        neu = sp["neutral"].to_numpy(bool)
        if (~neu).sum() >= self.CAL_MIN:
            act_m = (sp["home_p100"] - sp["away_p100"]).to_numpy(float)[~neu]
            obs = float(np.mean(act_m - (oh - da - oa + dh)[~neu]))
            n = int((~neu).sum())
            self.hca = (n * obs + self.HCA_W * self.prev_hca) / (n + self.HCA_W)

    def _pace_state(self, g: pd.DataFrame) -> None:
        pace_prev, lg_prev = self.prev_pace
        if len(g):
            poss = g["poss"].to_numpy(float)
            ids = np.concatenate([g["home_id"].to_numpy(), g["away_id"].to_numpy()])
            agg = (pd.DataFrame({"t": ids, "p": np.concatenate([poss, poss])})
                   .groupby("t")["p"].agg(["sum", "size"]))
            lg = (len(g) * float(poss.mean()) + self.W_LEVEL * lg_prev) \
                / (len(g) + self.W_LEVEL)
        else:
            agg = pd.DataFrame({"sum": [], "size": []}, dtype=float)
            lg = lg_prev
        su = agg["sum"].to_dict()
        nn = agg["size"].to_dict()
        pace = {}
        for t in set(su) | set(pace_prev):
            pp = float(pace_prev.get(t, lg))
            pace[int(t)] = (float(su.get(t, 0.0)) + self.W_PACE * pp
                            + self.W_LGPACE * lg) \
                / (float(nn.get(t, 0.0)) + self.W_PACE + self.W_LGPACE)
        self.pace, self.lg_pace = pace, lg

    def _opp_state(self) -> None:
        """Opponent ratings used from here on while accumulating box rows."""
        fit = self.fit
        nd_o = fit.off.get(NOND1_ID, -12.0)
        nd_d = fit.dfn.get(NOND1_ID, -12.0)
        n_games = pd.Series(fit.games, dtype=float)
        b = (n_games / (n_games + self.OPP_BLEND)).reindex(self.L.teams) \
            .fillna(0.0).to_numpy()
        cur_o = pd.Series(fit.off, dtype=float).reindex(self.L.teams) \
            .fillna(nd_o).to_numpy()
        cur_d = pd.Series(fit.dfn, dtype=float).reindex(self.L.teams) \
            .fillna(nd_d).to_numpy()
        car_o, car_d = self._carry_opp_arrays()
        self._opp_o = b * cur_o + (1 - b) * car_o
        self._opp_d = b * cur_d + (1 - b) * car_d

    def _team_resid(self) -> None:
        """The team level, split into the two things player ratings can say.

        A team's rating decomposes into a part the team's own results measure
        directly and two roster deltas, and the two deltas deserve different
        weights because they are different claims:

        * **turnover** `roster_season - roster_prev` - how this season's rotation
          compares with last season's. It competes with the carried team rating
          and the `players` lane's section 4.3 is clear that carrying player
          values forward is *worse* than just using last year's team number, so it
          enters shrunk by `ROSTER_W` and only while `n` is small.
        * **lineup** `roster_proj - roster_season` - how tonight's projected
          lineup compares with the one that produced the season's results. The
          team's own game record contains **no** information about this, so it
          enters at `LINEUP_W` (1.0 by default). This is the availability channel
          and the only place the two twins differ.

              off_hat  = [ n * off_ridge
                           + K0 * (CARRY * off_prev + ROSTER_W * turnover) ] / (n + K0)
              off_team = off_hat + LINEUP_W * (roster_proj - roster_season)
        """
        self.off_hat, self.dfn_hat = {}, {}
        self.roster_season = {}
        for t in self.L.d1.get(self.season, set()):
            t = int(t)
            n = float(self.n_cur.get(t, 0.0))
            ro_s, rd_s = self._roster_sum_season(t)
            self.roster_season[t] = (ro_s, rd_s)
            pv = self._prev_roster.get(t)
            if pv is None:
                turn_o = turn_d = 0.0
            else:
                idx, w = pv
                turn_o = ro_s - float((w * self._o_imp[idx]).sum())
                turn_d = rd_s - float((w * self._d_imp[idx]).sum())
            po = self.CARRY * self.prev_off.get(t, 0.0) + self.ROSTER_W * turn_o
            pdf = self.CARRY * self.prev_dfn.get(t, 0.0) + self.ROSTER_W * turn_d
            self.off_hat[t] = (n * self.fit.off.get(t, po) + self.K0 * po) / (n + self.K0)
            self.dfn_hat[t] = (n * self.fit.dfn.get(t, pdf) + self.K0 * pdf) / (n + self.K0)

    def _roster_sum_season(self, team_id: int) -> tuple[float, float]:
        """`sum_i (season-average minutes_i / 40) * impact_i` for one team."""
        r = self.fs.rotation_arrays_before(team_id, self.now, window_games=0,
                                           season=self.season)
        ids = r["athlete_id"]
        if not len(ids):
            return 0.0, 0.0
        idx = self._ath_index(ids)
        w = r["min_share"] * H.TEAM_MINUTES / 40.0
        return float((w * self._o_imp[idx]).sum()), float((w * self._d_imp[idx]).sum())

    def _ath_index(self, ids: np.ndarray) -> np.ndarray:
        i = np.searchsorted(self.L.ath, ids)
        return np.minimum(i, len(self.L.ath) - 1)

    # ------------------------------------------------------------- projection

    def minutes(self, team_id: int, game_id: int | None) -> tuple[np.ndarray, np.ndarray]:
        """`(athlete_index, minutes)` for one team-game.

        Blind: the trailing rotation, blended between the last `RECENT_GAMES`
        games and the season to date, with anyone who has not appeared in the
        team's last `OUT_GAMES` games projected out. Foresight: the same
        rotation, zeroed for whoever did not dress, water-filled back to 200.
        """
        key = (int(team_id), int(game_id) if (self.foresight and game_id) else 0)
        hit = self._min_cache.get(key)
        if hit is not None:
            return hit
        t, now, s = int(team_id), self.now, self.season
        r8 = self.fs.rotation_arrays_before(t, now, window_games=self.RECENT_GAMES,
                                            season=s)
        ra = self.fs.rotation_arrays_before(t, now, window_games=0, season=s)
        ids = np.union1d(r8["athlete_id"], ra["athlete_id"])
        if not len(ids):
            self._min_cache[key] = (np.zeros(0, dtype=np.int64), np.zeros(0))
            return self._min_cache[key]
        s8 = pd.Series(r8["min_share"], index=r8["athlete_id"]).reindex(ids) \
            .fillna(0.0).to_numpy()
        sa = pd.Series(ra["min_share"], index=ra["athlete_id"]).reindex(ids) \
            .fillna(0.0).to_numpy()
        share = self.RECENT_W * s8 + (1 - self.RECENT_W) * sa

        # Only a player the rotation actually expects to play can be "out". ESPN's
        # box score marks ~5 of a team's 15 dressed players `played = False` every
        # night, most of them end-of-bench; treating those as absences and
        # reallocating their minutes concentrates every team's rotation onto its
        # best players and over-disperses the ratings. The floor is applied in
        # BOTH twins, so they differ only in where the absence comes from.
        out_mask = np.zeros(len(ids), dtype=bool)
        eligible = share >= self.ABS_MIN_SHARE
        if self.foresight and game_id is not None:
            try:
                dressed = self.fs.dressed(int(game_id)).get(t, set())
            except KeyError:
                dressed = None
            if dressed:
                cand = eligible & ~np.isin(ids, np.fromiter(
                    dressed, dtype=np.int64, count=len(dressed)))
                if share[~cand].sum() >= 0.25 * max(share.sum(), 1e-9):
                    out_mask = cand          # else nobody recognisable dressed
        else:
            n_team = float(ra["games_played"].max()) if len(ra["games_played"]) else 0.0
            if n_team >= self.OUT_GAMES + 1:
                r3 = self.fs.rotation_arrays_before(
                    t, now, window_games=self.OUT_GAMES, season=s)
                out_mask = eligible & ~np.isin(ids, r3["athlete_id"])
        mins = H.water_fill(share, out_mask, cap=self.MAX_MIN)
        out = (self._ath_index(ids), mins)
        self._min_cache[key] = out
        return out

    def roster_strength(self, team_id: int, game_id: int | None) -> tuple[float, float]:
        idx, mins = self.minutes(team_id, game_id)
        if not len(idx):
            return 0.0, 0.0
        w = mins / 40.0
        return float((w * self._o_imp[idx]).sum()), float((w * self._d_imp[idx]).sum())

    def team_rating(self, team_id: int, game_id: int | None) -> tuple[float, float]:
        t = int(team_id)
        ro, rd = self.roster_strength(t, game_id)
        so, sd = self.roster_season.get(t, (0.0, 0.0))
        return (self.off_hat.get(t, 0.0) + self.LINEUP_W * (ro - so),
                self.dfn_hat.get(t, 0.0) + self.LINEUP_W * (rd - sd))

    def predict(self, games: pd.DataFrame) -> pd.DataFrame:
        first = self.first_date if self.first_date is not None else self.now
        wk = H.week_of_season(games["date"].to_numpy(), first)
        shape = self.hca_shape.to_numpy()
        base = float(self.hca)
        n = len(games)
        ph, pa = np.empty(n), np.empty(n)
        gid = games["game_id"].to_numpy()
        hid = games["home_id"].to_numpy()
        aid = games["away_id"].to_numpy()
        neu = games["neutral"].to_numpy(bool)
        for i in range(n):
            g = int(gid[i]) if self.foresight else None
            oh, dh = self.team_rating(int(hid[i]), g)
            oa, da = self.team_rating(int(aid[i]), g)
            bump = 0.0 if neu[i] else (base + shape[wk[i]]) / 2.0
            poss = (self.pace.get(int(hid[i]), self.lg_pace)
                    * self.pace.get(int(aid[i]), self.lg_pace) / max(self.lg_pace, 1.0))
            pm = self.lg_pace + self.MARGIN_PACE_W * (poss - self.lg_pace)
            tot = (2 * self.level + oh - da + oa - dh) * poss / 100.0
            mar = (2 * bump + oh - da - oa + dh) * pm / 100.0
            ph[i] = (tot + mar) / 2.0
            pa[i] = (tot - mar) / 2.0
        return pd.DataFrame({"game_id": games["game_id"].to_numpy(),
                             "pred_home": ph, "pred_away": pa})

    # ------------------------------------------------------------ ratings dump

    def rating_frame(self) -> pd.DataFrame:
        """The current as-of ratings, one row per rated athlete."""
        m = self._rated
        T = self._tot
        out = pd.DataFrame({
            "athlete_id": self.L.ath[m],
            "season": self.season,
            "asof": self.now,
            "o_impact": self._o_imp[m],
            "d_impact": self._d_imp[m],
            "net_impact": self._o_imp[m] + self._d_imp[m],
            "minutes_basis": T.minutes[m],
            "poss_basis": T.poss[m],
            "games_basis": T.games[m],
            "season_minutes": self.C.minutes[m],
            "season_games": self.C.games[m],
            "mpg": T.minutes[m] / np.maximum(T.games[m], 1.0),
        })
        ms, so, sd = self.season_impacts()
        out["o_season"] = pd.Series(so, index=self.L.ath[ms]).reindex(
            self.L.ath[m]).to_numpy()
        out["d_season"] = pd.Series(sd, index=self.L.ath[ms]).reindex(
            self.L.ath[m]).to_numpy()
        out["net_season"] = out["o_season"] + out["d_season"]
        return out


# ============================================================ harness models


class _Base:
    """Harness model: `fit` per season, `advance` + `predict` per window."""

    FORESIGHT = False

    def __init__(self, **kw):
        self.eng = BoxEngine(foresight_mode=self.FORESIGHT, **kw)
        self._season = None

    def fit(self, store):
        self.eng.fit_season(int(store.season))
        self._season = int(store.season)

    def predict(self, store, games):
        if games is None or not len(games):
            return None
        if self._season != int(store.season):
            self.fit(store)
        self.eng.advance(store.now)
        return self.eng.predict(games)


class BlindModel(_Base):
    """Leak-free twin: minutes from `rotation_before`, absences *forecast*."""
    FORESIGHT = False


class ForeModel(_Base):
    """`MODEL_FORESIGHT = True`: minutes reallocated among the players who dressed."""
    FORESIGHT = True


# ================================================================ ratings file


RATING_SNAPSHOT_MD = ((11, 15), (12, 15), (1, 15), (2, 15), (3, 15), (4, 20))


def _snapshot_dates(season: int) -> list[pd.Timestamp]:
    return [pd.Timestamp(year=season - 1 if mo >= 7 else season, month=mo, day=day)
            for mo, day in RATING_SNAPSHOT_MD]


def build_ratings(seasons=range(2011, 2028), out: Path | None = RATINGS_PATH,
                  verbose: bool = True, **kw) -> pd.DataFrame:
    """Walk every season forward and dump the as-of ratings at six dates a season.

    Snapshots run mid-November to late April, so a season's last row is its
    end-of-season rating and its first is three weeks old. Every row uses only
    games strictly before its own `asof`.
    """
    eng = BoxEngine(foresight_mode=False, **kw)
    names = pd.read_parquet(F.PLAYER_GAMES_PATH, columns=["athlete_id", "name", "date"])
    names = (names.sort_values("date").drop_duplicates("athlete_id", keep="last")
             .set_index("athlete_id")["name"])
    teams = _season_team_map()
    frames, t0 = [], time.time()
    for s in seasons:
        eng.fit_season(int(s))
        for d in _snapshot_dates(int(s)):
            eng.advance(d)
            fr = eng.rating_frame()
            # only players who have actually played this season: a decayed box
            # history exists for everyone who ever played in D1, and dumping all
            # of them would make the file 4x bigger and much less browsable.
            frames.append(fr[fr["season_minutes"].to_numpy() > 0])
        if verbose:
            print(f"  {s}: {len(frames[-1]):>6,} rated players "
                  f"({time.time() - t0:.0f}s)", flush=True)
    df = pd.concat(frames, ignore_index=True)
    df["name"] = df["athlete_id"].map(names)
    df["team_id"] = teams.reindex(pd.MultiIndex.from_arrays(
        [df["season"], df["athlete_id"]])).to_numpy()
    df = df[["athlete_id", "name", "season", "asof", "team_id",
             "o_impact", "d_impact", "net_impact",
             "o_season", "d_season", "net_season",
             "minutes_basis", "poss_basis", "games_basis",
             "season_minutes", "season_games", "mpg"]]
    df = df.sort_values(["season", "asof", "net_impact"],
                        ascending=[True, True, False], ignore_index=True)
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, index=False)
        if verbose:
            print(f"wrote {out}  ({len(df):,} rows, "
                  f"{Path(out).stat().st_size / 1e6:.1f} MB)")
    return df


def _season_team_map() -> pd.Series:
    """(season, athlete) -> the team he logged the most minutes for that season."""
    L = lake()
    df = pd.DataFrame({"season": L.r["season"].astype(int),
                       "athlete_id": L.ath[L.r["ai"]],
                       "team_id": L.teams[L.r["ti"]],
                       "minutes": L.r["minutes"].astype(float)})
    g = (df.groupby(["season", "athlete_id", "team_id"], as_index=False)["minutes"].sum()
           .sort_values("minutes").drop_duplicates(["season", "athlete_id"], keep="last"))
    return g.set_index(["season", "athlete_id"])["team_id"]


# ======================================================================= tuning


DEV_SEASONS = (2016, 2019, 2023)


def run_engine(seasons, foresight: bool = False, verbose: bool = False,
               **kw) -> pd.DataFrame:
    """Walk the engine over `seasons` on the harness's own window grid, without
    the harness - used for ablation so a variant costs one pass, not a run."""
    from .harness import windows
    L = lake()
    games = L.games
    eng = BoxEngine(foresight_mode=foresight, **kw)
    rows, t0 = [], time.time()
    for s in seasons:
        eng.fit_season(int(s))
        for start, end in windows(games, int(s)):
            win = games[(games["date"] >= start) & (games["date"] < end)
                        & (games["season"] == int(s))]
            if win.empty:
                continue
            eng.advance(start)
            rows.append(eng.predict(win[list(G.PREGAME_COLS)].reset_index(drop=True)))
        if verbose:
            print(f"  {s} done ({time.time() - t0:.0f}s)", flush=True)
    preds = pd.concat(rows, ignore_index=True)
    return preds.merge(games[["game_id", "season", "date"]], on="game_id", how="left")


def _score(preds: pd.DataFrame, seasons) -> dict:
    L = lake()
    g = L.games[L.games["season"].isin(list(seasons))]
    sc = M.score_preds(preds, g)
    nov = []
    for s in seasons:
        gs = L.games[L.games["season"] == s]
        if not len(gs):
            continue
        cut = gs["date"].min() + pd.Timedelta(days=30)
        nov.append(gs[gs["date"] < cut])
    if nov:
        sc["nov"] = M.score_preds(preds, pd.concat(nov))["margin_mae"]
    return sc


def dev(argv=None) -> pd.DataFrame:
    """Ablation on {2016, 2019, 2023}. All tuning happened here."""
    variants = {
        "full": {},
        "LAM=1": {"LAM": 1.0}, "LAM=4": {"LAM": 4.0}, "LAM=8": {"LAM": 8.0},
        "K0=1": {"K0": 1.0}, "K0=4": {"K0": 4.0},
        "CARRY=0.8": {"CARRY": 0.8}, "CARRY=1.0": {"CARRY": 1.0},
        "DECAY=0.3": {"DECAY": 0.3}, "DECAY=0.7": {"DECAY": 0.7},
        "PSEUDO=120": {"PSEUDO": 120.0}, "PSEUDO=450": {"PSEUDO": 450.0},
        "no role blocks": {"N_BLOCKS": 1},
        "blocks by mpg": {"BLOCK_BY": "mpg"},
        "box defence = all feats": {"DFN_FEATS": PROFILE_COLS},
        "roster turnover on": {"ROSTER_W": 0.5},
        "no lineup channel": {"LINEUP_W": 0.0},
        "no player channel": {"PSEUDO": 1e9},
        "no recency blend": {"RECENT_W": 0.0},
        "no out-forecast": {"OUT_GAMES": 99},
        "guarantee games full": {"W_GUAR": 1.0},
        "flat home edge": {"HCA_W": 1e9},
        "no pace in margin": {"MARGIN_PACE_W": 0.0},
        "minutes cap 40": {"MAX_MIN": 40.0},
    }
    rows = []
    for name, kw in variants.items():
        t0 = time.time()
        p = run_engine(DEV_SEASONS, **kw)
        sc = _score(p, DEV_SEASONS)
        rows.append({"variant": name, "margin_mae": sc["margin_mae"],
                     "total_mae": sc["total_mae"], "nov_mae": sc.get("nov"),
                     "winner_pct": sc["winner_pct"], "cal_slope": sc["cal_slope"],
                     "secs": round(time.time() - t0)})
        print(pd.DataFrame(rows[-1:]).to_string(index=False), flush=True)
    out = pd.DataFrame(rows).sort_values("margin_mae").reset_index(drop=True)
    print()
    print(out.to_string(index=False))
    return out


# ===================================================================== analysis


def _ats_pct(cover: np.ndarray) -> float:
    d = cover[cover != 0]
    return 100.0 * float((d > 0).mean()) if len(d) else float("nan")


def _cluster_ci(dates, wins, n_boot: int = 2000, seed: int = 11,
                q=(2.5, 97.5)) -> tuple[float, float]:
    """Date-clustered bootstrap CI for a win rate (per `edges.md` Sec 3.4)."""
    dates = np.asarray(dates)
    wins = np.asarray(wins, float)
    uniq, inv = np.unique(dates, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    inv_s, wins_s = inv[order], wins[order]
    starts = np.searchsorted(inv_s, np.arange(len(uniq)))
    ends = np.append(starts[1:], len(inv_s))
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        w = np.concatenate([wins_s[starts[p]:ends[p]] for p in pick])
        out[b] = 100.0 * w.mean() if len(w) else np.nan
    return float(np.nanpercentile(out, q[0])), float(np.nanpercentile(out, q[1]))


def _mean_ci(x) -> tuple[float, float, float, int]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return float("nan"), float("nan"), float("nan"), 0
    se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")
    return float(x.mean()), float(x.mean() - 1.96 * se), float(x.mean() + 1.96 * se), len(x)


def _panel() -> pd.DataFrame:
    """One row per game: both models' margins, the line, and the absence context."""
    L = lake()
    g = L.games.copy()
    blind = pd.read_parquet(G.EXP / "preds_pbox_blind.parquet")
    fore = pd.read_parquet(G.EXP / "preds_pbox_fore.parquet")
    for name, p in (("blind", blind), ("fore", fore)):
        p = p.drop_duplicates("game_id")
        g[f"m_{name}"] = g["game_id"].map(
            pd.Series((p["pred_home"] - p["pred_away"]).to_numpy(),
                      index=p["game_id"].to_numpy()))
        g[f"t_{name}"] = g["game_id"].map(
            pd.Series((p["pred_home"] + p["pred_away"]).to_numpy(),
                      index=p["game_id"].to_numpy()))
    tor = G.EXP / "preds_b_torvik_sked.parquet"
    if tor.exists():
        p = pd.read_parquet(tor).drop_duplicates("game_id")
        g["m_torvik"] = g["game_id"].map(
            pd.Series((p["pred_home"] - p["pred_away"]).to_numpy(),
                      index=p["game_id"].to_numpy()))
    g["actual"] = g["home_score"] - g["away_score"]
    g["line"] = -g["spread_close"]
    g["delta"] = g["m_fore"] - g["m_blind"]          # the player-specific adjustment

    ab = F.load_absences(columns=["game_id", "team_id", "trailing_min_share",
                                  "top3", "trailing_rank", "absence_type"])
    grp = ab.groupby(["game_id", "team_id"])
    share = grp["trailing_min_share"].sum()
    best = grp["trailing_rank"].min()
    nabs = grp.size()
    key_h = pd.MultiIndex.from_arrays([g["game_id"], g["home_id"]])
    key_a = pd.MultiIndex.from_arrays([g["game_id"], g["away_id"]])
    g["share_h"] = share.reindex(key_h).fillna(0.0).to_numpy()
    g["share_a"] = share.reindex(key_a).fillna(0.0).to_numpy()
    g["rank_h"] = best.reindex(key_h).fillna(99).to_numpy()
    g["rank_a"] = best.reindex(key_a).fillna(99).to_numpy()
    g["n_h"] = nabs.reindex(key_h).fillna(0).to_numpy()
    g["n_a"] = nabs.reindex(key_a).fillna(0).to_numpy()
    g["net_share"] = g["share_h"] - g["share_a"]     # home-relative, the Sec 4.3 regressor
    g["top3_h"] = g["rank_h"] <= 3
    g["top3_a"] = g["rank_a"] <= 3
    g["affected"] = (g["top3_h"] & ~g["top3_a"]) | (g["top3_a"] & ~g["top3_h"])
    g["any_abs"] = (g["n_h"] > 0) | (g["n_a"] > 0)
    return g


def _mae(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.mean(np.abs(a[m] - b[m]))) if m.any() else float("nan")


def _twin_block(g: pd.DataFrame, label: str) -> dict:
    L = lake()
    sub = L.games[L.games["game_id"].isin(set(g["game_id"]))]
    out = {"label": label, "n": int(len(g))}
    for mode in ("blind", "fore"):
        p = pd.DataFrame({"game_id": g["game_id"],
                          "pred_home": (g[f"t_{mode}"] + g[f"m_{mode}"]) / 2,
                          "pred_away": (g[f"t_{mode}"] - g[f"m_{mode}"]) / 2})
        sc = M.score_preds(p, sub)
        out[f"{mode}_mae"] = sc.get("margin_mae")
        out[f"{mode}_total_mae"] = sc.get("total_mae")
        out[f"{mode}_winner"] = sc.get("winner_pct")
        out[f"{mode}_reg"] = sc.get("reg_model")
        out[f"{mode}_reg_se"] = sc.get("reg_model_se")
        out[f"{mode}_line_mae"] = sc.get("line_margin_mae")
        out[f"{mode}_ats0"] = next((r["pct"] for r in sc.get("ats", [])
                                    if r["edge"] == 0), None)
    out["delta_mae"] = (out["blind_mae"] - out["fore_mae"]) \
        if out.get("blind_mae") and out.get("fore_mae") else None
    return out


def analysis(n_boot: int = 2000) -> dict:
    """Every number in `docs/reports/player-box.md`, printed and returned."""
    g = _panel()
    res: dict = {}
    pr = print

    pr("\n=== 1. blind vs foresight ===")
    rows = []
    scored = g[g["m_blind"].notna() & g["m_fore"].notna()]
    rows.append(_twin_block(scored, "pooled 2015-2027"))
    rows.append(_twin_block(scored[scored["season"] >= 2024], "live era 2024-27"))
    rows.append(_twin_block(scored[scored["affected"]], "top-3 absence games"))
    rows.append(_twin_block(scored[scored["affected"] & (scored["season"] >= 2024)],
                            "top-3 absence, 2024-27"))
    rows.append(_twin_block(scored[scored["any_abs"]], "any rotation absence"))
    rows.append(_twin_block(scored[~scored["any_abs"]], "no absence either side"))
    tw = pd.DataFrame(rows)
    pr(tw.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    res["twins"] = tw.to_dict("records")

    pr("\n--- per-season margin MAE ---")
    per = (scored.groupby("season")
           .apply(lambda d: pd.Series({
               "n": len(d),
               "blind": _mae(d["m_blind"], d["actual"]),
               "fore": _mae(d["m_fore"], d["actual"]),
               "torvik": _mae(d.get("m_torvik"), d["actual"])
               if "m_torvik" in d else np.nan,
               "line": _mae(d["line"], d["actual"])}), include_groups=False))
    pr(per.to_string(float_format=lambda v: f"{v:.3f}"))
    res["per_season"] = per.reset_index().to_dict("records")

    pr("\n=== 2. player-specific vs the scalar minute-share rule ===")
    lined = scored[scored["line"].notna()].copy()
    aff = lined[lined["affected"]].copy()
    res["scalar"] = _scalar_vs_player(lined, aff, pr)

    pr("\n=== 3. star-out ATS, walk-forward ===")
    res["ats"] = _star_out_ats(scored, n_boot, pr)

    pr("\n=== 4. face validity ===")
    res["faces"] = _face_validity(pr)

    ANALYSIS_PATH.parent.mkdir(parents=True, exist_ok=True)
    ANALYSIS_PATH.write_text(json.dumps(res, indent=1, default=str))
    pr(f"\n[pbox] wrote {ANALYSIS_PATH}")
    return res


def _scalar_vs_player(lined: pd.DataFrame, aff: pd.DataFrame, pr) -> dict:
    """Does the identity of the missing player beat `-5.94 * net absent share`?"""
    out = {}
    # (a) the published slope, applied as-is, on top of the closing line
    for base_name, base in (("line", "line"), ("pbox_blind", "m_blind")):
        rows = []
        for cut_name, d in (("all lined", lined), ("top-3 absence", aff)):
            b = d[base].to_numpy(float)
            act = d["actual"].to_numpy(float)
            sc_pub = SCALAR_SLOPE_LINE * d["net_share"].to_numpy(float)
            # walk-forward scalar: fitted on seasons strictly before each season
            sc_wf = np.full(len(d), np.nan)
            for s in sorted(d["season"].unique()):
                tr = lined[lined["season"] < s]
                if len(tr) < 500:
                    continue
                x = tr["net_share"].to_numpy(float)
                y = (tr["actual"] - tr[base]).to_numpy(float)
                ok = np.isfinite(x) & np.isfinite(y)
                slope = float(np.dot(x[ok], y[ok]) / max(np.dot(x[ok], x[ok]), 1e-9))
                m = (d["season"] == s).to_numpy()
                sc_wf[m] = slope * d.loc[m, "net_share"].to_numpy(float)
            delta = d["delta"].to_numpy(float)
            rows.append({
                "base": base_name, "cut": cut_name, "n": len(d),
                "mae_base": _mae(b, act),
                "mae_scalar_pub": _mae(b + sc_pub, act),
                "mae_scalar_wf": _mae(b + np.nan_to_num(sc_wf), act),
                "mae_player": _mae(b + delta, act),
                "mae_player_half": _mae(b + 0.5 * delta, act)})
        t = pd.DataFrame(rows)
        pr(t.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        out[base_name] = t.to_dict("records")

    # (b) direction agreement and size, on the affected games
    d = aff
    resid_line = (d["actual"] - d["line"]).to_numpy(float)
    resid_blind = (d["actual"] - d["m_blind"]).to_numpy(float)
    delta = d["delta"].to_numpy(float)
    scal = SCALAR_SLOPE_LINE * d["net_share"].to_numpy(float)
    rows = []
    for nm, adj, resid in (("player-specific", delta, resid_line),
                           ("scalar", scal, resid_line),
                           ("player-specific", delta, resid_blind),
                           ("scalar", scal, resid_blind)):
        m = np.isfinite(adj) & np.isfinite(resid) & (np.abs(adj) > 1e-9)
        rows.append({"adjustment": nm,
                     "vs": "line" if resid is resid_line else "pbox_blind",
                     "n": int(m.sum()),
                     "mean_adj": float(adj[m].mean()),
                     "sd_adj": float(adj[m].std()),
                     "dir_agree_pct": 100.0 * float(
                         (np.sign(adj[m]) == np.sign(resid[m])).mean()),
                     "corr": float(np.corrcoef(adj[m], resid[m])[0, 1])})
    t = pd.DataFrame(rows)
    pr("\n--- direction of adjustment vs what happened (affected games) ---")
    pr(t.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    out["direction"] = t.to_dict("records")

    # (c) the two adjustments against each other in one regression
    m = np.isfinite(delta) & np.isfinite(scal) & np.isfinite(resid_line)
    X = np.column_stack([np.ones(m.sum()), scal[m], delta[m]])
    coef, *_ = np.linalg.lstsq(X, resid_line[m], rcond=None)
    r = resid_line[m] - X @ coef
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X) * r.var(ddof=3)))
    pr(f"\nresidual_vs_line ~ 1 + scalar + player   (n = {int(m.sum())})")
    pr(f"  scalar {coef[1]:+.3f} ({se[1]:.3f})   player {coef[2]:+.3f} ({se[2]:.3f})")
    out["joint"] = {"n": int(m.sum()), "scalar": float(coef[1]),
                    "scalar_se": float(se[1]), "player": float(coef[2]),
                    "player_se": float(se[2])}

    # (d) the absence effect the infra measured, as this lane's twins see it
    rows = []
    for nm, col in (("vs closing line", "line"), ("vs pbox_blind", "m_blind"),
                    ("vs pbox_fore", "m_fore")):
        side_h = lined[lined["top3_h"] & ~lined["top3_a"]]
        side_a = lined[lined["top3_a"] & ~lined["top3_h"]]
        r_h = (side_h["actual"] - side_h[col]).to_numpy(float)
        r_a = -(side_a["actual"] - side_a[col]).to_numpy(float)
        mean, lo, hi, n = _mean_ci(np.concatenate([r_h, r_a]))
        rows.append({"reference": nm, "n": n, "mean_resid": mean,
                     "lo": lo, "hi": hi})
    t = pd.DataFrame(rows)
    pr("\n--- shorthanded side's residual (top-3 out, opponent not) ---")
    pr(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    out["shorthanded_residual"] = t.to_dict("records")
    return out


def _star_out_ats(scored: pd.DataFrame, n_boot: int, pr) -> dict:
    """Fade the shorthanded side; does my predicted impact sharpen the flat rule?

    One row per (lined game, shorthanded side) with the opponent not missing a
    top-3 player. `impact` is how much worse the foresight twin thinks that side
    is than the blind twin does - a positive number means "my ratings say this
    absence hurts". The fade wins when the shorthanded side fails to cover.
    """
    d = scored[scored["line"].notna() & scored["affected"]].copy()
    h = d[d["top3_h"]].copy()
    a = d[d["top3_a"]].copy()
    # `delta` is the home-relative margin adjustment, so the shorthanded side's
    # own cost is -delta when it is the home team and +delta when it is away.
    h["impact"] = -h["delta"]
    a["impact"] = a["delta"]
    h["cover"] = np.sign((h["actual"] - h["line"]).to_numpy())
    a["cover"] = np.sign((a["line"] - a["actual"]).to_numpy())
    bets = pd.concat([h[["game_id", "date", "season", "impact", "cover"]],
                      a[["game_id", "date", "season", "impact", "cover"]]],
                     ignore_index=True)
    bets["fade_win"] = (bets["cover"] < 0).astype(float)   # side failed to cover
    bets = bets[bets["cover"] != 0]

    out = {}
    flat = bets["fade_win"].to_numpy()
    lo, hi = _cluster_ci(bets["date"], flat, n_boot)
    pr(f"flat fade of every shorthanded side: {100 * flat.mean():.2f} % "
       f"({len(flat)} bets), clustered 95 % CI [{lo:.2f}, {hi:.2f}]")
    out["flat"] = {"bets": int(len(flat)), "pct": 100 * float(flat.mean()),
                   "ci": [lo, hi]}

    grid = [-99.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5,
            3.0, 3.5, 4.0, 5.0, 6.0]
    rows = []
    for th in grid:
        m = bets["impact"].to_numpy() >= th
        if m.sum() < 50:
            continue
        rows.append({"threshold": th, "bets": int(m.sum()),
                     "pct": 100 * float(bets["fade_win"].to_numpy()[m].mean())})
    pr("\nin-sample threshold sweep (NOT a result - the honest path is below):")
    pr(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    out["sweep"] = rows

    rows = []
    for th in grid[1:]:
        m = bets["impact"].to_numpy() <= -th
        if m.sum() < 50:
            continue
        w = 1.0 - bets["fade_win"].to_numpy()[m]        # back the short side
        rows.append({"threshold": -th, "bets": int(m.sum()),
                     "back_pct": 100 * float(w.mean())})
    if rows:
        pr("\nbacking the shorthanded side when the ratings say the absence is "
           "harmless (in-sample):")
        pr(pd.DataFrame(rows).to_string(index=False,
                                        float_format=lambda v: f"{v:.2f}"))
        out["back_sweep"] = rows

    # the honest path: threshold chosen on seasons < S, graded on S
    BE = 52.381
    picks, graded = [], []
    for S in sorted(bets["season"].unique()):
        if S < 2018:
            continue
        tr = bets[bets["season"] < S]
        if len(tr) < 300:
            continue
        best, best_sc = None, -1e9
        for th in grid:
            m = tr["impact"].to_numpy() >= th
            w = tr["fade_win"].to_numpy()[m]
            if len(w) < 150:
                continue
            sc = (w.sum() + 250 * BE / 100) / (len(w) + 250)
            if sc > best_sc:
                best, best_sc = th, sc
        if best is None:
            continue
        te = bets[bets["season"] == S]
        m = te["impact"].to_numpy() >= best
        picks.append({"season": int(S), "threshold": best,
                      "bets": int(m.sum()),
                      "pct": 100 * float(te["fade_win"].to_numpy()[m].mean())
                      if m.sum() else None})
        graded.append(te[m])
    pr("\nhonest walk-forward path (threshold fitted on seasons < S):")
    pr(pd.DataFrame(picks).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    out["path"] = picks
    if graded:
        gg = pd.concat(graded, ignore_index=True)
        w = gg["fade_win"].to_numpy()
        lo, hi = _cluster_ci(gg["date"], w, n_boot)
        pr(f"pooled honest: {100 * w.mean():.2f} % on {len(w)} bets, "
           f"clustered 95 % CI [{lo:.2f}, {hi:.2f}]")
        out["honest"] = {"bets": int(len(w)), "pct": 100 * float(w.mean()),
                         "ci": [lo, hi]}
        live = gg[gg["season"] >= 2024]
        if len(live) > 50:
            w2 = live["fade_win"].to_numpy()
            lo2, hi2 = _cluster_ci(live["date"], w2, n_boot)
            pr(f"  2024-27 only: {100 * w2.mean():.2f} % on {len(w2)} bets, "
               f"CI [{lo2:.2f}, {hi2:.2f}]")
            out["honest_live"] = {"bets": int(len(w2)),
                                  "pct": 100 * float(w2.mean()),
                                  "ci": [lo2, hi2]}
        # the same volume, chosen at random among shorthanded sides
        rng = np.random.default_rng(7)
        k = len(w)
        samp = [bets["fade_win"].to_numpy()[rng.choice(len(bets), k, replace=False)].mean()
                for _ in range(400)]
        pr(f"  same number of bets drawn at random from the flat rule: "
           f"{100 * float(np.mean(samp)):.2f} % "
           f"(sd {100 * float(np.std(samp)):.2f})")
        out["random_same_n"] = {"pct": 100 * float(np.mean(samp)),
                                "sd": 100 * float(np.std(samp))}
    return out


def _face_validity(pr, seasons=(2019, 2024, 2027)) -> dict:
    """Top-25 lists, the rating distribution, and honest year-over-year stability.

    Lists are built on `net_season` / `o_season` - the rating from **that
    season's** box line alone. The headline `net_impact` carries a player's own
    earlier seasons at `DECAY` per season, which would put a senior ahead of an
    equally good sophomore for reasons that are not about this season.
    """
    if not RATINGS_PATH.exists():
        pr(f"{RATINGS_PATH} not built - run `players_box ratings` first")
        return {}
    r = pd.read_parquet(RATINGS_PATH)
    fin = r.sort_values("asof").drop_duplicates(["season", "athlete_id"], keep="last")
    out = {}

    def _cut(d):
        """Adaptive minutes floor: 60 % of the season's 99th-percentile minutes,
        so a part-season like 2027 is not filtered down to nothing."""
        return d[d["season_minutes"] >= 0.60 * d["season_minutes"].quantile(0.99)]

    cols = ["name", "o_season", "d_season", "net_season", "net_impact",
            "season_minutes", "mpg"]
    for sn in seasons:
        d = _cut(fin[fin["season"] == sn])
        pr(f"\n--- top 25 by season net impact, {sn} "
           f"({len(d)} qualified, floor {d['season_minutes'].min():.0f} min) ---")
        top = d.nlargest(25, "net_season")
        pr(top[cols].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        pr(f"\n   top 12 by OFFENSIVE impact alone, {sn}:")
        pr(d.nlargest(12, "o_season")[["name", "o_season", "d_season", "mpg"]]
           .to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        out[str(sn)] = top[["athlete_id"] + cols].to_dict("records")
        out[f"{sn}_off"] = d.nlargest(12, "o_season")[
            ["athlete_id", "name", "o_season"]].to_dict("records")

    pr("\n--- where some well-known players land (rank by season net impact) ---")
    spots = {2019: ["Zion Williamson", "Ja Morant", "Grant Williams", "Cassius Winston",
                    "Carsen Edwards", "Markus Howard", "Rui Hachimura"],
             2024: ["Zach Edey", "Reed Sheppard", "Dalton Knecht", "RJ Davis",
                    "Tristen Newton", "Mark Sears", "Donovan Clingan"]}
    rows = []
    for sn, names in spots.items():
        d = _cut(fin[fin["season"] == sn]).sort_values("net_season", ascending=False) \
            .reset_index(drop=True)
        for nm in names:
            hit = d.index[d["name"] == nm].tolist()
            rows.append({"season": sn, "name": nm,
                         "rank": (hit[0] + 1) if hit else None,
                         "of": len(d),
                         "net_season": float(d.loc[hit[0], "net_season"]) if hit else None,
                         "o_season": float(d.loc[hit[0], "o_season"]) if hit else None,
                         "d_season": float(d.loc[hit[0], "d_season"]) if hit else None})
    t = pd.DataFrame(rows)
    pr(t.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    out["spot_checks"] = t.to_dict("records")

    pr("\n--- rating distribution (season rating, qualified players) ---")
    q = pd.concat([_cut(fin[fin["season"] == sn]) for sn in sorted(fin["season"].unique())])
    dist = q.groupby("season")["net_season"].agg(
        n="size", mean="mean", sd="std", p5=lambda x: x.quantile(0.05),
        p50="median", p95=lambda x: x.quantile(0.95), mx="max").round(2)
    pr(dist.to_string())
    out["dist"] = dist.reset_index().to_dict("records")
    pr("\n   by position group (2024): ")
    pr(q[q["season"] == 2024].groupby(
        pd.cut(q[q["season"] == 2024]["mpg"], [0, 20, 28, 45]), observed=True)
        [["o_season", "d_season", "net_season"]].mean().round(2).to_string())

    pr("\n--- year-over-year stability, qualified in both seasons ---")
    f = q[["athlete_id", "season", "o_season", "d_season", "net_season",
           "o_impact", "d_impact", "net_impact"]]
    nxt = f.copy()
    nxt["season"] = nxt["season"] - 1
    j = f.merge(nxt, on=["athlete_id", "season"], suffixes=("", "_next"))
    rows = []
    for sn, d in j.groupby("season"):
        if len(d) < 50:
            continue
        rows.append({"season": int(sn), "n": len(d),
                     "corr_o": float(d["o_season"].corr(d["o_season_next"])),
                     "corr_d": float(d["d_season"].corr(d["d_season_next"])),
                     "corr_net": float(d["net_season"].corr(d["net_season_next"])),
                     "corr_net_carried": float(
                         d["net_impact"].corr(d["net_impact_next"]))})
    t = pd.DataFrame(rows)
    pr(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    pooled = {"n": int(len(j)),
              "corr_o": float(j["o_season"].corr(j["o_season_next"])),
              "corr_d": float(j["d_season"].corr(j["d_season_next"])),
              "corr_net": float(j["net_season"].corr(j["net_season_next"])),
              "corr_net_carried": float(j["net_impact"].corr(j["net_impact_next"]))}
    pr(f"pooled season-only: corr_o {pooled['corr_o']:.3f}  "
       f"corr_d {pooled['corr_d']:.3f}  corr_net {pooled['corr_net']:.3f}   "
       f"(carried rating, mechanically autocorrelated: "
       f"{pooled['corr_net_carried']:.3f})   n = {pooled['n']}")
    out["yoy"] = t.to_dict("records")
    out["yoy_pooled"] = pooled
    return out


# ========================================================================= CLI


def _cli(argv=None):
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else "ratings"
    if cmd == "ratings":
        build_ratings()
    elif cmd == "analysis":
        analysis()
    elif cmd == "dev":
        dev()
    elif cmd == "coefs":
        eng = BoxEngine()
        eng.fit_season(int(argv[1]) if len(argv) > 1 else 2024)
        print(f"box map: n = {eng.map_o.n} team-seasons, "
              f"R2 off {eng.map_o.r2[0]:.3f} / dfn {eng.map_d.r2[1]:.3f}")
        print("--- offence map ---")
        print(eng.map_o.coefs()[["block", "feat", "off"]].to_string(
            index=False, float_format=lambda v: f"{v:.3f}"))
        print("--- defence map ---")
        print(eng.map_d.coefs()[["block", "feat", "dfn"]].to_string(
            index=False, float_format=lambda v: f"{v:.3f}"))
    else:
        raise SystemExit("usage: python3 -m hoops.exp.players_box "
                         "[ratings|analysis|dev|coefs]")


if __name__ == "__main__":
    _cli()
