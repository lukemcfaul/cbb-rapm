"""Game-level with/without player impact — the on-off rating lane.

What happens to a team's margin when a player does not play, pooled over every
natural experiment in the 2010-2027 box scores and shrunk hard toward the
minute-share prior that carries almost all of the information.

The lane in one paragraph
-------------------------
`docs/reports/foresight-infra.md` establishes that a missing rotation player is
worth about **−6 points of margin per unit of missing minute share against the
closing line and −9.6 against a team model**, and that a *single* team's
with/without split is pure noise (±3-5 points of standard error on 5-15 games).
So the only way to learn anything player-specific is to pool thousands of
absence events and shrink. This module does exactly that: it builds an as-of
team-rating baseline, measures every absence event as a deviation from it,
fits a role-based prior (minute share × role band) plus a per-player deviation
under empirical-Bayes ridge shrinkage, and re-fits the whole thing at every
Monday of every test season so the ratings are strictly as-of.

Pipeline
--------
    cd src
    python3 -m hoops.exp.players_onoff base      # as-of baseline preds 2010-2027     9 s
    python3 -m hoops.exp.players_onoff panel     # rotation panel from player_games  16 s
    python3 -m hoops.exp.players_onoff events    # absence events + baseline residual 2 s
    python3 -m hoops.exp.players_onoff fit       # 270 weekly as-of snapshots        18 s
    python3 -m hoops.exp.players_onoff ratings   # ratings_onoff.parquet              2 s
    python3 -m hoops.exp.players_onoff eval      # the report numbers         3 min (+12
                                                 # for the seven ablation walks, which
                                                 # are cached in onoff_abl_*.parquet;
                                                 # `eval --force` re-walks them, and
                                                 # `all` forces them, because refitting
                                                 # the snapshots makes them stale)
    python3 -m hoops.exp.players_onoff all

    python3 -m hoops.exp.harness run onoff_blind
    python3 -m hoops.exp.harness run onoff_fore

Artefacts, all in `data/mbb/exp/` (gitignored)
----------------------------------------------
`onoff_base.parquet`      walk-forward baseline prediction for every game 2010-2027
`onoff_panel.parquet`     one row per (team-game, expected-rotation player), absent or not
`onoff_events.parquet`    the absence events, joined to the baseline residual
`onoff_snapshots.parquet` as-of player deltas at every Monday of 2015-2027
`onoff_prior.parquet`     as-of prior coefficients + shrinkage constants per Monday
`onoff_blind_out.parquet` the **leak-free** availability forecast per (Monday, team)
`ratings_onoff.parquet`   the deliverable: per (season, player) impact estimates
`onoff_eval.json`         every number quoted in `docs/reports/player-onoff.md`

Sign convention
---------------
`impact` is **points of home-relative margin the team loses by not having him**,
so a positive impact means the team is worse without him. For a game,

    resid_home = Σ_{p absent for away} impact_p − Σ_{p absent for home} impact_p + e

which is the `X` matrix built by `event_matrix`: `+1` for an away absence, `−1`
for a home absence.

Leakage
-------
Everything here is leak-free *except* the one accessor the foresight channel
exists for. `onoff_blind` never learns who dressed; it forecasts availability
from `rotation_before` plus "has he been missing games up to the window start",
both of which read only completed games strictly before `store.now`.
`onoff_fore` sets `MODEL_FORESIGHT = True` and calls `Foresight.dressed`.

The ratings themselves are as-of at weekly resolution: the snapshot used for a
game is the one fitted at that game's window start from absence events dated
strictly before it, with cross-season carryover decayed by `EVENT_HALFLIFE_DAYS`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from . import foresight as F
from . import games as G
from . import harness as H
from .store import Store

# ----------------------------------------------------------------- paths / knobs

BASE_PATH = G.EXP / "onoff_base.parquet"
PANEL_PATH = G.EXP / "onoff_panel.parquet"
EVENTS_PATH = G.EXP / "onoff_events.parquet"
SNAP_PATH = G.EXP / "onoff_snapshots.parquet"
PRIOR_PATH = G.EXP / "onoff_prior.parquet"
BLIND_PATH = G.EXP / "onoff_blind_out.parquet"
RATINGS_PATH = G.EXP / "ratings_onoff.parquet"
EVAL_PATH = G.EXP / "onoff_eval.json"
NAMES_PATH = G.EXP / "onoff_names.parquet"

ALL_SEASONS = tuple(range(2010, 2028))
TEST_SEASONS = tuple(range(2015, 2028))

#: baseline team ridge: ridge penalty, recency half-life in days, seasons of history
BASE_LAM = 0.5
BASE_HALFLIFE_DAYS = 130.0
BASE_NBACK = 2
#: predictions are clipped to something a basketball game can plausibly produce
MARGIN_CLIP = 45.0

#: expected rotation: trailing window in team games, minute-share floor, appearances
ROT_WINDOW = 10
ROT_MIN_SHARE = 0.06
ROT_MIN_GAMES = 2

#: absence events older than this count half as much when fitting the ratings
EVENT_HALFLIFE_DAYS = 1100.0
#: floor on the between-player variance of impact, in points²; stops the
#: empirical-Bayes ridge from going to infinity (and all deltas to exactly zero)
#: in the early seasons where the method-of-moments estimate can come out negative
TAU2_FLOOR = 0.05
#: ...and a ceiling on it, so one freak season cannot un-shrink the whole table
TAU2_CEIL = 9.0
#: a snapshot needs at least this many absence events before it fits anything
MIN_EVENTS = 300


# ================================================================= baseline model


class TeamRidge:
    """Recency-weighted least-squares team ratings — the as-of baseline.

    `margin ~ r[home] − r[away] + hca·host` and `total ~ t[home] + t[away] + c`,
    both ridge-penalised, both fitted on the `nback + 1` most recent seasons of
    completed games with weight `0.5 ** (days_before_now / halflife)`.

    This is deliberately the cheapest honest team model that is not embarrassing:
    on 2016-2018 it runs 8.85 margin MAE / 13.92 total MAE walk-forward, i.e.
    a shade better than `b_torvik_sked` (8.93) and a shade worse than the closing
    line (8.76). The **on-off lane's headline is the blind-vs-foresight delta**,
    not this number — the baseline exists so that the delta has something
    self-consistent to be measured against.
    """

    def __init__(self, lam: float = BASE_LAM, halflife: float = BASE_HALFLIFE_DAYS,
                 nback: int = BASE_NBACK):
        self.lam = float(lam)
        self.halflife = float(halflife)
        self.nback = int(nback)
        self.idx: dict[int, int] = {}
        self.r = np.zeros(1)
        self.t = np.zeros(1)
        self.hca = 0.0
        self.base_total = 140.0
        self.n_fit = 0

    def fit(self, pool: pd.DataFrame, now) -> "TeamRidge":
        """Fit on completed games `pool` (already filtered to `date < now`)."""
        if pool is None or len(pool) < 100:
            self.n_fit = 0
            return self
        now = pd.Timestamp(now)
        teams = np.sort(pd.unique(np.concatenate([pool["home_id"].to_numpy(),
                                                  pool["away_id"].to_numpy()])))
        self.idx = {int(t): i for i, t in enumerate(teams)}
        n = len(teams)
        h = pool["home_id"].map(self.idx).to_numpy()
        a = pool["away_id"].map(self.idx).to_numpy()
        w = 0.5 ** ((now - pool["date"]).dt.days.to_numpy(float) / self.halflife)
        host = (~pool["neutral"].to_numpy(bool)).astype(float)
        y_m = (pool["home_score"] - pool["away_score"]).to_numpy(float)
        y_t = (pool["home_score"] + pool["away_score"]).to_numpy(float)

        m = len(h)
        rows = np.repeat(np.arange(m), 3)
        cols = np.column_stack([h, a, np.full(m, n)]).ravel()
        Xm = sp.csr_matrix((np.column_stack([np.ones(m), -np.ones(m), host]).ravel(),
                            (rows, cols)), shape=(m, n + 1))
        Xt = sp.csr_matrix((np.ones(3 * m), (rows, cols)), shape=(m, n + 1))
        W = sp.diags(w)
        pen = np.full(n + 1, self.lam)
        pen[n] = 1e-6                      # the intercept-like columns are free
        P = sp.diags(pen)
        cm = spsolve((Xm.T @ W @ Xm + P).tocsc(), Xm.T @ (w * y_m))
        ct = spsolve((Xt.T @ W @ Xt + P).tocsc(), Xt.T @ (w * y_t))
        self.r, self.hca = cm[:n], float(cm[n])
        self.t, self.base_total = ct[:n], float(ct[n])
        self.n_fit = m
        return self

    def _lookup(self, ids: np.ndarray, vec: np.ndarray) -> np.ndarray:
        out = np.zeros(len(ids))
        if not self.idx:
            return out
        pos = pd.Series(ids).map(self.idx).to_numpy()
        ok = ~pd.isna(pos)
        out[ok] = vec[pos[ok].astype(int)]
        return out

    def predict(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """`(pred_margin, pred_total)` for a pregame frame."""
        h = frame["home_id"].to_numpy()
        a = frame["away_id"].to_numpy()
        host = (~frame["neutral"].to_numpy(bool)).astype(float)
        if not self.n_fit:
            return (np.full(len(frame), 3.5 * host), np.full(len(frame), self.base_total))
        pm = self._lookup(h, self.r) - self._lookup(a, self.r) + self.hca * host
        pt = self._lookup(h, self.t) + self._lookup(a, self.t) + self.base_total
        return np.clip(pm, -MARGIN_CLIP, MARGIN_CLIP), np.clip(pt, 90.0, 220.0)


def pool_for(games: pd.DataFrame, now, season: int, nback: int = BASE_NBACK) -> pd.DataFrame:
    """Completed games strictly before `now` in the `nback + 1` recent seasons."""
    lo = int(season) - int(nback)
    return games[(games["date"] < pd.Timestamp(now))
                 & (games["season"] >= lo) & (games["season"] <= int(season))]


def build_base(games: pd.DataFrame | None = None, seasons=ALL_SEASONS,
               out: Path | None = BASE_PATH, verbose: bool = True) -> pd.DataFrame:
    """Walk `TeamRidge` forward over `seasons` and record its as-of prediction.

    Identical protocol to `hoops.exp.harness`: Monday-start weekly windows, fitted
    on games strictly before the window start. Every prediction in the output is
    therefore one a model could have made at the time, which is what makes it a
    legitimate baseline both for the harness models and for measuring absence
    residuals.
    """
    games = G.load() if games is None else games
    games = games.assign(date=pd.to_datetime(games["date"]))
    rows = []
    for season in seasons:
        model = TeamRidge()
        for start, end in H.windows(games, season):
            win = games[(games["date"] >= start) & (games["date"] < end)
                        & (games["season"] == season)]
            if win.empty:
                continue
            model.fit(pool_for(games, start, season), start)
            pm, pt = model.predict(win)
            rows.append(pd.DataFrame({"game_id": win["game_id"].to_numpy(),
                                      "season": season,
                                      "date": win["date"].to_numpy(),
                                      "snapshot": start,
                                      "base_margin": pm, "base_total": pt,
                                      "n_fit": model.n_fit}))
        if verbose:
            print(f"  base {season}: {sum(len(r) for r in rows):>6,} cumulative", flush=True)
    base = pd.concat(rows, ignore_index=True)
    am = (games["home_score"] - games["away_score"]).rename("actual_margin")
    base = base.merge(pd.concat([games["game_id"], am,
                                 (games["home_score"] + games["away_score"])
                                 .rename("actual_total")], axis=1),
                      on="game_id", how="left")
    base["resid"] = base["actual_margin"] - base["base_margin"]
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        base.to_parquet(out, index=False)
        if verbose:
            print(f"wrote {out} ({len(base):,} rows); "
                  f"margin MAE {base['resid'].abs().mean():.4f}")
    return base


def load_base(path: Path = BASE_PATH) -> pd.DataFrame:
    return _require(path, "base")


# ================================================================ rotation panel


PANEL_COLS = ("game_id", "date", "season", "team_id", "athlete_id", "share",
              "games_played", "rank", "played", "absent", "miss_before",
              "miss_through", "spine")


def _panel_one_team(log: pd.DataFrame, season: int, team_id: int, window: int,
                    min_share: float, min_games: int):
    """One team-season of the expected-rotation panel. Vectorised, same trailing
    arithmetic as `foresight._absences_one_team` (whose correctness is pinned by
    the infra's tests) but emitting *present* players too, plus the leak-free
    miss-streak counters the blind model forecasts availability from."""
    gkey = (log[["game_id", "date", "spine"]].drop_duplicates("game_id")
               .sort_values(["date", "game_id"], ignore_index=True))
    n_g = len(gkey)
    if n_g == 0:
        return None
    ath = np.sort(log["athlete_id"].unique())
    n_a = len(ath)
    r = pd.Series(np.arange(n_a), index=ath).reindex(log["athlete_id"].to_numpy()).to_numpy()
    c = pd.Series(np.arange(n_g), index=gkey["game_id"].to_numpy()).reindex(
        log["game_id"].to_numpy()).to_numpy()
    played = log["played"].to_numpy(dtype=bool)
    mins = np.nan_to_num(log["minutes"].to_numpy(dtype="float64"))

    Mi = np.zeros((n_a, n_g))
    P = np.zeros((n_a, n_g), dtype=bool)
    Mi[r, c] = np.where(played, mins, 0.0)
    P[r, c] = played

    T = Mi.sum(axis=0)
    CM = np.concatenate([np.zeros((n_a, 1)), np.cumsum(Mi, axis=1)], axis=1)
    CP = np.concatenate([np.zeros((n_a, 1)), np.cumsum(P, axis=1)], axis=1)
    CT = np.concatenate([[0.0], np.cumsum(T)])

    g = np.arange(n_g)
    lo = np.maximum(0, g - window)
    win_min = CM[:, g] - CM[:, lo]
    win_gp = CP[:, g] - CP[:, lo]
    win_tm = CT[g] - CT[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        S = np.where(win_tm > 0, win_min / np.where(win_tm > 0, win_tm, 1.0), 0.0)

    rotation = (S >= min_share) & (win_gp >= min_games)
    ai, gi = np.nonzero(rotation)
    if len(ai) == 0:
        return None

    order = np.argsort(-S, axis=0, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(n_a)[:, None] + 1, axis=0)

    nonP = ~P
    through = np.zeros((n_a, n_g), dtype=np.int32)   # misses ending at g, incl. g
    for j in range(n_g):
        prev = through[:, j - 1] if j else 0
        through[:, j] = np.where(nonP[:, j], prev + 1, 0)
    before = np.concatenate([np.zeros((n_a, 1), dtype=np.int32), through[:, :-1]], axis=1)

    return pd.DataFrame({
        "game_id": gkey["game_id"].to_numpy()[gi],
        "date": gkey["date"].to_numpy()[gi],
        "season": np.int16(season),
        "team_id": np.int64(team_id),
        "athlete_id": ath[ai],
        "share": S[ai, gi].astype("float32"),
        "games_played": win_gp[ai, gi].astype("int16"),
        "rank": rank[ai, gi].astype("int16"),
        "played": P[ai, gi],
        "absent": ~P[ai, gi],
        "miss_before": before[ai, gi].astype("int16"),
        "miss_through": through[ai, gi].astype("int16"),
        "spine": gkey["spine"].to_numpy(dtype=bool)[gi],
    })


def build_panel(player_games: pd.DataFrame | None = None, window: int = ROT_WINDOW,
                min_share: float = ROT_MIN_SHARE, min_games: int = ROT_MIN_GAMES,
                out: Path | None = PANEL_PATH, verbose: bool = True) -> pd.DataFrame:
    """The expected-rotation panel: one row per (team-game, rotation player).

    Looser than `absences.parquet`'s rotation definition (share ≥ 0.06 over 10
    games with 2 appearances, against 0.10 over 8 with 3) because the whole
    difficulty of this lane is event count: the shipped catalog gives a player
    2.5 absence events in his career, which at a residual sd of 11 points is
    nothing to shrink *from*. The looser bar roughly triples that. Non-spine
    (vs non-D1) games get rows too — they carry no margin residual, but they are
    where the blind model reads "has he been missing games".
    """
    if player_games is None:
        player_games = F.load_player_games(
            columns=["game_id", "date", "season", "team_id", "athlete_id",
                     "played", "minutes", "spine"])
    out_frames = []
    gb = player_games.groupby(["season", "team_id"], sort=True)
    for i, ((season, team_id), log) in enumerate(gb):
        if verbose and i and i % 1500 == 0:
            print(f"  ...{i} team-seasons", flush=True)
        f = _panel_one_team(log, int(season), int(team_id), window, min_share, min_games)
        if f is not None:
            out_frames.append(f)
    panel = pd.concat(out_frames, ignore_index=True)
    panel = panel.sort_values(["season", "team_id", "date", "game_id"], ignore_index=True)
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        panel[list(PANEL_COLS)].to_parquet(out, index=False)
        if verbose:
            print(f"wrote {out} ({len(panel):,} rows, "
                  f"{panel['absent'].sum():,} absences, "
                  f"{panel['athlete_id'].nunique():,} athletes)")
    return panel


def load_panel(path: Path = PANEL_PATH, columns=None) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not built — run `python3 -m "
                                f"hoops.exp.players_onoff panel`")
    return pd.read_parquet(path, columns=columns)


def build_names(player_games: pd.DataFrame | None = None,
                out: Path | None = NAMES_PATH) -> pd.DataFrame:
    """athlete_id → display name and last team/season seen. For readability only."""
    if player_games is None:
        player_games = F.load_player_games(
            columns=["date", "season", "team_id", "athlete_id", "name"])
    pg = player_games.sort_values("date")
    names = pg.groupby("athlete_id").agg(name=("name", "last"),
                                         last_team=("team_id", "last"),
                                         last_season=("season", "last")).reset_index()
    if out is not None:
        names.to_parquet(out, index=False)
    return names


# ===================================================================== the events


def build_events(panel: pd.DataFrame | None = None, base: pd.DataFrame | None = None,
                 games: pd.DataFrame | None = None, out: Path | None = EVENTS_PATH,
                 verbose: bool = True) -> pd.DataFrame:
    """Absence events joined to the baseline residual — the fitting table.

    One row per (spine game, absent rotation player). `side` is +1 when the
    player's team was the home team, and `x = −side` is the column sign in the
    design matrix (a home absence pushes the home-relative residual down).

    Rows for a team's **last game of the season** are dropped. The infra's §4.2
    shows that cut (`season_over`) at −4.9 points, almost all of it postseason
    games a team lost badly while shorthanded — reverse causation, since you only
    play a last game because you lost it. Dropping it loses 1 % of the events and
    is the one place where a retrospective fact touches the training set; it only
    ever removes rows, never adds a feature.
    """
    panel = load_panel() if panel is None else panel
    base = load_base() if base is None else base
    games = (G.load() if games is None else games).assign(
        date=lambda d: pd.to_datetime(d["date"]))

    ev = panel[panel["absent"] & panel["spine"]].copy()
    # drop each team's final game of the season (reverse causation, see docstring)
    last = (panel.groupby(["season", "team_id"])["date"].max().rename("team_last"))
    ev = ev.join(last, on=["season", "team_id"])
    ev = ev[ev["date"] < ev["team_last"]].drop(columns="team_last")

    side = games[["game_id", "home_id", "away_id", "neutral", "spread_close"]]
    ev = ev.merge(side, on="game_id", how="inner")
    ev["side"] = np.where(ev["team_id"] == ev["home_id"], 1,
                          np.where(ev["team_id"] == ev["away_id"], -1, 0))
    ev = ev[ev["side"] != 0]
    ev["x"] = -ev["side"]

    ev = ev.merge(base[["game_id", "base_margin", "actual_margin", "resid"]],
                  on="game_id", how="inner")
    ev["line_margin"] = -ev["spread_close"]
    ev["line_resid"] = ev["actual_margin"] - ev["line_margin"]
    cols = ["game_id", "date", "season", "team_id", "athlete_id", "share",
            "games_played", "rank", "miss_before", "side", "x", "base_margin",
            "actual_margin", "resid", "line_margin", "line_resid"]
    ev = ev[cols].sort_values(["date", "game_id", "athlete_id"], ignore_index=True)
    if out is not None:
        ev.to_parquet(out, index=False)
        if verbose:
            print(f"wrote {out} ({len(ev):,} events, "
                  f"{ev['athlete_id'].nunique():,} players, "
                  f"{ev['game_id'].nunique():,} games)")
    return ev


def load_events(path: Path = EVENTS_PATH) -> pd.DataFrame:
    return _require(path, "events")


# ================================================================== the estimator

#: The role prior: `impact ≈ c + k·share + k3·share·1{rank ≤ 3} + kp·min(streak, 3)`.
#: Chosen from a seven-design comparison on the pooled events (see the report
#: §3): minute share carries nearly all of it, a top-3 role adds a little, and
#: an absence that is **already public** — he has been missing games — costs
#: ~0.4 points a game more, which is the same asymmetry the infra found against
#: the closing line. `min(streak, 3)` and `rank` are both backward-looking, so
#: the prior is legal in blind mode.
PRIOR_NAMES = ("k_const", "k_share", "k_share_top3", "k_public")
PUBLIC_CAP = 3


def prior_features(share, rank, miss_before) -> np.ndarray:
    """The role-based prior design matrix, one row per absent player.

    `share` alone (with `k_share` fitted through the origin) is the
    zero-information scalar rule the brief asks this lane to beat; the other
    three columns are the hierarchical role pooling.
    """
    share = np.asarray(share, dtype=float)
    rank = np.asarray(rank, dtype=float)
    pub = np.minimum(np.asarray(miss_before, dtype=float), PUBLIC_CAP)
    return np.column_stack([np.ones(len(share)), share,
                            share * (rank <= 3), pub])


def event_matrix(ev: pd.DataFrame, players: np.ndarray | None = None):
    """Collapse events to one row per game: the signed player design matrix.

    Returns `(game_ids, X, players, Z, resid)` where `X` is sparse (games ×
    players) with ±1 entries, `Z` is the summed signed prior design (games × 3)
    and `resid` is the game's baseline residual.
    """
    if players is None:
        players = np.sort(ev["athlete_id"].unique())
    pidx = pd.Series(np.arange(len(players)), index=players)
    gids = ev["game_id"].drop_duplicates().to_numpy()
    gidx = pd.Series(np.arange(len(gids)), index=gids)

    rows = gidx.reindex(ev["game_id"].to_numpy()).to_numpy()
    cols = pidx.reindex(ev["athlete_id"].to_numpy()).to_numpy()
    keep = ~pd.isna(cols)
    x = ev["x"].to_numpy(float)
    X = sp.csr_matrix((x[keep], (rows[keep], cols[keep].astype(int))),
                      shape=(len(gids), len(players)))
    Zi = prior_features(ev["share"].to_numpy(), ev["rank"].to_numpy(),
                        ev["miss_before"].to_numpy()) * x[:, None]
    Z = np.zeros((len(gids), Zi.shape[1]))
    np.add.at(Z, rows, Zi)
    resid = (ev.groupby("game_id", sort=False)["resid"].first()
               .reindex(gids).to_numpy(float))
    return gids, X, players, Z, resid


#: index of the `share` column of `prior_features` — the scalar rule on its own
SCALAR_COL = 1


def fit_prior(Z: np.ndarray, resid: np.ndarray, w: np.ndarray,
              scalar_only: bool = False) -> np.ndarray:
    """Weighted least squares of the baseline residual on the summed prior design.

    No overall intercept: a game with nobody out contributes no row, and a game's
    prior is the sum over its absent players, so the "constant" of the prior is
    per *absent player*, not per game. `scalar_only` keeps the `share` column
    alone and fits it through the origin — the `k × min_share` rule.
    """
    cols = [SCALAR_COL] if scalar_only else list(range(Z.shape[1]))
    A = Z[:, cols]
    WA = A * w[:, None]
    coef, *_ = np.linalg.lstsq(A.T @ WA + 1e-6 * np.eye(A.shape[1]),
                               WA.T @ resid, rcond=None)
    out = np.zeros(Z.shape[1])
    out[cols] = coef
    return out


def eb_tau2(X: sp.csr_matrix, y: np.ndarray, w: np.ndarray | None = None
            ) -> tuple[float, float]:
    """Empirical-Bayes variance components `(sigma2, tau2)`.

    `sigma2` is the game-level residual variance; `tau2` the between-player
    variance of the *prior-adjusted* impact. Method of moments on the per-player
    means: `E[ȳ_p²] = tau2 + sigma2 / n_p`, averaged over players with ≥ 2
    events, which is the only part of the sample that can separate the two.
    The ridge penalty is then `sigma2 / tau2` — a player needs `sigma2/tau2`
    absence events to get half his raw signal through.

    **`w` is deliberately ignored.** The identity above has no weights in it, and
    `tau2` is a small difference between two large numbers — `mean(ȳ²) ≈ 41`
    against `sigma2/n_p ≈ 40` — so a recency-weighted `sigma2`, which runs ~4 %
    above the unweighted one, moves the estimate by more than the estimate is.
    Both terms are therefore measured on the same footing: unweighted, and over
    the events of the multi-absence players who are the ones being compared.
    `w` stays in the signature because every caller has one and passing it is
    the natural thing to write.
    """
    if not len(y):
        return 121.0, TAU2_FLOOR
    n_p = np.asarray(np.abs(X).sum(axis=0)).ravel()
    sums = np.asarray((X.multiply(y[:, None])).sum(axis=0)).ravel()
    ok = n_p >= 2
    # the events that enter the between-player comparison at all
    rows = np.asarray(np.abs(X[:, ok]).sum(axis=1)).ravel() > 0 if ok.any() \
        else np.zeros(len(y), bool)
    sigma2 = float(np.mean(y[rows] ** 2)) if rows.sum() >= 30 else float(np.mean(y ** 2))
    if ok.sum() < 30:
        return sigma2, TAU2_FLOOR
    ybar = sums[ok] / n_p[ok]
    tau2 = float(np.mean(ybar ** 2 - sigma2 / n_p[ok]))
    return sigma2, float(np.clip(tau2, TAU2_FLOOR, TAU2_CEIL))


def fit_deltas(X: sp.csr_matrix, y: np.ndarray, w: np.ndarray, lam: float):
    """Ridge on the signed player design: `min Σ w(y − Xδ)² + lam Σ δ²`.

    Returns `(delta, n_eff)` where `n_eff` is each player's weighted event count
    — the diagonal of `XᵀWX`, which is what the shrinkage weight
    `n_eff / (n_eff + lam)` is computed from.
    """
    W = sp.diags(w)
    A = (X.T @ W @ X).tocsc()
    n_eff = np.asarray(A.diagonal()).ravel().copy()
    A = A + sp.diags(np.full(X.shape[1], float(lam)))
    b = X.T @ (w * y)
    delta = spsolve(A, b)
    return np.asarray(delta).ravel(), n_eff


class ImpactFit:
    """One as-of fit: the prior coefficients, the shrinkage constants, the deltas."""

    def __init__(self, coef: np.ndarray, sigma2: float, tau2: float,
                 players: np.ndarray, delta: np.ndarray, n_eff: np.ndarray,
                 n_events: int, n_games: int, scalar_coef: float):
        self.coef = coef
        self.sigma2 = sigma2
        self.tau2 = tau2
        self.lam = sigma2 / tau2 if tau2 > 0 else np.inf
        self.players = players
        self.delta = delta
        self.n_eff = n_eff
        self.n_events = n_events
        self.n_games = n_games
        self.scalar_coef = scalar_coef

    def delta_map(self) -> pd.Series:
        return pd.Series(self.delta, index=self.players)

    def frame(self) -> pd.DataFrame:
        keep = self.n_eff > 0
        return pd.DataFrame({"athlete_id": self.players[keep],
                             "delta": self.delta[keep].astype("float32"),
                             "n_eff": self.n_eff[keep].astype("float32"),
                             "shrink": (self.n_eff[keep] /
                                        (self.n_eff[keep] + self.lam)).astype("float32")})


def fit_asof(ev: pd.DataFrame, as_of, halflife: float = EVENT_HALFLIFE_DAYS,
             lam: float | None = None, scalar_only: bool = False,
             min_events: int = MIN_EVENTS) -> ImpactFit | None:
    """Fit the impact model from events dated **strictly before** `as_of`.

    Cross-season carryover is a plain exponential decay on event age, so a
    player's rating is mostly his recent absences but never forgets the old ones.
    """
    as_of = pd.Timestamp(as_of)
    past = ev[ev["date"] < as_of]
    if len(past) < min_events:
        return None
    w_ev = 0.5 ** ((as_of - past["date"]).dt.days.to_numpy(float) / halflife)
    gids, X, players, Z, resid = event_matrix(past)
    # a game's weight is the mean weight of its events (they share a date)
    w_g = pd.Series(w_ev, index=past["game_id"].to_numpy()).groupby(level=0).mean() \
            .reindex(gids).to_numpy()
    coef = fit_prior(Z, resid, w_g, scalar_only=scalar_only)
    scalar = float(fit_prior(Z, resid, w_g, scalar_only=True)[SCALAR_COL])
    y = resid - Z @ coef
    sigma2, tau2 = eb_tau2(X, y, w_g)
    lam_used = sigma2 / max(tau2, 1e-9) if lam is None else float(lam)
    delta, n_eff = fit_deltas(X, y, w_g, lam_used)
    fit = ImpactFit(coef, sigma2, max(tau2, 1e-9), players, delta, n_eff,
                    len(past), len(gids), scalar)
    fit.lam = float(lam_used)
    return fit


# ============================================================ weekly as-of fits


def snapshot_dates(games: pd.DataFrame, seasons=TEST_SEASONS) -> list[tuple[int, pd.Timestamp]]:
    out = []
    for s in seasons:
        for start, _ in H.windows(games, s):
            out.append((int(s), pd.Timestamp(start)))
    return out


def build_snapshots(ev: pd.DataFrame | None = None, games: pd.DataFrame | None = None,
                    seasons=TEST_SEASONS, lam: float | None = None,
                    out: Path | None = SNAP_PATH, prior_out: Path | None = PRIOR_PATH,
                    verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Refit the impact model at every Monday of every test season.

    This is what makes the ratings as-of: the snapshot a game is predicted from
    was fitted only on absence events dated before that game's window opened.
    """
    ev = load_events() if ev is None else ev
    games = (G.load() if games is None else games).assign(
        date=lambda d: pd.to_datetime(d["date"]))
    snaps, priors = [], []
    for season, monday in snapshot_dates(games, seasons):
        fit = fit_asof(ev, monday, lam=lam)
        if fit is None:
            continue
        f = fit.frame()
        f.insert(0, "snapshot", monday)
        f.insert(0, "season", season)
        snaps.append(f)
        priors.append({"season": season, "snapshot": monday,
                       **dict(zip(PRIOR_NAMES, fit.coef)),
                       "scalar_k": fit.scalar_coef, "sigma2": fit.sigma2,
                       "tau2": fit.tau2, "lam": fit.lam,
                       "n_events": fit.n_events, "n_games": fit.n_games})
        if verbose and monday.month == 11:
            print(f"  snap {season} {monday.date()}: {fit.n_events:,} events, "
                  f"k={fit.coef[0]:.2f} tau2={fit.tau2:.2f} lam={fit.lam:.0f}", flush=True)
    snap = pd.concat(snaps, ignore_index=True)
    prior = pd.DataFrame(priors)
    if out is not None:
        snap.to_parquet(out, index=False)
        prior.to_parquet(prior_out, index=False)
        if verbose:
            print(f"wrote {out} ({len(snap):,} rows) and {prior_out} ({len(prior)} snapshots)")
    return snap, prior


def build_blind_out(panel: pd.DataFrame | None = None, games: pd.DataFrame | None = None,
                    seasons=TEST_SEASONS, out: Path | None = BLIND_PATH,
                    verbose: bool = True) -> pd.DataFrame:
    """The **leak-free** availability forecast: who was already missing games.

    For every (test-season Monday, team) this records each expected-rotation
    player's miss streak as of that Monday, read from the team's most recent
    completed game *strictly before* it. Nothing here touches the game being
    predicted, so `onoff_blind` may use it; it is the honest half of what a
    sportsbook's injury desk knows (the player who has been out three straight
    games is probably out again) without the half it cannot know (tonight's
    scratch).
    """
    panel = load_panel(columns=["game_id", "date", "season", "team_id", "athlete_id",
                                "share", "rank", "miss_through"]) if panel is None else panel
    games = (G.load() if games is None else games).assign(
        date=lambda d: pd.to_datetime(d["date"]))
    rows = []
    for season in seasons:
        ps = panel[panel["season"] == season]
        if ps.empty:
            continue
        mondays = [m for s, m in snapshot_dates(games, [season])]
        # the last game strictly before each Monday, per team
        gkey = (ps[["team_id", "game_id", "date"]].drop_duplicates("game_id")
                  .sort_values(["team_id", "date", "game_id"]))
        for monday in mondays:
            prev = gkey[gkey["date"] < monday]
            if prev.empty:
                continue
            last = prev.groupby("team_id").tail(1)[["team_id", "game_id"]]
            cur = ps.merge(last, on=["team_id", "game_id"], how="inner")
            cur = cur[cur["miss_through"] >= 1]
            if cur.empty:
                continue
            rows.append(pd.DataFrame({"season": season, "snapshot": monday,
                                      "team_id": cur["team_id"].to_numpy(),
                                      "athlete_id": cur["athlete_id"].to_numpy(),
                                      "share": cur["share"].to_numpy(),
                                      "rank": cur["rank"].to_numpy(),
                                      "miss_streak": cur["miss_through"].to_numpy()}))
        if verbose:
            print(f"  blind {season}: {sum(len(r) for r in rows):,} cumulative rows",
                  flush=True)
    blind = pd.concat(rows, ignore_index=True)
    if out is not None:
        blind.to_parquet(out, index=False)
        if verbose:
            print(f"wrote {out} ({len(blind):,} rows)")
    return blind


def recurrence_rates(panel: pd.DataFrame | None = None, seasons=TEST_SEASONS,
                     max_streak: int = 4) -> pd.DataFrame:
    """P(absent again | missed the last k games), estimated from seasons strictly
    before each test season. The blind model's availability probability.

    Leak-free twice over: the conditioning variable is `miss_before`, which counts
    only earlier games, and the rate itself is fitted on earlier *seasons*.
    """
    panel = load_panel(columns=["season", "athlete_id", "absent", "miss_before"]) \
        if panel is None else panel
    p = panel[["season", "absent", "miss_before"]].copy()
    p["k"] = np.minimum(p["miss_before"], max_streak)
    agg = p.groupby(["season", "k"])["absent"].agg(["sum", "size"]).reset_index()
    rows = []
    for s in seasons:
        prev = agg[agg["season"] < s]
        if prev.empty:
            prev = agg
        g = prev.groupby("k")[["sum", "size"]].sum()
        for k, r in g.iterrows():
            rows.append({"season": s, "k": int(k),
                         "p_out": float(r["sum"] / max(r["size"], 1)),
                         "n": int(r["size"])})
    return pd.DataFrame(rows)


# ============================================================ the rating table


def build_ratings(ev: pd.DataFrame | None = None, panel: pd.DataFrame | None = None,
                  games: pd.DataFrame | None = None, out: Path | None = RATINGS_PATH,
                  verbose: bool = True) -> pd.DataFrame:
    """`ratings_onoff.parquet` — the interpretable per-player deliverable.

    One row per (season, player) with an absence history, estimated **as of the
    end of that season** (so a 2019 row is what the model believed about him in
    April 2019, using every absence event up to then and nothing after). Columns:

    `prior`   the role-based prior impact at his typical absent-game minute share
    `delta`   the shrunk player-specific deviation from it
    `impact`  `prior + delta` — points of margin his team loses without him
    `shrink`  `n_eff / (n_eff + lam)`, the share of his raw with/without signal
              that survived the empirical-Bayes shrinkage
    `n_absence_games`, `n_eff`  his raw and recency-weighted absence-event counts
    """
    ev = load_events() if ev is None else ev
    panel = load_panel(columns=["season", "team_id", "athlete_id", "share", "rank",
                                "absent"]) if panel is None else panel
    games = (G.load() if games is None else games).assign(
        date=lambda d: pd.to_datetime(d["date"]))
    names = (pd.read_parquet(NAMES_PATH) if NAMES_PATH.exists() else build_names())

    out_rows = []
    for season in sorted(ev["season"].unique()):
        as_of = pd.Timestamp(games.loc[games["season"] == season, "date"].max()) \
            + pd.Timedelta(days=1)
        fit = fit_asof(ev, as_of)
        if fit is None:
            continue
        dm = fit.frame()
        hist = ev[ev["season"] <= season]
        # his profile when absent: share/rank he is typically missed at
        prof = (hist.groupby("athlete_id")
                    .agg(share=("share", "mean"), rank=("rank", "median"),
                         n_absence_games=("game_id", "size"),
                         last_absence=("date", "max"),
                         team_id=("team_id", "last")).reset_index())
        prof = prof.merge(dm, on="athlete_id", how="inner")
        # the prior is quoted for the **first** game he misses (streak 0), so two
        # players with the same role get the same prior whatever their injury
        # histories looked like
        prof["prior"] = prior_features(prof["share"].to_numpy(),
                                       prof["rank"].to_numpy(),
                                       np.zeros(len(prof))) @ fit.coef
        prof["impact"] = prof["prior"] + prof["delta"]
        prof["season"] = season
        prof["lam"] = fit.lam
        prof["tau2"] = fit.tau2
        prof["prior_k"] = fit.coef[0]
        # only the players still active in this season, to keep the table readable
        active = set(panel.loc[panel["season"] == season, "athlete_id"].unique())
        prof = prof[prof["athlete_id"].isin(active)]
        out_rows.append(prof)
    ratings = pd.concat(out_rows, ignore_index=True)
    ratings = ratings.merge(names[["athlete_id", "name"]], on="athlete_id", how="left")
    ratings["latest"] = ratings["season"] == ratings.groupby("athlete_id")["season"].transform("max")
    cols = ["season", "athlete_id", "name", "team_id", "share", "rank",
            "n_absence_games", "n_eff", "shrink", "prior", "delta", "impact",
            "last_absence", "lam", "tau2", "prior_k", "latest"]
    ratings = ratings[cols].sort_values(["season", "impact"], ascending=[True, False],
                                        ignore_index=True)
    if out is not None:
        ratings.to_parquet(out, index=False)
        if verbose:
            print(f"wrote {out} ({len(ratings):,} rows, "
                  f"{ratings['athlete_id'].nunique():,} players)")
    return ratings


# ================================================================ the predictors


class OnOff:
    """The shared prediction engine behind `onoff_blind` and `onoff_fore`.

    `foresight=False` — the absent set is **forecast** from the leak-free
    `rotation_before` plus the miss streaks of `onoff_blind_out.parquet`, each
    player entering with his recurrence probability.
    `foresight=True` — the absent set is **read off the box score** via
    `Foresight.dressed`, which is the deliberate leak the phase exists to price.

    Both modes share the same baseline (`TeamRidge`, refitted every window) and
    the same as-of impact ratings, so the gap between their leaderboard rows is
    the value of availability information and nothing else.
    """

    def __init__(self, foresight: bool = False, use_delta: bool = True,
                 scalar_only: bool = False, blind_p: bool = True,
                 clip_low: float | None = None):
        self.foresight = bool(foresight)
        self.use_delta = bool(use_delta)
        self.scalar_only = bool(scalar_only)
        self.blind_p = bool(blind_p)
        self.clip_low = clip_low
        self.base = TeamRidge()
        self._base_key = None
        self._snap: pd.DataFrame | None = None
        self._prior: pd.DataFrame | None = None
        self._blind: pd.DataFrame | None = None
        self._rates: pd.DataFrame | None = None
        self._fs = F.Foresight()
        self._cache: dict = {}

    # -------------------------------------------------------------- lazy tables

    def _load(self):
        if self._snap is None:
            self._snap = pd.read_parquet(SNAP_PATH)
            self._prior = pd.read_parquet(PRIOR_PATH)
            self._blind = pd.read_parquet(BLIND_PATH)
            self._rates = recurrence_rates()

    def _asof_tables(self, season: int, now: pd.Timestamp):
        """The snapshot in force at `now`: delta map, prior coefficients, lam."""
        key = (int(season), pd.Timestamp(now))
        if key in self._cache:
            return self._cache[key]
        self._load()
        pr = self._prior[self._prior["snapshot"] <= now]
        if pr.empty:
            res = (None, None, np.zeros(len(PRIOR_NAMES)))
        else:
            snap_date = pr["snapshot"].max()
            s = self._snap[self._snap["snapshot"] == snap_date]
            coef = pr.loc[pr["snapshot"] == snap_date, list(PRIOR_NAMES)].to_numpy()[0]
            if self.scalar_only:
                k = float(pr.loc[pr["snapshot"] == snap_date, "scalar_k"].to_numpy()[0])
                coef = np.zeros(len(PRIOR_NAMES))
                coef[SCALAR_COL] = k          # k × min_share, through the origin
            dmap = pd.Series(s["delta"].to_numpy(), index=s["athlete_id"].to_numpy())
            res = (dmap, snap_date, coef)
        self._cache[key] = res
        return res

    def _p_out(self, season: int, streak: np.ndarray) -> np.ndarray:
        r = self._rates[self._rates["season"] == int(season)]
        if r.empty:
            return np.full(len(streak), 0.65)
        m = dict(zip(r["k"], r["p_out"]))
        kmax = max(m)
        return np.array([m.get(int(min(k, kmax)), 0.65) for k in streak])

    # ------------------------------------------------------------- the absences

    def _streaks(self, season: int, now: pd.Timestamp) -> pd.DataFrame:
        """The leak-free "who has been missing games" table at this window start."""
        bl = self._blind
        return bl[(bl["season"] == season) & (bl["snapshot"] == pd.Timestamp(now))]

    def _absent_rows(self, store: Store, games: pd.DataFrame) -> pd.DataFrame:
        """`game_id, side, athlete_id, share, rank, miss_before, p` for the players
        this model thinks will be missing. `side` is +1 for a home-team player."""
        now = pd.Timestamp(store.now)
        season = int(store.season)
        streaks = self._streaks(season, now)
        tg = pd.concat([games[["game_id", "home_id"]].rename(
                            columns={"home_id": "team_id"}).assign(side=1),
                        games[["game_id", "away_id"]].rename(
                            columns={"away_id": "team_id"}).assign(side=-1)],
                       ignore_index=True)

        if not self.foresight:
            # ---- leak-free: the absent set *is* the already-missing set, each
            # player weighted by his empirical probability of missing again.
            if streaks.empty:
                return _empty_absent()
            bl = streaks.assign(
                miss_before=streaks["miss_streak"].to_numpy(),
                p=self._p_out(season, streaks["miss_streak"].to_numpy()))
            hit = tg.merge(bl[["team_id", "athlete_id", "share", "rank",
                               "miss_before", "p"]], on="team_id", how="inner")
            return hit[list(_ABSENT_COLS)] if len(hit) else _empty_absent()

        # ---- FORESIGHT: who actually dressed, against the leak-free rotation
        smap = {(int(t), int(a)): int(k) for t, a, k in
                zip(streaks["team_id"], streaks["athlete_id"], streaks["miss_streak"])}
        out = []
        for gid, h, a in zip(games["game_id"].to_numpy(), games["home_id"].to_numpy(),
                             games["away_id"].to_numpy()):
            try:
                dressed = self._fs.dressed(int(gid))
            except KeyError:
                continue                          # the 80 spine games with no box score
            if not dressed:
                continue
            for side, team in ((1, int(h)), (-1, int(a))):
                rot = self._fs.rotation_arrays_before(team, now, window_games=ROT_WINDOW,
                                                      season=season)
                if not len(rot["athlete_id"]):
                    continue
                keep = ((rot["min_share"] >= ROT_MIN_SHARE)
                        & (rot["games_played"] >= ROT_MIN_GAMES))
                ids = rot["athlete_id"][keep]
                if not len(ids):
                    continue
                played = dressed.get(team, set())
                miss = ~np.isin(ids, list(played)) if played else np.ones(len(ids), bool)
                if not miss.any():
                    continue
                # rank within the expected rotation, biggest minute-eater = 1
                rank = np.arange(1, len(ids) + 1)      # rot arrays are share-sorted
                out.append(pd.DataFrame({
                    "game_id": int(gid), "side": side, "athlete_id": ids[miss],
                    "share": rot["min_share"][keep][miss], "rank": rank[miss],
                    "miss_before": [smap.get((team, int(i)), 0) for i in ids[miss]],
                    "p": 1.0}))
        if not out:
            return _empty_absent()
        return pd.concat(out, ignore_index=True)[list(_ABSENT_COLS)]

    # ---------------------------------------------------------------- the model

    def adjustment(self, store: Store, games: pd.DataFrame) -> pd.Series:
        """Points of home-relative margin to add to the baseline, per game_id."""
        self._load()
        ab = self._absent_rows(store, games)
        if ab.empty:
            return pd.Series(0.0, index=games["game_id"].to_numpy())
        dmap, _, coef = self._asof_tables(int(store.season), pd.Timestamp(store.now))
        prior = prior_features(ab["share"].to_numpy(), ab["rank"].to_numpy(),
                               ab["miss_before"].to_numpy()) @ coef
        delta = np.zeros(len(ab))
        if self.use_delta and dmap is not None:
            delta = dmap.reindex(ab["athlete_id"].to_numpy()).fillna(0.0).to_numpy()
        impact = prior + delta
        if self.clip_low is not None:
            impact = np.maximum(impact, self.clip_low)
        if not self.foresight and self.blind_p:
            impact = impact * ab["p"].to_numpy()
        ab = ab.assign(contrib=-ab["side"].to_numpy() * impact)
        adj = ab.groupby("game_id")["contrib"].sum()
        return adj.reindex(games["game_id"].to_numpy()).fillna(0.0)

    def predict(self, store: Store, games: pd.DataFrame) -> pd.DataFrame:
        key = (pd.Timestamp(store.now), int(store.season))
        if key != self._base_key:
            self.base.fit(pool_for(store.games_before(store.now), store.now,
                                   store.season), store.now)
            self._base_key = key
        pm, pt = self.base.predict(games)
        adj = self.adjustment(store, games).to_numpy()
        pm = np.clip(pm + adj, -MARGIN_CLIP, MARGIN_CLIP)
        return pd.DataFrame({"game_id": games["game_id"].to_numpy(),
                             "pred_home": (pt + pm) / 2.0,
                             "pred_away": (pt - pm) / 2.0})


_ABSENT_COLS = ("game_id", "side", "athlete_id", "share", "rank", "miss_before", "p")


def _empty_absent() -> pd.DataFrame:
    return pd.DataFrame({"game_id": pd.Series(dtype="int64"),
                         "side": pd.Series(dtype="int64"),
                         "athlete_id": pd.Series(dtype="int64"),
                         "share": pd.Series(dtype="float64"),
                         "rank": pd.Series(dtype="int64"),
                         "miss_before": pd.Series(dtype="int64"),
                         "p": pd.Series(dtype="float64")})


def _require(path: Path, what: str) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not built — run "
                                f"`cd src && python3 -m hoops.exp.players_onoff {what}`")
    return pd.read_parquet(path)


# ======================================================================== the CLI


def _cli(argv=None):
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else "all"
    if cmd in ("base", "all"):
        build_base()
    if cmd in ("panel", "all"):
        build_panel()
        build_names()
    if cmd in ("events", "fit", "all"):
        build_events()
    if cmd in ("fit", "all"):
        build_snapshots()
        build_blind_out()
    if cmd in ("ratings", "all"):
        build_ratings()
    if cmd in ("eval", "all"):
        from . import players_onoff_eval as E
        # `all` has just refitted the snapshots, so the cached ablation walks
        # are stale by construction
        E.main(force=(cmd == "all") or "--force" in argv)
    if cmd not in ("base", "panel", "events", "fit", "ratings", "eval", "all"):
        raise SystemExit("usage: python3 -m hoops.exp.players_onoff "
                         "[base|panel|events|fit|ratings|eval|all]")


if __name__ == "__main__":
    _cli()
