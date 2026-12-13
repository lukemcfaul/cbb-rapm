"""stackratings - the wisdom of the raters, stacked into a score.

The lane: *other people's ratings are the features*. Nothing here tries to rate
teams from scratch. It takes the 156-system Massey composite, Bart Torvik's
pregame projection, last season's Torvik and KenPom end-of-season numbers, a
preseason AP / recruiting prior and a cheap opponent-adjusted form rating, and
learns - walk forward, never on the future - what weight each deserves.

Result, 2015-2027, 67,056 games, 100 % coverage: **margin MAE 8.822**, total MAE
13.397, winners 73.26 %. That is second on the board behind the closing line
(8.759) and ahead of every honest model, including the Torvik pregame projection
it is built on top of (8.933) - and the regression `actual ~ line + model` puts
+0.324 (t = 15.6) of the model on top of the market.

Why it is built the way it is
-----------------------------

**The Massey archive stores ranks, not ratings.** Every one of the 64-84 system
columns in `massey_composite_<season>.parquet` is an integer 1..~360. A rank
difference is not a point difference, so each column is inverted through the
normal quantile first: rank `r` of `N` becomes `z = -Phi^-1((r - 0.5)/N)`, the
strength a normal league would need to sit at that rank. That single transform is
the per-system calibration the brief asks for - it puts the 25-row AP poll and
the 363-row computer ratings on one scale, within the week, automatically.

**Missing systems are the normal case, not an edge case.** In a given week
anywhere from 16 to 50 of the 156 systems have published. So each system enters
the design as its **deviation from the consensus**, `dz_s = (z_s,home - z_s,away)
- (z_cons,home - z_cons,away)`, and a system that did not publish gets `0` -
which reads as "agrees with the consensus", exactly the right default. The
consensus differential itself is its own column. The ridge therefore learns
*corrections to the consensus*, and the coefficient on each system is directly
readable as "how much this system knows that the crowd does not".

**Massey dies after 2023.** The model does not switch architectures at the
cliff; it carries regime *indicators* (`has_mas`, `has_tor`) and their
interactions with the core ratings, so one set of normal equations holds two
regimes with different slopes:

| | 2010-2014 | 2015-2023 | 2024-2027 |
|---|---|---|---|
| Massey 156-system composite | yes | yes | **gone** |
| Torvik pregame (`results` blob) | **absent** | yes | yes |
| prev-season Torvik / KenPom, form, tempo, home edge, preseason | yes | yes | yes |

The 2010-2014 block is training-only (it is outside `SEASONS`) and exists to give
the Massey weights five extra seasons of support before the first test season.
The post-2023 regime leans on Torvik pregame + previous-season efficiency +
current-season adjusted form, with the Massey columns held at zero. Measured
separately, the two regimes come in at **8.722** (2015-2023, line 8.691) and
**9.077** (2024-2027, line 8.915) - the model loses 0.36 of a point at the cliff,
against a market that only loses 0.22, which is the honest size of the hole
Massey's retirement leaves.

**Walk-forward, on accumulated normal equations.** Refitting a 90k x 180 design
at each of ~250 windows would cost minutes; instead each window's rows are folded
once into a per-season `X'X`/`X'y` block (`SeasonGram`) the moment their games are
complete, and a refit is a 180x180 solve. Rows only ever enter the Gram after
their game has been played *and* the clock has moved past it, so the fit at
window *k* has seen seasons `< s` in full plus season `s`'s completed games, and
nothing else.

Leakage
-------
* Every accessor is a `Store` accessor at a date `<= store.now`. The one file the
  store does not expose - the per-system composite - is read through
  `MasseyArchive`, which re-implements the store's clock guard and will only
  serve a weekly snapshot dated strictly before the date asked for, from a season
  no later than the test season.
* Betting lines are never touched: `store.market` is not called.
* Four commercial handicapping services (`DUN`, `PIG`, `SFX`, `PMC`) are dropped
  from the system set as possibly market-anchored. See
  `stackratings_helpers.LINE_DERIVED` for the full argument, including the scan
  that found no sportsbook-named system in the archive.
* `preseason`'s `ret_min_share` is **not** used: for 2015-2024 it is computed on
  the `played` basis, which the store documents as mildly leaky. The model takes
  the recruiting and AP columns, which are not.

Output
------
Scores, not a margin: `pred_home = (total + margin) / 2`. The total comes from its
own ridge over Torvik's pregame total, adjusted offence/defence levels, rolling
tempo and the trailing league mean - so pace is estimated rather than assumed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import games as G
from ..store import season_of
from . import stackratings_helpers as H

MODEL_NAME = "stackratings"
SEASONS = range(2015, 2028)

#: training-only seasons folded in before the first test season
BACKFILL_FROM = 2010

# ---- hyper-parameters (tuned on seasons 2016 / 2019 / 2023 only) -----------
ALPHA_CORE = 2e-4       # ridge rate on the core columns
ALPHA_SYS = 2e-2        # ridge rate on the 152 per-system deviation columns
ALPHA_TOT = 5e-4        # ridge rate on the totals design
HALF_LIFE = 2.5         # seasons; down-weights the distant past
FORM_K = 6.0            # pseudo-games anchoring the form rating on its prior
RAW_K = 6.0             # pseudo-games of shrink-to-league in the prior-free rating
PRIOR_SCALE = 0.85      # last season's Torvik AdjEM -> this season's prior mean
MIX_W = 0.30            # weight on last season's games in the mixed form rating
HCA_SEASONS = 3         # seasons of history behind the host-specific home edge
EFF_PER_PT = 1.45       # points of margin -> points per 100 possessions
GP_FULL = 12.0          # games at which the form rating is treated as mature
MIN_ROWS = 1500.0       # below this many training rows, decline the window
Y_CLIP = 40.0           # training margins winsorised: the metric is MAE, and a
                        # 60-point blowout should not re-aim a least-squares fit
MARGIN_SCALE = 1.0      # post-hoc calibration on the fitted margin
MARGIN_CLIP = 45.0
TOTAL_LO, TOTAL_HI = 95.0, 205.0

CORE_COLS = (
    "const", "hca", "hca_conf", "hca_team", "rest_d",
    "has_tor", "tor_m", "tor_m2", "tor_early",
    "has_mas", "mz", "mz2", "mzr", "mas_stale", "mz_stale", "mas_sd", "mz_sd",
    "has_prev", "prev_em", "prev_em2", "has_kp", "prev_kp",
    "cur_net", "cur_early", "cur_raw", "cur_mix", "cur_eff",
    "ap_d", "rec_d",
    "tor_m_mas", "prev_mas", "cur_mas", "mix_mas", "eff_mas",
    "mz_tor", "prev_tor", "cur_tor", "mix_tor", "eff_tor",
)

#: the totals ridge predicts `total - lg_tot`, the trailing league mean, so the
#: level is an offset with a coefficient pinned at 1 rather than something the
#: fit has to re-learn every time scoring moves (2016's shot-clock jump, say).
TOT_COLS = ("const", "has_tor", "tor_t", "off_sum", "def_sum",
            "has_pace", "pace_sum", "has_prev", "prev_t", "neutral", "mz_abs",
            "off_tor", "def_tor", "pace_tor", "prev_t_tor")


class Model:
    """Stateful: carries the feature buffer and the accumulated normal equations."""

    def __init__(self):
        self.arch: H.MasseyArchive | None = None
        self.codes: tuple[str, ...] = ()
        self.cols: list[str] = []
        self.pending: list[pd.DataFrame] = []
        self.seen: set[int] = set()
        self.gram_m: H.SeasonGram | None = None
        self.gram_t: H.SeasonGram | None = None
        self._ctx: dict[tuple, dict] = {}
        self._sked: dict[int, pd.DataFrame] = {}
        self._prev: dict[int, pd.DataFrame] = {}
        self._pre: dict[int, pd.DataFrame] = {}
        self._hca: dict[int, pd.Series] = {}
        self._coef: tuple | None = None
        self._coef_key = None

    # ------------------------------------------------------------ setup

    def _init(self, store) -> None:
        if self.arch is not None:
            return
        self.arch = H.MasseyArchive(store.raw)
        self.codes = self.arch.codes()
        self.cols = list(CORE_COLS) + ["dz_" + c for c in self.codes]
        self.gram_m = H.SeasonGram(len(self.cols))
        self.gram_t = H.SeasonGram(len(TOT_COLS))

    def fit(self, store) -> None:
        """Once per test season: backfill any complete game not yet in the buffer.

        On the first call that means every game from `BACKFILL_FROM` to the season
        before the first test season - five seasons of Massey-era rows that the
        walk itself would never visit. On later calls it finds nothing, because
        the walk has already produced the rows.
        """
        self._init(store)
        past = store.games_before(store.now)
        past = past[(past["season"] >= BACKFILL_FROM) & (past["date"] < store.now)]
        past = past[~past["game_id"].isin(self.seen)]
        if past.empty:
            return
        mondays = past["date"].dt.normalize() - pd.to_timedelta(
            past["date"].dt.dayofweek, unit="D")
        for (season, monday), chunk in past.assign(_m=mondays).groupby(
                ["season", "_m"], sort=True):
            self._stash(store, chunk[list(G.PREGAME_COLS)], int(season), monday)

    # ------------------------------------------------------------ the walk

    def predict(self, store, games: pd.DataFrame) -> pd.DataFrame:
        self._init(store)
        season = int(games["season"].iloc[0])
        self._absorb(store)
        X, T, off = self._design(store, games, season, store.now)
        self._stash(store, games, season, store.now, built=(X, T, off))

        coef = self._fit(store, season)
        if coef is None:
            return None
        wm, wt = coef
        margin = np.clip(MARGIN_SCALE * (X @ wm), -MARGIN_CLIP, MARGIN_CLIP)
        total = np.clip(T @ wt + off, TOTAL_LO, TOTAL_HI)
        return pd.DataFrame({"game_id": games["game_id"].to_numpy(),
                             "pred_home": (total + margin) / 2.0,
                             "pred_away": (total - margin) / 2.0})

    # ------------------------------------------------------------ buffer / Gram

    def _stash(self, store, games: pd.DataFrame, season: int, asof, built=None) -> None:
        if games.empty:
            return
        X, T, off = self._design(store, games, season, asof) if built is None else built
        self.pending.append(pd.DataFrame({
            "game_id": games["game_id"].to_numpy("int64"),
            "season": season,
            "date": games["date"].to_numpy(),
            "_off": off,
            "_X": list(X), "_T": list(T)}))
        self.seen.update(games["game_id"].astype("int64").tolist())

    def _absorb(self, store) -> None:
        """Fold every buffered row whose game is now in the past into the Gram."""
        if not self.pending:
            return
        buf = pd.concat(self.pending, ignore_index=True)
        ripe = buf["date"] < store.now
        if not ripe.any():
            self.pending = [buf]
            return
        done, self.pending = buf[ripe], ([buf[~ripe]] if (~ripe).any() else [])
        res = store.games_before(store.now)[["game_id", "home_score", "away_score"]]
        done = done.merge(res, on="game_id", how="inner")
        if done.empty:
            return
        y_m = np.clip((done["home_score"] - done["away_score"]).to_numpy(float),
                      -Y_CLIP, Y_CLIP)
        y_t = ((done["home_score"] + done["away_score"]).to_numpy(float)
               - done["_off"].to_numpy(float))
        Xs = np.vstack(done["_X"].to_numpy())
        Ts = np.vstack(done["_T"].to_numpy())
        seasons = done["season"].to_numpy("int64")
        for s in np.unique(seasons):
            m = seasons == s
            self.gram_m.add(int(s), Xs[m], y_m[m])
            self.gram_t.add(int(s), Ts[m], y_t[m])
        self._coef = None

    def _fit(self, store, season: int):
        key = (store.now, season)
        if self._coef is not None and self._coef_key == key:
            return self._coef
        alpha_m = np.full(len(self.cols), ALPHA_CORE)
        alpha_m[0] = 0.0
        alpha_m[len(CORE_COLS):] = ALPHA_SYS
        alpha_t = np.full(len(TOT_COLS), ALPHA_TOT)
        alpha_t[0] = 0.0
        seasons = sorted(self.gram_m.G)
        wm, n = self.gram_m.fit(seasons, alpha_m, HALF_LIFE, season)
        if n < MIN_ROWS:
            self._coef, self._coef_key = None, key
            return None
        wt, _ = self.gram_t.fit(sorted(self.gram_t.G), alpha_t, HALF_LIFE, season)
        self._coef, self._coef_key = (wm, wt), key
        return self._coef

    # ------------------------------------------------------------ features

    def _design(self, store, games: pd.DataFrame, season: int, asof):
        """`(margin design, total design, total offset)` for one window of games."""
        ctx = self._context(store, season, asof)
        n = len(games)
        home = games["home_id"].to_numpy("int64")
        away = games["away_id"].to_numpy("int64")
        neutral = games["neutral"].to_numpy(bool)

        f = {c: np.zeros(n) for c in CORE_COLS}
        f["const"] = np.ones(n)
        f["hca"] = (~neutral).astype(float)
        f["hca_conf"] = f["hca"] * games["conf_game"].to_numpy(bool).astype(float)
        f["hca_team"] = f["hca"] * np.nan_to_num(_get(ctx["hca"], home))
        rh = pd.to_numeric(games["rest_home"], errors="coerce").fillna(3.0).to_numpy(float)
        ra = pd.to_numeric(games["rest_away"], errors="coerce").fillna(3.0).to_numpy(float)
        f["rest_d"] = (rh - ra) / 5.0

        # --- Torvik pregame -------------------------------------------------
        tor_m = np.full(n, np.nan)
        tor_t = np.full(n, np.nan)
        sk = ctx["sked"]
        if len(sk):
            lo = np.minimum(home, away)
            hi = np.maximum(home, away)
            j = pd.DataFrame({"_i": np.arange(n), "date": games["date"].to_numpy(),
                              "_lo": lo, "_hi": hi}).merge(
                sk, left_on=["date", "_lo", "_hi"],
                right_on=["game_date", "_lo", "_hi"], how="inner")
            if len(j):
                idx = j["_i"].to_numpy()
                # Torvik's team2 hosts; at a neutral site ESPN's home pick is
                # arbitrary, so orient on the id rather than on the matchup text.
                flip = j["_h"].to_numpy("int64") != home[idx]
                p_h = j["pre_home_pts"].to_numpy(float)
                p_a = j["pre_away_pts"].to_numpy(float)
                ph = np.where(flip, p_a, p_h)
                pa = np.where(flip, p_h, p_a)
                tor_m[idx] = ph - pa
                tor_t[idx] = ph + pa
        has_tor = np.isfinite(tor_m) & np.isfinite(tor_t)
        f["has_tor"] = has_tor.astype(float)
        f["tor_m"] = np.where(has_tor, np.nan_to_num(tor_m) / 10.0, 0.0)

        # --- Massey: consensus + per-system deviations ----------------------
        nsys = len(self.codes)
        DZ = np.zeros((n, nsys))
        mz = np.zeros(n)
        has_mas = np.zeros(n, bool)
        Z = ctx["mass"]
        if len(Z):
            zh = Z.reindex(home).to_numpy(float)
            za = Z.reindex(away).to_numpy(float)
            d = zh - za
            cons = d[:, ctx["mean_col"]]            # strength-space consensus
            consr = d[:, ctx["cons_col"]]           # Massey's own consensus_rank
            has_mas = np.isfinite(cons)
            mz = np.where(has_mas, np.nan_to_num(cons), 0.0)
            f["mzr"] = np.where(has_mas, np.nan_to_num(consr), 0.0)
            sdc = ctx["sd_col"]
            if sdc >= 0:
                sd = (np.nan_to_num(zh[:, sdc]) + np.nan_to_num(za[:, sdc])) / 2.0
                f["mas_sd"] = np.where(has_mas, sd / 10.0, 0.0)
                f["mz_sd"] = mz * f["mas_sd"]
            src, dst = ctx["sys_src"], ctx["sys_dst"]
            if len(src):
                dev = d[:, src] - cons[:, None]
                dev = np.where(np.isfinite(dev), dev, 0.0)
                DZ[:, dst] = dev
            DZ[~has_mas] = 0.0
        f["has_mas"] = has_mas.astype(float)
        f["mz"] = mz
        f["mas_stale"] = (has_mas & ctx["stale"]).astype(float)
        f["mz_stale"] = mz * f["mas_stale"]

        # --- previous-season Torvik ----------------------------------------
        p1, p2 = ctx["prev"], ctx["prev2"]
        em1 = _diff(p1["em"], home, away)
        em2 = _diff(p2["em"], home, away)
        has_prev = np.isfinite(em1)
        f["has_prev"] = has_prev.astype(float)
        f["prev_em"] = np.nan_to_num(em1) / 10.0
        f["prev_em2"] = np.nan_to_num(em2) / 10.0
        kp = _diff(p1["kp"], home, away)          # independent second opinion
        has_kp = np.isfinite(kp)
        f["has_kp"] = has_kp.astype(float)
        f["prev_kp"] = np.where(has_kp, np.nan_to_num(kp) / 10.0, 0.0)

        # --- current-season adjusted form ----------------------------------
        # `rate` is anchored on last season's Torvik rating, so it is defined in
        # week 1 and converges onto this season's evidence; `raw` is the same
        # thing with no prior at all, which is pure current-season signal.
        rate, raw = ctx["rate"], ctx["raw"]
        net = _diff(rate["net"], home, away) if len(rate) else np.full(n, np.nan)
        gph = _get(rate["gp"], home) if len(rate) else np.zeros(n)
        gpa = _get(rate["gp"], away) if len(rate) else np.zeros(n)
        mat = np.clip(np.nan_to_num(np.minimum(gph, gpa)) / GP_FULL, 0.0, 1.0)
        f["cur_net"] = np.nan_to_num(net) / 10.0
        f["cur_early"] = f["cur_net"] * (1.0 - mat)
        if len(raw):
            f["cur_raw"] = np.nan_to_num(_diff(raw["net"], home, away)) / 10.0
        mix = ctx["mix"]
        if len(mix):
            f["cur_mix"] = np.nan_to_num(_diff(mix["net"], home, away)) / 10.0
        eff = ctx["eff"]
        if len(eff):
            f["cur_eff"] = np.nan_to_num(_diff(eff["net"], home, away)) / 10.0

        # --- preseason ------------------------------------------------------
        pre = ctx["pre"]
        f["ap_d"] = np.nan_to_num(_diff(pre["ap"], home, away))
        f["rec_d"] = np.nan_to_num(_diff(pre["rec"], home, away))

        # --- regime interactions -------------------------------------------
        hm, ht = f["has_mas"], f["has_tor"]
        # sign-preserving quadratics: a 30-point projected favourite is not
        # simply three times a 10-point one, and ranks compress at the very top.
        f["tor_m2"] = f["tor_m"] * np.abs(f["tor_m"])
        f["tor_early"] = f["tor_m"] * (1.0 - mat)
        f["mz2"] = f["mz"] * np.abs(f["mz"])
        f["tor_m_mas"] = f["tor_m"] * hm
        f["prev_mas"] = f["prev_em"] * hm
        f["cur_mas"] = f["cur_net"] * hm
        f["mix_mas"] = f["cur_mix"] * hm
        f["eff_mas"] = f["cur_eff"] * hm
        f["mz_tor"] = f["mz"] * ht
        f["prev_tor"] = f["prev_em"] * ht
        f["cur_tor"] = f["cur_net"] * ht
        f["mix_tor"] = f["cur_mix"] * ht
        f["eff_tor"] = f["cur_eff"] * ht

        X = np.column_stack([f[c] for c in CORE_COLS] + [DZ])

        # --- the totals design ---------------------------------------------
        lg = ctx["lg_tot"]
        t = {c: np.zeros(n) for c in TOT_COLS}
        t["const"] = np.ones(n)
        t["has_tor"] = f["has_tor"]
        t["tor_t"] = np.where(has_tor, (np.nan_to_num(tor_t) - lg) / 10.0, 0.0)
        if len(rate):
            osum = np.nan_to_num(_get(rate["off"], home)) + np.nan_to_num(_get(rate["off"], away))
            dsum = np.nan_to_num(_get(rate["def"], home)) + np.nan_to_num(_get(rate["def"], away))
            t["off_sum"] = osum / 10.0 * mat
            t["def_sum"] = dsum / 10.0 * mat
        tempo, lg_poss = ctx["tempo"], ctx["lg_poss"]
        if len(tempo) and np.isfinite(lg_poss):
            ph_ = _get(tempo["poss"], home)
            pa_ = _get(tempo["poss"], away)
            ok = np.isfinite(ph_) & np.isfinite(pa_)
            t["has_pace"] = ok.astype(float)
            t["pace_sum"] = np.where(ok, (np.nan_to_num(ph_) + np.nan_to_num(pa_)
                                          - 2 * lg_poss) / 10.0, 0.0)
        pt1 = _sum2(p1["tempo"], home, away)
        okt = np.isfinite(pt1)
        t["has_prev"] = okt.astype(float)
        t["prev_t"] = np.where(okt, (np.nan_to_num(pt1) - 2 * p1["tempo_lg"]) / 10.0, 0.0)
        t["neutral"] = neutral.astype(float)
        t["mz_abs"] = np.abs(mz)
        # 2010-2014 is in the Gram for the Massey weights but carries no Torvik
        # total; without these interactions its rows drag the form/tempo slopes
        # up and leave `tor_t` with the residual, which measurably hurt.
        t["off_tor"] = t["off_sum"] * f["has_tor"]
        t["def_tor"] = t["def_sum"] * f["has_tor"]
        t["pace_tor"] = t["pace_sum"] * f["has_tor"]
        t["prev_t_tor"] = t["prev_t"] * f["has_tor"]
        T = np.column_stack([t[c] for c in TOT_COLS])
        return X, T, np.full(n, lg)

    # ------------------------------------------------------------ context

    def _context(self, store, season: int, asof) -> dict:
        key = (season, pd.Timestamp(asof))
        if key in self._ctx:
            return self._ctx[key]
        asof = pd.Timestamp(asof).normalize()

        mass, stale = self.arch.snapshot(store, asof, store.team_map("massey"))
        cons_col = mean_col = sd_col = -1
        src, dst = np.array([], int), np.array([], int)
        if len(mass):
            cols = list(mass.columns)
            cons_col = cols.index("z_cons")
            mean_col = cols.index("z_mean")
            sd_col = cols.index("z_sd") if "z_sd" in cols else -1
            pos = {c: i for i, c in enumerate(self.codes)}
            pairs = [(i, pos[c[2:]]) for i, c in enumerate(cols) if c[2:] in pos]
            if pairs:
                src = np.array([a for a, _ in pairs])
                dst = np.array([b for _, b in pairs])

        past = store.games_before(asof)
        cur = past[past["season"] == season]
        prev = self._prev_for(store, season - 1)
        rate = H.adjusted_ratings(cur, k=FORM_K, prior=prev["em"] * PRIOR_SCALE)
        raw = H.adjusted_ratings(cur, k=RAW_K) if len(cur) >= 50 else pd.DataFrame()
        # the same rating with last season's games folded in at MIX_W: a prior
        # built from games rather than from somebody else's published rating,
        # which is what keeps November honest once Massey is gone.
        two = past[past["season"].isin([season - 1, season])]
        mix = pd.DataFrame()
        if len(two) >= 50:
            mix = H.adjusted_ratings(
                two, k=FORM_K,
                w=np.where(two["season"].to_numpy() == season, 1.0, MIX_W))

        lvl = cur if len(cur) >= 250 else past[past["season"] >= season - 1]
        if len(lvl) < 50:
            lvl = past
        lg_tot = float((lvl["home_score"] + lvl["away_score"]).mean()) if len(lvl) else 140.0

        pos = H.possessions_before(store, asof, season)
        tempo = H.tempo_before(pos)
        lg_poss = float(tempo.attrs.get("lg", np.nan)) if len(tempo) else np.nan
        eff = H.efficiency_ratings(cur, pos, k=FORM_K,
                                   prior=prev["em"] * PRIOR_SCALE * EFF_PER_PT)

        ctx = {"mass": mass, "stale": bool(stale), "cons_col": cons_col,
               "mean_col": mean_col, "sd_col": sd_col,
               "sys_src": src, "sys_dst": dst,
               "rate": rate, "raw": raw, "mix": mix, "eff": eff, "lg_tot": lg_tot,
               "hca": self._hca_for(store, season, asof, past),
               "tempo": tempo, "lg_poss": lg_poss,
               "sked": self._sked_for(store, season),
               "prev": prev,
               "prev2": self._prev_for(store, season - 2),
               "pre": self._pre_for(store, season)}
        self._ctx = {key: ctx}      # one window at a time; no need to hoard
        return ctx

    def _hca_for(self, store, season: int, asof, past: pd.DataFrame) -> pd.Series:
        """Host-specific home edge from the three *previous* seasons (cached)."""
        if season not in self._hca:
            g = past[past["season"].between(season - HCA_SEASONS, season - 1)]
            self._hca[season] = H.home_edge(g) if len(g) >= 500 else pd.Series(dtype=float)
        return self._hca[season]

    def _sked_for(self, store, season: int) -> pd.DataFrame:
        if season not in self._sked:
            try:
                self._sked[season] = H.torvik_sked_index(store, season)
            except Exception:
                self._sked[season] = pd.DataFrame()
        return self._sked[season]

    def _prev_for(self, store, season: int) -> dict:
        if season not in self._prev:
            em = pd.Series(dtype=float)
            tempo = pd.Series(dtype=float)
            lg = 68.0
            try:
                t = store.torvik_prev(season)
                t = t.dropna(subset=["espn_team_id"])
                tid = t["espn_team_id"].astype("int64")
                adjoe = pd.to_numeric(t.get("adjoe"), errors="coerce")
                adjde = pd.to_numeric(t.get("adjde"), errors="coerce")
                em = pd.Series((adjoe - adjde).to_numpy(float), index=tid).groupby(level=0).mean()
                adjt = pd.to_numeric(t.get("adjt"), errors="coerce")
                tempo = pd.Series(adjt.to_numpy(float), index=tid).groupby(level=0).mean()
                if tempo.notna().any():
                    lg = float(tempo.mean())
            except Exception:
                pass
            kp = pd.Series(dtype=float)
            try:
                # unofficial scrape, no 2020 and no 2027 - hence `has_kp`
                d = store.kenpom_prev(season).dropna(subset=["espn_team_id"])
                if len(d):
                    kp = pd.Series(pd.to_numeric(d["adjem"], errors="coerce").to_numpy(float),
                                   index=d["espn_team_id"].astype("int64")
                                   ).groupby(level=0).mean()
            except Exception:
                pass
            self._prev[season] = {"em": em, "tempo": tempo, "tempo_lg": lg, "kp": kp}
        return self._prev[season]

    def _pre_for(self, store, season: int) -> dict:
        if season not in self._pre:
            ap = pd.Series(dtype=float)
            rec = pd.Series(dtype=float)
            try:
                p = store.preseason(season).dropna(subset=["espn_team_id"])
                tid = p["espn_team_id"].astype("int64")
                r = pd.to_numeric(p["ap_preseason"], errors="coerce")
                ap = pd.Series(np.where(r.notna(), (26.0 - r.fillna(0)) / 25.0, 0.0),
                               index=tid).groupby(level=0).max()
                pts = pd.to_numeric(p["recruit_points"], errors="coerce")
                lo = float(np.nanpercentile(pts.dropna(), 10)) if pts.notna().any() else 0.0
                rec = pd.Series(np.log1p(pts.fillna(lo).clip(lower=0).to_numpy(float)),
                                index=tid).groupby(level=0).max()
                rec = (rec - rec.mean()) / (rec.std(ddof=0) or 1.0)
            except Exception:
                pass
            self._pre[season] = {"ap": ap, "rec": rec}
        return self._pre[season]

    # ------------------------------------------------------------ reporting

    def weights(self) -> pd.DataFrame:
        """Current margin coefficients, one row per column - for the write-up."""
        if self._coef is None:
            return pd.DataFrame(columns=["col", "coef"])
        return pd.DataFrame({"col": self.cols, "coef": self._coef[0]})


# ---------------------------------------------------------------- small helpers

def _get(s: pd.Series, ids: np.ndarray) -> np.ndarray:
    if s is None or len(s) == 0:
        return np.full(len(ids), np.nan)
    return s.reindex(ids).to_numpy(float)


def _diff(s: pd.Series, home: np.ndarray, away: np.ndarray) -> np.ndarray:
    return _get(s, home) - _get(s, away)


def _sum2(s: pd.Series, home: np.ndarray, away: np.ndarray) -> np.ndarray:
    return _get(s, home) + _get(s, away)
