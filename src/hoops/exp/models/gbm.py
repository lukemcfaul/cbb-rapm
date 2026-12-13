"""Gradient-boosted score projection - `python3 -m hoops.exp.harness run gbm`.

Two `HistGradientBoostingRegressor` heads over 179 per-game features built from
as-of team state: rolling efficiency and four factors, an as-of ridge rating with a
previous-season prior, previous-season Torvik/KenPom, preseason talent, Massey
consensus while it exists, rest and schedule spots. The heads predict `margin` and
`total` as a **residual** off the ridge rating's own projection, which is what lets
thirteen seasons of different scoring environments be pooled into one training set
(`RESIDUAL`; `docs/reports/model-gbm.md` §1b has the measurement).

How the leakage law is honoured
-------------------------------
A **snapshot** is the team-state table as of a date `D`, and it is a pure function
of data strictly before `D` (`store.team_box_before(D)`, `store.games_before(D)`,
plus the previous-season and preseason accessors, which have their own guards).
Every game - predicted or trained on - is featurised from the snapshot at the
**Monday on or before its date**:

* a game in the window `[M, M+7)` being predicted uses the snapshot at `M`;
* a training game that was played in `[M, M+7)` uses the snapshot at `M` too,
  rebuilt later from the same accessors.

So a training row carries exactly the information its own prediction row would
have carried, 0-6 days stale, and nothing else. There is no second code path:
`_featurize` produces both. The model never touches `store.games`, never reads
`data/mbb/raw` for anything the store serves, and never sees `spread_close` or
`total_close` - `store.market` is not called at all.

Training history is accumulated by walking a weekly clock forward from
`BOOT_START` (November 2010, the first season with a previous season of box
scores) to the window being predicted, emitting the same features for every game
along the way. The clock only moves forward, so the walk costs one snapshot per
basketball week over the whole run.

Cadence and early stopping
--------------------------
Refitting every week is pure runtime for no accuracy - the training set grows by
~0.5 % a window. The model refits at the start of each test season and once again
after `REFIT_DAYS`, i.e. about twice a season. The number of boosting iterations
is chosen by a **time-ordered** holdout (the most recent `VAL_FRAC` of training
rows by date, never a random split), searched by warm-starting in steps of
`ITER_STEP` with patience `PATIENCE`, then used for a fit on the full history. The
search itself is re-run only when the training set has grown by `TUNE_GROWTH`,
which over 2015-2027 is four times per head rather than twenty-six.

Dead feeds degrade, they do not guess: the Massey archive stops after season 2023
and KenPom is missing several seasons, so when a feed is not live for the test
season its columns are NaN'd in the *training* matrix as well, and the trees never
split on them. Note that `massey_asof` does **not** go empty when the archive ends
- it keeps serving the last week it has - so freshness is checked by date. See
`_dead_feed_mask` and `massey_staleness`.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .. import games as G
from ..store import season_of
from . import gbm_helpers as H

MODEL_NAME = "gbm"
SEASONS = range(2015, 2028)

BOOT_START = pd.Timestamp("2010-11-01")   # a Monday; 2011 is the first trainable season
MIN_TRAIN_SEASON = 2011
WEEK = pd.Timedelta(days=7)
SPOT_WINDOW = pd.Timedelta(days=20)       # how far back schedule-density needs to look

HEADS = "margin_total"                    # or "scores"; see docs/reports/model-gbm.md
RESIDUAL = True                           # boost the residual off the ridge projection
REFIT_DAYS = 28                           # four weeks; 0.005 better on dev than 56
VAL_FRAC = 0.15                           # time-ordered validation tail. 0.08 leaves
                                          # ~5k games and picks a noisy iteration
                                          # count (0.012 worse); 0.20/0.25 no better
ITER_STEP = 40
MAX_ITER = 600
PATIENCE = 2
TUNE_GROWTH = 1.6                        # re-search the iteration count once the
                                          # training set has grown by this factor
SEASON_HALFLIFE = 7.0                     # sample weight: 0.5**(age_in_seasons/halflife)

# Drop `preseason()`'s returning-minutes columns. For every season before 2025
# `ret_basis` is `"played"`, which decides who returned from *who records minutes
# in that season at all* - a player who never suits up is counted as gone, which
# nobody knew in September. harness.md documents the leak and says a strict model
# may drop the feature; permutation importance on a held-out 2016 made
# `ret_min_share` the single largest engineered-feature contributor (0.062 pts of
# margin MAE, against 0.020 for the next one), which is exactly the shape of a
# feature earning its keep from information it should not have. Dropped.
STRICT_RETURNING = True

PARAMS = dict(learning_rate=0.045, max_leaf_nodes=31, min_samples_leaf=60,
              l2_regularization=1.0, max_bins=255, early_stopping=False,
              random_state=0)

# ---- the per-team snapshot schema ------------------------------------------------
RECENCY_HALFLIFE = 30.0                   # days, for the second (form-weighted) ridge
RATING_COLS = ("adj_off", "adj_def", "adj_net", "rec_off", "rec_def", "rec_net")
SOS_COLS = ("sos_off", "sos_def", "sos_net")
FORM_COLS = ("n_games", "off_raw", "def_raw", "net_raw", "pace", "margin_pg",
             "win_pct", "off_sd", "def_sd", "margin_sd",
             "efg_std", "efg_d_std", "tov_r_std", "tov_r_d_std", "orb_r_std",
             "orb_r_d_std", "ftr_std", "ftr_d_std", "fg3_rate_std", "fg3_pct_std",
             "ft_pct_std",
             "off_l5", "def_l5", "net_l5", "margin_l5",
             "off_l10", "def_l10", "net_l10", "margin_l10", "win_l10", "pace_l10",
             "split_gap", "home_share_l5", "streak")
PREV_COLS = ("prev_off", "prev_def", "prev_net", "prev_pace")
TORVIK_COLS = ("tv_adjoe", "tv_adjde", "tv_adjem", "tv_adjt", "tv_barthag", "tv_wab")
KENPOM_COLS = ("kp_adjo", "kp_adjd", "kp_adjem", "kp_adjt")
PRESEASON_COLS = ("recruit_points", "recruit_rank", "recruit_avg",
                  "recruit_points_247", "ret_min_share", "prev_min",
                  "portal_in", "portal_net", "portal_in_rating", "ap_rank")
MASSEY_COLS = ("massey_rank", "massey_mean", "massey_sd", "massey_n")

# `store.massey_asof(D)` returns "the latest dated week strictly before D", and
# harness.md says that is an **empty frame** once the archive ends after season
# 2023. It is not: for any date in 2024-2027 it hands back the final 2023 week
# (`as_of == 2023-03-12`), i.e. three-year-old rankings wearing a current-season
# label. Stale data is the opposite of a leak, but it is still a wrong value, and
# the first full run was scored with it. So the snapshot checks the row's own
# `as_of` and drops the family when it is older than MASSEY_STALE_DAYS - which
# also, correctly, leaves Massey NaN in early November of every season, before
# anyone has published a current-season composite. `_dead_feed_mask` applies the
# separate, season-level test (is the newest week older than this season?) to blank
# the columns in the *training* matrix too.
MASSEY_STALE_DAYS = 45

TEAM_COLS = (RATING_COLS + SOS_COLS + FORM_COLS + PREV_COLS + TORVIK_COLS
             + KENPOM_COLS + PRESEASON_COLS + MASSEY_COLS)

CTX_COLS = ("lg_off", "lg_pace", "lg_hca", "lg_n", "season_prog", "days_in",
            "neutral", "conf_game", "rest_home", "rest_away", "rest_diff",
            "home_g5", "away_g5", "home_g10", "away_g10", "g5_diff",
            "days_stale", "exp_poss", "base_margin", "base_total")

# the ridge projection itself, carried alongside the features as the offset the
# heads are boosted off when RESIDUAL is on (never fed to the trees as a level)
OFFSET_COLS = ("base_home", "base_away")

FEATURES = (tuple(f"h_{c}" for c in TEAM_COLS) + tuple(f"a_{c}" for c in TEAM_COLS)
            + tuple(f"d_{c}" for c in H.DIFF_COLS) + CTX_COLS)
ALL_COLS = FEATURES + OFFSET_COLS


def _mae(a, b) -> float:
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


def massey_staleness(store, D) -> float:
    """Days between `D` and the Massey week the store would serve for it.

    `inf` when there is no week at all. See the MASSEY_STALE_DAYS note: the store
    keeps serving the last week it has forever, so the age has to be checked.
    """
    ms = store.massey_asof(D)
    if not len(ms) or "as_of" not in ms.columns:
        return float("inf")
    a = pd.to_datetime(ms["as_of"]).max()
    if pd.isna(a):
        return float("inf")
    return float((pd.Timestamp(D) - a).days)


def _fresh_massey(store, D) -> pd.DataFrame:
    """`massey_asof(D)`, but empty when the week it serves is too old to be about
    the season being played."""
    ms = store.massey_asof(D)
    if massey_staleness(store, D) > MASSEY_STALE_DAYS:
        return ms.iloc[:0]
    return ms


class Model:
    """Stateful across windows: the clock only moves forward, so state is cheap."""

    def __init__(self, heads: str | None = None, refit_days: int | None = None,
                 freeze_after_fit: bool = False, keep_X: bool = False):
        # read the module constants at construction so experiments can patch them
        self.heads = HEADS if heads is None else heads
        self.refit_days = REFIT_DAYS if refit_days is None else refit_days
        self.residual = RESIDUAL
        self.freeze = freeze_after_fit
        self.keep_X = keep_X
        self.covered_to: pd.Timestamp | None = None
        self.X_rows: list[pd.DataFrame] = []
        self.y_rows: list[pd.DataFrame] = []
        self.est: dict[str, HistGradientBoostingRegressor] = {}
        self.fit_at: pd.Timestamp | None = None
        self.iters: dict[str, tuple[int, int]] = {}
        self.dead_cols: np.ndarray = np.array([], dtype="int64")
        self._snap_cache: dict[pd.Timestamp, tuple] = {}
        self._season_cache: dict[tuple, object] = {}
        self._kept: list[pd.DataFrame] = []
        self.timing = {"snap": 0.0, "fit": 0.0}

    # ------------------------------------------------------------ season tables

    def _d1(self, store, season: int) -> set[int]:
        k = ("d1", season)
        if k not in self._season_cache:
            ps = store.preseason(season)
            ids = pd.to_numeric(ps["espn_team_id"], errors="coerce").dropna()
            self._season_cache[k] = set(ids.astype("int64")) or set()
        return self._season_cache[k]           # type: ignore[return-value]

    def _preseason(self, store, season: int) -> pd.DataFrame:
        k = ("pre", season)
        if k in self._season_cache:
            return self._season_cache[k]       # type: ignore[return-value]
        ps = store.preseason(season).copy()
        ps["espn_team_id"] = pd.to_numeric(ps["espn_team_id"], errors="coerce")
        ps = ps.dropna(subset=["espn_team_id"])
        ps["team_id"] = ps["espn_team_id"].astype("int64")
        ps = ps.rename(columns={"ap_preseason": "ap_rank"})
        # an absent recruiting class means "signed nobody ranked", not "unknown"
        ps["recruit_points"] = ps["recruit_points"].fillna(0.0)
        ps["recruit_points_247"] = ps["recruit_points_247"].fillna(0.0)
        ps["recruit_rank"] = ps["recruit_rank"].fillna(400.0)
        if STRICT_RETURNING:
            ps["ret_min_share"] = np.nan
            ps["prev_min"] = np.nan
        out = ps.set_index("team_id")[list(PRESEASON_COLS)]
        self._season_cache[k] = out
        return out

    def _prev_ratings(self, store, season: int, asof=None) -> pd.DataFrame:
        """Our own ridge on the whole of `season - 1`'s completed box scores.

        `asof` is the snapshot clock, so even this previous-season table obeys the
        strictly-before rule; in practice season `s - 1` has been over for months by
        the time season `s` opens, so the table is the full previous season.
        """
        k = ("prev", season)
        if k in self._season_cache:
            return self._season_cache[k]       # type: ignore[return-value]
        prev = season - 1
        out = pd.DataFrame(columns=["adj_off", "adj_def", "adj_net", "pace"],
                           dtype="float64")
        try:
            tb = store.team_box_before(asof if asof is not None else store.now,
                                       seasons=[prev], columns=H.BOX_COLS)
        except Exception:
            tb = None
        lb = H.long_box(tb)
        if len(lb):
            d1 = self._d1(store, prev) or set(lb["team_id"].unique())
            r, _ = H.ridge_offdef(lb, d1, None)
            pace = lb.groupby("team_id")["poss"].mean()
            r["pace"] = pace.reindex(r.index)
            out = r
        self._season_cache[k] = out
        return out

    def _torvik(self, store, season: int) -> pd.DataFrame:
        k = ("tv", season)
        if k in self._season_cache:
            return self._season_cache[k]       # type: ignore[return-value]
        out = pd.DataFrame(columns=list(TORVIK_COLS), dtype="float64")
        try:
            tv = store.torvik_prev(season - 1)
        except Exception:
            tv = None
        if tv is not None and len(tv):
            tv = tv.dropna(subset=["espn_team_id"]).copy()
            tv["team_id"] = tv["espn_team_id"].astype("int64")
            tv = tv.groupby("team_id").first()
            out = pd.DataFrame({
                "tv_adjoe": tv.get("adjoe"), "tv_adjde": tv.get("adjde"),
                "tv_adjem": tv.get("adjoe") - tv.get("adjde"),
                "tv_adjt": tv.get("adjt"), "tv_barthag": tv.get("barthag"),
                "tv_wab": tv.get("wab")}, index=tv.index)
        self._season_cache[k] = out
        return out

    def _kenpom(self, store, season: int) -> pd.DataFrame:
        k = ("kp", season)
        if k in self._season_cache:
            return self._season_cache[k]       # type: ignore[return-value]
        out = pd.DataFrame(columns=list(KENPOM_COLS), dtype="float64")
        try:
            kp = store.kenpom_prev(season - 1)
        except Exception:
            kp = None
        if kp is not None and len(kp):
            kp = kp.dropna(subset=["espn_team_id"]).copy()
            kp["team_id"] = kp["espn_team_id"].astype("int64")
            kp = kp.groupby("team_id").first()
            out = pd.DataFrame({"kp_adjo": kp.get("adjusto"), "kp_adjd": kp.get("adjustd"),
                                "kp_adjem": kp.get("adjem"), "kp_adjt": kp.get("adjustt")},
                               index=kp.index)
        self._season_cache[k] = out
        return out

    # ------------------------------------------------------------ the snapshot

    def _snapshot(self, store, D: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
        """Per-team state as of `D` - a pure function of data strictly before `D`."""
        if D in self._snap_cache:
            return self._snap_cache[D]
        t0 = time.time()
        s = season_of(D)
        tb = store.team_box_before(D, seasons=[s], columns=H.BOX_COLS)
        lb = H.long_box(tb)
        d1 = self._d1(store, s)
        prev = self._prev_ratings(store, s, asof=D)
        ratings, ctx = H.ridge_offdef(lb, d1, prev)
        if RECENCY_HALFLIFE:
            # the same fit again with older games exponentially down-weighted: a team
            # that found a rotation in January is not its season line
            rec, _ = H.ridge_offdef(lb, d1, prev,
                                    w=H.recency_weights(lb, D, RECENCY_HALFLIFE))
            ratings = ratings.join(rec.rename(columns={"adj_off": "rec_off",
                                                       "adj_def": "rec_def",
                                                       "adj_net": "rec_net"}))
        sos = H.sos_iterate(lb, d1)
        form = H.form_table(lb)

        idx = pd.Index(sorted(d1 or set(form.index)), name="team_id", dtype="int64")
        snap = pd.DataFrame(index=idx)
        for src, cols in ((ratings, RATING_COLS), (sos, SOS_COLS)):
            for c in cols:
                snap[c] = src[c].reindex(idx) if c in src.columns else np.nan
        for c in FORM_COLS:
            snap[c] = form[c].reindex(idx) if c in form.columns else np.nan
        snap["n_games"] = snap["n_games"].fillna(0.0)

        for c, src in zip(PREV_COLS, ("adj_off", "adj_def", "adj_net", "pace")):
            snap[c] = prev[src].reindex(idx) if src in prev.columns else np.nan
        tv = self._torvik(store, s)
        for c in TORVIK_COLS:
            snap[c] = tv[c].reindex(idx) if c in tv.columns else np.nan
        kp = self._kenpom(store, s)
        for c in KENPOM_COLS:
            snap[c] = kp[c].reindex(idx) if c in kp.columns else np.nan
        ps = self._preseason(store, s)
        for c in PRESEASON_COLS:
            snap[c] = ps[c].reindex(idx) if c in ps.columns else np.nan

        ms = _fresh_massey(store, D)
        for c in MASSEY_COLS:
            snap[c] = np.nan
        if len(ms):
            ms = ms.dropna(subset=["espn_team_id"]).copy()
            ms["team_id"] = ms["espn_team_id"].astype("int64")
            ms = ms.groupby("team_id").first()
            snap["massey_rank"] = ms["consensus_rank"].reindex(idx)
            snap["massey_mean"] = ms["massey_mean"].reindex(idx)
            snap["massey_sd"] = ms["massey_stdev"].reindex(idx)
            snap["massey_n"] = ms["n_systems"].reindex(idx)

        snap = snap[list(TEAM_COLS)].astype("float64")
        # season-level context: the scoring environment the heads have to hit
        season_start = pd.Timestamp(year=s - 1, month=11, day=1)
        ctx = dict(ctx)
        ctx["days_in"] = float((D - season_start).days)
        ctx["season_prog"] = float(np.clip(ctx["days_in"] / 150.0, 0, 1.4))
        self._snap_cache[D] = (snap, ctx)
        if len(self._snap_cache) > 6:                 # only the recent clock matters
            for k in sorted(self._snap_cache)[:-4]:
                self._snap_cache.pop(k, None)
        self.timing["snap"] += time.time() - t0
        return snap, ctx

    # ------------------------------------------------------------ featurisation

    def _featurize(self, store, D: pd.Timestamp, g: pd.DataFrame,
                   past: pd.DataFrame) -> pd.DataFrame:
        """Feature rows for `g` from the snapshot at `D`. Used for both heads of the
        pipeline - prediction rows and training rows - so they cannot diverge."""
        snap, ctx = self._snapshot(store, D)
        h = snap.reindex(pd.to_numeric(g["home_id"], errors="coerce").astype("int64"))
        a = snap.reindex(pd.to_numeric(g["away_id"], errors="coerce").astype("int64"))
        data = {}
        for c in TEAM_COLS:
            data[f"h_{c}"] = h[c].to_numpy()
            data[f"a_{c}"] = a[c].to_numpy()
        for c in H.DIFF_COLS:
            data[f"d_{c}"] = data[f"h_{c}"] - data[f"a_{c}"]
        for c in ("lg_off", "lg_pace", "lg_hca", "lg_n", "season_prog", "days_in"):
            data[c] = np.full(len(g), float(ctx.get(c, np.nan)))
        data["neutral"] = g["neutral"].to_numpy(dtype="float64")
        data["conf_game"] = g["conf_game"].to_numpy(dtype="float64")
        rh = pd.to_numeric(g["rest_home"], errors="coerce").to_numpy(dtype="float64")
        ra = pd.to_numeric(g["rest_away"], errors="coerce").to_numpy(dtype="float64")
        data["rest_home"], data["rest_away"], data["rest_diff"] = rh, ra, rh - ra
        spots = H.schedule_spots(g.reset_index(drop=True), past)
        data["home_g5"] = spots["home_g5"].to_numpy()
        data["away_g5"] = spots["away_g5"].to_numpy()
        data["home_g10"] = spots["home_g10"].to_numpy()
        data["away_g10"] = spots["away_g10"].to_numpy()
        data["g5_diff"] = data["home_g5"] - data["away_g5"]
        # how stale the snapshot is for this particular game: 0 for a Monday game,
        # 6 for a Sunday one. Identical at training and serving time, and it lets
        # the trees discount the team state for the back end of the week.
        data["days_stale"] = (pd.to_datetime(g["date"]) - D).dt.days.to_numpy("float64")
        data.update(self._base_projection(data, ctx))
        missing = [c for c in ALL_COLS if c not in data]
        if missing:                       # a typo in a schema tuple, caught loudly
            raise KeyError(f"gbm: feature(s) never built: {missing}")
        return pd.DataFrame(data, columns=list(ALL_COLS)).astype("float32")

    @staticmethod
    def _base_projection(data: dict, ctx: dict) -> dict:
        """The ridge rating's own score projection - the offset the GBM corrects.

        `off_i vs def_j` at `exp_poss = pace_i * pace_j / lg_pace` possessions,
        with half the fitted league home-court edge to each side and none at a
        neutral site. Teams with no games yet fall back to their previous-season
        rating and then to the league mean, so November never produces a NaN
        offset. Pooling 13 seasons of games only works because the heads predict a
        *deviation* from this: scoring levels moved by several points per 100
        between 2015 and 2027, and a tree cannot extrapolate past its training
        range.
        """
        lg_off = float(ctx.get("lg_off", np.nan))
        lg_pace = float(ctx.get("lg_pace", np.nan))
        lg_hca = float(ctx.get("lg_hca", np.nan))
        if not np.isfinite(lg_off):
            lg_off = 103.0
        if not np.isfinite(lg_pace):
            lg_pace = 69.0
        if not np.isfinite(lg_hca):
            lg_hca = 3.5

        def pick(*cands):
            out = np.asarray(cands[0], dtype="float64").copy()
            for c in cands[1:]:
                out = np.where(np.isfinite(out), out, np.asarray(c, dtype="float64"))
            return np.where(np.isfinite(out), out, 0.0)

        ho = pick(data["h_adj_off"], data["h_prev_off"])
        hd = pick(data["h_adj_def"], data["h_prev_def"])
        ao = pick(data["a_adj_off"], data["a_prev_off"])
        ad = pick(data["a_adj_def"], data["a_prev_def"])
        hp = pick(data["h_pace"], data["h_prev_pace"], np.full(len(ho), lg_pace))
        ap = pick(data["a_pace"], data["a_prev_pace"], np.full(len(ho), lg_pace))
        hp = np.where(hp > 40, hp, lg_pace)
        ap = np.where(ap > 40, ap, lg_pace)
        exp_poss = np.clip(hp * ap / lg_pace, 50.0, 95.0)

        # the ridge fits `off_eff = ... + site * h` with site = +1 home / -1 away, so
        # the home team's offence gains h and the visitor's loses h: the margin effect
        # is 2h per 100, not h. Applying h/2 per side (the obvious-looking split)
        # under-predicts the home edge by a factor of four.
        site = np.where(data["neutral"] > 0, 0.0, 1.0) * lg_hca
        home_eff = lg_off + ho + ad + site
        away_eff = lg_off + ao + hd - site
        base_home = home_eff * exp_poss / 100.0
        base_away = away_eff * exp_poss / 100.0
        return {"exp_poss": exp_poss, "base_home": base_home, "base_away": base_away,
                "base_margin": base_home - base_away,
                "base_total": base_home + base_away}

    def _past_for_spots(self, hist: pd.DataFrame, D: pd.Timestamp,
                        g: pd.DataFrame) -> pd.DataFrame:
        """Dates and team ids only: recent history plus the window's own schedule."""
        cols = ["date", "home_id", "away_id"]
        recent = hist[hist["date"] >= D - SPOT_WINDOW][cols]
        return pd.concat([recent, g[cols]], ignore_index=True)

    # ------------------------------------------------------------ walking forward

    def _advance(self, store) -> None:
        """Emit training rows for every completed game up to the current clock."""
        M = pd.Timestamp(store.now).normalize()
        if self.covered_to is None:
            self.covered_to = BOOT_START
        if self.covered_to >= M:
            return
        hist = store.games_before(M)
        hist = hist[hist["season"] >= MIN_TRAIN_SEASON]
        while self.covered_to < M:
            a = self.covered_to
            b = min(a + WEEK, M)
            batch = hist[(hist["date"] >= a) & (hist["date"] < b)]
            if len(batch):
                batch = batch.sort_values(["date", "game_id"]).reset_index(drop=True)
                past = self._past_for_spots(hist[hist["date"] < a], a, batch)
                X = self._featurize(store, a, batch, past)
                self.X_rows.append(X)
                self.y_rows.append(pd.DataFrame({
                    "date": batch["date"].to_numpy(),
                    "season": batch["season"].to_numpy(),
                    "home": batch["home_score"].to_numpy(dtype="float64"),
                    "away": batch["away_score"].to_numpy(dtype="float64")}))
            self.covered_to = b

    # ------------------------------------------------------------ dead feeds

    def _dead_feed_mask(self, store) -> np.ndarray:
        """Column indices to blank out because the feed is dead for this season.

        The Massey archive stops at season 2023 and KenPom has no 2020 or 2016-;
        a tree trained where those columns are populated sends a *missing* value to
        whichever child holds the most samples, which is a coin flip dressed up as a
        model. So when a feed is not live for the test season the columns are set to
        NaN in the **training** matrix too: the trees then never split on them and
        the model degrades to its remaining features instead of guessing. Recomputed
        at every refit, so 2024 loses Massey and 2015 loses KenPom automatically.
        """
        dead: list[str] = []
        try:
            # Massey is dead for this season if the newest week the store will ever
            # serve predates the season's own start - which is how 2024-2027 look,
            # the archive having stopped in March 2023
            ms = store.massey_asof(store.now)
            newest = pd.to_datetime(ms["as_of"]).max() if len(ms) else pd.NaT
            season_start = pd.Timestamp(year=int(store.season) - 1, month=7, day=1)
            if pd.isna(newest) or newest < season_start:
                dead += [f"{p}massey_rank" for p in ("h_", "a_", "d_")]
                dead += [f"{p}{c}" for p in ("h_", "a_")
                         for c in MASSEY_COLS if c != "massey_rank"]
        except Exception:
            pass
        try:
            kp = store.kenpom_prev(int(store.season) - 1)
            live = len(kp) > 0
        except Exception:
            live = False
        if not live:
            dead += [f"{p}{c}" for p in ("h_", "a_") for c in KENPOM_COLS]
            dead += ["d_kp_adjem"]
        idx = [FEATURES.index(c) for c in dead if c in FEATURES]
        return np.array(sorted(set(idx)), dtype="int64")

    def _blank(self, Xv: np.ndarray) -> np.ndarray:
        if len(self.dead_cols):
            Xv[:, self.dead_cols] = np.nan
        return Xv

    def _train_frame(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        X = pd.concat(self.X_rows, ignore_index=True) if self.X_rows else pd.DataFrame()
        y = pd.concat(self.y_rows, ignore_index=True) if self.y_rows else pd.DataFrame()
        return X, y

    def _targets(self, y: pd.DataFrame, base: np.ndarray) -> dict[str, np.ndarray]:
        """Heads, optionally as a residual off the ridge projection in `base`."""
        bh, ba = (base[:, 0], base[:, 1]) if self.residual else (0.0, 0.0)
        home = y["home"].to_numpy(dtype="float64") - bh
        away = y["away"].to_numpy(dtype="float64") - ba
        if self.heads == "scores":
            return {"home": home, "away": away}
        return {"margin": home - away, "total": home + away}

    def _from_heads(self, pred: dict[str, np.ndarray],
                    base: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Inverse of `_targets`: head outputs back to projected scores."""
        if self.heads == "scores":
            ph, pa = pred["home"], pred["away"]
        else:
            ph = (pred["total"] + pred["margin"]) / 2.0
            pa = (pred["total"] - pred["margin"]) / 2.0
        if self.residual:
            ph = ph + base[:, 0]
            pa = pa + base[:, 1]
        return ph, pa

    def _weights(self, y: pd.DataFrame, season: int) -> np.ndarray:
        age = (season - y["season"].to_numpy(dtype="float64")).clip(0, None)
        return 0.5 ** (age / SEASON_HALFLIFE)

    def _tune_iters(self, X: np.ndarray, y: np.ndarray, w: np.ndarray,
                    cut: int) -> int:
        """Early stopping on a **time-ordered** tail, one head at a time.

        sklearn's own `early_stopping` splits at random, which for a walk-forward
        model validates on rows interleaved with the training ones; the tail here
        is the most recent `VAL_FRAC` of training games by date, i.e. the nearest
        thing to the window about to be predicted. Iterations are added by
        warm-starting in blocks of `ITER_STEP`, so the search costs one full fit
        plus a prediction per block rather than one fit per candidate.
        """
        est = HistGradientBoostingRegressor(**PARAMS, warm_start=True,
                                            max_iter=ITER_STEP)
        best_err, best_n, bad = np.inf, ITER_STEP, 0
        for n in range(ITER_STEP, MAX_ITER + 1, ITER_STEP):
            est.max_iter = n
            est.fit(X[:cut], y[:cut], sample_weight=w[:cut])
            err = _mae(est.predict(X[cut:]), y[cut:])
            if err < best_err - 1e-4:
                best_err, best_n, bad = err, n, 0
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        return best_n

    def _maybe_fit(self, store, force: bool = False) -> None:
        M = pd.Timestamp(store.now).normalize()
        if not force and self.est:
            if self.freeze:
                return
            if self.fit_at is not None and (M - self.fit_at).days < self.refit_days:
                return
        X, y = self._train_frame()
        if len(X) < 2000:
            return
        t0 = time.time()
        self.dead_cols = self._dead_feed_mask(store)
        order = np.argsort(y["date"].to_numpy(), kind="mergesort")
        Xv = self._blank(X[list(FEATURES)].to_numpy()[order])
        base = X[list(OFFSET_COLS)].to_numpy(dtype="float64")[order]
        y = y.iloc[order].reset_index(drop=True)
        targets = self._targets(y, base)
        season = int(store.season or y["season"].max())
        w = self._weights(y, season)
        cut = max(1000, int(len(Xv) * (1.0 - VAL_FRAC)))
        cut = min(cut, len(Xv) - 500) if len(Xv) > 1500 else len(Xv)
        self.est = {}
        for k, yk in targets.items():
            # the search is the expensive half of a refit, and the best iteration
            # count only moves when the training set changes size, so re-search
            # when it has grown by TUNE_GROWTH rather than every single refit
            got = self.iters.get(k)
            if got is None or len(Xv) > got[1] * TUNE_GROWTH:
                self.iters[k] = (self._tune_iters(Xv, yk, w, cut), len(Xv))
            e = HistGradientBoostingRegressor(**PARAMS, max_iter=self.iters[k][0])
            e.fit(Xv, yk, sample_weight=w)
            self.est[k] = e
        self.fit_at = M
        self.timing["fit"] += time.time() - t0

    # ------------------------------------------------------------ harness hooks

    def fit(self, store) -> None:
        self._advance(store)
        self._maybe_fit(store, force=True)

    def predict(self, store, games: pd.DataFrame):
        self._advance(store)
        self._maybe_fit(store)
        if not self.est:
            return None
        M = pd.Timestamp(store.now).normalize()
        g = games.sort_values(["date", "game_id"]).reset_index(drop=True)
        hist = store.games_before(M)
        past = self._past_for_spots(hist, M, g)
        X = self._featurize(store, M, g, past)
        if self.keep_X:
            self._kept.append(X.assign(game_id=g["game_id"].to_numpy()))
        Xv = self._blank(X[list(FEATURES)].to_numpy())
        base = X[list(OFFSET_COLS)].to_numpy(dtype="float64")
        ph, pa = self._from_heads({k: e.predict(Xv) for k, e in self.est.items()}, base)
        ok = np.isfinite(ph) & np.isfinite(pa)
        return pd.DataFrame({"game_id": g["game_id"].to_numpy()[ok],
                             "pred_home": ph[ok], "pred_away": pa[ok]})


# ---------------------------------------------------------------- diagnostics

def collect_season(season: int, heads: str = HEADS, games=None, store=None,
                   freeze: bool = True):
    """Walk one season with the refits frozen after the season-start fit.

    Returns `(model, X, y)` where `X` is every feature row the model served that
    season and `y` carries the actual scores - the held-out set for permutation
    importance. With `freeze=True` the estimator was trained **only** on games
    before the season, so nothing in `X`/`y` is in its training data.
    """
    from ..harness import windows
    from ..store import Store

    games = G.load() if games is None else games
    games = games.assign(date=pd.to_datetime(games["date"]))
    store = Store(games) if store is None else store
    m = Model(heads=heads, freeze_after_fit=freeze, keep_X=True)
    wins = windows(games, season)
    store.set_now(wins[0][0], season)
    m.fit(store)
    for a, b in wins:
        win = games[(games["date"] >= a) & (games["date"] < b)
                    & (games["season"] == season)]
        if win.empty:
            continue
        store.set_now(a, season)
        m.predict(store, win[list(G.PREGAME_COLS)].reset_index(drop=True))
    X = pd.concat(m._kept, ignore_index=True)
    act = games.set_index("game_id").reindex(X["game_id"].to_numpy())
    y = pd.DataFrame({"game_id": X["game_id"].to_numpy(),
                      "home": act["home_score"].to_numpy(dtype="float64"),
                      "away": act["away_score"].to_numpy(dtype="float64")})
    return m, X, y


def permutation_importance(season: int = 2026, n_repeats: int = 3, seed: int = 0,
                           heads: str = HEADS, games=None) -> pd.DataFrame:
    """Permutation importance on a held-out season, in points of margin MAE.

    Each feature column is shuffled `n_repeats` times across the whole season and
    the rise in margin MAE recorded. Features are grouped by name so `h_adj_net`,
    `a_adj_net` and `d_adj_net` are permuted together - permuting one side of a
    symmetric pair while leaving the other intact understates both.
    """
    m, X, y = collect_season(season, heads=heads, games=games)
    nf = len(FEATURES)
    mat = X[list(ALL_COLS)].to_numpy(dtype="float64")   # features then the two offsets
    actual = (y["home"] - y["away"]).to_numpy()

    def margin_of(a):
        feats = m._blank(a[:, :nf].astype("float32"))
        ph, pa = m._from_heads({k: e.predict(feats) for k, e in m.est.items()},
                               a[:, nf:])
        return ph - pa

    base_mae = _mae(margin_of(mat), actual)
    groups: dict[str, list[int]] = {}
    for i, f in enumerate(ALL_COLS):
        key = f[2:] if f[:2] in ("h_", "a_", "d_") else f
        if key in ("base_home", "base_away", "base_margin", "base_total"):
            key = "base_projection"          # offset and its features move together
        groups.setdefault(key, []).append(i)
    rng = np.random.default_rng(seed)
    rows = []
    for key, idx in groups.items():
        maes = []
        for _ in range(n_repeats):
            Xp = mat.copy()
            Xp[:, idx] = Xp[rng.permutation(len(Xp))][:, idx]
            maes.append(_mae(margin_of(Xp), actual))
        rows.append({"feature": key, "n_cols": len(idx),
                     "delta_mae": float(np.mean(maes) - base_mae),
                     "sd": float(np.std(maes))})
    return (pd.DataFrame(rows).sort_values("delta_mae", ascending=False)
              .reset_index(drop=True).assign(base_mae=base_mae))
