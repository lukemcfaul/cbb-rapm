"""Dynamic team strength as a state-space model, filtered by hand with Kalman.

Every team carries two latent efficiencies, measured in points per 100 possessions
relative to the league:

* ``O_i`` - what team *i* scores against an average defence,
* ``D_i`` - how much it suppresses an average offence (positive = good defence).

Three more states are shared by the whole league: ``level`` (league-average points
per 100), ``hca`` (the home-court edge, in per-100 margin) and the extra home edge
that non-conference play carries. A game is then two noisy observations of that
state,

    home per-100  =  level + hca/2 + O_home - D_away + e
    away per-100  =  level - hca/2 + O_away - D_home + e

with ``e ~ N(0, R)`` and ``R`` inversely proportional to the game's possessions,
because a per-100 rate from 60 possessions is noisier than one from 75. Between
observations the whole state random-walks, ``P += Q``; across the summer it is
shrunk toward a roster-continuity-weighted carryover of itself plus a recruiting
prior, and its variance is re-inflated so that November evidence counts for a lot.

How the filter is run
---------------------
By hand, in date order, one pass over 2010-2027. The **update** step is written in
information form, which is where this gets cheap and exact at the same time:

    Lambda = P^-1 ;  eta = Lambda x
    Lambda += H' R^-1 H ;  eta += H' R^-1 y    (one small sparse block per
    P = Lambda^-1 ;  x = P eta                  observation - no m x m solve)

Each observation touches only a handful of the ~780 states, so a week of 400 games
is accumulated by scattering a few dozen numbers per observation into ``Lambda``.
The only dense work is the pair of inversions that converts between the two forms,
done once per **step** (7 days by default) rather than once per game - about 12 ms
each, ~800 steps for the whole history, well under a minute for a 2015-2027 walk.

Deferring the process noise to a step boundary is the one approximation; the
update itself is the exact full-covariance filter, cross-team covariances
included. That matters: it is the off-diagonal entries of ``P`` that let one
team's result move its opponents' opponents, which is all of strength of schedule.
A filter that keeps only the diagonal - one variance per state, the obvious "few
lines per game" version - was built first and plateaus at **9.03** pooled margin
MAE on the development seasons (2016, 2019, 2023); the same model with the full
covariance restored reaches **8.90**. The off-diagonals are worth 0.13 points.

Nothing here needs the future. The inputs are finished games
(``store.games_before``), their box scores (``store.team_box_before``, for the
possession count) and preseason roster/recruiting information
(``store.preseason``), all taken strictly as of the window start.

Pace rides along as a second, much simpler filter: a shrunk running mean of each
team's game pace, carried partway across the season boundary and combined as
``poss = pace_h * pace_a / lg_pace`` exactly as ``hoops.project.project`` does.
The per-100 margin is turned back into scores with that possession count.

What the state-space form buys over a plain ridge:

1. **Time variation that is derived rather than tuned.** A rolling window or a
   decay weight has to pick one horizon; here the horizon falls out of ``Q`` and
   ``R``, and is automatically short when the state is uncertain (November, after
   a roster turns over) and long when it is not (February).
2. **A posterior variance that means something.** Every prediction carries its own
   predictive sd, published in ``PRED_SD``; ``docs/reports/model-statespace.md``
   grades whether the absolute error actually tracks it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MODEL_NAME = "statespace"
SEASONS = range(2015, 2028)

# The filter is warmed up from this season forward so that the first *test* season
# opens with several years of filtering behind it rather than a flat prior.
# Seasons before 2015 are never scored; they only move the state.
WARMUP_SEASON = 2010

REF_POSS = 68.0          # possessions at which `r_base` is the observation variance
BOX_COLS = ("game_id", "game_date", "team_id", "field_goals_attempted",
            "offensive_rebounds", "total_turnovers", "turnovers",
            "free_throws_attempted")
# League-wide states, ahead of the teams. `HCA` is the home edge everywhere;
# `HCA_NC` the *extra* home edge in non-conference play, which is where the
# visitor is usually the one that travelled; `REST` the per-day effect of days
# off, which measured out at nothing and is switched off by `use_rest`.
LEVEL, HCA, HCA_NC, REST = 0, 1, 2, 3
NGLOBAL = 4              # team i's offence sits at NGLOBAL+2i, its defence at +1

PARAMS = dict(
    # ---- filter geometry ---------------------------------------------------
    step_days=7,         # process noise is applied once per this many days
    # ---- within-season dynamics -------------------------------------------
    q_team=0.05,         # process variance per step on each team's O and D
    q_level=0.06,        # process variance per step on the league level
    q_hca=0.02,          # process variance per step on the home-court state
    q_hca_nc=0.02,       # ... and on the extra non-conference home edge
    q_rest=0.0008,       # ... and on the rest-day coefficient
    r_base=150.0,        # observation variance (per-100) at REF_POSS possessions
    r_poss=1.0,          # 1.0 = R scales as REF_POSS/poss, 0.0 = flat R
    y_clip=0.0,          # winsorise the innovation at this many per-100 (0 = off)
    use_hca_nc=1.0,      # 0 disables the non-conference home-edge state
    use_rest=0.0,        # 0 disables the rest-day state (measured: no signal)
    rest_cap=4.0,        # rest days are centred on 2 and clipped to +/- this
    # ---- season transition -------------------------------------------------
    q_season=20.0,       # variance injected into every team state at the boundary
    q_season_ret=0.7,    # ... scaled up for teams that lost most of their minutes
    carry0=0.60,         # carryover of last season's state at zero returning minutes
    carry1=0.40,         # extra carryover per unit of `ret_min_share`
    ret_default=0.52,    # `ret_min_share` when the feed has none
    rec_beta=6.0,        # per-100 net strength per sd of (log) recruiting points
    ap_beta=10.0,        # per-100 net strength per unit of preseason-AP score
    conf_shrink=0.0,     # 1 = the summer shrinks teams toward their conference mean
    prev_blend=0.0,      # weight on last season's Torvik adjO/adjD at the boundary
    new_team=-2.0,       # net per-100 prior for a team in the filter's first season
    new_team_late=-2.0,  # ... and for one that joins D1 later (reclassified: weak)
    p_new=120.0,         # variance for that team
    # ---- pace --------------------------------------------------------------
    pace_prior_k=3.0,    # pseudo-games of last season's pace at a season start
    lg_pace_k=700.0,     # pseudo-games of last season's league pace
    pace_carry=0.65,     # how much of last season's team pace deviation survives
    # ---- static starting values -------------------------------------------
    level0=102.0,
    hca0=5.2,
    p_level0=25.0,
    p_hca0=6.0,
    p_hca_nc0=4.0,
    p_rest0=0.25,
    p_floor=1e-6,        # keeps P strictly positive definite
)

# game_id -> predictive sd of the margin, in points. Filled as the walk proceeds so
# the report can ask whether the filter's own uncertainty is informative.
PRED_SD: dict[int, float] = {}


def _possessions(tb: pd.DataFrame) -> pd.Series:
    """Per-row possession estimate, the same formula as `hoops.project`."""
    to = tb["total_turnovers"] if "total_turnovers" in tb else tb["turnovers"]
    return (tb["field_goals_attempted"].astype(float)
            - tb["offensive_rebounds"].astype(float)
            + to.astype(float)
            + 0.44 * tb["free_throws_attempted"].astype(float))


def _anchor(season: int) -> pd.Timestamp:
    """Monday on or before 1 July of `season - 1` - the filter's step grid origin.

    Anchoring on a Monday makes the 7-day steps coincide with the harness's own
    windows, so a step is never half-absorbed.
    """
    ts = pd.Timestamp(year=int(season) - 1, month=7, day=1)
    return ts - pd.Timedelta(days=int(ts.dayofweek))


class Model:
    """One sequential Kalman pass, carried forward across windows and seasons.

    The harness builds this once for a whole run and walks the clock forward, so
    `predict` only has to catch the filter up: every game in the table dated before
    `store.now` that has not been absorbed yet is filtered, step by step in date
    order, and then the window is projected off the posterior.
    """

    def __init__(self, **over):
        self.p = dict(PARAMS)
        self.p.update(over)
        self._reset()

    # ------------------------------------------------------------------ state
    def _reset(self) -> None:
        p = self.p
        self.idx: dict[int, int] = {}          # espn team id -> team slot
        self.x = np.array([float(p["level0"]), float(p["hca0"]), 0.0, 0.0])
        self.P = np.diag([float(p["p_level0"]), float(p["p_hca0"]),
                          float(p["p_hca_nc0"]), float(p["p_rest0"])])
        self.pace_sum = np.zeros(0)            # running sum of game pace, this season
        self.pace_cnt = np.zeros(0)
        self.pace_prior = np.zeros(0)          # last season's pace estimate
        self.lg_pace = 67.0
        self.lg_prior = 67.0
        self.lg_sum = 0.0
        self.lg_cnt = 0.0
        self.cur_season: int | None = None
        self.last_key: tuple[int, int] | None = None   # (season, step bucket)
        self.cursor = pd.Timestamp("1900-01-01")       # all games before this: absorbed
        self.seen: set[int] = set()
        self._poss: dict[int, float] = {}      # game_id -> game possessions

    @property
    def n_teams(self) -> int:
        return len(self.idx)

    def _slots(self, teams: np.ndarray) -> np.ndarray:
        """Team slots for `teams`, growing the state for any the filter has not met."""
        new = [int(t) for t in pd.unique(teams) if int(t) not in self.idx]
        if new:
            k = len(new)
            base = len(self.idx)
            for j, t in enumerate(new):
                self.idx[t] = base + j
            key = "new_team" if self.cur_season is None else "new_team_late"
            half = 0.5 * float(self.p[key])
            self.x = np.concatenate([self.x, np.full(2 * k, half)])
            m = len(self.P)
            P = np.zeros((m + 2 * k, m + 2 * k))
            P[:m, :m] = self.P
            np.fill_diagonal(P[m:, m:], float(self.p["p_new"]))
            self.P = P
            self.pace_sum = np.concatenate([self.pace_sum, np.zeros(k)])
            self.pace_cnt = np.concatenate([self.pace_cnt, np.zeros(k)])
            self.pace_prior = np.concatenate([self.pace_prior,
                                              np.full(k, self.lg_prior)])
        return np.array([self.idx[int(t)] for t in teams], dtype=np.int64)

    # ------------------------------------------------------- the Kalman steps
    def _q(self, steps: float) -> np.ndarray:
        """Diagonal process-noise vector for `steps` steps of random walk."""
        p = self.p
        q = np.full(len(self.x), float(p["q_team"]) * steps)
        q[LEVEL] = float(p["q_level"]) * steps
        q[HCA] = float(p["q_hca"]) * steps
        q[HCA_NC] = float(p["q_hca_nc"]) * steps
        q[REST] = float(p["q_rest"]) * steps
        return q

    def _drift(self, steps: float) -> None:
        """Predict step: the state is a random walk, so only `P` moves."""
        if steps <= 0:
            return
        self.P[np.diag_indices_from(self.P)] += self._q(steps)

    def _update(self, idx: np.ndarray, coef: np.ndarray,
                y: np.ndarray, R: np.ndarray) -> None:
        """Update step, in information form.

        `idx` and `coef` are the sparse design: row *k* says that observation *k*
        equals ``sum_j coef[k, j] * x[idx[k, j]]`` plus noise of variance ``R[k]``.
        Each row contributes one small outer-product block to `Lambda` and a
        handful of entries to `eta`, so the cost of absorbing games is linear in
        their number; the two dense inversions that convert between the covariance
        and information forms are the only part that scales with the state size,
        and they happen once per step rather than once per game.
        """
        n = len(self.x)
        lam = np.linalg.inv(self.P)
        eta = lam @ self.x

        clip = float(self.p["y_clip"])
        if clip > 0:
            pred = np.einsum("kj,kj->k", coef, self.x[idx])
            y = pred + np.clip(y - pred, -clip, clip)

        m = idx.shape[1]
        w = coef / R[:, None]
        rows = np.repeat(idx, m, axis=1).ravel()
        cols = np.tile(idx, (1, m)).ravel()
        vals = (w[:, :, None] * coef[:, None, :]).ravel()
        np.add.at(lam, (rows, cols), vals)
        np.add.at(eta, idx.ravel(), (w * y[:, None]).ravel())

        self.P = np.linalg.inv(lam)
        self.x = self.P @ eta
        d = np.diag_indices(n)
        self.P[d] = np.maximum(self.P[d], float(self.p["p_floor"]))

    # ----------------------------------------------------------- the design
    def _design(self, grp: pd.DataFrame, h: np.ndarray, a: np.ndarray,
                poss: np.ndarray):
        """Sparse design rows for one batch of games: two observations each.

        Columns are `level`, `hca`, the extra non-conference `hca`, the rest-day
        coefficient, the scoring team's offence and the conceding team's defence.
        """
        p = self.p
        n = len(h)
        hw = np.where(grp["neutral"].to_numpy(bool), 0.0, 0.5)
        nc = hw * (0.0 if not p["use_hca_nc"]
                   else (~grp["conf_game"].to_numpy(bool)).astype(float))
        cap = float(p["rest_cap"])
        rh = np.clip(np.nan_to_num(grp["rest_home"].to_numpy(float), nan=2.0) - 2.0,
                     -cap, cap) * float(p["use_rest"])
        ra = np.clip(np.nan_to_num(grp["rest_away"].to_numpy(float), nan=2.0) - 2.0,
                     -cap, cap) * float(p["use_rest"])

        idx = np.empty((2 * n, 6), dtype=np.int64)
        idx[:, LEVEL] = LEVEL
        idx[:, HCA] = HCA
        idx[:, HCA_NC] = HCA_NC
        idx[:, REST] = REST
        idx[:, 4] = np.r_[NGLOBAL + 2 * h, NGLOBAL + 2 * a]        # scorer's offence
        idx[:, 5] = np.r_[NGLOBAL + 2 * a + 1, NGLOBAL + 2 * h + 1]  # conceder's defence
        coef = np.empty((2 * n, 6))
        coef[:, LEVEL] = 1.0
        coef[:, HCA] = np.r_[hw, -hw]
        coef[:, HCA_NC] = np.r_[nc, -nc]
        coef[:, REST] = np.r_[rh, ra]
        coef[:, 4] = 1.0
        coef[:, 5] = -1.0
        R = p["r_base"] * (1.0 + p["r_poss"] * (REF_POSS / poss - 1.0))
        return idx, coef, np.r_[R, R]

    # ------------------------------------------------------- season transition
    def _season_transition(self, store, season: int) -> None:
        """Summer: shrink every state toward its roster-weighted carryover.

        `ret_min_share` scales how much of last season's efficiency survives;
        recruiting points shift what the rest of it is shrunk *toward*. In state
        terms this is a non-identity transition matrix `C` (diagonal, one weight
        per team) plus a large injection of process noise, so the first weeks of
        the new season move the state a long way.
        """
        p = self.p
        if self.cur_season is not None and self.n_teams:
            carry, prior, ret = self._carry_and_prior(store, season)
            c = np.ones(len(self.x))
            c[NGLOBAL::2] = carry
            c[NGLOBAL + 1::2] = carry
            tgt = np.zeros(len(self.x))
            cs = float(p["conf_shrink"])
            if cs > 0:
                # hierarchical prior: a team's conference is the best guess about
                # it once its own history is discounted, and conferences move far
                # more slowly than the teams inside them
                tgt = cs * self._conference_mean(store, season)
            tgt[NGLOBAL::2] += 0.5 * prior
            tgt[NGLOBAL + 1::2] += 0.5 * prior
            self.x = c * self.x + (1.0 - c) * tgt
            b = float(p["prev_blend"])
            if b > 0:
                ext = self._external_prior(store, season)   # NaN where unknown
                w = b * np.isfinite(ext)
                self.x = np.where(w > 0, (1.0 - w) * self.x + w * np.nan_to_num(ext),
                                  self.x)
            self.P = self.P * np.outer(c, c)
            # roster turnover enters twice: it lowers how much of last season's
            # state is carried, and it raises how much new variance is injected,
            # so the filter re-learns a gutted roster faster than a returning one
            qs = float(p["q_season"]) * np.clip(
                1.0 + float(p["q_season_ret"]) * (float(p["ret_default"]) - ret),
                0.2, 4.0)
            q = np.empty(len(self.x))
            q[NGLOBAL::2] = qs
            q[NGLOBAL + 1::2] = qs
            for i, key in ((LEVEL, "p_level0"), (HCA, "p_hca0"),
                           (HCA_NC, "p_hca_nc0"), (REST, "p_rest0")):
                q[i] = max(float(p[key]) - self.P[i, i], 0.0)
            self.P[np.diag_indices(len(self.x))] += q
            # pace: last season's estimate becomes the new prior, partly regressed
            if self.lg_cnt > 0:
                self.lg_prior = self.lg_sum / self.lg_cnt
            prev = np.where(self.pace_cnt > 0,
                            (self.pace_sum + p["pace_prior_k"] * self.pace_prior)
                            / (self.pace_cnt + p["pace_prior_k"]),
                            self.pace_prior)
            self.pace_prior = (self.lg_prior
                               + float(p["pace_carry"]) * (prev - self.lg_prior))
        else:
            self.pace_prior = np.full(self.n_teams, self.lg_prior)
        self.pace_sum = np.zeros(self.n_teams)
        self.pace_cnt = np.zeros(self.n_teams)
        self.lg_sum = 0.0
        self.lg_cnt = 0.0
        self.lg_pace = self.lg_prior
        self.cur_season = int(season)

    def _carry_and_prior(self, store, season: int):
        """Per-team (carry weight, net per-100 preseason prior, returning share)."""
        p = self.p
        n = self.n_teams
        ret = np.full(n, float(p["ret_default"]))
        prior = np.zeros(n)
        try:
            pre = store.preseason(season)
        except Exception:
            pre = None
        if pre is not None and len(pre):
            pre = pre.dropna(subset=["espn_team_id"]).copy()
            pre["espn_team_id"] = pre["espn_team_id"].astype("int64")
            slot = pre["espn_team_id"].map(self.idx)
            keep = slot.notna()
            pre, slot = pre[keep], slot[keep].astype(int).to_numpy()

            r = pre["ret_min_share"].to_numpy(float)
            ret[slot] = np.where(np.isfinite(r), np.clip(r, 0.0, 1.0),
                                 float(p["ret_default"]))

            rec = pre["recruit_points"].to_numpy(float)
            rec = np.log1p(np.where(rec > 0, rec, np.nan))
            ok = np.isfinite(rec)
            if ok.sum() >= 20:
                # a team absent from the On3 table signed nobody ranked: impute
                # low, not null
                rec = np.where(ok, rec, np.nanpercentile(rec[ok], 10.0))
                sd = rec.std() or 1.0
                prior[slot] += float(p["rec_beta"]) * (rec - rec.mean()) / sd
            ap = pre["ap_preseason"].to_numpy(float)
            if p["ap_beta"] and np.isfinite(ap).any():
                prior[slot] += float(p["ap_beta"]) * np.where(
                    np.isfinite(ap), (26.0 - ap) / 25.0, 0.0)
        carry = np.clip(float(p["carry0"]) + float(p["carry1"]) * ret, 0.0, 0.95)
        return carry, prior, ret

    def _conference_mean(self, store, season: int) -> np.ndarray:
        """Each team's conference mean of the current state, on the state vector.

        The conference labels come from the previous season's Torvik team table
        (an end-of-season file for a *previous* season, so allowed); teams whose
        conference is unknown get the league mean, which is zero by construction.
        """
        out = np.zeros(len(self.x))
        try:
            tv = store.torvik_prev(season - 1)
        except Exception:
            return out
        if not len(tv) or "conf" not in tv.columns:
            return out
        tv = tv.dropna(subset=["espn_team_id", "conf"])
        slot = tv["espn_team_id"].astype("int64").map(self.idx)
        keep = slot.notna()
        slot = slot[keep].astype(int).to_numpy()
        conf = tv.loc[keep, "conf"].astype(str).to_numpy()
        df = pd.DataFrame({"conf": conf,
                           "o": self.x[NGLOBAL + 2 * slot],
                           "d": self.x[NGLOBAL + 2 * slot + 1]})
        mu = df.groupby("conf")[["o", "d"]].transform("mean")
        out[NGLOBAL + 2 * slot] = mu["o"].to_numpy()
        out[NGLOBAL + 2 * slot + 1] = mu["d"].to_numpy()
        return out

    def _external_prior(self, store, season: int) -> np.ndarray:
        """Last season's Torvik adjusted efficiencies, laid out on the state vector.

        An optional anchor for the season transition (`prev_blend`), used to
        measure how much of the November gap is the filter's own preseason prior
        being worse than a published one. NaN for anything not covered.
        """
        out = np.full(len(self.x), np.nan)
        try:
            tv = store.torvik_prev(season - 1)
        except Exception:
            return out
        if not len(tv) or "adjoe" not in tv.columns:
            return out
        tv = tv.dropna(subset=["espn_team_id", "adjoe", "adjde"])
        slot = tv["espn_team_id"].astype("int64").map(self.idx)
        keep = slot.notna()
        tv, slot = tv[keep], slot[keep].astype(int).to_numpy()
        o = tv["adjoe"].to_numpy(float)
        d = tv["adjde"].to_numpy(float)
        out[NGLOBAL + 2 * slot] = o - o.mean()
        out[NGLOBAL + 2 * slot + 1] = d.mean() - d
        return out

    # ------------------------------------------------------------ possessions
    def _load_poss(self, store, seasons) -> None:
        """Cache game possessions for the finished games of `seasons`.

        Only rows with `game_date < store.now` are ever read, so an in-progress
        season simply grows as the clock advances. `Store` caches the parquet read
        per (season, columns), so this costs one date filter per window.
        """
        want = sorted({int(s) for s in seasons})
        if not want:
            return
        tb = store.team_box_before(store.now, seasons=want, columns=list(BOX_COLS))
        if not len(tb):
            return
        gp = _possessions(tb).groupby(tb["game_id"].to_numpy()).mean()
        self._poss.update({int(k): float(v) for k, v in gp.items()
                           if np.isfinite(v) and v > 20.0})

    # ----------------------------------------------------------- the one pass
    def _absorb(self, store) -> None:
        """Filter every finished game dated before the window start, in date order."""
        past = store.games_before(store.now)
        past = past[(past["season"] >= WARMUP_SEASON) & (past["date"] >= self.cursor)]
        if len(self.seen):
            past = past[~past["game_id"].isin(self.seen)]
        self.cursor = pd.Timestamp(store.now)
        self.seen = set()
        if past.empty:
            return
        self._load_poss(store, sorted(set(past["season"].astype(int))))

        step = int(self.p["step_days"])
        seas = past["season"].to_numpy("int64")
        lo, hi = int(seas.min()), int(seas.max())
        lut = np.array([_anchor(s).to_datetime64().astype("datetime64[D]").astype("int64")
                        for s in range(lo, hi + 1)], dtype="int64")
        days = past["date"].to_numpy("datetime64[D]").astype("int64")
        bucket = (days - lut[seas - lo]) // step
        order = np.lexsort((past["game_id"].to_numpy("int64"), bucket, seas))
        past = past.iloc[order]
        seas, bucket = seas[order], bucket[order]

        key = seas * 100000 + bucket
        cuts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        bounds = np.r_[cuts, len(past)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            self._absorb_step(store, past.iloc[a:b], (int(seas[a]), int(bucket[a])))

    def _absorb_step(self, store, grp: pd.DataFrame, key: tuple[int, int]) -> None:
        """Absorb one step's games, having first moved the clock to that step."""
        season, bucket = key
        if season != self.cur_season:
            self._season_transition(store, season)
        elif self.last_key is not None:
            gap = bucket - self.last_key[1] - 1
            if gap > 0:
                self._drift(float(min(gap, 4)))
        self.last_key = key
        self.seen.update(int(g) for g in grp["game_id"])

        h = self._slots(grp["home_id"].to_numpy("int64"))
        a = self._slots(grp["away_id"].to_numpy("int64"))
        gid = grp["game_id"].to_numpy("int64")
        poss = np.array([self._poss.get(int(g), np.nan) for g in gid])
        fallback = self._poss_pred(h, a)
        poss = np.where(np.isfinite(poss), poss, fallback)
        poss = np.clip(poss, 45.0, 100.0)

        # ---- pace filter --------------------------------------------------
        np.add.at(self.pace_sum, h, poss)
        np.add.at(self.pace_cnt, h, 1.0)
        np.add.at(self.pace_sum, a, poss)
        np.add.at(self.pace_cnt, a, 1.0)
        self.lg_sum += float(poss.sum())
        self.lg_cnt += float(len(poss))
        self.lg_pace = ((self.lg_sum + self.p["lg_pace_k"] * self.lg_prior)
                        / (self.lg_cnt + self.p["lg_pace_k"]))

        # ---- efficiency filter ---------------------------------------------
        idx, coef, R = self._design(grp, h, a, poss)
        yh = 100.0 * grp["home_score"].to_numpy(float) / poss
        ya = 100.0 * grp["away_score"].to_numpy(float) / poss
        self._update(idx, coef, np.r_[yh, ya], R)
        self._drift(1.0)

    # --------------------------------------------------------------- pace/poss
    def _poss_pred(self, h: np.ndarray, a: np.ndarray) -> np.ndarray:
        k = self.p["pace_prior_k"]
        pace = (self.pace_sum + k * self.pace_prior) / (self.pace_cnt + k)
        lg = self.lg_pace if self.lg_pace > 20 else 67.0
        return np.clip(pace[h] * pace[a] / lg, 50.0, 90.0)

    # ----------------------------------------------------------------- predict
    def predict(self, store, games: pd.DataFrame) -> pd.DataFrame:
        self._absorb(store)
        season = int(games["season"].iloc[0])
        if season != self.cur_season:
            # the opening window of a season: every finished game still belongs to
            # the previous one, so the summer transition has not fired yet
            self._season_transition(store, season)

        h = self._slots(games["home_id"].to_numpy("int64"))
        a = self._slots(games["away_id"].to_numpy("int64"))
        n = len(h)
        poss = self._poss_pred(h, a)
        scale = poss / 100.0

        idx, coef, R = self._design(games, h, a, poss)
        eff = np.einsum("kj,kj->k", coef, self.x[idx])
        eff_h, eff_a = eff[:n], eff[n:]

        # Predictive sd of the margin: the state's own covariance, propagated
        # through the home-minus-away contrast of the two design rows, plus the
        # two games' worth of observation noise. This is the number published in
        # PRED_SD, and the only thing a ridge cannot hand back.
        cols = np.concatenate([idx[:n], idx[n:]], axis=1)             # (n, 12)
        w = np.concatenate([coef[:n], -coef[n:]], axis=1)
        sub = self.P[cols[:, :, None], cols[:, None, :]]
        var = np.einsum("ij,ijk,ik->i", w, sub, w)
        sd = np.sqrt(np.maximum(var + R[:n] + R[n:], 0.0)) * scale
        gid = games["game_id"].to_numpy("int64")
        PRED_SD.update(dict(zip(gid.tolist(), sd.tolist())))

        return pd.DataFrame({"game_id": gid,
                             "pred_home": eff_h * scale,
                             "pred_away": eff_a * scale})
