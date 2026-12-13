"""Linear algebra for the box-impact rating lane (`hoops.exp.players_box`).

Three pieces, all pure functions / small classes over numpy frames so they can be
tested on synthetic data without touching the lake:

1. **`per100_ridge`** - team offence / defence effects in *points per 100
   possessions*, from game scores, with optional per-team prior means and a
   possession weight. The whole lane works per-possession rather than per-game,
   which is the one structural change from the `players` lane (its report lists
   "no pace model" as negative 3).
2. **`BoxMap`** - a possession-weighted, standardised two-target ridge mapping a
   **per-100 box profile** onto a team's adjusted offence and defence. It is
   fitted at team-season level and then applied one player at a time, which is
   legitimate because a team's per-100 profile is exactly the
   possession-weighted mean of its players' per-100 profiles
   (`tests/test_exp_pbox.py::test_team_profile_is_the_possession_weighted_mean`).
   The design optionally splits the coefficients into **role blocks** (by minutes
   per game), which keeps that aggregation identity exact while letting a bench
   big and a 35-minute guard be valued by different coefficients.
3. **`water_fill`** - a vectorised equivalent of `hoops.project.allocate_minutes`
   for the hot path; a test pins the two against each other.

Units and signs, fixed once here and used everywhere in the lane:

* `off[t]`  - points per 100 possessions **scored** above the league average
  (positive = good offence);
* `dfn[t]`  - points per 100 possessions **allowed below** the league average
  (positive = good defence);
* a team's expected scoring is `level + hca/2 + off_home - dfn_away`;
* a player's `o_impact` / `d_impact` are on the **BPM scale**: points per 100
  above league average contributed by one of the five slots on the floor, so

      team off above league = sum_i (minutes_i / 40) * o_impact_i

  and a roster of five `+2.0` players is a `+10` offence. League average is 0 by
  construction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

TEAM_MINUTES = 200.0
MAX_MINUTES = 40.0

#: the counting stats the box profile is built from. `pts` is deliberately absent:
#: it is 2*fg2m + 3*fg3m + ftm, so including it only splits those coefficients and
#: makes them unreadable. Scoring efficiency is encoded as makes against attempts,
#: which is how every statistical plus-minus since Rosenbaum (2004) has done it.
RATE_STATS = ("fg2m", "fg2a", "fg3m", "fg3a", "ftm", "fta",
              "oreb", "dreb", "ast", "stl", "blk", "tov", "pf")
#: role and context columns appended to the per-100 rates
CTX_COLS = ("mpg", "start", "sos_o", "sos_d", "pace")
PROFILE_COLS = RATE_STATS + CTX_COLS

#: every non-D1 opponent collapses onto one shared pseudo-team, as in the
#: `players` lane; its own offence/defence are estimated by the ridge from the
#: several hundred guarantee games a season.
NOND1_ID = -99


# --------------------------------------------------------------- the score ridge


class TeamFit:
    """Per-100 team effects: `off`, `dfn`, `hca`, `level`, `games`."""

    __slots__ = ("off", "dfn", "hca", "level", "games")

    def __init__(self, off, dfn, hca, level, games):
        self.off, self.dfn = off, dfn
        self.hca, self.level, self.games = hca, level, games

    def net(self) -> dict[int, float]:
        return {t: self.off.get(t, 0.0) + self.dfn.get(t, 0.0) for t in self.off}


def per100_ridge(g: pd.DataFrame, lam: float = 8.0,
                 prior_o: dict | None = None, prior_d: dict | None = None,
                 level: float | None = None, hca0: float | None = None,
                 hca_w: float = 0.0) -> TeamFit:
    """Ridge of per-100 team scoring on (offence of the scorer - defence of the
    opponent) plus a home edge.

        home_p100 = L + hca/2 * (not neutral) + off_home - dfn_away
        away_p100 = L - hca/2 * (not neutral) + off_away - dfn_home

    `g` needs `home_id, away_id, home_p100, away_p100, neutral` and optionally
    `w` (the game's possessions / 100, so a 75-possession game counts more than a
    60-possession one). `prior_o` / `prior_d` give a team a non-zero prior mean,
    and `lam` then penalises its *deviation from that prior*.
    """
    if g is None or not len(g):
        return TeamFit({}, {}, 3.0 if hca0 is None else float(hca0),
                       100.0 if level is None else float(level), {})
    h = g["home_id"].to_numpy(np.int64)
    a = g["away_id"].to_numpy(np.int64)
    hs = g["home_p100"].to_numpy(float)
    as_ = g["away_p100"].to_numpy(float)
    nonneu = 1.0 - g["neutral"].to_numpy(float)
    w = g["w"].to_numpy(float) if "w" in g.columns else np.ones(len(g))

    teams = np.unique(np.concatenate([h, a]))
    pos = pd.Series(np.arange(len(teams)), index=teams)
    hi = pos.reindex(h).to_numpy()
    ai = pos.reindex(a).to_numpy()
    n = len(teams)

    L = float(np.average(np.concatenate([hs, as_]), weights=np.tile(w, 2))) \
        if level is None else float(level)
    po = np.zeros(n) if not prior_o else \
        pd.Series(prior_o, dtype=float).reindex(teams).fillna(0.0).to_numpy()
    pdf = np.zeros(n) if not prior_d else \
        pd.Series(prior_d, dtype=float).reindex(teams).fillna(0.0).to_numpy()

    m = len(g)
    y = np.concatenate([hs - L - po[hi] + pdf[ai], as_ - L - po[ai] + pdf[hi]])
    rows = np.concatenate([np.arange(m)] * 3 + [m + np.arange(m)] * 3)
    cols = np.concatenate([np.zeros(m, int), 1 + hi, 1 + n + ai,
                           np.zeros(m, int), 1 + ai, 1 + n + hi])
    vals = np.concatenate([0.5 * nonneu, np.ones(m), -np.ones(m),
                           -0.5 * nonneu, np.ones(m), -np.ones(m)])
    X = sparse.csr_matrix((vals, (rows, cols)), shape=(2 * m, 1 + 2 * n))

    w2 = np.tile(w, 2)
    XtX = np.asarray((X.T @ sparse.diags(w2) @ X).todense())
    Xty = X.T @ (w2 * y)
    idx = np.arange(1, 1 + 2 * n)
    XtX[idx, idx] += lam
    if hca_w > 0 and hca0 is not None:
        XtX[0, 0] += hca_w
        Xty[0] += hca_w * float(hca0)
    try:
        theta = np.linalg.solve(XtX, Xty)
    except np.linalg.LinAlgError:
        theta = np.linalg.lstsq(XtX, Xty, rcond=None)[0]

    off = dict(zip(teams.tolist(), (po + theta[1:1 + n]).tolist()))
    dfn = dict(zip(teams.tolist(), (pdf + theta[1 + n:1 + 2 * n]).tolist()))
    cnt = pd.Series(np.concatenate([h, a])).value_counts()
    return TeamFit(off, dfn, float(theta[0]), L,
                   {int(k): int(v) for k, v in cnt.items()})


# ------------------------------------------------------------------- the box map


def role_of(mpg, n_blocks: int, cuts=(14.0, 26.0)) -> np.ndarray:
    """Role bucket per player: 0 = bench, 1 = rotation, 2 = heavy minutes."""
    mpg = np.asarray(mpg, float)
    if n_blocks <= 1:
        return np.zeros(len(mpg), dtype=np.int64)
    edges = np.asarray(cuts[:n_blocks - 1], float)
    return np.searchsorted(edges, np.nan_to_num(mpg, nan=0.0), side="right")


class BoxMap:
    """Possession-weighted two-target ridge: per-100 box profile -> (off, dfn).

    Fitted on **team-seasons** and applied to **players**. The design is built
    from standardised player profiles aggregated with possession weights, so with
    `n_blocks = 1` a team's row is literally its own standardised profile and the
    fit is an ordinary ridge; with `n_blocks > 1` the coefficients split by role
    bucket and the aggregation identity still holds exactly, because the team row
    is the concatenation of the per-bucket weighted sums.
    """

    def __init__(self, feats=PROFILE_COLS, n_blocks: int = 1, alpha: float = 12.0):
        self.feats = list(feats)
        self.n_blocks = int(n_blocks)
        self.alpha = float(alpha)
        self.ok = False
        self.base = (0.0, 0.0)

    # --- design -------------------------------------------------------------

    def _z(self, X: pd.DataFrame) -> np.ndarray:
        A = X.reindex(columns=self.feats).to_numpy(float)
        A = np.where(np.isfinite(A), A, self.mu[None, :])
        return (A - self.mu) / self.sd

    def team_design(self, X: pd.DataFrame, w, role, group) -> tuple[np.ndarray, np.ndarray]:
        """Aggregate standardised player rows into one row per `group`.

        Returns `(design, groups)`; `design` has `n_blocks * (1 + n_feats)`
        columns: per bucket, the bucket's total weight then its weighted sum of
        standardised features.
        """
        Z = self._z(X)
        w = np.asarray(w, float)
        role = np.asarray(role, np.int64)
        groups, gi = np.unique(np.asarray(group), return_inverse=True)
        f = len(self.feats)
        out = np.zeros((len(groups), self.n_blocks * (1 + f)))
        for k in range(self.n_blocks):
            m = role == k
            if not m.any():
                continue
            np.add.at(out[:, k * (1 + f)], gi[m], w[m])
            np.add.at(out[:, k * (1 + f) + 1: (k + 1) * (1 + f)], gi[m],
                      w[m, None] * Z[m])
        return out, groups

    # --- fit / predict ------------------------------------------------------

    def fit(self, X: pd.DataFrame, w, role, group, yo, yd, weight=None,
            min_rows: int = 30) -> "BoxMap":
        A = X.reindex(columns=self.feats).to_numpy(float)
        w = np.asarray(w, float)
        good = np.isfinite(A).all(1) & np.isfinite(w) & (w > 0)
        if good.sum() < min_rows:
            return self
        self.mu = np.average(A[good], axis=0, weights=w[good])
        self.sd = np.sqrt(np.average((A[good] - self.mu) ** 2, axis=0,
                                     weights=w[good])) + 1e-9
        X = X.loc[good] if isinstance(X, pd.DataFrame) else X[good]
        D, groups = self.team_design(X, w[good], np.asarray(role)[good],
                                     np.asarray(group)[good])
        yo = pd.Series(yo).reindex(groups).to_numpy(float)
        yd = pd.Series(yd).reindex(groups).to_numpy(float)
        sw = np.ones(len(groups)) if weight is None else \
            pd.Series(weight).reindex(groups).to_numpy(float)
        keep = np.isfinite(yo) & np.isfinite(yd) & np.isfinite(sw) & (sw > 0) \
            & np.isfinite(D).all(1)
        if keep.sum() < min_rows:
            return self
        D, yo, yd, sw = D[keep], yo[keep], yd[keep], sw[keep]
        self.base = (float(np.average(yo, weights=sw)),
                     float(np.average(yd, weights=sw)))

        f = len(self.feats)
        pen = np.ones(D.shape[1]) * self.alpha
        pen[[k * (1 + f) for k in range(self.n_blocks)]] = 0.0   # free intercepts
        G = (D * sw[:, None]).T @ D + np.diag(pen)
        self.theta_o = np.linalg.solve(G, (D * sw[:, None]).T @ yo)
        self.theta_d = np.linalg.solve(G, (D * sw[:, None]).T @ yd)

        def _r2(y, th):
            p = D @ th
            ss = np.average((y - p) ** 2, weights=sw)
            return 1.0 - ss / np.average((y - np.average(y, weights=sw)) ** 2, weights=sw)

        self.r2 = (float(_r2(yo, self.theta_o)), float(_r2(yd, self.theta_d)))
        self.n = int(keep.sum())
        self.ok = True
        return self

    def player_values(self, X: pd.DataFrame, role) -> tuple[np.ndarray, np.ndarray]:
        """`(off, dfn)` in **team** per-100 units - "the rating a team of five of
        him would have". Divide by 5 for the BPM scale."""
        if not len(X):
            return np.zeros(0), np.zeros(0)
        if not self.ok:
            return np.full(len(X), self.base[0]), np.full(len(X), self.base[1])
        Z = self._z(X)
        role = np.asarray(role, np.int64)
        f = len(self.feats)
        o = np.empty(len(Z))
        d = np.empty(len(Z))
        for k in range(self.n_blocks):
            m = role == k
            if not m.any():
                continue
            b = slice(k * (1 + f), (k + 1) * (1 + f))
            to, td = self.theta_o[b], self.theta_d[b]
            o[m] = to[0] + Z[m] @ to[1:]
            d[m] = td[0] + Z[m] @ td[1:]
        return o, d

    def coefs(self) -> pd.DataFrame:
        """Standardised coefficients, one row per feature per role block."""
        if not self.ok:
            return pd.DataFrame()
        f = len(self.feats)
        rows = []
        for k in range(self.n_blocks):
            b = slice(k * (1 + f) + 1, (k + 1) * (1 + f))
            rows.append(pd.DataFrame({"block": k, "feat": self.feats,
                                      "off": self.theta_o[b],
                                      "dfn": self.theta_d[b]}))
        return pd.concat(rows, ignore_index=True)


# --------------------------------------------------------------------- minutes


def water_fill(share: np.ndarray, out: np.ndarray | None = None,
               total: float = TEAM_MINUTES, cap: float = MAX_MINUTES) -> np.ndarray:
    """Scale `share` to `total` minutes among the players not in `out`, capping
    anyone at `cap` and spilling the excess onto the rest.

    Vectorised equivalent of `hoops.project.allocate_minutes` with no locked
    players; `tests/test_exp_pbox.py::test_water_fill_matches_allocate_minutes`
    pins them against each other.
    """
    s = np.array(share, dtype=float, copy=True)
    s[~np.isfinite(s)] = 0.0
    s[s < 0] = 0.0
    if out is not None:
        s[np.asarray(out, bool)] = 0.0
    res = np.zeros_like(s)
    free = s > 0
    left = float(total)
    while free.any() and left > 1e-9:
        tot = s[free].sum()
        if tot <= 0:
            break
        prop = s[free] / tot * left
        hit = prop >= cap - 1e-9
        if not hit.any():
            res[free] = prop
            break
        idx = np.nonzero(free)[0][hit]
        res[idx] = cap
        left -= cap * len(idx)
        free[idx] = False
    return res


# ------------------------------------------------------------------ small utils


def shrink_rates(tot: np.ndarray, denom: np.ndarray, lg: np.ndarray,
                 pseudo: float) -> np.ndarray:
    """Per-100 rates with `pseudo` possessions of league-average production added.

    `tot` is (n, k) accumulated counts, `denom` (n,) accumulated possessions,
    `lg` (k,) the league per-100 rates.
    """
    d = np.asarray(denom, float)[:, None]
    return 100.0 * (tot + pseudo * np.asarray(lg, float)[None, :] / 100.0) / (d + pseudo)


def week_of_season(dates, first) -> np.ndarray:
    """Week index of each date counted from the season's first game, capped at 10."""
    d = (pd.to_datetime(pd.Series(np.asarray(dates))).dt.normalize()
         - pd.Timestamp(first)).dt.days
    return np.clip((d // 7).fillna(0).to_numpy(int), 0, 10)
