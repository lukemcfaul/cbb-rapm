"""Linear algebra and plumbing for the hierarchical Bayesian scoring model.

Everything here is deliberately free of `Store` and of the harness: pure arrays in,
pure arrays out, so it can be unit-tested on three hand-made games.

The model, in one place
----------------------
For a game `g` played at `p_g` possessions (box-score estimate, both teams share a
possession count in basketball), the two offensive efficiencies

    y_h = 100 * home_score / p_g        y_a = 100 * away_score / p_g

are modelled as

    y_h = mu + h*H_g + att_h - def_a + e_h
    y_a = mu - h*H_g + att_a - def_h + e_a
    (e_h, e_a) ~ N(0, sigma^2 [[1, rho], [rho, 1]])

`H_g` is 1 at a hosted game and 0 at a neutral site, so `2h` is the full home-court
edge in points per 100 possessions. Possessions get their own additive model

    p_g = pi + pace_h + pace_a + e_p

with the same hierarchy. Scores come back as `p_hat * y_hat / 100`.

Hierarchy / priors
------------------
    att_i ~ N(prior_att_i + ca_{c(i)}, tau_a^2)      ca_c ~ N(0, nu_a^2)

i.e. each team is shrunk toward a *preseason* prior mean, and a conference-level
offset `ca_c` lets a whole conference move together when its members are
collectively beating (or missing) their priors. `prior_att_i` is built by
`transition.py`-style regression from the previous season's fitted rating and
`Store.preseason`. Same shape for defence and pace.

Because the likelihood is normal and the priors are normal, the MAP is the
solution of one sparse normal system - a structured ridge - not an iterative
optimisation. With `k = sigma^2 / tau^2` the prior precision in units of
*pseudo-games*, the system is

    (X' Omega X + K) theta = X' Omega y + K theta_prior

and `Omega` is block-diagonal with one 2x2 block `w_g * R^-1` per game. Writing the
home rows as `X1` and the away rows as `X2`,

    X' Omega X = a(X1'X1 + X2'X2) + b(X1'X2 + X2'X1)

with `a = w/(1-rho^2)` and `b = -rho*w/(1-rho^2)`. Note what a positive `rho` does:
it is equivalent to down-weighting the *sum* channel (total points, precision
1/(1+rho)) relative to the *difference* channel (margin, precision 1/(1-rho)).
Shared game flow makes rho positive, so GLS automatically leans on margin
information - which is exactly what the scorer rewards.

One Cholesky of an ~900x900 matrix per weekly refit; no warm start needed because
there is no iteration to warm-start.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

# ESPN team-box columns needed for possessions and the three-point luck adjustment.
POSS_COLS = ("game_id", "game_date", "team_home_away",
             "field_goals_attempted", "offensive_rebounds",
             "total_turnovers", "free_throws_attempted",
             "three_point_field_goals_made", "three_point_field_goals_attempted",
             "free_throws_made")

BOX_COLS = ("poss", "fg3m_home", "fg3a_home", "fg3m_away", "fg3a_away",
            "ftm_home", "fta_home", "ftm_away", "fta_away")


def game_box(tb: pd.DataFrame) -> pd.DataFrame:
    """One row per game_id: possessions plus each side's three-point volume.

    Possessions are the classic `FGA - OREB + TO + 0.475*FTA`, averaged over the two
    team rows - both teams have the same number of possessions up to the
    end-of-period rounding the formula cannot see.
    """
    cols = list(BOX_COLS)
    if tb is None or not len(tb):
        return pd.DataFrame(columns=cols, index=pd.Index([], name="game_id", dtype="int64"))
    t = tb[tb["team_home_away"].isin(("home", "away"))].copy()
    t["game_id"] = t["game_id"].astype("int64")
    t["poss"] = (t["field_goals_attempted"].astype("float64")
                 - t["offensive_rebounds"].astype("float64")
                 + t["total_turnovers"].astype("float64")
                 + 0.475 * t["free_throws_attempted"].astype("float64"))
    t["fg3m"] = t["three_point_field_goals_made"].astype("float64")
    t["fg3a"] = t["three_point_field_goals_attempted"].astype("float64")
    t["ftm"] = t["free_throws_made"].astype("float64")
    t["fta"] = t["free_throws_attempted"].astype("float64")
    poss = t.groupby("game_id")["poss"].mean()
    wide = t.pivot_table(index="game_id", columns="team_home_away",
                         values=["fg3m", "fg3a", "ftm", "fta"], aggfunc="mean")
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    out = wide.reindex(columns=[c for c in cols if c != "poss"])
    out.insert(0, "poss", poss)
    return out


# ------------------------------------------------------------------ efficiency

def _as2d(v, n: int) -> np.ndarray:
    """`(n, k)` float view of a covariate block; `None` or 1-D both allowed."""
    if v is None:
        return np.zeros((n, 0))
    a = np.asarray(v, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    return a.reshape(n, a.shape[1] if a.ndim > 1 else 1)


def _eff_design(hi: np.ndarray, ai: np.ndarray, hx: np.ndarray,
                z1: np.ndarray, z2: np.ndarray, n_team: int, n_conf: int):
    """Sparse home-row and away-row design matrices.

    Layout: `[mu, hx(k1), z(k2), att(n_team), def(n_team), ca(n_conf), cd(n_conf)]`.

    * `hx` are **antisymmetric** covariates - `+hx` on the home row, `-hx` on the
      away row - so their coefficients are *half* a home-court edge. One column of
      1-at-a-hosted-game is the classic HCA; splitting it by `conf_game` gives
      separate non-conference and conference home edges.
    * `z1` / `z2` are **own-team** covariates with a shared coefficient (rest days,
      say): the home row sees `z1`, the away row sees `z2`, so the margin picks up
      the difference.
    """
    n = len(hi)
    k1, k2 = hx.shape[1], z1.shape[1]
    off = 1 + k1 + k2
    p = off + 2 * n_team + 2 * n_conf
    att, dfn = off, off + n_team
    if n == 0:
        z = sparse.csr_matrix((0, p))
        return z, z, p, k1, k2
    nnz = 3 + k1 + k2
    rows = np.repeat(np.arange(n), nnz)
    zc = np.zeros(n, dtype=np.int64)
    one = np.ones(n)
    base = [zc] + [zc + 1 + j for j in range(k1)] + [zc + 1 + k1 + j for j in range(k2)]
    c1 = np.stack(base + [att + hi, dfn + ai], axis=1).ravel()
    c2 = np.stack(base + [att + ai, dfn + hi], axis=1).ravel()
    v1 = np.stack([one] + [hx[:, j] for j in range(k1)]
                  + [z1[:, j] for j in range(k2)] + [one, -one], axis=1).ravel()
    v2 = np.stack([one] + [-hx[:, j] for j in range(k1)]
                  + [z2[:, j] for j in range(k2)] + [one, -one], axis=1).ravel()
    x1 = sparse.csr_matrix((v1, (rows, c1)), shape=(n, p))
    x2 = sparse.csr_matrix((v2, (rows, c2)), shape=(n, p))
    return x1, x2, p, k1, k2


def _hier_prior(a: np.ndarray, b: np.ndarray, base: int, cbase: int, n_team: int,
                cidx: np.ndarray, k_team: float, k_conf: float,
                prior: np.ndarray) -> None:
    """Add  k_team * sum_i (theta_i - conf_{c(i)} - prior_i)^2  +  k_conf * sum_c conf_c^2."""
    ti = base + np.arange(n_team)
    ci = cbase + cidx
    np.add.at(a, (ti, ti), k_team)
    np.add.at(a, (ci, ci), k_team)
    np.add.at(a, (ti, ci), -k_team)
    np.add.at(a, (ci, ti), -k_team)
    np.add.at(b, ti, k_team * prior)
    np.add.at(b, ci, -k_team * prior)
    nc = int(cidx.max()) + 1 if len(cidx) else 0
    cc = cbase + np.arange(nc)
    np.add.at(a, (cc, cc), k_conf)


def solve_eff(hi, ai, hx, y1, y2, w, *, n_team: int, cidx: np.ndarray, n_conf: int,
              prior_att: np.ndarray, prior_def: np.ndarray, rho: float,
              k_att: float, k_def: float, k_ca: float, k_cd: float,
              mu0: float, h0, k_mu: float, k_h: float,
              z1=None, z2=None, k_z: float = 10.0, z0=0.0,
              want_cov: bool = False) -> dict:
    """MAP fit of the efficiency model. Returns centred att/def plus mu and h.

    `hx` is `(n, k1)` antisymmetric home-court covariates, `h0` the matching vector
    of prior means. `z1`/`z2` are `(n, k2)` own-team covariates sharing one
    coefficient each, shrunk toward zero with precision `k_z`.

    `want_cov` additionally returns the Laplace posterior covariance of the
    parameters *in units of sigma^2* (multiply by the fitted sigma^2 to use it).
    """
    hi = np.asarray(hi, dtype=np.int64)
    ai = np.asarray(ai, dtype=np.int64)
    y1 = np.asarray(y1, dtype=float)
    y2 = np.asarray(y2, dtype=float)
    w = np.asarray(w, dtype=float)
    n = len(hi)
    hx = _as2d(hx, n)
    z1, z2 = _as2d(z1, n), _as2d(z2, n)
    h0 = np.atleast_1d(np.asarray(h0, dtype=float))

    x1, x2, p, k1, k2 = _eff_design(hi, ai, hx, z1, z2, n_team, n_conf)
    off = 1 + k1 + k2
    if n:
        d = 1.0 / (1.0 - rho * rho)
        wa, wb = w * d, -rho * w * d
        wam, wbm = sparse.diags(wa), sparse.diags(wb)
        a = (x1.T @ wam @ x1 + x2.T @ wam @ x2
             + x1.T @ wbm @ x2 + x2.T @ wbm @ x1).toarray()
        b = (x1.T @ (wa * y1 + wb * y2)) + (x2.T @ (wa * y2 + wb * y1))
    else:
        a, b = np.zeros((p, p)), np.zeros(p)

    _hier_prior(a, b, off, off + 2 * n_team, n_team, cidx, k_att, k_ca, prior_att)
    _hier_prior(a, b, off + n_team, off + 2 * n_team + n_conf, n_team, cidx,
                k_def, k_cd, prior_def)
    a[0, 0] += k_mu
    b[0] += k_mu * mu0
    for j in range(k1):
        a[1 + j, 1 + j] += k_h
        b[1 + j] += k_h * (h0[j] if j < len(h0) else h0[-1])
    z0 = np.atleast_1d(np.asarray(z0, dtype=float))
    for j in range(k2):
        a[1 + k1 + j, 1 + k1 + j] += k_z
        b[1 + k1 + j] += k_z * (z0[j] if j < len(z0) else z0[-1])

    a[np.diag_indices_from(a)] += 1e-8
    fac = cho_factor(a, lower=True)
    th = cho_solve(fac, b)

    mu = float(th[0])
    h = th[1:1 + k1].copy()
    att = th[off:off + n_team].copy()
    dfn = th[off + n_team:off + 2 * n_team].copy()
    ma, md = float(att.mean()), float(dfn.mean())
    att -= ma
    dfn -= md
    mu += ma - md

    out = {"mu": mu, "h": h, "zc": th[1 + k1:off].copy(),
           "att": att, "def": dfn, "n": n, "k1": k1, "k2": k2, "off": off,
           "ca": th[off + 2 * n_team:off + 2 * n_team + n_conf].copy(),
           "cd": th[off + 2 * n_team + n_conf:].copy(),
           "shift": ma - md, "theta": th}
    if n:
        r1 = y1 - x1 @ th
        r2 = y2 - x2 @ th
        sw = float(w.sum())
        out["sigma2"] = float((w * (r1 * r1 + r2 * r2)).sum() / (2.0 * sw))
        out["rho_hat"] = float((w * r1 * r2).sum() / (sw * out["sigma2"]))
        out["mae"] = float(np.abs(r1 - r2).mean())
    else:
        out["sigma2"], out["rho_hat"], out["mae"] = np.nan, np.nan, np.nan
    if want_cov:
        out["cov"] = cho_solve(fac, np.eye(p))
    return out


# ------------------------------------------------------------------ pace

def solve_pace(hi, ai, y, w, *, n_team: int, cidx: np.ndarray, n_conf: int,
               prior_pace: np.ndarray, k_pace: float, k_cp: float,
               pi0: float, k_pi: float, zx=None, z0=0.0, k_z: float = 10.0) -> dict:
    """MAP fit of  p_g = pi + zx'c + pace_h + pace_a  with the same hierarchy.

    `zx` is an optional `(n, k)` block of game-level covariates - a non-conference
    indicator, say, since non-conference games run a possession or two faster than
    the conference games that dominate a season's average.
    """
    hi = np.asarray(hi, dtype=np.int64)
    ai = np.asarray(ai, dtype=np.int64)
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    n = len(hi)
    zx = _as2d(zx, n)
    kz = zx.shape[1]
    off = 1 + kz
    p = off + n_team + n_conf
    if n:
        rows = np.repeat(np.arange(n), 3 + kz)
        zc = np.zeros(n, dtype=np.int64)
        one = np.ones(n)
        cols = np.stack([zc] + [zc + 1 + j for j in range(kz)]
                        + [off + hi, off + ai], axis=1).ravel()
        vals = np.stack([one] + [zx[:, j] for j in range(kz)]
                        + [one, one], axis=1).ravel()
        x = sparse.csr_matrix((vals, (rows, cols)), shape=(n, p))
        wm = sparse.diags(w)
        a = (x.T @ wm @ x).toarray()
        b = x.T @ (w * y)
    else:
        x = sparse.csr_matrix((0, p))
        a, b = np.zeros((p, p)), np.zeros(p)

    _hier_prior(a, b, off, off + n_team, n_team, cidx, k_pace, k_cp, prior_pace)
    a[0, 0] += k_pi
    b[0] += k_pi * pi0
    z0 = np.atleast_1d(np.asarray(z0, dtype=float))
    for j in range(kz):
        a[1 + j, 1 + j] += k_z
        b[1 + j] += k_z * (z0[j] if j < len(z0) else z0[-1])
    a[np.diag_indices_from(a)] += 1e-8
    fac = cho_factor(a, lower=True)
    th = cho_solve(fac, b)

    pace = th[off:off + n_team].copy()
    m = float(pace.mean())
    pace -= m
    out = {"pi": float(th[0]) + 2.0 * m, "pace": pace, "n": n,
           "zc": th[1:off].copy(), "kz": kz, "cp": th[off + n_team:].copy()}
    if n:
        r = y - x @ th
        out["sigma2"] = float((w * r * r).sum() / float(w.sum()))
    else:
        out["sigma2"] = np.nan
    return out


# ------------------------------------------------------------------ prediction

def predict_scores(fit_e: dict, fit_p: dict, hi, ai, hx, z1=None, z2=None, pz=None,
                   margin_scale: float = 1.0, total_scale: float = 1.0) -> tuple:
    """(pred_home, pred_away, pred_poss) from a fitted pair.

    `margin_scale` / `total_scale` re-inflate the efficiency margin and total about
    the league mean. They exist because the luck adjustment removes real scoring
    variance from the training target, so ratings fit on it under-disperse the
    *actual* scores they are asked to predict.
    """
    hi = np.asarray(hi, dtype=np.int64)
    ai = np.asarray(ai, dtype=np.int64)
    hx = _as2d(hx, len(hi))
    adv = hx @ fit_e["h"] if fit_e["k1"] else np.zeros(len(hi))
    oh = oa = 0.0
    if fit_e["k2"]:
        z1, z2 = _as2d(z1, len(hi)), _as2d(z2, len(hi))
        oh, oa = z1 @ fit_e["zc"], z2 @ fit_e["zc"]
    eh = fit_e["mu"] + adv + oh + fit_e["att"][hi] - fit_e["def"][ai]
    ea = fit_e["mu"] - adv + oa + fit_e["att"][ai] - fit_e["def"][hi]
    if margin_scale != 1.0 or total_scale != 1.0:
        mu, half = fit_e["mu"], (eh - ea) / 2.0
        mid = mu + total_scale * ((eh + ea) / 2.0 - mu)
        eh, ea = mid + margin_scale * half, mid - margin_scale * half
    pp = fit_p["pi"] + fit_p["pace"][hi] + fit_p["pace"][ai]
    if fit_p.get("kz"):
        pp = pp + _as2d(pz, len(hi)) @ fit_p["zc"]
    pp = np.clip(pp, 50.0, 95.0)
    return pp * eh / 100.0, pp * ea / 100.0, pp


def margin_param_var(fit_e: dict, n_team: int, hi, ai, hx) -> np.ndarray:
    """Var of the predicted efficiency *margin* from parameter uncertainty.

    The margin contrast is  2*hx'h + (att_h - att_a) + (def_h - def_a): a handful of
    coefficients per game, so this is a batched small quadratic form, not P x P.
    Returned in units of sigma^2.
    """
    cov = fit_e["cov"]
    hi = np.asarray(hi, dtype=np.int64)
    ai = np.asarray(ai, dtype=np.int64)
    hx = _as2d(hx, len(hi))
    off, k1 = fit_e["off"], fit_e["k1"]
    att, dfn = off, off + n_team
    one = np.ones(len(hi), dtype=np.int64)
    idx = np.stack([one * (1 + j) for j in range(k1)]
                   + [att + hi, att + ai, dfn + hi, dfn + ai], axis=1)
    val = np.stack([2.0 * hx[:, j] for j in range(k1)]
                   + [np.ones(len(hi)), -np.ones(len(hi)),
                      np.ones(len(hi)), -np.ones(len(hi))], axis=1)
    sub = cov[idx[:, :, None], idx[:, None, :]]
    return np.einsum("ni,nij,nj->n", val, sub, val)


# ------------------------------------------------------------------ small utils

def decay_weights(dates: np.ndarray, now, half_life_days: float) -> np.ndarray:
    """exp(-ln2 * age / half_life); `half_life_days <= 0` means no decay."""
    if half_life_days is None or half_life_days <= 0:
        return np.ones(len(dates))
    age = (np.datetime64(pd.Timestamp(now)) - np.asarray(dates, dtype="datetime64[ns]"))
    days = age / np.timedelta64(1, "D")
    return np.exp(-np.log(2.0) * np.maximum(days, 0.0) / float(half_life_days))


def winsorise_margin(y1: np.ndarray, y2: np.ndarray, cap: float):
    """Clip a training game's efficiency *margin* at +-cap, leaving the total alone.

    A 40-point win says a team is good; it does not say it is twice as good as a
    20-point win, because the last eight minutes were reserves. Capping the margin
    channel is the cheap version of a robust loss.
    """
    if cap is None or cap <= 0:
        return y1, y2
    s = (y1 + y2) / 2.0
    d = np.clip(y1 - y2, -cap, cap)
    return s + d / 2.0, s - d / 2.0


def zscore(s: pd.Series, fill: float = 0.0) -> pd.Series:
    """z-score that keeps NaN as `fill` standard deviations (impute-low friendly)."""
    v = pd.to_numeric(s, errors="coerce")
    m, sd = v.mean(), v.std()
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(np.full(len(v), fill), index=s.index)
    return ((v - m) / sd).fillna(fill)


def ridge_lstsq(x: np.ndarray, y: np.ndarray, lam: float = 1e-3) -> np.ndarray:
    """Ridge-regularised least squares with an intercept already in `x`."""
    p = x.shape[1]
    a = x.T @ x + lam * np.eye(p)
    a[0, 0] -= lam
    return np.linalg.solve(a, x.T @ y)
