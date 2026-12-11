"""Prior-informed RAPM: ridge shrinks toward last season's rating instead of zero.

Early in a season a plain ridge fit has a month of stints to work with, so almost
everyone sits near 0. Shrinking toward a prior is the standard fix: subtract the
prior's predicted value from every row, fit ridge on the residual, and add the
prior back. Players with no prior (freshmen, players new to D1) shrink toward 0
exactly as before; returning players start from DECAY x last season's rating and
move away from it as this season's evidence accumulates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Weight on last season's rating as the prior mean, per league. Set to 1.5: each
# returning player starts at 1.5 x last season's rating. Weights above 1 help
# because last season's ratings are themselves ridge estimates already pulled
# toward 0, so scaling them back up undoes some of that shrinkage. Re-tuned on the
# 2026-27 backtest (cutoff Nov 22, 788 women's / 794 men's games, box prior on,
# production lambdas): 1.5 beat 1.0 by ~0.5 points of error (women) and ~0.2 (men),
# with 1.75 statistically tied; see METHODOLOGY section 23 for the full table.
DECAY = {"wbb": 1.5, "mbb": 1.5}


def prior_vectors(col_of: dict[int, int], non_d1_col: int, prev: pd.DataFrame,
                  decay: float, box: dict[int, tuple[float, float]] | None = None,
                  box_blend: float = 0.0) -> dict[str, np.ndarray]:
    """Prior means per design column.

    Returning players: decay x last season's rating (optionally blended with their
    box-score estimate, weight box_blend). Players with no rating last season: the
    box-score estimate if `box` has one, else 0.
    """
    n = non_d1_col + 1
    out = {k: np.zeros(n) for k in ("rapm_margin", "orapm", "drapm")}
    prev = prev.set_index("athlete_id")
    box = box or {}
    for a, c in col_of.items():
        if a in prev.index:
            row = prev.loc[a]
            for k in out:
                v = float(row[k])
                out[k][c] = decay * v if np.isfinite(v) else 0.0
            if box_blend and a in box:
                o, d = box[a]
                out["orapm"][c] = (1 - box_blend) * out["orapm"][c] + box_blend * o
                out["drapm"][c] = (1 - box_blend) * out["drapm"][c] + box_blend * d
                out["rapm_margin"][c] = out["orapm"][c] + out["drapm"][c]
        elif a in box:
            o, d = box[a]
            out["orapm"][c], out["drapm"][c], out["rapm_margin"][c] = o, d, o + d
    return out


def fit_prior_models(rapm_mod, stints, col_of, non_d1_col, prev: pd.DataFrame,
                     lam_margin=None, lam_od=None, decay: float = 1.0, verbose=True,
                     box: dict | None = None, box_blend: float = 0.0, kind: str = "ridge") -> dict:
    """Same output shape as rapm.fit_models (ridge), but shrunk toward `prev`
    (and toward box-score estimates for players with no `prev` rating)."""
    pv = prior_vectors(col_of, non_d1_col, prev, decay, box, box_blend)
    n = non_d1_col + 1

    Xm, ym, wm, gm = rapm_mod.build_margin_system(stints, col_of, non_d1_col)
    Xo, yo, wo, go = rapm_mod.build_od_system(stints, col_of, non_d1_col)
    bm = pv["rapm_margin"]
    # O/D design: [O block | D block (points allowed) | home]; drapm is negated D
    bo = np.concatenate([pv["orapm"], -pv["drapm"], [0.0]])
    ym_r = ym - Xm @ bm
    yo_r = yo - Xo @ bo

    cv = {}
    if lam_margin is None:
        lam_margin, cv["margin"] = rapm_mod.cv_lambda(Xm, ym_r, wm, gm)
    if lam_od is None:
        lam_od, cv["od"] = rapm_mod.cv_lambda(Xo, yo_r, wo, go)
    if verbose:
        print(f"  prior fit: lambda (margin) = {lam_margin}, lambda (O/D) = {lam_od}")
    # kind: ridge (penalty lam) or lasso / enet (calibrated alphas), all shrinking toward the prior
    mm = rapm_mod._fit(Xm, ym_r, wm, lam_margin, kind, system="margin")
    om = rapm_mod._fit(Xo, yo_r, wo, lam_od, kind, system="od")
    coefs = rapm_mod._package_coefs(mm, om, n, lam_margin, lam_od, Xm.shape[0], cv)
    coefs["rapm_margin"] = coefs["rapm_margin"] + bm
    coefs["orapm"] = coefs["orapm"] + pv["orapm"]
    coefs["drapm"] = coefs["drapm"] + pv["drapm"]
    coefs["prior_decay"] = decay
    return coefs
