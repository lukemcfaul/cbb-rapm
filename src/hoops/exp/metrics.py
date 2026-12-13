"""One scoring function for every bake-off model, built on the existing metrics.

`score_preds(preds, games)` joins predicted scores to actual ones and returns a
flat dict. The margin block is `hoops.project.summarize` verbatim (so the numbers
are comparable with everything already on the About page); the market block is
`hoops.marketeval.ats_record` plus the incremental regression from
`hoops.vegas.summarize`.

Keys returned
-------------
n_games, n_scored_of          games scored / games offered for scoring
margin_mae, margin_rmse       home-margin error
winner_pct                    share of games whose winner the sign of the margin got right
cal_slope                     slope of actual ~ predicted margin (1.0 = calibrated)
resid_sd                      sd of the margin residual
total_mae, total_rmse         total-points error
score_mae                     per-team score error (both sides pooled)
home_bias, total_bias         mean signed error (actual - predicted)
n_lined, lined_pct            games in the scored set that carry a closing spread
line_margin_mae               the closing line's own MAE on that same subset
corr_with_line                corr(model margin, line margin)
reg_line, reg_model,          actual ~ 1 + line + model: the two coefficients and
reg_model_se, reg_model_t     the model's standard error and t-statistic
ats                           list of {edge, bets, wins, losses, pushes, pct}
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import marketeval as ME
from .. import project as P

EDGES = (0, 2, 4, 6, 8)
PRED_COLS = ("game_id", "pred_home", "pred_away")


def incremental(line: np.ndarray, model: np.ndarray, actual: np.ndarray) -> dict:
    """actual ~ 1 + line + model. Does the model carry anything the line does not?

    Same ordinary least squares as hoops.vegas.summarize lines 154-159. A model
    that *is* the line (the b_line baseline) makes the design singular; that case
    returns NaNs rather than raising.
    """
    X = np.column_stack([np.ones(len(line)), line, model])
    coef, *_ = np.linalg.lstsq(X, actual, rcond=None)
    resid = actual - X @ coef
    try:
        cov = np.linalg.inv(X.T @ X) * resid.var(ddof=3)
        se = float(np.sqrt(cov[2, 2]))
    except np.linalg.LinAlgError:
        return {"reg_line": float("nan"), "reg_model": float("nan"),
                "reg_model_se": float("nan"), "reg_model_t": float("nan")}
    return {"reg_line": float(coef[1]), "reg_model": float(coef[2]),
            "reg_model_se": se,
            "reg_model_t": float(coef[2] / se) if se > 0 else float("nan")}


def score_preds(preds: pd.DataFrame, games: pd.DataFrame) -> dict:
    """Score `preds` (game_id, pred_home, pred_away) against the canonical `games`.

    Only games present in both frames are scored; `n_scored_of` records how many
    games were on offer, so a model that declines to predict (the closing-line
    baseline on unlined games) is visibly scored on a subset rather than silently
    flattered.
    """
    missing = [c for c in PRED_COLS if c not in preds.columns]
    if missing:
        raise ValueError(f"preds is missing {missing}; expected {list(PRED_COLS)}")
    g = games.drop_duplicates("game_id").set_index("game_id")
    p = (preds.dropna(subset=["pred_home", "pred_away"])
              .drop_duplicates("game_id", keep="last")
              .set_index("game_id"))
    idx = g.index.intersection(p.index)
    out = {"n_games": int(len(idx)), "n_scored_of": int(len(g))}
    if len(idx) < 3:
        return out

    g, p = g.loc[idx], p.loc[idx]
    ph = p["pred_home"].to_numpy(float)
    pa = p["pred_away"].to_numpy(float)
    ah = g["home_score"].to_numpy(float)
    aa = g["away_score"].to_numpy(float)
    pm, am = ph - pa, ah - aa
    pt, at = ph + pa, ah + aa

    s = P.summarize(pm, am)
    out.update({"margin_mae": s["mae"], "margin_rmse": s["rmse"],
                "winner_pct": 100.0 * s["winner_acc"], "cal_slope": s["slope"],
                "resid_sd": s["resid_sd"]})
    out.update(ME.accuracy(pt, at))
    out["total_mae"], out["total_rmse"] = out.pop("mae"), out.pop("rmse")
    out["score_mae"] = float(np.mean(np.abs(np.concatenate([ah - ph, aa - pa]))))
    out["home_bias"] = float(np.mean(am - pm))
    out["total_bias"] = float(np.mean(at - pt))

    if "spread_close" in g.columns:
        m = g["spread_close"].notna().to_numpy()
        out["n_lined"] = int(m.sum())
        out["lined_pct"] = round(100.0 * float(m.mean()), 1)
        if m.sum() >= 10:
            line = -g.loc[m, "spread_close"].to_numpy(float)   # to the home-margin scale
            mod, act = pm[m], am[m]
            out["line_margin_mae"] = ME.accuracy(line, act)["mae"]
            out["corr_with_line"] = float(np.corrcoef(mod, line)[0, 1])
            out.update(incremental(line, mod, act))
            out["ats"] = ME.ats_record(mod, line, act, edges=EDGES)
    return out


def flat(scored: dict) -> dict:
    """`score_preds` output with the ATS list unpacked into ats_<edge>_pct columns."""
    out = {k: v for k, v in scored.items() if k != "ats"}
    for r in scored.get("ats", []):
        out[f"ats{r['edge']}_pct"] = None if r["pct"] is None else round(100 * r["pct"], 2)
        out[f"ats{r['edge']}_n"] = r["bets"]
    return out
