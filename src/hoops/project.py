"""Game score projections from player ratings x expected minutes.

This is the reference (Python) version of the model the site runs in the browser
(site/assets/app.js `projectGame`); the backtest uses it so the numbers on the
About page describe exactly what the site does.

For each team, a player's share of the floor is minutes / 40, so with the five
on-court slots summing to 200 minutes:

    team offense  O = sum_i ORAPM_i * min_i / 40      (points per 100 added)
    team defense  D = sum_i DRAPM_i * min_i / 40      (points per 100 prevented)

    home pts/100 = L + HCA/2 + O_home - D_away       (neutral site: no HCA term)
    away pts/100 = L - HCA/2 + O_away - D_home
    possessions  = pace_home * pace_away / league_pace
    score        = pts/100 * possessions / 100

L is the league scoring level from the O/D model fit. HCA is the HOME TEAM's
home-court edge from the multi-season game-score regression in hoops.hca,
converted to per-100 units (hca.team_hca100); callers pass the home team's value
per game and fall back to the league value (or the O/D fit's home coefficient if
no hca table exists). Win probability treats the final margin as normal around
the projected margin with the backtested residual SD.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

TEAM_MINUTES = 200.0
MAX_MINUTES = 40.0
PACE_SHRINK_GAMES = 5  # pace regresses toward league average with this many pseudo-games


def allocate_minutes(mpg: dict[int, float], locked: dict[int, float] | None = None,
                     out: set[int] | None = None) -> dict[int, float]:
    """Scale average minutes so the active roster fills exactly 200 minutes.

    Locked players keep their minutes; the remaining minutes go to the other
    active players in proportion to their averages, capped at 40 (water-filling).
    """
    locked = dict(locked or {})
    out = set(out or ())
    res = {a: 0.0 for a in mpg}
    for a, m in locked.items():
        if a not in out:
            res[a] = min(max(m, 0.0), MAX_MINUTES)
    free = [a for a in mpg if a not in out and a not in locked and mpg[a] > 0]
    left = TEAM_MINUTES - sum(res[a] for a in locked if a not in out)
    while free and left > 1e-6:
        tot = sum(mpg[a] for a in free)
        if tot <= 0:
            break
        capped = [a for a in free if mpg[a] / tot * left >= MAX_MINUTES - 1e-9]
        if not capped:
            for a in free:
                res[a] = mpg[a] / tot * left
            break
        for a in capped:
            res[a] = MAX_MINUTES
            left -= MAX_MINUTES
            free.remove(a)
    return res


def team_strength(minutes: dict[int, float], o: dict[int, float], d: dict[int, float]):
    off = sum(o.get(a, 0.0) * m / 40.0 for a, m in minutes.items())
    de = sum(d.get(a, 0.0) * m / 40.0 for a, m in minutes.items())
    return off, de


def team_possessions(team_box: pd.DataFrame) -> pd.Series:
    tb = team_box
    to = tb["total_turnovers"] if "total_turnovers" in tb else tb["turnovers"]
    return (tb["field_goals_attempted"] - tb["offensive_rebounds"] + to
            + 0.44 * tb["free_throws_attempted"]).astype(float)


def pace_table(team_box: pd.DataFrame, d1_ids: set[int]) -> tuple[dict[int, float], float]:
    tb = team_box[team_box["team_id"].isin(d1_ids)].copy()
    tb["poss"] = team_possessions(tb)
    # game pace = mean of both teams' possession estimates
    g = tb.groupby("game_id")["poss"].mean().rename("gposs")
    tb = tb.join(g, on="game_id")
    lg = float(tb["gposs"].mean())
    agg = tb.groupby("team_id")["gposs"].agg(["sum", "count"])
    pace = ((agg["sum"] + PACE_SHRINK_GAMES * lg) / (agg["count"] + PACE_SHRINK_GAMES)).to_dict()
    return {int(k): float(v) for k, v in pace.items()}, lg


def project(home_min, away_min, o, d, pace_h, pace_a, lg_pace, level, hca, neutral=False):
    oh, dh = team_strength(home_min, o, d)
    oa, da = team_strength(away_min, o, d)
    bump = 0.0 if neutral else hca / 2.0
    h100 = level + bump + oh - da
    a100 = level - bump + oa - dh
    poss = pace_h * pace_a / lg_pace
    return h100 * poss / 100.0, a100 * poss / 100.0


def win_prob(margin: float, sd: float) -> float:
    return 0.5 * (1.0 + math.erf(margin / (sd * math.sqrt(2.0))))


def summarize(pred: np.ndarray, actual: np.ndarray) -> dict:
    resid = actual - pred
    slope = float(np.polyfit(pred, actual, 1)[0]) if len(pred) > 2 else float("nan")
    return {
        "n_games": int(len(pred)),
        "mae": float(np.mean(np.abs(resid))),
        "rmse": float(np.sqrt(np.mean(resid ** 2))),
        "winner_acc": float(np.mean(np.sign(pred) == np.sign(actual))),
        "slope": slope,
        "resid_sd": float(np.std(resid)),
    }
