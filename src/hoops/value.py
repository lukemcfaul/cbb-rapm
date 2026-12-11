"""Wins added: rating x playing time, on a wins scale.

    points added = (RAPM - replacement) x possessions on the floor / 100
    wins added   = points added / points per win

RAPM is one player's share of the team's per-100 margin, so multiplying by the
possessions he or she played gives season points. Replacement level is the
minutes-weighted rating of everyone outside their team's top seven in minutes (the
players a team would turn to). Points per win comes from how much game margins
scatter around expectation (see points_per_win).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_SD = 12.5


def points_per_win(sd: float | None) -> float:
    """Points of season scoring margin that buy one win.

    A game's final margin lands about `sd` points either side of expectation (the
    projection backtest's residual spread). For a typical, evenly matched game, one
    extra point of expected margin raises win probability by the normal density at
    zero, 0.399 / sd, so a win costs sd / 0.399 points (about 31-35).
    """
    sd = sd if sd and np.isfinite(sd) else DEFAULT_SD
    return float(sd / 0.3989)


def replacement_level(ratings: pd.DataFrame) -> float:
    r = ratings.dropna(subset=["team_id", "minutes", "rapm"]).copy()
    r["rk"] = r.groupby("team_id")["minutes"].rank(ascending=False, method="first")
    bench = r[(r["rk"] > 7) & (r["minutes"] > 0)]
    if bench.empty:
        return -1.5
    return float(np.average(bench["rapm"], weights=bench["minutes"]))


def wins_added(ratings: pd.DataFrame, pace: dict[int, float], lg_pace: float, ppw: float,
               repl: float) -> pd.Series:
    poss = ratings["minutes"].fillna(0) * ratings["team_id"].map(pace).fillna(lg_pace) / 40.0
    return (ratings["rapm"] - repl) * poss / 100.0 / ppw
