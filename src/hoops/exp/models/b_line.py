"""Baseline: the closing line, inverted into two projected scores.

The market is the benchmark every model in the bake-off is really competing with.
With the home-relative closing spread `s` (negative = home favored, so the implied
home margin is `-s`) and the closing total `t`:

    home + away = t
    home - away = -s
    =>  home = (t - s) / 2      away = (t + s) / 2

A game needs **both** numbers to be split into two scores, so games missing either
get no prediction at all rather than a guess. That is deliberate: the leaderboard's
`pred_pct` column then shows exactly how much of the slate the market baseline
covers (~84% of 2010-2027, ~99% of 2019-2023), and every other model is still
scored on the full slate.
"""
from __future__ import annotations

import pandas as pd

MODEL_NAME = "b_line"


def predict(store, games: pd.DataFrame) -> pd.DataFrame:
    mk = store.market(games)
    mk = mk.dropna(subset=["spread_close", "total_close"])
    s = mk["spread_close"].astype(float)
    t = mk["total_close"].astype(float)
    return pd.DataFrame({"game_id": mk["game_id"].to_numpy(),
                         "pred_home": (t - s) / 2.0,
                         "pred_away": (t + s) / 2.0})
