"""Baseline: nothing but the league average and home court. The floor.

Every team is the league. The only two numbers used are

* `level` - the mean points a team scored, over completed games in a trailing
  window ending at the window start (the current season to date if there are
  enough games, otherwise the previous season), and
* `HCA` - a fixed 3.5-point home-margin edge, split +/- half onto the two sides
  and dropped entirely at neutral sites.

So `pred_home = level + HCA/2`, `pred_away = level - HCA/2`. Any model that cannot
beat this has learned nothing: its margin prediction is a constant, so its margin
MAE is simply the mean absolute deviation of the home margin about 3.5 points.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MODEL_NAME = "b_home"

HCA = 3.5           # points of home-margin edge, fixed
MIN_GAMES = 400     # below this, fall back to the previous season's level
FALLBACK_LEVEL = 70.0


class Model:
    """Keeps the running league level so it is recomputed once per window, not per game."""

    def predict(self, store, games: pd.DataFrame) -> pd.DataFrame:
        level = self._level(store)
        bump = np.where(games["neutral"].to_numpy(bool), 0.0, HCA / 2.0)
        return pd.DataFrame({"game_id": games["game_id"].to_numpy(),
                             "pred_home": level + bump,
                             "pred_away": level - bump})

    @staticmethod
    def _level(store) -> float:
        past = store.games_before(store.now)
        if past.empty:
            return FALLBACK_LEVEL
        cur = past[past["season"] == store.season]
        use = cur if len(cur) >= MIN_GAMES else past[past["season"] >= (store.season or 0) - 1]
        if len(use) < 10:
            use = past
        pts = np.concatenate([use["home_score"].to_numpy(float),
                              use["away_score"].to_numpy(float)])
        return float(pts.mean())
