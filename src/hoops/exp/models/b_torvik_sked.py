"""Baseline: Bart Torvik's own **pregame** projected score, from super_sked.

A strong public model, free, and a fair out-of-sample benchmark - which makes it
the most useful of the four baselines to lose to.

Which field, and why it matters
-------------------------------
super_sked carries two projections per game and it is easy to grab the wrong one.

* the top-level `prediction` column ("Duke -1.3, 73-71 (55%)") is the **retro**
  projection, recomputed from current / end-of-season ratings. Measured against
  the ESPN spine it scores a margin MAE of 8.0-8.4 and **beats the closing line in
  every season tested** (2016, 2019, 2023 and the in-progress 2027). That is the
  signature of postgame information, not of a good model.
* fields 3 and 4 of the `;`-joined `results` blob are the **pregame** projected
  points for team1 / team2, with the matching human-readable line in field 2.
  Those score 8.7-9.6 MAE - a shade worse than the market, which is what an honest
  pregame projection looks like.

`Store.torvik_sked` exposes the pregame pair as `pre_home_pts` / `pre_away_pts`
and leaves the postgame columns clearly labelled. This baseline uses only the
pregame pair. (Note that `docs/reports/torvik.md` labels these the other way
round; the measurement above is the reason this module does not.)

The `results` blob is empty for 2010-2014, so the model has no prediction before
season 2015 - which is exactly where the test seasons start.

Join
----
Torvik's `matchup` reads "team1 **at** team2", so team2 hosts; at neutral sites
(`venue == "1"`) nobody does and ESPN's home/away assignment is arbitrary. The
join is therefore on (game date, unordered ESPN team pair) and the projection is
oriented onto whichever side ESPN calls home.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MODEL_NAME = "b_torvik_sked"
SEASONS = range(2015, 2028)


class Model:
    def __init__(self):
        self._by_season: dict[int, pd.DataFrame] = {}

    def _sked(self, store, season: int) -> pd.DataFrame:
        if season not in self._by_season:
            t = store.torvik_sked(season)
            t = t.dropna(subset=["home_id", "away_id", "pre_home_pts", "pre_away_pts"])
            h = t["home_id"].astype("int64")
            a = t["away_id"].astype("int64")
            t = t.assign(_lo=np.minimum(h, a), _hi=np.maximum(h, a),
                         _h=h, _a=a)
            self._by_season[season] = t[["game_date", "_lo", "_hi", "_h", "_a",
                                         "pre_home_pts", "pre_away_pts"]] \
                .drop_duplicates(["game_date", "_lo", "_hi"])
        return self._by_season[season]

    def predict(self, store, games: pd.DataFrame) -> pd.DataFrame:
        season = int(games["season"].iloc[0])
        t = self._sked(store, season)
        g = games.assign(
            _lo=np.minimum(games["home_id"], games["away_id"]).astype("int64"),
            _hi=np.maximum(games["home_id"], games["away_id"]).astype("int64"))
        j = g.merge(t, left_on=["date", "_lo", "_hi"],
                    right_on=["game_date", "_lo", "_hi"], how="inner")
        if j.empty:
            return j.iloc[:0][["game_id"]].assign(pred_home=np.nan, pred_away=np.nan)
        same = (j["home_id"].astype("int64") == j["_h"]).to_numpy()
        ph = np.where(same, j["pre_home_pts"], j["pre_away_pts"])
        pa = np.where(same, j["pre_away_pts"], j["pre_home_pts"])
        return pd.DataFrame({"game_id": j["game_id"].to_numpy(),
                             "pred_home": ph, "pred_away": pa})
