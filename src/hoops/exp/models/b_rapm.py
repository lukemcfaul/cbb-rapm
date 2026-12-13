"""Baseline: the site's own player-level RAPM projection (hoops.sim).

Wraps `hoops.sim.model_inputs` + `hoops.sim.game_projection` - the exact math the
site and `METHODOLOGY.md` describe - in roster mode (everyone on the roster at
season-average minutes filling 200, no injury information), which is the right
mode here because the harness gives a model no team news.

Only seasons **2026 and 2027** run: those are the two seasons with a
`ratings_<season>_prior.parquet` and a `validation_<season>.json` on disk.

RETROSPECTIVE - read the leaderboard accordingly
------------------------------------------------
The player ratings in `data/mbb/processed/ratings_<season>_prior.parquet` were fit
on the **whole** season, including the games being graded, so this baseline is not
an out-of-sample result and should not be compared like-for-like with the other
three. What *is* as-of is everything the harness can control: minutes, rosters and
the pace table are rebuilt from box scores strictly before each window start (and
from the previous season's box early in the season, before there is enough of the
current one), so the baseline degrades honestly in November rather than knowing
December's minute distribution. The ratings themselves are the leak, and it
flatters the number by roughly the gap `hoops.vegas` reports between a refit and a
full-season fit. The proper out-of-sample version is a model agent's job, not a
baseline's.
"""
from __future__ import annotations

import importlib

import numpy as np
import pandas as pd

from ... import sim as S

MODEL_NAME = "b_rapm"
SEASONS = (2026, 2027)

MIN_TBOX_ROWS = 400     # below this, lean on the previous season's box instead
LEAGUE = "mbb"


class Model:
    def __init__(self):
        self.cfg = importlib.import_module("mbbrapm.config")
        self.io = importlib.import_module("mbbrapm.io")
        self._mi = None
        self._mi_key = None

    def _inputs(self, store, season: int):
        """Rebuild the model view from box scores strictly before the window start."""
        key = (season, store.now)
        if self._mi_key == key:
            return self._mi
        pbox = store.player_box_before(store.now, seasons=[season])
        tbox = store.team_box_before(store.now, seasons=[season])
        if len(tbox) < MIN_TBOX_ROWS:
            prev = season - 1
            pbox = pd.concat([store.player_box_before(store.now, seasons=[prev]), pbox],
                             ignore_index=True)
            tbox = pd.concat([store.team_box_before(store.now, seasons=[prev]), tbox],
                             ignore_index=True)
        mi = S.model_inputs(LEAGUE, season, self.cfg, self.io, pbox, tbox)
        self._mi, self._mi_key = mi, key
        return mi

    def predict(self, store, games: pd.DataFrame) -> pd.DataFrame:
        season = int(games["season"].iloc[0])
        mi = self._inputs(store, season)
        ids, ph, pa = [], [], []
        for r in games.itertuples(index=False):
            margin, total = S.game_projection(mi, int(r.home_id), int(r.away_id),
                                              bool(r.neutral))
            if not np.isfinite(margin) or not np.isfinite(total):
                continue
            ids.append(int(r.game_id))
            ph.append((total + margin) / 2.0)
            pa.append((total - margin) / 2.0)
        return pd.DataFrame({"game_id": ids, "pred_home": ph, "pred_away": pa})
