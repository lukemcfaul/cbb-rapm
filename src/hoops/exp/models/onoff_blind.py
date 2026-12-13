"""`onoff_blind` — the leak-free twin of the with/without lane.

Baseline: `players_onoff.TeamRidge`, a recency-weighted least-squares team
rating refitted at every window start (documented in `players_onoff`; ~8.9
margin MAE walk-forward on its own).

Availability: **forecast, never observed.** The only thing this model knows is
which expected-rotation players had already been missing games when the window
opened (`onoff_blind_out.parquet`, built from completed games strictly before
each Monday), and how often such a player misses the next one as well
(`recurrence_rates`, fitted on strictly earlier seasons). It never calls
`Foresight.dressed`.

Its paired foresight twin is `onoff_fore`; the gap between the two leaderboard
rows is the deliverable. See `docs/reports/player-onoff.md`.
"""
from __future__ import annotations

from ..players_onoff import OnOff

MODEL_NAME = "onoff_blind"
MODEL_FORESIGHT = False

_M = OnOff(foresight=False)


def predict(store, games):
    return _M.predict(store, games)
