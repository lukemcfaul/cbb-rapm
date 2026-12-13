"""`onoff_fore` — the foresight twin of the with/without lane.

**MODEL_FORESIGHT = True.** This model calls `Foresight.dressed(game_id)`, which
reads the box score of the game being predicted. It is the deliberate leak of
`docs/reports/foresight-infra.md` §1: perfect knowledge of who will log zero
minutes tonight, which no bettor has. Its leaderboard row is comparable only
with other foresight rows — never with `b_line` or `b_torvik_sked`.

Everything else is identical to `onoff_blind`: the same `TeamRidge` baseline,
the same as-of impact ratings, the same prior. The absent set is the only
difference, so the blind-vs-foresight gap is the price of availability
information and nothing else.
"""
from __future__ import annotations

from ..players_onoff import OnOff

MODEL_NAME = "onoff_fore"
MODEL_FORESIGHT = True

_M = OnOff(foresight=True)


def predict(store, games):
    return _M.predict(store, games)
