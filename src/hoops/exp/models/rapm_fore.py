"""Lineup RAPM with perfect availability foresight - **NOT out of sample**.

`MODEL_FORESIGHT = True`. Identical to `rapm_blind` - same as-of ratings, same
prior chain, same pace table - except that the minute allocation is passed the set
of players who actually dressed: anyone who did not appear in the game being
predicted is zeroed out and his minutes are re-allocated among the rest by
`hoops.project.allocate_minutes`. That reads the box score of the game being
predicted, which is the deliberate leak of `docs/reports/foresight-infra.md` §1,
so this row is only comparable with other foresight-mode rows, never with
`b_line` or `b_torvik_sked`.

The *actual* minutes played are not used - only the dressed/not-dressed set - so
the leak is availability information and not the realised rotation.

Seasons **2024-2027 only** (see `rapm_blind` for why).

    cd src && python3 -m hoops.exp.harness run rapm_fore --seasons 2024-2027
"""
from __future__ import annotations

from ..players_stint import SEASONS, StintModel

MODEL_NAME = "rapm_fore"
MODEL_FORESIGHT = True
SEASONS = SEASONS


class Model(StintModel):
    def __init__(self):
        super().__init__(foresight=True)
