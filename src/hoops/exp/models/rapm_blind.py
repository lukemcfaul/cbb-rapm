"""Honest walk-forward lineup RAPM, leak-free twin.

At every window start the ratings are refitted on stints from games **strictly
before** that Monday, anchored on the previous season's own as-of fit plus a
box-score prior for newcomers; minutes come from `foresight.rotation_before`, the
trailing 8-game minute shares. Nothing here reads the game being predicted.

Seasons **2024-2027 only**, and the restriction is the data's: CBBD's
`/substitutions` endpoint starts at season 2024 and ESPN's play-by-play carries no
substitution events before 2025-02-12, so there is no lineup design matrix to fit
for 2015-2023.

    cd src && python3 -m hoops.exp.harness run rapm_blind --seasons 2024-2027

The engine, the data sources and the leakage argument are documented in
`hoops.exp.players_stint`; the measurements are in `docs/reports/player-stint.md`.
"""
from __future__ import annotations

from ..players_stint import SEASONS, StintModel

MODEL_NAME = "rapm_blind"
SEASONS = SEASONS


class Model(StintModel):
    def __init__(self):
        super().__init__(foresight=False)
