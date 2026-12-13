"""`pbox_fore` - box-impact player ratings with perfect availability foresight.

**MODEL_FORESIGHT = True.** This model calls `foresight.dressed(game_id)`, which
reads the box score of the game being predicted, so it is **not out of sample**
and its leaderboard row is only comparable with other foresight-mode rows.

It is identical to `pbox_blind` in every other respect - same ratings, same
trailing rotation, same team residual, same pace and home-edge model. The only
difference is which players are projected to play: the trailing rotation is
zeroed for whoever did not dress and water-filled back to 200 minutes among the
rest. Minutes *actually played* are deliberately not used; they carry in-game
information (foul trouble, blowout benchings, ejections) that is not
availability.

The gap between the twins is the phase's deliverable - see
`docs/reports/player-box.md`.
"""
from ..players_box import ForeModel as Model        # noqa: F401

MODEL_NAME = "pbox_fore"
MODEL_FORESIGHT = True
SEASONS = range(2015, 2028)
