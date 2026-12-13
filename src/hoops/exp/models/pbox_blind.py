"""`pbox_blind` - box-impact player ratings, leak-free twin.

Minutes come from `foresight.rotation_arrays_before` only, and the single piece
of availability information is a *forecast* made from the same leak-free feed: a
rotation player with no minutes in the team's last three games is projected out
and his minutes are water-filled to the rest. Nothing reads the box score of the
game being predicted.

The paired foresight twin is `pbox_fore`. See `hoops.exp.players_box` for the
rating engine and `docs/reports/player-box.md` for the measurement.
"""
from ..players_box import BlindModel as Model       # noqa: F401

MODEL_NAME = "pbox_blind"
MODEL_FORESIGHT = False
SEASONS = range(2015, 2028)
