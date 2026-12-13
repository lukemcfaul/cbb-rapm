"""Score Elo: a margin-of-victory Elo with a learned preseason anchor.

Run it with

    cd src && python3 -m hoops.exp.harness run elo
    cd src && python3 -m hoops.exp.harness leaderboard

One sequential pass over every game in the table, in date order, maintaining two
ratings per team - both in points, both updated by online gradient descent on the
game's own residual:

    pred_margin = (net_home - net_away) * shrink + home_edge
    pred_total  = lvl_home + lvl_away          (recentred by `shrink_tot`)
    pred_home   = (pred_total + pred_margin) / 2
    pred_away   = (pred_total - pred_margin) / 2

`net` is the MOV Elo (written in points rather than Elo units - the logistic link
buys nothing when the target is a margin instead of a win probability) and `lvl`
is the same machinery pointed at the total, which is what lets the model emit two
scores. The engine, the anchor regression and the walk driver live in
`elo_helpers.py`; this file is the harness adapter plus the chosen constants.

**Between seasons** every rating is replaced by a ridge regression of last
season's (and the season before's) end-of-season rating plus `Store.preseason()`
- On3 recruiting points, 247 points, returning-minutes share, portal count and
incoming-transfer rating, preseason AP - onto this season's end-of-season rating.
The regression is **refit at every season boundary on completed seasons only**,
so the carryover fraction (its coefficient on last year's rating, about 0.5) and
the weight on each preseason signal are learned from history rather than set by
hand. Seasons 2010-2014 are burn-in: the harness's own game table reaches back to
2010, the engine walks all of it, and the first test season therefore starts with
four completed season-pairs of anchor training data.

**As-of discipline.** The only two things this model reads are
`store.games_before(store.now)` - which the harness guarantees is strictly before
the window start - and `store.preseason(season)`, which the store allows for the
current season because it is preseason information. A persistent cursor means
every game is folded in exactly once, in date order, the first window after it
was played. `store.market` is never called: lines are not inputs.

Measured results, hyperparameters and the full list of levers that did **not**
work are in `docs/reports/model-elo.md`.
"""
from __future__ import annotations

import pandas as pd

from . import elo_helpers as EH

MODEL_NAME = "elo"
SEASONS = range(2015, 2028)

# Tuned on seasons {2016, 2019, 2023} only (see docs/reports/model-elo.md).
PARAMS = dict(
    # --- margin rating -------------------------------------------------
    k_net=0.045,          # points of rating per point of residual
    clip_m=28.0,          # residual clip; the MOV damping, done in margin space
    early_boost=1.6,      # K x (1 + 1.6 e^-gp/6): Glicko-style early widening
    early_tau=6.0,
    shrink=0.95,          # output calibration of the rating gap
    guard=0.0,            # autocorrelation guard: tested, no gain
    beta=0.0,             # pace interaction on the margin: tested, no gain
    # --- home court ----------------------------------------------------
    hca0=3.3,             # league home edge, points
    k_hca=0.0005,         # very slow online drift (protects 2021's empty arenas)
    k_hcadev=0.005,       # per-team deviation, learned online
    hca_carry=0.5,        # how much of it survives the offseason
    hca_neutral=0.8,      # residual edge for the nominal home side at neutral sites
    hca_boost=1.2,        # extra edge in a team's first games of a season
    hca_tau=4.0,
    # --- scoring level / total ----------------------------------------
    k_lvl=0.05,
    clip_t=60.0,
    carry_lvl=0.65,
    shrink_tot=0.88,
    k_goff=0.004,         # fast league-wide scoring offset (2016's 30-second clock)
    tot_mode="add",       # log-additive totals: tested, no gain
    # --- season rollover / preseason anchor ----------------------------
    anchor_w=1.0,         # 1.0 = pure regression anchor (beats plain carryover by 0.14)
    anchor_target="end",
    use_prev2=True,       # the rating from two seasons back helps a little
    ridge=5.0,
    min_train_seasons=2,
    train_halflife=8.0,   # down-weight old season-pairs in the anchor fit
    new_net=-5.0,         # a team that has never appeared starts below average
    # --- alternatives kept available, not selected ---------------------
    mode="sgd",           # "kf" = per-team Kalman variance; tested, no gain
    pull=0.0,             # per-game pull toward the anchor: tested, no gain
    avg_w=0.0,            # Polyak averaging of the rating path: tested, no gain
)


class Model:
    """Sequential engine with a cursor, so each game is folded in exactly once."""

    def __init__(self) -> None:
        self.eng = EH.EloEngine(PARAMS, preseason=self._preseason)
        self._store = None
        self._cursor: pd.Timestamp | None = None

    def _preseason(self, season: int):
        """Preseason feature table for `season`; the store caches it per season."""
        if self._store is None:
            return None
        try:
            return self._store.preseason(int(season))
        except Exception:
            return None

    def predict(self, store, games: pd.DataFrame) -> pd.DataFrame:
        self._store = store
        past = store.games_before(store.now)
        if self._cursor is not None:
            past = past[past["date"] >= self._cursor]
        self.eng.observe(past)
        self._cursor = store.now
        self.eng.set_season(int(games["season"].iloc[0]))
        ph, pa = self.eng.predict_frame(games)
        return pd.DataFrame({"game_id": games["game_id"].to_numpy(),
                             "pred_home": ph, "pred_away": pa})
