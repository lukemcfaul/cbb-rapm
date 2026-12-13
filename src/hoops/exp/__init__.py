"""The model bake-off harness: one game table, one as-of store, one scorer.

Eight model agents code against this package. The full contract, the accessor
inventory and the baseline leaderboard live in `docs/reports/harness.md`; this
docstring is the short version that ships with the code.

Layout
------
    hoops.exp.games       canonical D1-vs-D1 game table, 2010-2027, with closing lines
    hoops.exp.store       Store: leak-safe as-of access to the whole data lake
    hoops.exp.metrics     score_preds(preds, games) -> dict
    hoops.exp.harness     the weekly walk-forward runner + the leaderboard CLI
    hoops.exp.models.*    one module per model; four baselines ship here

Writing a model
---------------
Create `src/hoops/exp/models/<name>.py` with a module-level `MODEL_NAME` and
either a plain function or a `Model` class:

    MODEL_NAME = "my_model"
    SEASONS = range(2015, 2028)        # optional: restrict the test seasons

    def predict(store, games):
        '''games: one weekly window, PREGAME columns only. Return one row per
        game you want scored.'''
        return pd.DataFrame({"game_id": games["game_id"],
                             "pred_home": ..., "pred_away": ...})

    # ...or, to keep state across windows:
    class Model:
        def fit(self, store): ...                  # optional, once per test season
        def predict(self, store, games): ...       # required
        def update(self, store, games): ...        # optional, after each window

Return `game_id, pred_home, pred_away` - **projected scores, not a margin**, so
that total-points and per-team error are scorable too. Returning fewer rows than
you were given is allowed and honest: the leaderboard prints `pred_pct`.

What the model is given
-----------------------
`games` carries exactly `hoops.exp.games.PREGAME_COLS`:

    game_id, date, season, home_id, away_id, neutral, conf_game, rest_home, rest_away

Scores, closing spread and total are **stripped**. The closing line is available
on request for the window you were handed, via `store.market(games)` - the close
is real pregame information, so using it is legitimate (and `b_line` is the
baseline that does nothing else).

Leakage rules
-------------
The harness sets `store.now` to the window start before each call. Every as-of
accessor returns rows *strictly before* the date you ask for and raises
`hoops.exp.store.AsOfError` if you ask for a date past `store.now`. Season-keyed
accessors to end-of-season files (`torvik_prev`, `kenpom_prev`) refuse the current
season outright. `store.games` is the *whole* table and is deliberately not
guarded - touching it instead of `store.games_before(...)` is cheating, and the
only thing stopping you is this sentence.

Store accessors (full signatures in docs/reports/harness.md)
------------------------------------------------------------
    store.games_before(date)                       completed games, the training feed
    store.market(games)                            closing spread/total for these games
    store.team_box_before(date, seasons, columns)   ESPN team box
    store.player_box_before(date, seasons, columns) ESPN player box
    store.massey_asof(date)                        Massey consensus, latest prior week
    store.torvik_prev(season)                      Torvik end-of-season team table
    store.kenpom_prev(season)                      KenPom end-of-season ratings
    store.torvik_sked(season)                      Torvik super_sked, pregame split out
    store.preseason(season)                        recruiting / returning / portal / AP
    store.team_map(source, by)                     {source key -> espn_team_id}
    store.games, store.crosswalk, store.now, store.season

Running
-------
    cd src && python3 -m hoops.exp.games build          # once; writes data/mbb/exp/games.parquet
    cd src && python3 -m hoops.exp.harness run <name> [--seasons 2015-2027]
    cd src && python3 -m hoops.exp.harness leaderboard
"""
from __future__ import annotations

import importlib

# Lazy re-exports (PEP 562). Importing the submodules eagerly would make
# `python3 -m hoops.exp.games` warn about a double import of its own module.
_EXPORTS = {
    "COLS": ("games", "COLS"),
    "PREGAME_COLS": ("games", "PREGAME_COLS"),
    "build_games": ("games", "build"),
    "load_games": ("games", "load"),
    "score_preds": ("metrics", "score_preds"),
    "Store": ("store", "Store"),
    "AsOfError": ("store", "AsOfError"),
}
__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod, attr = _EXPORTS[name]
    return getattr(importlib.import_module(f"{__name__}.{mod}"), attr)


def __dir__():
    return sorted(__all__)
