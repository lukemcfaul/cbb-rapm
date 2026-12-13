"""Unit tests for the bake-off harness (hoops.exp).

Tiny synthetic frames only - nothing here reads the data lake, so these run in CI
whether or not `data/mbb/` exists.
"""
import numpy as np
import pandas as pd
import pytest

from hoops.exp import games as G
from hoops.exp import harness as H
from hoops.exp import metrics as M
from hoops.exp.models import b_line
from hoops.exp.store import AsOfError, Store, season_of


def _games(rows) -> pd.DataFrame:
    """Build a canonical-shaped game table from (game_id, date, h, a, hs, as, sp, tt)."""
    df = pd.DataFrame(rows, columns=["game_id", "date", "home_id", "away_id",
                                     "home_score", "away_score",
                                     "spread_close", "total_close"])
    df["date"] = pd.to_datetime(df["date"])
    df["season"] = 2020
    df["neutral"] = False
    df["conf_game"] = False
    df["rest_home"] = np.nan
    df["rest_away"] = np.nan
    df["line_source"] = np.where(df["spread_close"].notna(), "test", None)
    return df[list(G.COLS)]


THREE = _games([
    # pred 80-70 (margin +10, total 150); actual 75-70 (margin +5, total 145)
    (1, "2020-01-06", 10, 20, 75, 70, -8.0, 148.0),
    # pred 60-65 (margin -5, total 125); actual 70-65 (margin +5, total 135)
    (2, "2020-01-07", 30, 40, 70, 65, 2.0, 130.0),
    # pred 90-80 (margin +10, total 170); actual 80-90 (margin -10, total 170)
    (3, "2020-01-08", 50, 60, 80, 90, -6.0, 171.0),
])
PREDS = pd.DataFrame({"game_id": [1, 2, 3],
                      "pred_home": [80.0, 60.0, 90.0],
                      "pred_away": [70.0, 65.0, 80.0]})


# ---------------------------------------------------------------- metrics

def test_score_preds_margin_math_by_hand():
    s = M.score_preds(PREDS, THREE)
    assert s["n_games"] == 3 and s["n_scored_of"] == 3
    # margin residuals: 5-10 = -5, 5-(-5) = +10, -10-10 = -20
    assert s["margin_mae"] == pytest.approx((5 + 10 + 20) / 3)
    assert s["margin_rmse"] == pytest.approx(np.sqrt((25 + 100 + 400) / 3))
    # winner sign: +10 vs +5 right, -5 vs +5 wrong, +10 vs -10 wrong
    assert s["winner_pct"] == pytest.approx(100 / 3)
    assert s["home_bias"] == pytest.approx((-5 + 10 - 20) / 3)


def test_score_preds_total_and_score_math_by_hand():
    s = M.score_preds(PREDS, THREE)
    # total residuals: 145-150 = -5, 135-125 = +10, 170-170 = 0
    assert s["total_mae"] == pytest.approx((5 + 10 + 0) / 3)
    assert s["total_rmse"] == pytest.approx(np.sqrt((25 + 100 + 0) / 3))
    # per-team: home |75-80|,|70-60|,|80-90| and away |70-70|,|65-65|,|90-80|
    assert s["score_mae"] == pytest.approx((5 + 10 + 10 + 0 + 0 + 10) / 6)


def test_score_preds_reports_the_subset_it_scored():
    s = M.score_preds(PREDS.iloc[:0], THREE)
    assert s == {"n_games": 0, "n_scored_of": 3}
    s = M.score_preds(PREDS, THREE)
    assert s["n_lined"] == 3 and s["lined_pct"] == 100.0


def test_score_preds_requires_the_contract_columns():
    with pytest.raises(ValueError, match="pred_away"):
        M.score_preds(PREDS.drop(columns=["pred_away"]), THREE)


def test_incremental_regression_recovers_a_planted_coefficient():
    rng = np.random.default_rng(3)
    line = rng.normal(0, 8, 4000)
    model = line + rng.normal(0, 4, 4000)
    actual = 1.0 * line + 0.5 * (model - line) + rng.normal(0, 10, 4000)
    r = M.incremental(line, model, actual)
    assert r["reg_model"] == pytest.approx(0.5, abs=0.1)
    assert r["reg_model_se"] > 0


def test_incremental_regression_survives_a_model_that_is_the_line():
    line = np.arange(50.0)
    r = M.incremental(line, line, line + 1)
    assert np.isnan(r["reg_model"]) and np.isnan(r["reg_model_se"])


# ---------------------------------------------------------------- store as-of

def test_games_before_is_strict_and_excludes_the_boundary_day():
    st = Store(THREE, now="2020-01-07", season=2020)
    got = st.games_before("2020-01-07")
    assert list(got["game_id"]) == [1]          # the 2020-01-07 game is NOT included
    st.set_now("2020-01-08", 2020)
    assert list(st.games_before("2020-01-08")["game_id"]) == [1, 2]


def test_asking_past_the_window_start_raises():
    st = Store(THREE, now="2020-01-07", season=2020)
    with pytest.raises(AsOfError):
        st.games_before("2020-01-08")
    st.set_now("2020-01-08", 2020)
    assert len(st.games_before("2020-01-08")) == 2   # same call, clock moved on


def test_unclocked_store_imposes_no_ceiling():
    st = Store(THREE)
    assert len(st.games_before("2021-01-01")) == 3


def test_end_of_season_files_refuse_the_current_season():
    st = Store(THREE, now="2020-01-07", season=2020)
    with pytest.raises(AsOfError, match="torvik_prev"):
        st.torvik_prev(2020)
    with pytest.raises(AsOfError, match="kenpom_prev"):
        st.kenpom_prev(2021)


def test_pregame_season_files_allow_the_current_season_but_not_later():
    st = Store(THREE, now="2020-01-07", season=2020)
    with pytest.raises(AsOfError, match="torvik_sked"):
        st.torvik_sked(2021)
    with pytest.raises(AsOfError, match="preseason"):
        st.preseason(2021)


def test_market_serves_only_the_games_it_is_given():
    st = Store(THREE, now="2020-01-07", season=2020)
    mk = st.market(THREE.iloc[[1]])
    assert list(mk["game_id"]) == [2]
    assert mk["spread_close"].iloc[0] == 2.0
    assert list(mk.columns) == ["game_id", "spread_close", "total_close", "line_source"]


def test_season_of_uses_the_july_boundary():
    assert season_of("2026-11-15") == 2027
    assert season_of("2027-03-18") == 2027
    assert season_of("2026-06-30") == 2026


# ---------------------------------------------------------------- harness

def test_monday_on_or_before():
    assert H.monday_on_or_before("2020-01-08") == pd.Timestamp("2020-01-06")  # Wed -> Mon
    assert H.monday_on_or_before("2020-01-06") == pd.Timestamp("2020-01-06")  # Mon -> itself


def test_windows_start_on_monday_and_tile_the_season():
    wins = H.windows(THREE, 2020)
    assert wins[0][0] == pd.Timestamp("2020-01-06")
    assert all((e - s) == pd.Timedelta(days=7) for s, e in wins)
    assert len(wins) == 1                       # all three games are in one week
    starts = [s for s, _ in wins]
    assert starts == sorted(starts)             # date order
    assert H.windows(THREE, 2019) == []


def test_windows_cover_every_game_exactly_once():
    g = _games([(i, f"2020-01-{i:02d}", 1, 2, 70, 60, np.nan, np.nan)
                for i in range(1, 29)])
    wins = H.windows(g, 2020)
    seen = [gid for s, e in wins
            for gid in g[(g["date"] >= s) & (g["date"] < e)]["game_id"]]
    assert sorted(seen) == sorted(g["game_id"])


def test_harness_hides_outcomes_and_lines_from_the_model(monkeypatch):
    seen = {}

    def predict(store, games):
        seen["cols"] = list(games.columns)
        seen["now"] = store.now
        return pd.DataFrame({"game_id": games["game_id"],
                             "pred_home": 70.0, "pred_away": 60.0})

    mod = type("M", (), {"MODEL_NAME": "probe", "predict": staticmethod(predict)})
    monkeypatch.setattr(H, "load_model", lambda name: H.Loaded("probe", mod))
    preds = H.run("probe", seasons=[2020], games=THREE, verbose=False)
    assert seen["cols"] == list(G.PREGAME_COLS)
    assert not {"home_score", "away_score", "spread_close"} & set(seen["cols"])
    assert seen["now"] == pd.Timestamp("2020-01-06")
    assert sorted(preds["game_id"]) == [1, 2, 3]
    assert list(preds.columns) == ["game_id", "season", "date", "pred_home",
                                   "pred_away", "model"]


def test_harness_drops_predictions_for_games_outside_the_window(monkeypatch):
    def predict(store, games):
        # one legitimate row plus one for a game that is not in this window
        return pd.DataFrame({"game_id": [games["game_id"].iloc[0], 99],
                             "pred_home": [70.0, 70.0], "pred_away": [60.0, 60.0]})

    mod = type("M", (), {"MODEL_NAME": "stray", "predict": staticmethod(predict)})
    monkeypatch.setattr(H, "load_model", lambda name: H.Loaded("stray", mod))
    preds = H.run("stray", seasons=[2020], games=THREE, verbose=False)
    assert list(preds["game_id"]) == [1]


def test_harness_calls_the_class_hooks_in_order(monkeypatch):
    calls = []

    class Model:
        def fit(self, store):
            calls.append(("fit", store.season))

        def predict(self, store, games):
            calls.append(("predict", store.now))
            return pd.DataFrame({"game_id": games["game_id"],
                                 "pred_home": 70.0, "pred_away": 60.0})

        def update(self, store, games):
            calls.append(("update", store.now))

    mod = type("M", (), {"MODEL_NAME": "stateful", "Model": Model})
    monkeypatch.setattr(H, "load_model", lambda name: H.Loaded("stateful", mod))
    H.run("stateful", seasons=[2020], games=THREE, verbose=False)
    assert [c[0] for c in calls] == ["fit", "predict", "update"]


def test_model_season_scope_is_respected():
    mod = type("M", (), {"MODEL_NAME": "scoped", "SEASONS": (2099,),
                         "predict": staticmethod(lambda store, games: None)})
    loaded = H.Loaded("scoped", mod)
    assert loaded.allowed(2099) and not loaded.allowed(2020)


# ---------------------------------------------------------------- b_line

def test_b_line_algebra_inverts_the_spread_and_total():
    st = Store(THREE, now="2020-01-06", season=2020)
    out = b_line.predict(st, THREE[list(G.PREGAME_COLS)])
    out = out.set_index("game_id")
    # game 1: spread -8 (home favored by 8), total 148 -> 78 / 70
    assert out.loc[1, "pred_home"] == pytest.approx(78.0)
    assert out.loc[1, "pred_away"] == pytest.approx(70.0)
    # game 2: spread +2 (away favored by 2), total 130 -> 64 / 66
    assert out.loc[2, "pred_home"] == pytest.approx(64.0)
    assert out.loc[2, "pred_away"] == pytest.approx(66.0)
    # the implied margin is always -spread and the implied total is always the total
    for gid, sp, tt in ((1, -8.0, 148.0), (2, 2.0, 130.0), (3, -6.0, 171.0)):
        assert out.loc[gid, "pred_home"] - out.loc[gid, "pred_away"] == pytest.approx(-sp)
        assert out.loc[gid, "pred_home"] + out.loc[gid, "pred_away"] == pytest.approx(tt)


def test_b_line_declines_games_without_both_numbers():
    g = THREE.copy()
    g.loc[g["game_id"] == 2, "total_close"] = np.nan
    g.loc[g["game_id"] == 3, "spread_close"] = np.nan
    st = Store(g, now="2020-01-06", season=2020)
    out = b_line.predict(st, g[list(G.PREGAME_COLS)])
    assert list(out["game_id"]) == [1]


# ---------------------------------------------------------------- games helpers

def test_cbbd_sign_repair_flips_an_outvoted_row():
    df = pd.DataFrame({"gameId": [1, 1, 1],
                       "provider": ["consensus", "teamrankings", "numberfire"],
                       "spread": [11.5, -11.5, -11.0]})
    out = G._cbbd_sign_repair(df)
    assert out.loc[0, "spread"] == pytest.approx(-11.5)
    assert bool(out.loc[0, "_flipped"]) and not out.loc[1:, "_flipped"].any()


def test_cbbd_sign_repair_drops_an_unresolvable_pair():
    df = pd.DataFrame({"gameId": [1, 1], "provider": ["consensus", "Bovada"],
                       "spread": [7.0, -7.0]})
    out = G._cbbd_sign_repair(df)
    assert out["spread"].isna().all() and out["_dropped"].all()


def test_cbbd_sign_repair_leaves_a_lone_provider_and_small_spreads_alone():
    df = pd.DataFrame({"gameId": [1, 2, 2], "provider": ["ESPN BET", "consensus", "teamrankings"],
                       "spread": [9.0, 1.5, -1.5]})
    out = G._cbbd_sign_repair(df)
    assert out["spread"].tolist() == [9.0, 1.5, -1.5]
    assert not out["_flipped"].any() and not out["_dropped"].any()


def test_rest_days_are_capped_and_null_on_the_first_game():
    sched = pd.DataFrame({
        "game_id": [1, 2, 3],
        "date": pd.to_datetime(["2020-01-01", "2020-01-04", "2020-02-01"]),
        "home_id": [10, 10, 10], "away_id": [20, 30, 40],
    })
    rest = G._rest(sched)
    assert np.isnan(rest["rest_home"].iloc[0])        # season opener
    assert rest["rest_home"].iloc[1] == 3.0
    assert rest["rest_home"].iloc[2] == G.MAX_REST    # 28 days, capped at 10
    assert rest["rest_away"].isna().all()             # every away team's first game
