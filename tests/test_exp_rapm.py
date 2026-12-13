"""Synthetic tests for the as-of lineup RAPM engine (`hoops.exp.players_stint`).

Nothing here reads the data lake. Every frame is hand-built, small enough to
check by eye, and the two that matter most are the leakage pins:

* `test_future_rows_cannot_change_an_as_of_fit` - the as-of fit is taken by
  zeroing the weights of later rows on a whole-season design, and this asserts
  that it equals a design built from the prefix alone;
* `test_a_player_with_no_as_of_rows_gets_exactly_his_prior` - the consequence
  that makes the whole-season column index safe.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hoops.exp import players_stint as PS          # noqa: E402
from hoops.exp.foresight import Foresight          # noqa: E402
from hoops.exp.store import Store                  # noqa: E402


# ------------------------------------------------------------------ fixtures

def stint_frame(rows) -> pd.DataFrame:
    """rows = (date, game_id, home_lineup, away_lineup, home_pts, away_pts, poss)."""
    recs = []
    for i, (date, gid, hl, al, hp, ap, poss) in enumerate(rows):
        recs.append({"game_id": gid, "date": pd.Timestamp(date), "season": 2026,
                     "stint": i, "seconds": 60.0 * poss,
                     "home_team_id": 1, "away_team_id": 2,
                     "home_lineup": list(hl), "away_lineup": list(al),
                     "home_pts": float(hp), "away_pts": float(ap),
                     "home_poss": float(poss), "away_poss": float(poss),
                     "n_home": len(hl), "n_away": len(al),
                     "clean_seg": len(hl) == 5 and len(al) == 5, "clean_game": True})
    return pd.DataFrame(recs).sort_values(["date", "game_id", "stint"],
                                          ignore_index=True)


def synthetic_season(n_games: int = 40, n_players: int = 40, seed: int = 0,
                     start: str = "2025-11-03") -> tuple[pd.DataFrame, np.ndarray]:
    """A league of `n_players` with known O/D skill, played out in 10-poss stints."""
    rng = np.random.default_rng(seed)
    skill = rng.normal(0, 2.0, n_players)
    rows = []
    day = pd.Timestamp(start)
    for g in range(n_games):
        hl = list(rng.choice(n_players // 2, 5, replace=False))
        al = list(rng.choice(n_players // 2, 5, replace=False) + n_players // 2)
        for k in range(8):
            poss = 10.0
            edge = (skill[hl].sum() - skill[al].sum()) / 100.0 * poss
            hp = 10 + edge / 2 + rng.normal(0, 0.5)
            ap = 10 - edge / 2 + rng.normal(0, 0.5)
            rows.append((day + pd.Timedelta(days=g), 1000 + g, hl, al, hp, ap, poss))
    return stint_frame(rows), skill


D1 = {1, 2}
TEAM = {}       # empty athlete_team -> every athlete counts as D1


# ------------------------------------------------------- the score step function

def test_step_value_is_a_monotone_step_anchored_at_zero():
    t = np.array([0.0, 100.0, 100.0, 300.0])
    v = np.array([0.0, 5.0, 3.0, 11.0])          # 3 at t=100 is a stale reading
    at = np.array([0.0, 50.0, 100.0, 200.0, 300.0, 400.0])
    got = PS._step_value(t, v, at)
    assert list(got) == [0.0, 0.0, 5.0, 5.0, 11.0, 11.0]


def test_segment_points_telescope_to_the_final_score():
    t = np.array([0.0, 240.0, 600.0, 2400.0])
    v = np.array([0.0, 12.0, 30.0, 71.0])
    at = np.array([0.0, 240.0, 600.0, 1200.0, 2400.0])
    s = PS._step_value(t, v, at)
    assert np.isclose(np.diff(s).sum(), 71.0)


# -------------------------------------------------------------------- design

def test_design_shape_response_and_weights():
    st = stint_frame([("2025-11-03", 1, [1, 2, 3, 4, 5], [6, 7, 8, 9, 10], 12, 8, 10.0)])
    d = PS.Design(st, D1, TEAM)
    assert d.players == list(range(1, 11))
    assert d.n_players == 11                       # ten players plus the non-D1 column
    assert d.X.shape == (2, d.n_cols)
    # home-offence row: five O, five opposing D, the hca flag and the intercept
    assert d.X[0].nnz == 12 and d.X[1].nnz == 11
    assert d.X[0, d.hca_col] == 1 and d.X[1, d.hca_col] == 0
    assert d.X[0, d.int_col] == 1 and d.X[1, d.int_col] == 1
    assert np.allclose(d.y, [120.0, 80.0])         # 100 * pts / poss
    assert np.allclose(d.w, [10.0, 10.0])


def test_zero_possession_sides_are_dropped_by_weight_not_by_row():
    st = stint_frame([("2025-11-03", 1, [1, 2, 3, 4, 5], [6, 7, 8, 9, 10], 2, 0, 0.0)])
    d = PS.Design(st, D1, TEAM)
    assert d.X.shape[0] == 2
    assert np.allclose(d.w, [0.0, 0.0])
    assert np.all(np.isfinite(d.y))


def test_a_segment_the_feed_reports_with_four_players_still_builds():
    st = stint_frame([("2025-11-03", 1, [1, 2, 3, 4], [6, 7, 8, 9, 10], 10, 10, 10.0)])
    d = PS.Design(st, D1, TEAM)
    assert d.X[0].nnz == 11                        # four O, five D, hca, intercept
    assert not bool(st["clean_seg"].iloc[0])


def test_minutes_before_counts_only_earlier_segments():
    st = stint_frame([("2025-11-03", 1, [1, 2, 3, 4, 5], [6, 7, 8, 9, 10], 10, 10, 10.0),
                      ("2025-11-10", 2, [1, 2, 3, 4, 5], [6, 7, 8, 9, 10], 10, 10, 10.0)])
    d = PS.Design(st, D1, TEAM)
    early = d.minutes_before("2025-11-05")
    late = d.minutes_before("2025-11-20")
    assert np.isclose(early[d.col_of[1]], 600.0)
    assert np.isclose(late[d.col_of[1]], 1200.0)


# ------------------------------------------------------------------- leakage

def test_future_rows_cannot_change_an_as_of_fit():
    """The whole-season design with later weights zeroed == a prefix-only design."""
    full, _ = synthetic_season(n_games=30, seed=1)
    cut = pd.Timestamp("2025-11-18")
    d_full = PS.Design(full, D1, TEAM)
    d_pre = PS.Design(full[full["date"] < cut].reset_index(drop=True), D1, TEAM)
    sol_full = d_full.solve(d_full.weights_before(cut), 500.0, rtol=1e-10, maxiter=4000)
    sol_pre = d_pre.solve(d_pre.w, 500.0, rtol=1e-10, maxiter=4000)
    shared = sorted(set(d_pre.col_of) & set(d_full.col_of))
    assert len(shared) > 10
    a = np.array([sol_full[d_full.col_of[p]] for p in shared])
    b = np.array([sol_pre[d_pre.col_of[p]] for p in shared])
    assert np.allclose(a, b, atol=1e-4)


def test_a_player_with_no_as_of_rows_gets_exactly_his_prior():
    st = stint_frame([("2025-11-03", 1, [1, 2, 3, 4, 5], [6, 7, 8, 9, 10], 12, 8, 10.0),
                      ("2025-12-20", 2, [1, 2, 3, 4, 99], [6, 7, 8, 9, 10], 12, 8, 10.0)])
    d = PS.Design(st, D1, TEAM)
    prior = np.zeros(d.n_cols)
    prior[d.col_of[99]] = 3.5                      # player 99 debuts in December
    sol = d.solve(d.weights_before("2025-11-10"), 1000.0, prior)
    assert np.isclose(sol[d.col_of[99]], 3.5, atol=1e-8)


def test_weights_before_is_strict():
    st = stint_frame([("2025-11-03", 1, [1, 2, 3, 4, 5], [6, 7, 8, 9, 10], 10, 10, 10.0)])
    d = PS.Design(st, D1, TEAM)
    assert d.weights_before("2025-11-03").sum() == 0.0      # the game itself is excluded
    assert d.weights_before("2025-11-04").sum() == 20.0


# -------------------------------------------------------------------- the fit

def test_ridge_recovers_known_skill_on_noiseless_data():
    st, skill = synthetic_season(n_games=120, seed=3)
    d = PS.Design(st, D1, TEAM)
    sol = d.solve(d.w, 50.0, rtol=1e-10, maxiter=4000)
    c = d.coefs(sol, d.w)
    net = np.array([c["orapm"][d.col_of[p]] + c["drapm"][d.col_of[p]]
                    for p in d.players])
    truth = np.array([skill[p] for p in d.players])
    assert np.corrcoef(net, truth)[0, 1] > 0.8


def test_a_heavier_penalty_shrinks_harder():
    st, _ = synthetic_season(n_games=60, seed=4)
    d = PS.Design(st, D1, TEAM)
    light = d.coefs(d.solve(d.w, 100.0), d.w)["orapm"][:-1]
    heavy = d.coefs(d.solve(d.w, 10000.0), d.w)["orapm"][:-1]
    assert np.std(heavy) < np.std(light)


def test_cv_lambda_returns_a_grid_value():
    st, _ = synthetic_season(n_games=60, seed=5)
    d = PS.Design(st, D1, TEAM)
    assert d.cv_lambda(d.w) in PS.LAMBDA_GRID


def test_cv_lambda_falls_back_when_there_is_nothing_to_score():
    st, _ = synthetic_season(n_games=2, seed=6)
    d = PS.Design(st, D1, TEAM)
    assert d.cv_lambda(d.w) == PS.LAMBDA_DEFAULT


def test_defence_coefficients_are_negated_to_higher_is_better():
    st = stint_frame([("2025-11-03", 1, [1, 2, 3, 4, 5], [6, 7, 8, 9, 10], 20, 0, 10.0)]
                     * 1)
    d = PS.Design(st, D1, TEAM)
    sol = d.solve(d.w, 10.0, rtol=1e-10, maxiter=2000)
    c = d.coefs(sol, d.w)
    # the away five conceded 200 per 100: their D rating must be negative
    assert c["drapm"][d.col_of[6]] < 0 < c["orapm"][d.col_of[1]]


# ------------------------------------------------------------------ non-D1

def test_non_d1_players_collapse_into_one_shared_column():
    st = stint_frame([("2025-11-03", 1, [1, 2, 3, 4, 5], [6, 7, 8, 9, 10], 10, 10, 10.0)])
    team = {p: (1 if p <= 5 else 99) for p in range(1, 11)}     # 99 is not in D1
    d = PS.Design(st, {1}, team)
    assert d.players == [1, 2, 3, 4, 5]
    assert d.non_d1_col == 5
    assert d.X[0, d.n_players + d.non_d1_col] == 5.0           # all five share it


def test_synthetic_athlete_ids_are_never_published():
    st = stint_frame([("2025-11-03", 1, [1, 2, 3, 4, -7], [6, 7, 8, 9, 10],
                       10, 10, 10.0)])
    d = PS.Design(st, D1, TEAM)
    assert -7 not in d.col_of


# -------------------------------------------------------------- the calibrator

def _finished(ids, hs, as_):
    return pd.DataFrame({"game_id": ids, "home_score": hs, "away_score": as_})


def test_calibrator_learns_an_under_dispersion_slope():
    cal = PS.Calibrator(pseudo=0.0)
    rng = np.random.default_rng(0)
    ids, hs, as_ = [], [], []
    for i in range(400):
        raw = float(rng.normal(0, 5))
        cal.remember(i, raw, 140.0, False)
        actual = 2.0 * raw                        # the truth is twice the projection
        ids.append(i); hs.append(70 + actual / 2); as_.append(70 - actual / 2)
    cal.observe(_finished(ids, hs, as_))
    k = cal.par[0][0]
    assert 1.8 < k < 2.2
    m, _ = cal.apply(10.0, 140.0, False)
    assert 18.0 < m < 22.0


def test_calibrator_is_shrunk_toward_no_correction():
    cal = PS.Calibrator(pseudo=1000.0)
    ids, hs, as_ = [], [], []
    for i in range(50):
        cal.remember(i, 5.0 if i % 2 else -5.0, 140.0, False)
        actual = (5.0 if i % 2 else -5.0) * 2.0
        ids.append(i); hs.append(70 + actual / 2); as_.append(70 - actual / 2)
    cal.observe(_finished(ids, hs, as_))
    assert cal.par[0][0] < 1.1                    # 50 games cannot move it far


def test_calibrator_keeps_maturity_buckets_apart():
    cal = PS.Calibrator(pseudo=0.0)
    ids, hs, as_ = [], [], []
    for i in range(200):
        bucket = i % 2
        raw = 4.0 if i % 4 < 2 else -4.0
        cal.remember(i, raw, 140.0, False, bucket)
        actual = raw * (3.0 if bucket == 0 else 1.0)
        ids.append(i); hs.append(70 + actual / 2); as_.append(70 - actual / 2)
    cal.observe(_finished(ids, hs, as_))
    # bucket 0's truth is 3x the projection (clipped at 2.5), bucket 1's is 1x
    assert cal.par[0][0] >= 2.4
    assert 0.9 < cal.par[1][0] < 1.1


def test_calibrator_never_grades_a_game_twice_and_stores_raw_margins():
    cal = PS.Calibrator(pseudo=0.0)
    for i in range(100):
        cal.remember(i, 1.0, 140.0, False)
    fin = _finished(list(range(100)), [75.0] * 100, [70.0] * 100)
    cal.observe(fin)
    first = cal.par[0]
    cal.observe(fin)                              # the same frame again
    assert cal.par[0] == first
    assert len(cal.rows[0]) == 100


def test_calibrator_corrects_the_total_separately_from_the_margin():
    cal = PS.Calibrator(pseudo=0.0)
    ids, hs, as_ = [], [], []
    for i in range(200):
        cal.remember(i, 0.0, 140.0, False)
        ids.append(i); hs.append(75.0); as_.append(75.0)     # real total 150
    cal.observe(_finished(ids, hs, as_))
    _, t = cal.apply(0.0, 140.0, False)
    assert np.isclose(t, 150.0, atol=0.5)


def test_an_infinite_pseudo_count_disables_the_calibrator():
    cal = PS.Calibrator(pseudo=float("inf"))
    ids, hs, as_ = [], [], []
    for i in range(300):
        cal.remember(i, 5.0, 140.0, False)
        ids.append(i); hs.append(90.0); as_.append(60.0)
    cal.observe(_finished(ids, hs, as_))
    assert cal.apply(7.0, 140.0, False) == (7.0, 140.0)


# ---------------------------------------------------------------- the minutes

def player_games(rows) -> pd.DataFrame:
    """rows = (game_id, date, team_id, athlete_id, played, minutes)."""
    df = pd.DataFrame(rows, columns=["game_id", "date", "team_id", "athlete_id",
                                     "played", "minutes"])
    df["date"] = pd.to_datetime(df["date"])
    df["season"] = 2026
    df["name"] = df["athlete_id"].astype(str)
    df["min_share"] = df["minutes"] / 200.0
    df["spine"] = True
    return df


def _model(pg: pd.DataFrame, foresight: bool) -> PS.StintModel:
    m = PS.StintModel(foresight=foresight, calibrate=False)
    m.fs = Foresight(player_games=pg)
    return m


def _store() -> Store:
    g = pd.DataFrame({"game_id": [1, 2, 3], "date": pd.to_datetime(
        ["2025-11-03", "2025-11-05", "2025-11-12"]), "season": 2026,
        "home_id": 1, "away_id": 2, "home_score": 70, "away_score": 60,
        "neutral": False, "conf_game": False, "rest_home": 3.0, "rest_away": 3.0,
        "spread_close": -5.0, "total_close": 140.0, "line_source": "x"})
    return Store(games=g, now=pd.Timestamp("2025-11-10"), season=2026)


ROTATION = [(1, "2025-11-03", 1, 101, True, 35.0), (1, "2025-11-03", 1, 102, True, 35.0),
            (1, "2025-11-03", 1, 103, True, 30.0), (1, "2025-11-03", 1, 104, True, 30.0),
            (1, "2025-11-03", 1, 105, True, 30.0), (1, "2025-11-03", 1, 106, True, 20.0),
            (1, "2025-11-03", 1, 107, True, 20.0),
            (2, "2025-11-05", 1, 101, True, 35.0), (2, "2025-11-05", 1, 102, True, 35.0),
            (2, "2025-11-05", 1, 103, True, 30.0), (2, "2025-11-05", 1, 104, True, 30.0),
            (2, "2025-11-05", 1, 105, True, 30.0), (2, "2025-11-05", 1, 106, True, 20.0),
            (2, "2025-11-05", 1, 107, True, 20.0)]


def test_blind_minutes_are_the_trailing_shares_scaled_to_200():
    m = _model(player_games(ROTATION), foresight=False)
    mins = m.minutes(_store(), 1, 3)
    assert np.isclose(sum(mins.values()), 200.0)
    assert mins[101] > mins[106]
    assert set(mins) == {101, 102, 103, 104, 105, 106, 107}


def test_foresight_zeroes_the_absent_and_reallocates_his_minutes():
    pg = pd.concat([player_games(ROTATION),
                    player_games([(3, "2025-11-12", 1, a, a != 101, 0.0 if a == 101
                                   else 30.0) for a in range(101, 108)])],
                   ignore_index=True)
    blind = _model(pg, foresight=False).minutes(_store(), 1, 3)
    fore = _model(pg, foresight=True).minutes(_store(), 1, 3)
    assert blind[101] > 30.0 and fore[101] == 0.0
    assert np.isclose(sum(fore.values()), 200.0)
    assert fore[106] > blind[106]                 # his minutes went to the rest


def test_foresight_does_not_invent_bench_players_who_only_dressed():
    pg = pd.concat([player_games(ROTATION),
                    player_games([(3, "2025-11-12", 1, a, True, 20.0)
                                  for a in list(range(101, 108)) + [199]])],
                   ignore_index=True)
    fore = _model(pg, foresight=True).minutes(_store(), 1, 3)
    assert 199 not in fore                        # a blow-out bench cameo is not news


def test_foresight_falls_back_to_blind_when_nobody_dressed_is_recognised():
    pg = pd.concat([player_games(ROTATION),
                    player_games([(3, "2025-11-12", 1, 900 + i, True, 25.0)
                                  for i in range(8)])], ignore_index=True)
    blind = _model(pg, foresight=False).minutes(_store(), 1, 3)
    fore = _model(pg, foresight=True).minutes(_store(), 1, 3)
    assert fore == blind


def test_a_team_with_no_history_at_all_gets_no_minutes():
    m = _model(player_games(ROTATION), foresight=False)
    assert m.minutes(_store(), 77, 3) == {}


# -------------------------------------------------------------- the id mapping

def test_cbbd_game_map_joins_on_date_plus_or_minus_one_day():
    subs = pd.DataFrame({"gameId": [10, 11], "teamId": [5, 6], "opponentId": [6, 5],
                         "startDate": ["2023-11-07T01:00:00.000Z",
                                       "2023-11-07T01:00:00.000Z"]})
    games = pd.DataFrame({"game_id": [900], "date": [pd.Timestamp("2023-11-07")],
                          "home_id": [50], "away_id": [60]})
    got = PS.cbbd_game_map(subs, {"5": 50, "6": 60}, games)
    assert set(got["game_id"]) == {900} and len(got) == 2


def test_cbbd_game_map_refuses_a_pair_that_never_met():
    subs = pd.DataFrame({"gameId": [10], "teamId": [5], "opponentId": [7],
                         "startDate": ["2023-11-07T01:00:00.000Z"]})
    games = pd.DataFrame({"game_id": [900], "date": [pd.Timestamp("2023-11-07")],
                          "home_id": [50], "away_id": [60]})
    assert PS.cbbd_game_map(subs, {"5": 50, "7": 70}, games).empty


# ------------------------------------------------------------------ bootstrap

def test_clustered_ci_brackets_a_known_rate():
    rng = np.random.default_rng(0)
    wins = (rng.random(4000) < 0.55).astype(float)
    dates = np.repeat(np.arange(200), 20)
    lo, hi, p = PS.clustered_ci(wins, dates, n=400)
    assert lo < 55.0 < hi and p > 0.9


def test_clustered_ci_is_wider_than_an_independent_interval():
    rng = np.random.default_rng(1)
    day = (rng.random(100) < 0.5)                 # whole days win or lose together
    wins = np.repeat(day, 20).astype(float)
    dates = np.repeat(np.arange(100), 20)
    lo, hi, _ = PS.clustered_ci(wins, dates, n=400)
    assert hi - lo > 10.0                          # clustering is visible


def test_paired_ci_signs_a_known_difference():
    rng = np.random.default_rng(2)
    a = rng.normal(0, 10, 2000)
    b = a / 2.0
    out = PS.paired_ci(a, b, np.repeat(np.arange(100), 20), n=400)
    assert out["delta"] > 0 and out["ci"][0] > 0 and out["p_a_worse"] == 1.0


def test_ats_counts_only_decided_bets():
    pred = np.array([5.0, -5.0, 0.0])
    line = np.array([0.0, 0.0, 0.0])
    actual = np.array([3.0, -3.0, 0.0])           # the third is a push
    w, idx = PS.ats(pred, line, actual, 0.0)
    assert list(w) == [1.0, 1.0] and list(idx) == [0, 1]


def test_ats_respects_the_edge_threshold():
    pred = np.array([1.0, 9.0])
    line = np.array([0.0, 0.0])
    actual = np.array([-4.0, 4.0])
    w, idx = PS.ats(pred, line, actual, 4.0)
    assert list(idx) == [1] and list(w) == [1.0]


# ----------------------------------------------------------------- the screen

def test_load_stints_screen_drops_only_the_broken_segments(tmp_path, monkeypatch):
    st = stint_frame([("2025-11-03", 1, [1, 2, 3, 4, 5], [6, 7, 8, 9, 10], 10, 10, 10.0),
                      ("2025-11-04", 2, [1, 2, 3, 4], [6, 7, 8, 9, 10], 10, 10, 10.0)])
    p = tmp_path / "stints_exp_2026.parquet"
    st[PS.STINT_COLS].to_parquet(p, index=False)
    monkeypatch.setattr(PS, "STINT_PATH", str(tmp_path / "stints_exp_{season}.parquet"))
    assert len(PS.load_stints(2026, screen=True)) == 1
    assert len(PS.load_stints(2026, screen=False)) == 2


def test_load_stints_says_so_when_the_table_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(PS, "STINT_PATH", str(tmp_path / "stints_exp_{season}.parquet"))
    with pytest.raises(FileNotFoundError, match="players_stint build"):
        PS.load_stints(2026)
