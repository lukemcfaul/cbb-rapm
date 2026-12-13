"""Unit tests for the state-space bake-off model (hoops.exp.models.statespace).

Tiny synthetic frames only. The `Store` is pointed at an empty directory, so the
box-score and preseason accessors return their documented empty frames and nothing
here touches `data/mbb/`.
"""
import numpy as np
import pandas as pd
import pytest

from hoops.exp import games as G
from hoops.exp.models import statespace as SS
from hoops.exp.store import Store

POSS = 67.0      # the possession count the pace filter sits at with no box scores


def _store(games: pd.DataFrame, now, tmp_path, season=2020) -> Store:
    return Store(games, raw_dir=tmp_path, now=now, season=season)


def _frame(rows) -> pd.DataFrame:
    """Canonical-shaped game table from (game_id, date, home, away, hs, as, neutral)."""
    df = pd.DataFrame(rows, columns=["game_id", "date", "home_id", "away_id",
                                     "home_score", "away_score", "neutral"])
    df["date"] = pd.to_datetime(df["date"])
    df["season"] = 2020
    df["conf_game"] = False
    df["rest_home"] = np.nan
    df["rest_away"] = np.nan
    df["spread_close"] = np.nan
    df["total_close"] = np.nan
    df["line_source"] = None
    return df[list(G.COLS)]


# ------------------------------------------------------- the Kalman algebra

def test_information_form_update_matches_the_textbook_kalman_update():
    """`_update` must be the exact covariance-form filter, not an approximation."""
    rng = np.random.default_rng(7)
    m = SS.Model()
    m._slots(np.array([1, 2, 3], dtype="int64"))
    n = len(m.x)
    A = rng.normal(size=(n, n))
    m.P = A @ A.T + np.eye(n) * 5.0
    m.x = rng.normal(size=n) * 3.0
    x0, P0 = m.x.copy(), m.P.copy()

    idx = np.array([[SS.LEVEL, SS.HCA, 4, 7], [SS.LEVEL, SS.HCA, 6, 5]])
    coef = np.array([[1.0, 0.5, 1.0, -1.0], [1.0, -0.5, 1.0, -1.0]])
    y = np.array([104.0, 97.0])
    R = np.array([150.0, 180.0])

    m._update(idx, coef, y, R)

    H = np.zeros((2, n))
    for r in range(2):
        H[r, idx[r]] = coef[r]
    S = H @ P0 @ H.T + np.diag(R)
    K = P0 @ H.T @ np.linalg.inv(S)
    assert m.x == pytest.approx(x0 + K @ (y - H @ x0), abs=1e-8)
    assert m.P == pytest.approx(P0 - K @ H @ P0, abs=1e-7)


def test_drift_only_moves_the_variance():
    m = SS.Model()
    m._slots(np.array([1, 2], dtype="int64"))
    x0, d0 = m.x.copy(), np.diag(m.P).copy()
    off0 = m.P[SS.LEVEL, SS.HCA]
    m._drift(3.0)
    assert m.x == pytest.approx(x0)                      # a random walk: mean unchanged
    assert np.diag(m.P) == pytest.approx(d0 + m._q(3.0))
    assert m.P[SS.LEVEL, SS.HCA] == pytest.approx(off0)  # off-diagonals untouched


# ------------------------------------------------------------ does it learn?

def _round_robin(teams, o, d, level, hca, start, repeats):
    """Noiseless games generated from a known state, two full home-and-away cycles."""
    rows, gid, day = [], 1, pd.Timestamp(start)
    for _ in range(repeats):
        for i, h in enumerate(teams):
            for j, a in enumerate(teams):
                if i == j:
                    continue
                eff_h = level + hca / 2 + o[i] - d[j]
                eff_a = level - hca / 2 + o[j] - d[i]
                rows.append((gid, day, h, a, eff_h * POSS / 100, eff_a * POSS / 100,
                             False))
                gid += 1
            day += pd.Timedelta(days=3)
    return _frame(rows)


def test_filter_recovers_known_team_strengths(tmp_path):
    teams = [11, 12, 13, 14, 15, 16]
    o = np.array([6.0, 3.0, 0.0, -1.0, -4.0, -4.0])
    d = np.array([-3.0, 1.0, 5.0, 0.0, -2.0, -1.0])
    level, hca = 101.0, 4.0
    games = _round_robin(teams, o, d, level, hca, "2019-11-05", 6)

    m = SS.Model(q_team=0.0, q_season=0.0)
    end = games["date"].max() + pd.Timedelta(days=1)
    ask = _frame([(90001, end, 11, 15, 0, 0, False),
                  (90002, end, 16, 12, 0, 0, False),
                  (90003, end, 13, 14, 0, 0, True)])
    out = m.predict(_store(pd.concat([games, ask]), end, tmp_path), ask[list(G.PREGAME_COLS)])

    want = []
    for h, a, neu in ((11, 15, False), (16, 12, False), (13, 14, True)):
        i, j = teams.index(h), teams.index(a)
        bump = 0.0 if neu else hca
        want.append((bump + o[i] + d[i] - o[j] - d[j]) * POSS / 100)
    got = (out["pred_home"] - out["pred_away"]).to_numpy()
    assert got == pytest.approx(np.array(want), abs=0.6)


def test_posterior_variance_shrinks_as_games_arrive(tmp_path):
    teams = [21, 22, 23, 24]
    o = np.zeros(4)
    d = np.zeros(4)
    games = _round_robin(teams, o, d, 100.0, 4.0, "2019-11-05", 5)
    ask = _frame([(90011, games["date"].max() + pd.Timedelta(days=1), 21, 22, 0, 0, False)])
    pre = ask[list(G.PREGAME_COLS)]

    m = SS.Model(q_team=0.0)
    first = games["date"].min()
    m.predict(_store(games, first, tmp_path), pre)      # nothing absorbed yet
    wide = np.diag(m.P)[SS.NGLOBAL:].mean()
    m.predict(_store(games, ask["date"].iloc[0], tmp_path), pre)
    tight = np.diag(m.P)[SS.NGLOBAL:].mean()
    assert tight < wide / 2


# --------------------------------------------------------------- leak safety

def test_a_game_on_the_window_start_is_not_absorbed(tmp_path):
    games = _frame([(1, "2020-01-06", 10, 20, 70, 65, False),
                    (2, "2020-01-07", 30, 40, 80, 60, False),
                    (3, "2020-01-13", 10, 40, 75, 70, False)])
    m = SS.Model()
    ask = games[games["game_id"] == 3][list(G.PREGAME_COLS)]
    m.predict(_store(games, "2020-01-13", tmp_path), ask)
    assert m.lg_cnt == 2        # games 1 and 2 only; game 3 is the one being predicted

    m2 = SS.Model()
    ask2 = games[games["game_id"] == 2][list(G.PREGAME_COLS)]
    m2.predict(_store(games, "2020-01-07", tmp_path), ask2)
    assert m2.lg_cnt == 1       # the 06 game, not the 07 one it is predicting


def test_predict_returns_one_row_per_game_with_a_predictive_sd(tmp_path):
    games = _frame([(1, "2020-01-06", 10, 20, 70, 65, False),
                    (2, "2020-01-13", 30, 40, 80, 60, True),
                    (3, "2020-01-13", 10, 40, 75, 70, False)])
    ask = games[games["date"] == "2020-01-13"][list(G.PREGAME_COLS)].reset_index(drop=True)
    SS.PRED_SD.clear()
    out = SS.Model().predict(_store(games, "2020-01-13", tmp_path), ask)
    assert list(out.columns) == ["game_id", "pred_home", "pred_away"]
    assert sorted(out["game_id"]) == [2, 3]
    assert np.isfinite(out[["pred_home", "pred_away"]].to_numpy()).all()
    assert (out[["pred_home", "pred_away"]].to_numpy() > 30).all()
    sd = [SS.PRED_SD[g] for g in (2, 3)]
    assert all(np.isfinite(s) and 5.0 < s < 40.0 for s in sd)


def test_neutral_games_get_no_home_bump(tmp_path):
    games = _frame([(1, "2020-01-06", 10, 20, 70, 65, False)])
    # 50 and 51 are new to the filter, so they carry identical priors and the only
    # thing that can separate them is the venue
    ask = _frame([(2, "2020-01-13", 50, 51, 0, 0, False),
                  (3, "2020-01-13", 50, 51, 0, 0, True)])[list(G.PREGAME_COLS)]
    out = SS.Model().predict(_store(pd.concat([games, ask]), "2020-01-13", tmp_path), ask)
    margin = (out["pred_home"] - out["pred_away"]).to_numpy()
    assert margin[0] > margin[1]
    assert margin[1] == pytest.approx(0.0, abs=1e-9)   # identical teams, no venue edge


# --------------------------------------------------------- season transition

def test_season_transition_shrinks_the_state_and_reopens_the_variance(tmp_path):
    m = SS.Model(carry0=0.5, carry1=0.0, q_season=30.0, q_season_ret=0.0)
    m.cur_season = 2019
    m._slots(np.array([1, 2], dtype="int64"))
    m.x[SS.NGLOBAL:] = np.array([8.0, -4.0, -2.0, 6.0])
    m.P[np.diag_indices_from(m.P)] = 2.0
    st = _store(_frame([(1, "2020-01-06", 1, 2, 70, 65, False)]), "2020-01-06", tmp_path)

    m._season_transition(st, 2020)

    # preseason() is empty here, so the carry weight is carry0 and the target is 0
    assert m.x[SS.NGLOBAL:] == pytest.approx([4.0, -2.0, -1.0, 3.0])
    assert np.diag(m.P)[SS.NGLOBAL:] == pytest.approx([0.5 ** 2 * 2.0 + 30.0] * 4)
    assert m.cur_season == 2020
    assert m.lg_cnt == 0 and not m.pace_cnt.any()


def test_a_team_never_seen_before_starts_below_average_and_uncertain():
    m = SS.Model(new_team=-4.0, p_new=90.0)
    m._slots(np.array([99], dtype="int64"))
    o, d = m.x[SS.NGLOBAL], m.x[SS.NGLOBAL + 1]
    assert o + d == pytest.approx(-4.0)
    assert np.diag(m.P)[SS.NGLOBAL:] == pytest.approx([90.0, 90.0])
