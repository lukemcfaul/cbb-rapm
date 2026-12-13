"""Unit tests for the bottom-up roster model (`hoops.exp.models.players`).

Synthetic frames only - nothing here reads the data lake. What is checked is the
arithmetic the model rests on: the score ridge recovers planted team effects, a
team's per-40 line really is the minutes-weighted mean of its players' lines (the
identity that lets a team-level map be applied to one player), the week-of-season
home edge is measured in the right direction, guarantee games are oriented
correctly, and the attrition table behaves.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hoops.exp.models import players_helpers as H  # noqa: E402


# ---------------------------------------------------------------- fixtures

def _round_robin(off, dfn, hca=3.0, level=70.0, rounds=6, seed=0):
    """A synthetic season: every team plays every other, twice per round."""
    rng = np.random.default_rng(seed)
    teams = list(off)
    rows = []
    gid = 0
    for _ in range(rounds):
        for h in teams:
            for a in teams:
                if h == a:
                    continue
                hs = level + hca / 2 + off[h] - dfn[a] + rng.normal(0, 4)
                as_ = level - hca / 2 + off[a] - dfn[h] + rng.normal(0, 4)
                rows.append((gid, h, a, hs, as_, False))
                gid += 1
    return pd.DataFrame(rows, columns=["game_id", "home_id", "away_id",
                                       "home_score", "away_score", "neutral"])


def _pbox(rows):
    """rows: (game_id, team_id, opp_id, athlete_id, minutes, pts, starter)."""
    out = []
    for gid, tid, opp, aid, mins, pts, start in rows:
        out.append({"game_id": gid, "game_date": pd.Timestamp("2016-01-01"),
                    "athlete_id": aid, "team_id": tid, "opponent_team_id": opp,
                    "minutes": mins, "did_not_play": False, "starter": start,
                    "field_goals_made": pts / 2.0, "field_goals_attempted": pts,
                    "points": pts, "three_point_field_goals_made": 0.0,
                    "three_point_field_goals_attempted": 0.0,
                    "free_throws_made": 0.0, "free_throws_attempted": 0.0,
                    "offensive_rebounds": 1.0, "defensive_rebounds": 2.0,
                    "assists": 1.0, "steals": 0.5, "blocks": 0.5,
                    "turnovers": 1.0, "fouls": 2.0})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- score ridge

def test_score_ridge_recovers_planted_effects():
    off = {1: 6.0, 2: 2.0, 3: -3.0, 4: -5.0, 5: 0.0, 6: 1.0}
    dfn = {1: 4.0, 2: -1.0, 3: 2.0, 4: -4.0, 5: 1.0, 6: -2.0}
    g = _round_robin(off, dfn, hca=3.0, level=70.0, rounds=14)
    r = H.score_ridge(g, lam=0.5)
    # effects are identified only up to a common shift of off and dfn together
    eo = pd.Series(r.off) - np.mean(list(r.off.values()))
    ed = pd.Series(r.dfn) - np.mean(list(r.dfn.values()))
    to = pd.Series(off) - np.mean(list(off.values()))
    td = pd.Series(dfn) - np.mean(list(dfn.values()))
    assert np.allclose(eo.reindex(to.index), to, atol=0.8)
    assert np.allclose(ed.reindex(td.index), td, atol=0.8)
    assert r.hca == pytest.approx(3.0, abs=0.5)
    assert r.level == pytest.approx(70.0, abs=0.5)


def test_score_ridge_prior_is_the_shrinkage_target():
    """With no games at all the prior is returned; with a huge penalty, likewise."""
    off = {1: 1.0, 2: -1.0}
    g = _round_robin(off, {1: 0.0, 2: 0.0}, rounds=1)
    prior = {1: 5.0, 2: -5.0}
    r = H.score_ridge(g, lam=1e9, prior_o=prior, prior_d={1: 0.0, 2: 0.0})
    assert r.off[1] == pytest.approx(5.0, abs=0.01)
    assert r.off[2] == pytest.approx(-5.0, abs=0.01)
    empty = H.score_ridge(pd.DataFrame(), hca0=3.9)
    assert empty.off == {} and empty.hca == pytest.approx(3.9)


def test_score_ridge_ignores_home_edge_at_neutral_sites():
    off = {1: 0.0, 2: 0.0}
    g = _round_robin(off, {1: 0.0, 2: 0.0}, hca=0.0, rounds=8, seed=3)
    g["neutral"] = True
    g["home_score"] = g["home_score"] + 10.0   # home "wins" by 10 at neutral sites
    r = H.score_ridge(g, lam=0.1)
    assert r.hca == pytest.approx(0.0, abs=1e-6)   # no non-neutral game to fit it


def test_score_ridge_weights_are_applied():
    off = {1: 0.0, 2: 0.0}
    g = _round_robin(off, {1: 0.0, 2: 0.0}, rounds=2, seed=1)
    a = H.score_ridge(g, lam=1.0)
    b = H.score_ridge(g, lam=1.0, weight=np.zeros(len(g)) + 1e-12)
    # weightless games cannot move a team off its (zero) prior
    assert max(abs(v) for v in b.off.values()) < 1e-3
    assert max(abs(v) for v in a.off.values()) > 1e-3


# ---------------------------------------------------------------- box lines

def test_team_line_is_the_minutes_weighted_mean_of_player_lines():
    """The identity the whole model rests on."""
    rows = [(1, 10, 20, 101, 30.0, 20.0, True),
            (1, 10, 20, 102, 25.0, 9.0, True),
            (1, 10, 20, 103, 10.0, 2.0, False),
            (2, 10, 21, 101, 28.0, 14.0, True),
            (2, 10, 21, 102, 30.0, 18.0, True),
            (2, 10, 21, 103, 12.0, 0.0, False)]
    pb = H.prep_pbox(_pbox(rows))
    pb = H.add_opp(pb, {20: 1.0, 21: -1.0}, {20: 2.0, 21: -2.0})
    tg = pb.groupby("team_id")["game_id"].nunique()
    pl = H.player_lines(pb, tg, pseudo=0.0, start_pseudo=0.0)
    tl = H.team_lines(pb, pl)
    w = pl["minutes"] / pl["minutes"].sum()
    for c in ("pts", "fg2a", "orb", "ast"):
        assert float((w * pl[c]).sum()) == pytest.approx(float(tl.loc[10, c]), rel=1e-9)
    assert float((w * pl["sos_o"]).sum()) == pytest.approx(float(tl.loc[10, "sos_o"]), rel=1e-9)
    assert float((w * pl["mpg"]).sum()) == pytest.approx(float(tl.loc[10, "mpg"]), rel=1e-9)


def test_pseudo_minutes_pull_a_cameo_toward_the_league():
    rows = [(1, 10, 20, 101, 35.0, 30.0, True),
            (1, 10, 20, 102, 2.0, 6.0, False)]   # 120 points per 40, on two minutes
    pb = H.add_opp(H.prep_pbox(_pbox(rows)), {}, {})
    tg = pb.groupby("team_id")["game_id"].nunique()
    raw = H.player_lines(pb, tg, pseudo=0.0)
    shr = H.player_lines(pb, tg, pseudo=25.0)
    assert raw.loc[102, "pts"] == pytest.approx(120.0)
    assert shr.loc[102, "pts"] < 0.5 * raw.loc[102, "pts"]
    assert abs(shr.loc[101, "pts"] - raw.loc[101, "pts"]) < 3.0   # the regular is barely moved


def test_prep_pbox_drops_dnp_and_zero_minute_rows():
    pb = _pbox([(1, 10, 20, 101, 30.0, 20.0, True), (1, 10, 20, 102, 0.0, 0.0, False)])
    pb.loc[1, "did_not_play"] = True
    out = H.prep_pbox(pb)
    assert list(out["athlete_id"]) == [101]


# ---------------------------------------------------------------- home edge

def test_home_edge_by_week_recovers_a_planted_shape():
    off = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
    g = _round_robin(off, {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}, hca=0.0, rounds=40, seed=7)
    g["season"] = 2016
    g["date"] = pd.Timestamp("2015-11-09") + pd.to_timedelta(
        np.arange(len(g)) % 28, unit="D")
    wk = ((g["date"] - g["date"].min()).dt.days // 7).to_numpy()
    g["home_score"] = g["home_score"] + np.where(wk == 0, 8.0, 2.0)
    r = H.home_edge_by_week(g, {2016: H.score_ridge(g.assign(home_score=g.home_score), lam=1e9)},
                            w_shrink=1.0)
    assert r[0] > r[3] + 3.0


def test_week_index_clips_and_handles_a_missing_start():
    d = pd.to_datetime(["2015-11-13", "2015-11-20", "2016-03-01"])
    assert list(H.week_index(d, pd.Timestamp("2015-11-13"))) == [0, 1, 10]
    assert list(H.week_index(d, None)) == [0, 0, 0]


# ---------------------------------------------------------------- guarantee games

def test_guarantee_games_orient_onto_the_pseudo_opponent():
    tb = pd.DataFrame({
        "game_id": [1, 2], "game_date": pd.Timestamp("2015-11-13"),
        "team_id": [10, 11], "opponent_team_id": [999, 998],
        "team_score": [90.0, 60.0], "opponent_team_score": [50.0, 70.0],
        "team_home_away": ["home", "away"]})
    out = H.guarantee_games(tb, {10, 11})
    assert list(out["home_id"]) == [10, H.NOND1_ID]
    assert list(out["away_id"]) == [H.NOND1_ID, 11]
    assert list(out["home_score"]) == [90.0, 70.0]
    assert list(out["away_score"]) == [50.0, 60.0]
    # a D1-vs-D1 row is left to the canonical game table
    assert len(H.guarantee_games(tb.assign(opponent_team_id=[11, 10]), {10, 11})) == 0


# ---------------------------------------------------------------- attrition

def test_attrition_is_lower_for_the_senior_and_shrinks_small_cells():
    rows = pd.DataFrame({
        "exp": [1] * 100 + [4] * 100,
        "mpg": [20.0] * 100 + [20.0] * 100,
        "ret": [True] * 80 + [False] * 20 + [True] * 5 + [False] * 95})
    tab = H.attrition_table(rows)
    p = H.attrition_p(tab, np.array([1, 4]), np.array([20.0, 20.0]))
    assert p[0] > 0.6 and p[1] < 0.3
    # an unseen cell falls back to the base rate, not to NaN
    q = H.attrition_p(tab, np.array([2]), np.array([3.0]))
    assert np.isfinite(q).all()
    assert H.attrition_p(pd.DataFrame(), np.array([1]), np.array([10.0]))[0] == 0.62


# ---------------------------------------------------------------- the linear map

def test_linmap_predicts_from_the_training_mean_when_a_feature_is_missing():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": np.linspace(-1, 1, 80), "b": rng.normal(3, 1, 80)})
    m = H.LinMap(["a", "b"], alpha=1e-6).fit(X, 3 * X["a"], -2 * X["a"])
    assert m.ok
    o, d = m.predict(pd.DataFrame({"a": [0.5], "b": [np.nan]}))
    assert o[0] == pytest.approx(1.5, abs=0.2)
    assert d[0] == pytest.approx(-1.0, abs=0.2)
    cold = H.LinMap(["a", "b"]).fit(X.head(3), [1, 2, 3], [1, 2, 3])
    assert not cold.ok
    assert cold.predict(X.head(2))[0].tolist() == [0.0, 0.0]
