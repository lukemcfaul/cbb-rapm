"""Unit tests for the four-factor matchup engine. Synthetic frames only - nothing
here reads the data lake."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hoops.exp.models import fourfactors as FF


# ---------------------------------------------------------------- box -> factors

def _box_row(game_id, team, opp, home, *, fga=60, fgm=24, tpa=20, tpm=8,
             fta=20, ftm=14, orb=10, drb=25, tov=12, pts=70, date="2019-01-05"):
    return dict(game_id=game_id, game_date=pd.Timestamp(date), team_id=team,
                opponent_team_id=opp, team_home_away=home, team_score=pts,
                opponent_team_score=0, field_goals_made=fgm,
                field_goals_attempted=fga, three_point_field_goals_made=tpm,
                three_point_field_goals_attempted=tpa, free_throws_made=ftm,
                free_throws_attempted=fta, offensive_rebounds=orb,
                defensive_rebounds=drb, total_turnovers=tov, turnovers=tov)


def _two_team_box():
    return pd.DataFrame([_box_row(1, 10, 20, "home"), _box_row(1, 20, 10, "away")])


def test_team_games_computes_the_four_factors():
    tg = FF.team_games(_two_team_box())
    assert len(tg) == 2
    r = tg.iloc[0]
    # eFG = (FGM + 0.5*3PM) / FGA
    assert r["efg"] == pytest.approx((24 + 4) / 60)
    # FTR = FTA / FGA
    assert r["ftr"] == pytest.approx(20 / 60)
    # ORB% = ORB / (ORB + opponent DRB)
    assert r["orb"] == pytest.approx(10 / (10 + 25))
    # possessions = FGA - ORB + TOV + 0.44*FTA, averaged over the two sides
    poss = 60 - 10 + 12 + 0.44 * 20
    assert r["lposs"] == pytest.approx(poss)
    assert r["tov"] == pytest.approx(12 / poss)
    assert r["ppp"] == pytest.approx(70 / poss)
    assert r["fg3r"] == pytest.approx(20 / 60)


def test_site_is_plus_minus_half_and_zero_at_a_neutral_floor():
    tg = FF.team_games(_two_team_box())
    assert sorted(tg["site"]) == [-0.5, 0.5]
    assert list(tg["neut"]) == [0.0, 0.0]
    tg = FF.team_games(_two_team_box(), neutral={1})
    assert list(tg["site"]) == [0.0, 0.0]
    assert list(tg["neut"]) == [1.0, 1.0]


def test_a_team_game_without_its_partner_row_is_dropped():
    box = _two_team_box().iloc[:1]          # only one side of the game
    assert len(FF.team_games(box)) == 0


def test_links_round_trip():
    for name in FF.OUTCOMES:
        link, inv = FF.LINKS[name]
        x = 0.37 if name not in ("lposs", "ppp") else (68.0 if name == "lposs" else 1.03)
        assert float(inv(link(x))) == pytest.approx(x, rel=1e-6)


# ---------------------------------------------------------------- the ridge

def _synthetic(n_teams=12, games_each=14, seed=0):
    """A league with known offence / defence effects, in link space."""
    rng = np.random.default_rng(seed)
    o = rng.normal(0, 0.30, n_teams)
    d = rng.normal(0, 0.30, n_teams)
    rows = []
    for i in range(n_teams):
        for _ in range(games_each):
            j = int(rng.integers(0, n_teams))
            if j == i:
                continue
            for a, b, site in ((i, j, 0.5), (j, i, -0.5)):
                x = FF._logit(0.50) + o[a] + d[b] + 0.08 * site
                rows.append(dict(team_id=100 + a, opp_id=100 + b, site=site, neut=0.0,
                                 game_date=pd.Timestamp("2019-01-01"),
                                 efg=float(FF._expit(x)), tov=0.19, orb=0.30, ftr=0.33,
                                 fg3r=0.39, fg3p=0.34, fg2p=0.50, lposs=70.0, ppp=1.03,
                                 fta=20.0, ftm=14.0))
    return pd.DataFrame(rows), o, d


def test_the_ridge_recovers_known_offence_and_defence_effects():
    tg, o, d = _synthetic()
    idx = FF.team_index({100 + i for i in range(len(o))})
    prof = FF.fit_profiles(tg, idx, np.ones(len(tg)), 0.5, FF.CFG)
    got_o = np.array([prof.off["efg"][prof.slot(100 + i)] for i in range(len(o))])
    got_d = np.array([prof.dff["efg"][prof.slot(100 + i)] for i in range(len(d))])
    assert np.corrcoef(got_o, o)[0, 1] > 0.97
    assert np.corrcoef(got_d, d)[0, 1] > 0.97
    assert prof.site["efg"] == pytest.approx(0.08, abs=0.02)


def test_more_shrinkage_pulls_the_effects_toward_the_league_mean():
    tg, o, _ = _synthetic()
    idx = FF.team_index({100 + i for i in range(len(o))})
    loose = FF.fit_profiles(tg, idx, np.ones(len(tg)), 0.5, FF.CFG)
    tight = FF.fit_profiles(tg, idx, np.ones(len(tg)), 200.0, FF.CFG)
    assert np.std(tight.off["efg"]) < 0.25 * np.std(loose.off["efg"])


def test_an_empty_current_season_falls_all_the_way_back_to_the_prior():
    """With no evidence the centred ridge must return the prior exactly."""
    tg, o, _ = _synthetic()
    idx = FF.team_index({100 + i for i in range(len(o))})
    prior = FF.fit_profiles(tg, idx, np.ones(len(tg)), 0.5, FF.CFG)
    none = FF.fit_profiles(tg, idx, np.full(len(tg), 1e-12), 5.0, FF.CFG,
                           prior=prior, carry=0.8)
    assert np.allclose(none.off["efg"], 0.8 * prior.off["efg"], atol=1e-5)
    assert none.site["efg"] == pytest.approx(prior.site["efg"], abs=1e-4)


def test_non_d1_opponents_are_pooled_into_slot_zero():
    idx = FF.team_index({5, 9, 2})
    assert idx == {2: 1, 5: 2, 9: 3}
    tg, o, _ = _synthetic(n_teams=4)
    prof = FF.fit_profiles(tg, FF.team_index({100, 101}), np.ones(len(tg)), 1.0, FF.CFG)
    # 102 and 103 are not in the index, so they share the bucket at slot 0
    assert prof.slot(102) == 0 and prof.slot(103) == 0


# ---------------------------------------------------------------- conversion

def test_the_factor_to_points_conversion_is_near_deterministic():
    """PPP really is almost a linear function of the factors, which is why step 3
    of the pipeline is a regression and not a guess."""
    rng = np.random.default_rng(1)
    n = 4000
    fga = rng.integers(50, 70, n).astype(float)
    tpa = np.round(fga * rng.uniform(0.2, 0.55, n))
    tpm = rng.binomial(tpa.astype(int), 0.34).astype(float)
    twm = rng.binomial((fga - tpa).astype(int), 0.49).astype(float)
    fta = np.round(fga * rng.uniform(0.15, 0.55, n))
    ftm = rng.binomial(fta.astype(int), 0.70).astype(float)
    orb = rng.integers(5, 16, n).astype(float)
    tov = rng.integers(6, 20, n).astype(float)
    poss = fga - orb + tov + 0.44 * fta
    pts = 2 * twm + 3 * tpm + ftm
    tg = pd.DataFrame({
        "efg": (twm + tpm + 0.5 * tpm) / fga, "tov": tov / poss,
        "orb": orb / (orb + 25.0), "ftr": fta / fga, "ppp": pts / poss,
        "fta": fta, "ftm": ftm, "team_id": 1, "opp_id": 2,
    })
    prof = FF.Profiles({}, {}, {}, {}, {}, {}, {})
    FF.fit_conversion(tg, np.ones(n), prof)
    assert prof.conv_r2 > 0.95
    hat = FF.ppp_from_factors(prof, tg["efg"], tg["tov"], tg["orb"], tg["ftr"],
                              tg["ftm"] / tg["fta"])
    assert np.abs(hat - tg["ppp"]).mean() < 0.02


# ---------------------------------------------------------------- matchup

def test_the_home_edge_is_applied_as_plus_and_minus_half_the_fitted_term():
    prof = FF.Profiles({"efg": 0.0}, {"efg": np.zeros(3)}, {"efg": np.zeros(3)},
                       {"efg": 0.4}, {"efg": 0.0}, {1: 1, 2: 2}, {"efg": 0.5})
    oi, di = np.array([1]), np.array([2])
    h = FF.predict_outcome(prof, "efg", oi, di, np.array([0.5]), False, True)
    a = FF.predict_outcome(prof, "efg", di, oi, np.array([-0.5]), False, True)
    assert FF._logit(h)[0] == pytest.approx(0.2, abs=1e-6)
    assert FF._logit(a)[0] == pytest.approx(-0.2, abs=1e-6)
    off = FF.predict_outcome(prof, "efg", oi, di, np.array([0.5]), False, False)
    assert off[0] == pytest.approx(0.5)


def test_a_neutral_floor_shifts_both_sides_by_the_same_amount():
    prof = FF.Profiles({"ppp": 1.0}, {"ppp": np.zeros(3)}, {"ppp": np.zeros(3)},
                       {"ppp": 0.0}, {"ppp": -0.03}, {1: 1, 2: 2}, {"ppp": 1.0})
    z = np.array([0.0])
    got = FF.predict_outcome(prof, "ppp", np.array([1]), np.array([2]), z,
                             False, True, neut=1.0)
    assert np.ravel(got)[0] == pytest.approx(0.97)


def test_the_model_declines_a_window_it_has_no_data_for():
    class Bare:
        raw = __import__("pathlib").Path("/nonexistent")
        now = pd.Timestamp("2019-11-04")
        season = 2019

        def team_box_before(self, *a, **k):
            return pd.DataFrame()

        def games_before(self, *a, **k):
            return pd.DataFrame({"game_id": [], "neutral": []})

    games = pd.DataFrame({"game_id": [1], "season": [2019], "home_id": [10],
                          "away_id": [20], "neutral": [False],
                          "date": [pd.Timestamp("2019-11-05")],
                          "rest_home": [3.0], "rest_away": [3.0], "conf_game": [False]})
    assert FF.Model().predict(Bare(), games) is None
