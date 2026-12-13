"""Tests for the score-Elo model. Synthetic frames only - nothing reads the lake."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hoops.exp.models import elo_helpers as EH
from hoops.exp.models.elo import PARAMS


def mkgames(rows):
    """rows = (date, season, home, away, hs, as_, neutral)."""
    g = pd.DataFrame(rows, columns=["date", "season", "home_id", "away_id",
                                    "home_score", "away_score", "neutral"])
    g["date"] = pd.to_datetime(g["date"])
    g["game_id"] = np.arange(1, len(g) + 1)
    return g


def season(n, home, away, hs, as_, start="2015-11-10", neutral=False, s=2016):
    d0 = pd.Timestamp(start)
    return [(d0 + pd.Timedelta(days=3 * i), s, home, away, hs, as_, neutral)
            for i in range(n)]


# ---------------------------------------------------------------- the engine

def test_margin_formula_and_home_edge():
    """pred_home - pred_away is the rating gap plus the home edge; none at neutral."""
    eng = EH.EloEngine(dict(PARAMS, hca_boost=0.0, k_hcadev=0.0))
    eng.set_season(2016)
    i, j = eng._idx(1), eng._idx(2)
    eng.net[i], eng.net[j] = 10.0, -2.0
    ask = mkgames([("2016-01-01", 2016, 1, 2, 0, 0, False),
                   ("2016-01-01", 2016, 1, 2, 0, 0, True)])
    ph, pa = eng.predict_frame(ask)
    assert ph[0] - pa[0] == pytest.approx(PARAMS["shrink"] * 12.0 + PARAMS["hca0"])
    assert ph[1] - pa[1] == pytest.approx(PARAMS["shrink"] * 12.0 + PARAMS["hca_neutral"])
    # the two scores always sum to the predicted total
    assert ph[0] + pa[0] == pytest.approx(ph[1] + pa[1])


def test_ratings_move_toward_the_winner():
    g = mkgames(season(12, 1, 2, 80, 60))
    eng = EH.EloEngine(PARAMS)
    eng.set_season(2016)
    eng.observe(g)
    assert eng.net[eng.ix[1]] > eng.net[eng.ix[2]]
    # and the gap is bounded by the residual it was fed, not runaway
    assert eng.net[eng.ix[1]] - eng.net[eng.ix[2]] < 40.0


def test_residual_clipping_caps_one_games_influence():
    """A 60-point win may not move a rating more than clip_m is worth."""
    base = dict(PARAMS, early_boost=0.0, clip_m=10.0, k_net=0.05, k_hca=0.0)
    out = []
    for margin in (30, 60):
        eng = EH.EloEngine(base)
        eng.set_season(2016)
        eng.observe(mkgames([("2016-01-01", 2016, 1, 2, 70 + margin, 70, True)]))
        out.append(eng.net[eng.ix[1]])
    assert out[0] == pytest.approx(out[1])     # both residuals clip to +10


def test_early_season_K_decays():
    """A team's first game moves its rating more than its twentieth."""
    eng = EH.EloEngine(dict(PARAMS, k_hca=0.0))
    eng.set_season(2016)
    eng.observe(mkgames(season(22, 1, 2, 80, 60)))
    steps = []
    for n in (0, 20):
        e = EH.EloEngine(dict(PARAMS, k_hca=0.0))
        e.set_season(2016)
        if n:
            e.observe(mkgames(season(n, 3, 4, 70, 70)))
        i = e._idx(1)
        e.gp[i] = n
        before = e.net[i]
        e.observe(mkgames([("2016-02-01", 2016, 1, 2, 90, 60, True)]))
        steps.append(e.net[e.ix[1]] - before)
    assert steps[0] > steps[1] > 0


def test_season_rollover_regresses_toward_the_anchor():
    """With no preseason feed the rollover is plain carryover at `carry_net`."""
    p = dict(PARAMS, anchor_w=0.0, carry_net=0.5, min_train_seasons=99)
    eng = EH.EloEngine(p)
    eng.set_season(2016)
    eng.observe(mkgames(season(20, 1, 2, 85, 60)))
    before = eng.net[eng.ix[1]]
    eng.set_season(2017)
    assert eng.net[eng.ix[1]] == pytest.approx(0.5 * before)
    assert eng.gp[eng.ix[1]] == 0
    assert eng.hist[2016][1][0] == pytest.approx(before)


def test_anchor_regression_learns_the_carryover():
    """Fed a world where strength is perfectly persistent, the fit recovers it."""
    rng = np.random.default_rng(0)
    n_teams = 120            # the anchor fit refuses a season with under 50 teams
    rows = []
    strength = {t: float(rng.normal(0, 8)) for t in range(1, n_teams + 1)}
    for s in (2011, 2012, 2013, 2014):
        d0 = pd.Timestamp(f"{s - 1}-11-10")
        for k in range(1800):
            h, a = rng.choice(range(1, n_teams + 1), 2, replace=False)
            m = strength[int(h)] - strength[int(a)] + 3.3
            rows.append((d0 + pd.Timedelta(days=int(k / 6)), s, int(h), int(a),
                         70 + m, 70, False))
    g = mkgames(rows)
    eng = EH.EloEngine(dict(PARAMS, min_train_seasons=1))
    for s in (2011, 2012, 2013, 2014, 2015):
        eng.set_season(s)
        eng.observe(g[g["season"] == s])
    w = eng.coef[2015]
    assert 0.6 < w[1] < 1.3           # coefficient on last season's rating
    # and the anchor it produces still separates the good teams from the bad
    best = max(strength, key=strength.get)
    worst = min(strength, key=strength.get)
    assert eng.net[eng.ix[best]] > eng.net[eng.ix[worst]]


# ---------------------------------------------------------------- the driver

def test_walk_predicts_before_it_observes():
    """The first window of a season is anchor-only: no game of it has been seen."""
    g = mkgames(season(6, 1, 2, 100, 60, start="2015-11-10"))
    out = EH.walk(g, dict(PARAMS, min_train_seasons=99), test_seasons=(2016,))
    assert len(out) == len(g)
    first = out.iloc[0]
    # both teams brand new -> equal ratings -> the margin is just the home edge
    assert (first.pred_home - first.pred_away) == pytest.approx(
        PARAMS["hca0"] + PARAMS["hca_boost"])
    # by the last window the home team is rated far higher
    assert (out.iloc[-1].pred_home - out.iloc[-1].pred_away) > 20.0


def test_walk_scores_only_test_seasons_and_is_deterministic():
    g = mkgames(season(8, 1, 2, 80, 70, s=2016) + season(8, 1, 2, 80, 70,
                start="2016-11-10", s=2017))
    a = EH.walk(g, PARAMS, test_seasons=(2017,))
    b = EH.walk(g, PARAMS, test_seasons=(2017,))
    assert set(a["season"]) == {2017}
    pd.testing.assert_frame_equal(a, b)


def test_extra_games_are_observed_but_never_predicted():
    g = mkgames(season(4, 1, 2, 80, 70, start="2015-11-10"))
    extra = mkgames([("2015-11-11", 2016, 1, EH.SENTINEL, 95, 55, False)])
    extra["game_id"] = 9001
    out = EH.walk(g, PARAMS, test_seasons=(2016,), extra=extra)
    assert 9001 not in set(out["game_id"])
    assert len(out) == len(g)


def test_window_tiling_matches_the_harness():
    from hoops.exp.harness import monday_on_or_before
    for d in pd.date_range("2015-11-08", periods=30):
        assert EH.monday(pd.Series([d])).iloc[0] == monday_on_or_before(d)
