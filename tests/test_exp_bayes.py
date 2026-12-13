"""Unit tests for the hierarchical Bayesian scoring model (`hoops.exp.models.bayes`).

Synthetic frames only - nothing here touches `data/mbb/`. The point of each test is
one claim the model makes: that the MAP solve recovers the parameters it was
generated from, that the bivariate rho really is a GLS re-weighting and not
decoration, that the priors take over exactly when there is no data, and that the
box-score and weighting plumbing does what the docstrings say.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hoops.exp.models import bayes as B                      # noqa: E402
from hoops.exp.models import bayes_helpers as H              # noqa: E402


# --------------------------------------------------------------- box plumbing

def _box_row(gid, ha, fga, orb, to, fta, fg3m, fg3a, ftm):
    return {"game_id": gid, "game_date": pd.Timestamp("2020-01-01"),
            "team_home_away": ha, "field_goals_attempted": fga,
            "offensive_rebounds": orb, "total_turnovers": to,
            "free_throws_attempted": fta, "three_point_field_goals_made": fg3m,
            "three_point_field_goals_attempted": fg3a, "free_throws_made": ftm}


def test_game_box_possessions_and_three_point_split():
    tb = pd.DataFrame([
        _box_row(1, "home", 60, 10, 12, 20, 8, 20, 15),
        _box_row(1, "away", 58, 8, 14, 10, 5, 18, 7),
        _box_row(2, "home", 50, 5, 10, 0, 4, 10, 0),
        _box_row(2, "away", 50, 5, 10, 0, 4, 10, 0),
    ])
    gb = H.game_box(tb)
    # FGA - OREB + TO + 0.475*FTA, averaged over the two team rows
    home1 = 60 - 10 + 12 + 0.475 * 20
    away1 = 58 - 8 + 14 + 0.475 * 10
    assert gb.loc[1, "poss"] == pytest.approx((home1 + away1) / 2)
    assert gb.loc[2, "poss"] == pytest.approx(50 - 5 + 10)
    assert gb.loc[1, "fg3m_home"] == 8 and gb.loc[1, "fg3a_away"] == 18
    assert list(gb.columns) == list(H.BOX_COLS)


def test_game_box_empty_keeps_schema():
    gb = H.game_box(pd.DataFrame())
    assert list(gb.columns) == list(H.BOX_COLS) and len(gb) == 0


def test_winsorise_margin_keeps_the_total():
    y1 = np.array([120.0, 100.0])
    y2 = np.array([80.0, 98.0])
    a, b = H.winsorise_margin(y1, y2, cap=20.0)
    assert np.allclose(a + b, y1 + y2)              # total untouched
    assert np.allclose(a - b, [20.0, 2.0])          # margin clipped, small one kept
    a2, b2 = H.winsorise_margin(y1, y2, cap=0.0)    # disabled
    assert np.allclose(a2, y1) and np.allclose(b2, y2)


def test_decay_weights_halve_at_the_half_life():
    now = pd.Timestamp("2020-02-01")
    dates = np.array([now, now - pd.Timedelta(days=30), now - pd.Timedelta(days=60)],
                     dtype="datetime64[ns]")
    w = H.decay_weights(dates, now, 30.0)
    assert w[0] == pytest.approx(1.0)
    assert w[1] == pytest.approx(0.5)
    assert w[2] == pytest.approx(0.25)
    assert np.allclose(H.decay_weights(dates, now, 0.0), 1.0)


# --------------------------------------------------------------- the MAP solve

def _round_robin(n_team: int, att: np.ndarray, dfn: np.ndarray, mu: float,
                 h: float, poss: float = 70.0):
    """Every ordered pair plays once; exact (noiseless) efficiencies."""
    hi, ai = [], []
    for i in range(n_team):
        for j in range(n_team):
            if i != j:
                hi.append(i)
                ai.append(j)
    hi, ai = np.array(hi), np.array(ai)
    hx = np.ones((len(hi), 1))
    y1 = mu + h + att[hi] - dfn[ai]
    y2 = mu - h + att[ai] - dfn[hi]
    return hi, ai, hx, y1, y2


def test_solve_eff_recovers_the_parameters_it_was_generated_from():
    rng = np.random.default_rng(0)
    n = 8
    att = rng.normal(0, 5, n)
    att -= att.mean()
    dfn = rng.normal(0, 5, n)
    dfn -= dfn.mean()
    hi, ai, hx, y1, y2 = _round_robin(n, att, dfn, mu=103.0, h=1.8)
    fit = H.solve_eff(hi, ai, hx, y1, y2, np.ones(len(hi)),
                      n_team=n, cidx=np.zeros(n, dtype=np.int64), n_conf=1,
                      prior_att=np.zeros(n), prior_def=np.zeros(n), rho=0.0,
                      k_att=1e-6, k_def=1e-6, k_ca=1e9, k_cd=1e9,
                      mu0=0.0, h0=[0.0], k_mu=1e-6, k_h=1e-6)
    assert fit["att"] == pytest.approx(att, abs=1e-6)
    assert fit["def"] == pytest.approx(dfn, abs=1e-6)
    assert fit["mu"] == pytest.approx(103.0, abs=1e-6)
    assert fit["h"][0] == pytest.approx(1.8, abs=1e-6)
    assert fit["sigma2"] == pytest.approx(0.0, abs=1e-12)


def test_no_data_means_the_posterior_is_the_prior():
    n = 5
    prior_a = np.array([3.0, -1.0, 0.0, -2.0, 0.0])
    prior_d = np.array([0.0, 1.0, -1.0, 2.0, -2.0])
    fit = H.solve_eff(np.zeros(0, np.int64), np.zeros(0, np.int64),
                      np.zeros((0, 1)), np.zeros(0), np.zeros(0), np.zeros(0),
                      n_team=n, cidx=np.zeros(n, dtype=np.int64), n_conf=1,
                      prior_att=prior_a, prior_def=prior_d, rho=0.0,
                      k_att=8.0, k_def=8.0, k_ca=1e9, k_cd=1e9,
                      mu0=103.0, h0=[1.8], k_mu=40.0, k_h=60.0)
    assert fit["att"] == pytest.approx(prior_a - prior_a.mean(), abs=1e-6)
    assert fit["def"] == pytest.approx(prior_d - prior_d.mean(), abs=1e-6)
    assert fit["mu"] == pytest.approx(103.0 + prior_a.mean() - prior_d.mean(), abs=1e-6)
    assert fit["h"][0] == pytest.approx(1.8, abs=1e-6)


def test_shrinkage_is_n_over_n_plus_k():
    """One team, k pseudo-games of prior: the posterior is the textbook average."""
    n_games, k, prior, obs = 6, 8.0, 4.0, 10.0
    hi = np.zeros(n_games, np.int64)
    ai = np.ones(n_games, np.int64)
    hx = np.zeros((n_games, 1))                      # neutral: no home term
    # team 0 posts `obs` above the mean on offence every time, team 1 is average
    y1 = np.full(n_games, 100.0 + obs)
    y2 = np.full(n_games, 100.0)
    fit = H.solve_eff(hi, ai, hx, y1, y2, np.ones(n_games),
                      n_team=2, cidx=np.zeros(2, dtype=np.int64), n_conf=1,
                      prior_att=np.array([prior, 0.0]), prior_def=np.zeros(2),
                      rho=0.0, k_att=k, k_def=1e9, k_ca=1e9, k_cd=1e9,
                      mu0=100.0, h0=[0.0], k_mu=1e9, k_h=1e9)
    want = (n_games * obs + k * prior) / (n_games + k)
    assert fit["att"][0] - fit["att"][1] == pytest.approx(want, abs=1e-6)


def test_rho_reweights_the_total_channel_against_the_margin_channel():
    """A positive rho must move the fit toward the margin, not leave it alone."""
    rng = np.random.default_rng(7)
    n = 10
    att = rng.normal(0, 4, n)
    dfn = rng.normal(0, 4, n)
    hi, ai, hx, y1, y2 = _round_robin(n, att, dfn, mu=103.0, h=2.0)
    e = rng.normal(0, 6, len(hi))                    # shared game-flow shock
    y1, y2 = y1 + e + rng.normal(0, 3, len(hi)), y2 + e + rng.normal(0, 3, len(hi))
    kw = dict(n_team=n, cidx=np.zeros(n, dtype=np.int64), n_conf=1,
              prior_att=np.zeros(n), prior_def=np.zeros(n),
              k_att=2.0, k_def=2.0, k_ca=1e9, k_cd=1e9,
              mu0=103.0, h0=[2.0], k_mu=1.0, k_h=1.0)
    a = H.solve_eff(hi, ai, hx, y1, y2, np.ones(len(hi)), rho=0.0, **kw)
    b = H.solve_eff(hi, ai, hx, y1, y2, np.ones(len(hi)), rho=0.6, **kw)
    assert not np.allclose(a["att"], b["att"])
    # the shared shock is what rho is for: it is estimated positive here
    assert a["rho_hat"] > 0.3


def test_conference_offset_moves_a_whole_conference():
    """Teams in a conference that collectively beats its prior get pulled up."""
    n = 6
    cidx = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    hi, ai, hx, y1, y2 = _round_robin(n, np.zeros(n), np.zeros(n), mu=100.0, h=0.0)
    boost = np.isin(hi, [0, 1, 2]).astype(float) * 6.0
    y1 = y1 + boost
    kw = dict(n_team=n, cidx=cidx, n_conf=2, prior_att=np.zeros(n),
              prior_def=np.zeros(n), rho=0.0, k_att=20.0, k_def=1e9,
              mu0=100.0, h0=[0.0], k_mu=1.0, k_h=1e9)
    tight = H.solve_eff(hi, ai, hx, y1, y2, np.ones(len(hi)),
                        k_ca=1e9, k_cd=1e9, **kw)      # no conference layer
    loose = H.solve_eff(hi, ai, hx, y1, y2, np.ones(len(hi)),
                        k_ca=1.0, k_cd=1e9, **kw)      # conference may move
    gap_t = tight["att"][:3].mean() - tight["att"][3:].mean()
    gap_l = loose["att"][:3].mean() - loose["att"][3:].mean()
    assert gap_l > gap_t > 0
    assert loose["ca"][0] > loose["ca"][1]


# --------------------------------------------------------------- pace & output

def test_solve_pace_recovers_additive_tempo():
    n = 7
    pace = np.arange(n, dtype=float) - (n - 1) / 2.0
    hi, ai = [], []
    for i in range(n):
        for j in range(n):
            if i != j:
                hi.append(i)
                ai.append(j)
    hi, ai = np.array(hi), np.array(ai)
    y = 69.0 + pace[hi] + pace[ai]
    fit = H.solve_pace(hi, ai, y, np.ones(len(hi)), n_team=n,
                       cidx=np.zeros(n, dtype=np.int64), n_conf=1,
                       prior_pace=np.zeros(n), k_pace=1e-6, k_cp=1e9,
                       pi0=0.0, k_pi=1e-6)
    assert fit["pace"] == pytest.approx(pace, abs=1e-5)
    assert fit["pi"] == pytest.approx(69.0, abs=1e-4)


def test_predict_scores_is_pace_times_efficiency():
    fit_e = {"mu": 100.0, "h": np.array([2.0]), "zc": np.zeros(0), "k1": 1, "k2": 0,
             "att": np.array([5.0, -5.0]), "def": np.array([1.0, -1.0])}
    fit_p = {"pi": 70.0, "pace": np.array([1.0, -1.0]), "kz": 0}
    ph, pa, pp = H.predict_scores(fit_e, fit_p, [0], [1], np.array([[1.0]]))
    assert pp[0] == pytest.approx(70.0)
    assert ph[0] == pytest.approx(70.0 * (100.0 + 2.0 + 5.0 - (-1.0)) / 100.0)
    assert pa[0] == pytest.approx(70.0 * (100.0 - 2.0 - 5.0 - 1.0) / 100.0)


def test_margin_scale_inflates_the_margin_and_leaves_the_total_alone():
    fit_e = {"mu": 100.0, "h": np.array([2.0]), "zc": np.zeros(0), "k1": 1, "k2": 0,
             "att": np.array([5.0, -5.0]), "def": np.array([1.0, -1.0])}
    fit_p = {"pi": 70.0, "pace": np.array([0.0, 0.0]), "kz": 0}
    h0, a0, _ = H.predict_scores(fit_e, fit_p, [0], [1], np.array([[1.0]]))
    h1, a1, _ = H.predict_scores(fit_e, fit_p, [0], [1], np.array([[1.0]]),
                                 margin_scale=1.5)
    assert (h1 - a1)[0] == pytest.approx(1.5 * (h0 - a0)[0])
    assert (h1 + a1)[0] == pytest.approx((h0 + a0)[0])


def test_margin_param_var_is_positive_and_falls_with_data():
    rng = np.random.default_rng(3)
    n = 8
    hi, ai, hx, y1, y2 = _round_robin(n, np.zeros(n), np.zeros(n), mu=100.0, h=2.0)
    kw = dict(n_team=n, cidx=np.zeros(n, dtype=np.int64), n_conf=1,
              prior_att=np.zeros(n), prior_def=np.zeros(n), rho=0.1,
              k_att=8.0, k_def=8.0, k_ca=1e9, k_cd=1e9,
              mu0=100.0, h0=[2.0], k_mu=40.0, k_h=60.0, want_cov=True)
    few = H.solve_eff(hi[:8], ai[:8], hx[:8], y1[:8], y2[:8], np.ones(8), **kw)
    many = H.solve_eff(hi, ai, hx, y1, y2, np.ones(len(hi)), **kw)
    v_few = H.margin_param_var(few, n, [0], [1], np.array([[1.0]]))
    v_many = H.margin_param_var(many, n, [0], [1], np.array([[1.0]]))
    assert v_few[0] > v_many[0] > 0


# --------------------------------------------------------------- model wiring

def test_conf_index_reserves_a_slot_for_unknown_teams():
    cidx, n_conf = B._conf_index([10, 11, 12, 13], {10: "A", 11: "B", 12: "A"})
    assert n_conf == 3                       # A, B, unknown
    assert cidx[0] == cidx[2] and cidx[0] != cidx[1]
    assert cidx[3] == 2                      # the unmapped team
    assert B._conf_index([1, 2], {})[1] == 1


def test_model_exposes_the_harness_contract():
    m = B.Model()
    assert B.MODEL_NAME == "bayes"
    assert set(B.SEASONS) == set(range(2015, 2028))
    assert callable(m.predict) and callable(m.fit)
    assert m.hp["k_att"] > 0 and 0.0 <= m.hp["luck"] <= 1.0


def test_hyperparameter_override_does_not_touch_the_module_default():
    before = dict(B.HP)
    m = B.Model({"k_att": 123.0})
    assert m.hp["k_att"] == 123.0
    assert B.HP == before


def test_covars_shapes_follow_the_switches():
    g = pd.DataFrame({"neutral": [False, True], "conf_game": [True, False],
                      "rest_home": [1.0, np.nan], "rest_away": [5.0, 4.0]})
    hx, z1, z2 = B.Model()._covars(g)
    assert hx.shape == (2, 1) and list(hx[:, 0]) == [1.0, 0.0]
    assert z1.shape[1] == 0
    hx2, z1b, z2b = B.Model({"hca": "conf", "rest": True})._covars(g)
    assert hx2.shape == (2, 2)
    assert list(hx2[0]) == [0.0, 1.0] and list(hx2[1]) == [0.0, 0.0]
    assert z1b.shape == (2, 2) and z1b[0, 0] == 1.0   # home on one day's rest
    assert z2b[0, 0] == 0.0
