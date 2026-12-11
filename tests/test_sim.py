"""Unit tests for the Monte Carlo season simulator (hoops.sim)."""
import numpy as np
import pytest

from hoops import sim


def rng():
    return np.random.default_rng(7)


# ---------------------------------------------------------------- game projection

def _mi():
    """A tiny two-team model view: team 1 strong, team 2 average."""
    return {
        "model": "prior", "level": 100.0, "hca": 4.0, "sd": 10.0,
        "nd1_off": -25.0, "nd1_def": -20.0,
        "d1": {1, 2}, "off": {1: 10.0, 2: 0.0}, "def": {1: 5.0, 2: 0.0},
        "o": {}, "d": {}, "mpg": {}, "roster": {},
        "pace": {1: 70.0, 2: 70.0}, "lg_pace": 70.0,
    }


def test_game_projection_matches_hand_math():
    mi = _mi()
    margin, total = sim.game_projection(mi, 1, 2, neutral=False)
    # h100 = 100 + 2 + 10 - 0 = 112; a100 = 100 - 2 + 0 - 5 = 93; poss = 70
    assert margin == pytest.approx((112 - 93) * 0.70)
    assert total == pytest.approx((112 + 93) * 0.70)


def test_game_projection_neutral_removes_hca():
    mi = _mi()
    home, _ = sim.game_projection(mi, 1, 2, neutral=False)
    neutral, _ = sim.game_projection(mi, 1, 2, neutral=True)
    assert home - neutral == pytest.approx(mi["hca"] * 0.70)  # hca pts/100 x poss/100


def test_game_projection_uses_home_teams_own_hca():
    """With a team home-court table, the bump is the HOME team's edge; teams not
    in the table fall back to the league value; neutral games get none."""
    mi = _mi()
    mi["hca_team"] = {1: 6.0}
    home, tot = sim.game_projection(mi, 1, 2, neutral=False)
    neutral, ntot = sim.game_projection(mi, 1, 2, neutral=True)
    assert home - neutral == pytest.approx(6.0 * 0.70)
    assert tot == pytest.approx(ntot)  # the bump moves margin, never the total
    # team 2 hosting is not in the table -> league value
    back, _ = sim.game_projection(mi, 2, 1, neutral=False)
    back_n, _ = sim.game_projection(mi, 2, 1, neutral=True)
    assert back - back_n == pytest.approx(mi["hca"] * 0.70)


def test_game_projection_non_d1_uses_shared_column():
    mi = _mi()
    margin, _ = sim.game_projection(mi, 1, 99, neutral=True)  # 99 is not D1
    # opponent: O = -25, D = -20, pace = league average
    h100 = 100 + 10 - (-20)
    a100 = 100 + (-25) - 5
    assert margin == pytest.approx((h100 - a100) * 0.70)


# ---------------------------------------------------------------- simulation core

def test_simulate_wins_deterministic_extremes():
    p = np.array([1.0, 0.0])            # game 0: home always wins; game 1: away always wins
    home = np.array([0, 0])
    away = np.array([1, 1])
    wins = sim.simulate_wins(p, home, away, n_teams=2, n_sims=50, rng=rng())
    assert (wins[:, 0] == 1).all()       # team 0 wins game 0, loses game 1
    assert (wins[:, 1] == 1).all()       # team 1 wins game 1, loses game 0


def test_simulate_wins_untracked_opponent():
    # one game vs a non-D1 side (index -1): only the tracked team accrues wins
    p = np.array([1.0])
    wins = sim.simulate_wins(p, np.array([0]), np.array([-1]), n_teams=2, n_sims=10, rng=rng())
    assert (wins[:, 0] == 1).all() and (wins[:, 1] == 0).all()


def test_simulate_wins_matches_probability():
    p = np.array([0.7])
    wins = sim.simulate_wins(p, np.array([0]), np.array([1]), n_teams=2,
                             n_sims=20000, rng=rng(), chunk=1500)
    assert wins[:, 0].mean() == pytest.approx(0.7, abs=0.02)
    assert ((wins[:, 0] + wins[:, 1]) == 1).all()  # every game has exactly one winner


def test_team_summary():
    wins = np.array([3, 4, 4, 5])
    s = sim.team_summary(wins)
    assert s["mean"] == pytest.approx(4.0)
    assert s["lo"] == 3
    assert s["dist"] == pytest.approx([0.25, 0.5, 0.25])
    assert s["pct"][2] == 4  # median
    assert sum(s["dist"]) == pytest.approx(1.0)


def test_conf_standings_clear_leader():
    # team 0 always finishes 10-0, team 1 always 5-5, team 2 always 0-10
    cw = np.tile(np.array([10, 5, 0]), (200, 1))
    tot = np.array([10, 10, 10])
    title, top4 = sim.conf_standings(cw, tot, {"A": [0, 1, 2]}, rng=rng())
    assert title == pytest.approx([1.0, 0.0, 0.0])
    assert top4 == pytest.approx([1.0, 1.0, 1.0])  # 3-team conference: everyone is top 4


def test_conf_standings_tie_splits_evenly():
    cw = np.tile(np.array([8, 8]), (4000, 1))
    tot = np.array([10, 10])
    title, _ = sim.conf_standings(cw, tot, {"A": [0, 1]}, rng=rng())
    assert title.sum() == pytest.approx(1.0)
    assert title[0] == pytest.approx(0.5, abs=0.03)


def test_conf_standings_top4_boundary():
    # five teams; teams 0-2 always ahead, teams 3-4 tied for the last top-4 spot
    cw = np.tile(np.array([9, 8, 7, 5, 5]), (4000, 1))
    tot = np.full(5, 10)
    title, top4 = sim.conf_standings(cw, tot, {"A": [0, 1, 2, 3, 4]}, rng=rng())
    assert top4[:3] == pytest.approx([1.0, 1.0, 1.0])
    assert top4[3] == pytest.approx(0.5, abs=0.03)
    assert top4[4] == pytest.approx(0.5, abs=0.03)
    assert title[0] == pytest.approx(1.0)
