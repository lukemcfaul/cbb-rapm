"""Unit tests for the bracketology engine (hoops.bracket)."""
import numpy as np
import pandas as pd
import pytest

from hoops import bracket as B


def rng():
    return np.random.default_rng(11)


# ---------------------------------------------------------------- selection

def _scores(n=80):
    """n teams, ids 1..n, scores strictly decreasing with id (1 is the best)."""
    return {t: {"score": float(n - t), "net": 0.0, "wab": 0.0, "w": 0, "l": 0}
            for t in range(1, n + 1)}


def test_pick_autobids_unique_and_tiebreak():
    scores = _scores(6)
    title = {1: ("A", 0.6), 2: ("A", 0.4), 3: ("B", 0.5), 4: ("B", 0.5),
             5: ("", None), 6: ("C", 1.0)}
    auto = B.pick_autobids(title, scores)
    assert auto == {"A": 1, "B": 3, "C": 6}  # B tie broken by score (3 > 4)
    assert len(set(auto.values())) == len(auto)  # one team per conference


def test_select_field_68_unique_with_autobids_locked():
    scores = _scores(90)
    # 32 conferences; conference champ of conf k is team 50+k (weak autobids)
    auto = {f"C{k}": 50 + k for k in range(1, 33)}
    field, bubble = B.select_field(scores, auto)
    assert len(field) == 68 == len(set(field))
    assert set(auto.values()) <= set(field)         # every auto-bid is in
    assert [scores[t]["score"] for t in field] == sorted(
        [scores[t]["score"] for t in field], reverse=True)  # S-curve order
    # 36 at-large spots -> best 36 non-auto teams: ids 1..40 minus autobids 51..82
    atl = [t for t in field if t not in set(auto.values())]
    assert len(atl) == 36
    assert bubble["lastin"] == atl[-4:]
    assert len(bubble["firstout"]) == len(bubble["nextout"]) == 4
    assert not (set(bubble["firstout"]) | set(bubble["nextout"])) & set(field)


# ---------------------------------------------------------------- seeding

def _seeded():
    """68-team field (ids 1..68 in S-curve order); autobids chosen so the four
    worst autobids are 65-68 and the four worst at-larges are 61-64."""
    field = list(range(1, 69))
    auto = set(range(1, 29)) | {65, 66, 67, 68}
    return field, auto, B.assign_seeds(field, auto)


def test_snake_seeding():
    field, auto, (seeds, unit_at, ff) = _seeded()
    # line 1: top 4 in region order 0,1,2,3; line 2 snakes back 3,2,1,0
    assert [seeds[t] for t in (1, 2, 3, 4)] == [(1, 0), (1, 1), (1, 2), (1, 3)]
    assert [seeds[t] for t in (5, 6, 7, 8)] == [(2, 3), (2, 2), (2, 1), (2, 0)]
    assert seeds[9] == (3, 0)  # snake turns again
    # every (region, seed) slot exists exactly once
    assert set(unit_at) == {(r, s) for r in range(4) for s in range(1, 17)}


def test_first_four_pairs_share_a_line():
    field, auto, (seeds, unit_at, ff) = _seeded()
    assert ff == {61, 62, 63, 64, 65, 66, 67, 68}
    for a, b in ((61, 62), (63, 64), (65, 66), (67, 68)):  # adjacent pairing
        assert seeds[a] == seeds[b]
    # the four worst autobids land on 16-lines, two play-in pairs
    assert {seeds[t][0] for t in (65, 66, 67, 68)} == {16}
    # pairs occupy one slot each, so 64 units cover 68 teams
    assert sum(len(u) for u in unit_at.values()) == 68
    assert sum(len(u) == 2 for u in unit_at.values()) == 4


def test_build_slots_play_order():
    field, auto, (seeds, unit_at, ff) = _seeded()
    slots = B.build_slots(unit_at)
    assert len(slots) == 64
    assert slots[0] == unit_at[(B.REGION_ORDER[0], 1)]   # overall #1 opens
    assert slots[1] == unit_at[(B.REGION_ORDER[0], 16)]  # against a 16 line
    # second game of the pod is 8 v 9
    assert slots[2] == unit_at[(B.REGION_ORDER[0], 8)]
    assert slots[3] == unit_at[(B.REGION_ORDER[0], 9)]


# ---------------------------------------------------------------- simulation

def _slots(n=68):
    """Bracket slots over team indices 0..67: FF pairs mirror assign_seeds."""
    field = list(range(1, 69))
    auto = set(range(1, 29)) | {65, 66, 67, 68}
    seeds, unit_at, ff = B.assign_seeds(field, auto)
    idx = {t: t - 1 for t in field}
    return [tuple(idx[t] for t in u) for u in B.build_slots(unit_at)]


def test_simulate_bracket_deterministic_favorite():
    # lower index always wins -> team 0 (overall #1) sweeps every simulation
    W = (np.subtract.outer(np.arange(68), np.arange(68)) < 0).astype(float)
    np.fill_diagonal(W, 0.5)
    counts = B.simulate_bracket(W, _slots(), n_sims=200, rng=rng())
    assert counts["champ"][0] == 200
    assert counts["champ"].sum() == 200          # exactly one champion per sim
    assert counts["r64"][0] == 200               # non-FF team always in R64
    # a First Four loser (index 61 loses to 60) never reaches the round of 64
    assert counts["r64"][61] == 0 and counts["r64"][60] == 200


def test_simulate_bracket_counts_and_monotonicity():
    r = rng()
    m = r.normal(0, 8, (68, 68))
    m = np.triu(m, 1) - np.triu(m, 1).T          # antisymmetric margins
    from scipy.stats import norm
    W = norm.cdf(m / 11.0)
    np.fill_diagonal(W, 0.5)
    n = 500
    counts = B.simulate_bracket(W, _slots(), n_sims=n, rng=r)
    for key, tot in [("r64", 64), ("r32", 32), ("s16", 16), ("e8", 8),
                     ("f4", 4), ("f2", 2), ("champ", 1)]:
        assert counts[key].sum() == tot * n      # every team has a path, rounds halve
    chain = ["r64", "r32", "s16", "e8", "f4", "f2", "champ"]
    for i in range(68):
        vals = [counts[k][i] for k in chain]
        assert all(a >= b for a, b in zip(vals, vals[1:]))


def test_win_matrix_is_complementary():
    mi = {"model": "prior", "level": 100.0, "hca": 4.0, "sd": 10.0,
          "nd1_off": -25.0, "nd1_def": -20.0,
          "d1": {1, 2, 3}, "off": {1: 10.0, 2: 0.0, 3: -5.0},
          "def": {1: 5.0, 2: 0.0, 3: 0.0},
          "o": {}, "d": {}, "mpg": {}, "roster": {},
          "pace": {1: 70.0, 2: 70.0, 3: 70.0}, "lg_pace": 70.0}
    W = B.win_matrix(mi, [1, 2, 3])
    assert np.allclose(W + W.T, 1.0)             # neutral court: P + P' = 1
    assert W[0, 1] > 0.5 > W[2, 1]               # better team is favored


# ---------------------------------------------------------------- resume score

def _sched(rows):
    cols = ["status_type_name", "home_id", "away_id", "home_score", "away_score",
            "neutral_site"]
    return pd.DataFrame(rows, columns=cols)


def test_resume_scores_wab_and_record():
    mi = {"model": "prior", "level": 100.0, "hca": 0.0, "sd": 10.0,
          "nd1_off": -25.0, "nd1_def": -20.0,
          "d1": {1, 2}, "off": {1: 10.0, 2: 0.0}, "def": {1: 5.0, 2: 0.0},
          "o": {}, "d": {}, "mpg": {}, "roster": {},
          "pace": {1: 70.0, 2: 70.0}, "lg_pace": 70.0}
    sched = _sched([
        ("STATUS_FINAL", 1, 2, 80, 70, True),    # 1 beats 2
        ("STATUS_FINAL", 2, 1, 75, 60, True),    # 2 beats 1
        ("STATUS_SCHEDULED", 1, 2, None, None, True),  # ignored
    ])
    s = B.resume_scores(mi, sched)
    assert s[1]["w"] == 1 and s[1]["l"] == 1
    assert s[2]["w"] == 1 and s[2]["l"] == 1
    # both went 1-1, but team 2's schedule (two games vs the stronger team 1)
    # is harder, so its WAB is higher; with a 2-team league the baseline is the
    # mean net, making the expectations symmetric -> WABs are exact opposites
    assert s[2]["wab"] > 0 > s[1]["wab"]
    assert s[2]["wab"] == pytest.approx(-s[1]["wab"])
    # net rating is O + D, straight from the model
    assert s[1]["net"] == pytest.approx(15.0)
    assert s[2]["net"] == pytest.approx(0.0)
    # score is the even z-blend: with two teams, team 1's net edge (+1 z) is
    # exactly offset by team 2's schedule-adjusted record edge (+1 z)
    assert s[1]["score"] == pytest.approx(0.0)
    assert s[2]["score"] == pytest.approx(0.0)


def test_resume_scores_wab_rewards_upsets():
    # team 2 (average) beats team 1 (strong) twice: WAB(2) must exceed WAB(1),
    # which lost both against the same baseline expectations
    mi = {"model": "prior", "level": 100.0, "hca": 0.0, "sd": 10.0,
          "nd1_off": -25.0, "nd1_def": -20.0,
          "d1": {1, 2}, "off": {1: 10.0, 2: 0.0}, "def": {1: 5.0, 2: 0.0},
          "o": {}, "d": {}, "mpg": {}, "roster": {},
          "pace": {1: 70.0, 2: 70.0}, "lg_pace": 70.0}
    sched = _sched([
        ("STATUS_FINAL", 1, 2, 60, 70, True),
        ("STATUS_FINAL", 2, 1, 75, 60, True),
    ])
    s = B.resume_scores(mi, sched)
    assert s[2]["wab"] > 0 > s[1]["wab"]
