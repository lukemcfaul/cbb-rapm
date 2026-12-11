"""Unit tests for the model-vs-market scorecard (hoops.marketeval)."""
import numpy as np
import pytest

from hoops import marketeval as me


def test_accuracy():
    a = me.accuracy(np.array([0.0, 0.0]), np.array([3.0, -4.0]))
    assert a["mae"] == pytest.approx(3.5)
    assert a["rmse"] == pytest.approx(np.sqrt((9 + 16) / 2))


def test_ats_record_counts_wins_losses_pushes():
    model = np.array([5.0, 5.0, 5.0, 1.0])
    line = np.array([2.0, 2.0, 2.0, 2.0])
    #       cover:   win    loss   push   (model under the line, actual under too: win)
    actual = np.array([4.0, 1.0, 2.0, 0.0])
    rec = me.ats_record(model, line, actual, edges=(0,))
    r = rec[0]
    assert r == {"edge": 0, "bets": 4, "wins": 2, "losses": 1, "pushes": 1,
                 "pct": pytest.approx(2 / 3, abs=1e-4)}


def test_ats_record_edge_threshold():
    model = np.array([5.0, 2.5])
    line = np.array([2.0, 2.0])
    actual = np.array([10.0, 10.0])
    rec = me.ats_record(model, line, actual, edges=(0, 2))
    assert rec[0]["bets"] == 2
    assert rec[1]["bets"] == 1  # only the 3-point disagreement clears edge >= 2


def test_straight_up():
    model = np.array([3.0, 3.0, -1.0])
    line = np.array([3.0, -2.0, -1.0])
    actual = np.array([5.0, 4.0, 2.0])
    su = me.straight_up(model, line, actual)
    assert su["model"] == {"n": 3, "correct": 2, "pct": pytest.approx(2 / 3, abs=1e-4)}
    assert su["market"] == {"n": 3, "correct": 1, "pct": pytest.approx(1 / 3, abs=1e-4)}
    # they disagree on game 2 only; the model was right
    assert su["disagree"] == {"n": 1, "model_right": 1, "pct": 1.0}


def test_straight_up_drops_pickems():
    model = np.array([0.0, 2.0])
    line = np.array([1.0, 0.0])
    actual = np.array([3.0, 3.0])
    su = me.straight_up(model, line, actual)
    assert su["model"]["n"] == 1 and su["market"]["n"] == 1
    assert su["disagree"]["n"] == 0


def test_calibration_buckets():
    wp = np.array([0.05, 0.05, 0.95, 0.95, 1.0])
    won = np.array([0, 0, 1, 1, 1])
    cal = me.calibration(wp, won, buckets=10)
    assert len(cal) == 10
    assert cal[0]["n"] == 2 and cal[0]["act"] == 0.0
    assert cal[9]["n"] == 3 and cal[9]["act"] == 1.0  # 1.0 lands in the last bucket
    assert cal[5]["n"] == 0 and cal[5]["pred"] is None
    assert sum(c["n"] for c in cal) == len(wp)


def test_read_odds_file(tmp_path):
    p = tmp_path / "odds.js"
    p.write_text('FT.put("w/2027/odds",{"401":{"spread":-1.5,"total":140.5}});\n')
    o = me.read_odds_file(p)
    assert o["401"]["spread"] == -1.5
    assert me.read_odds_file(tmp_path / "missing.js") == {}
