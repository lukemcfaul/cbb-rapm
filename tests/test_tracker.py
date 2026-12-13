"""Unit tests for the forward pick ledger (hoops.tracker).

Everything here is synthetic: a two-game schedule, a hand-written odds dict and a
projection stub, so the rules under test are the ledger's own (today-ET only,
pre-tip only, |spread| <= 12, one row per game_id, graded rows immutable).
"""
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from hoops import tracker as T

NOW = datetime(2026, 12, 13, 17, 0, tzinfo=timezone.utc)   # 12:00 ET, Dec 13
DAY = "2026-12-13"
D1 = {1, 2, 3, 4}


def sched(rows) -> pd.DataFrame:
    """rows: (game_id, iso tip, home, away, status) -> schedule-shaped frame."""
    return pd.DataFrame([{
        "game_id": g, "date": d, "home_id": h, "away_id": a,
        "home_display_name": f"Team {h}", "away_display_name": f"Team {a}",
        "neutral_site": False, "status_type_name": st,
    } for g, d, h, a, st in rows])


def project(margin):
    return lambda h, a, neutral: (margin, 140.0)


def one_game(spread=-3.0, margin=2.0, tip="2026-12-13T23:00Z", status="STATUS_SCHEDULED",
             home=1, away=2, **kw):
    s = sched([(101, tip, home, away, status)])
    return T.candidates("mbb", 2027, s, {"101": {"spread": spread, "book": "ESPN BET"}},
                        D1, project(margin), NOW, **kw)


def ledger(entries=()):
    return {"league": "mbb", "start": T.START_DATE, "price": -110, "entries": list(entries)}


# ---------------------------------------------------------------- recording

def test_records_a_pick_with_side_and_edge():
    (p,) = one_game(spread=-3.0, margin=2.0)
    assert p["game_id"] == 101 and p["date"] == DAY and p["status"] == "pending"
    assert p["line_home"] == -3.0 and p["model_margin_home"] == 2.0
    assert p["edge"] == 5.0 and p["side"] == "home"      # model likes the home dog
    assert p["side_label"] == "Team 1 +3.0"              # home getting 3
    assert p["teams"]["home"]["id"] == 1 and p["teams"]["away"]["id"] == 2
    assert p["result"] is None and p["units"] is None


def test_away_side_label_and_negative_edge():
    (p,) = one_game(spread=6.0, margin=1.0)   # home favored by 6, model says 1
    assert p["edge"] == -5.0 and p["side"] == "away"
    assert p["side_label"] == "Team 2 +6.0"


def test_pickem_label():
    (p,) = one_game(spread=0.0, margin=4.0)
    assert p["side"] == "home" and p["side_label"] == "Team 1 pk"


def test_skips_spreads_wider_than_the_cap():
    assert one_game(spread=-12.5, margin=0.0) == []
    assert one_game(spread=12.5, margin=0.0) == []
    assert len(one_game(spread=-12.0, margin=0.0)) == 1   # the cap itself is in


def test_skips_games_already_tipped_or_live():
    assert one_game(tip="2026-12-13T16:00Z") == []                 # tipped an hour ago
    assert one_game(tip="2026-12-13T17:00Z") == []                 # tipping right now
    assert one_game(status="STATUS_IN_PROGRESS") == []
    assert one_game(status="STATUS_FINAL") == []


def test_skips_other_days_and_non_d1():
    assert one_game(tip="2026-12-14T23:00Z") == []                 # tomorrow ET
    assert one_game(tip="2026-12-13T04:00Z") == []                 # Dec 12 ET (11pm)
    assert one_game(home=9) == []                                  # home not D1


def test_skips_games_without_a_posted_line():
    s = sched([(101, "2026-12-13T23:00Z", 1, 2, "STATUS_SCHEDULED")])
    assert T.candidates("mbb", 2027, s, {}, D1, project(5.0), NOW) == []
    assert T.candidates("mbb", 2027, s, {"101": {"spread": None}}, D1, project(5.0), NOW) == []


def test_empty_day_records_nothing():
    s = sched([])
    assert T.candidates("mbb", 2027, s, {}, D1, project(0.0), NOW) == []


def test_append_never_duplicates_a_game_id():
    led = ledger()
    picks = one_game()
    assert len(T.append(led, picks)) == 1
    assert T.append(led, picks) == []            # same game, second run of the day
    assert T.append(led, one_game(spread=-1.0, margin=9.0)) == []   # even on a new line
    assert len(led["entries"]) == 1
    assert led["entries"][0]["line_home"] == -3.0                   # first write wins


def test_grade_win_loss_push_and_units():
    assert T.result_for("home", -3.0, 80, 70) == ("win", T.WIN_UNITS)   # home +3, won by 10
    assert T.result_for("home", 6.0, 73, 70) == ("loss", -1.0)          # home -6, won by only 3
    assert T.result_for("away", 6.0, 73, 70) == ("win", T.WIN_UNITS)    # away +6, lost by 3
    assert T.result_for("away", 6.0, 80, 70) == ("loss", -1.0)          # away +6, lost by 10
    assert T.result_for("home", 10.0, 80, 70) == ("push", 0.0)
    assert T.result_for("away", 10.0, 80, 70) == ("push", 0.0)


def test_grade_entries_settles_pending_only():
    picks = one_game(spread=-3.0, margin=2.0)      # side home, line -3
    led = ledger(picks)
    finals = {101: {"status": "final", "home": 70.0, "away": 80.0}}   # home lost by 10
    done = T.grade_entries(led, finals, NOW)
    e = led["entries"][0]
    assert len(done) == 1 and e["status"] == "graded"
    assert e["result"] == "loss" and e["units"] == -1.0
    assert e["final_home"] == 70 and e["final_away"] == 80
    assert e["graded"].startswith("2026-12-13")


def test_graded_rows_are_immutable_on_a_later_grade():
    led = ledger(one_game(spread=-3.0, margin=2.0))
    T.grade_entries(led, {101: {"status": "final", "home": 80.0, "away": 70.0}}, NOW)
    before = dict(led["entries"][0])
    # the score "changes" (a correction, a rescrape) — the graded row must not move
    again = T.grade_entries(led, {101: {"status": "final", "home": 60.0, "away": 90.0}}, NOW)
    assert again == []
    assert led["entries"][0] == before
    assert before["result"] == "win" and before["units"] == T.WIN_UNITS


def test_pending_rows_stay_pending_without_a_final():
    led = ledger(one_game())
    assert T.grade_entries(led, {}, NOW) == []
    assert led["entries"][0]["status"] == "pending"


def test_canceled_game_is_voided_at_zero_units():
    led = ledger(one_game())
    T.grade_entries(led, {101: {"status": "canceled"}}, NOW)
    e = led["entries"][0]
    assert e["status"] == "graded" and e["result"] == "void" and e["units"] == 0.0
    assert e["final_home"] is None


# ---------------------------------------------------------------- summaries

def _graded(gid, date, edge, result, units):
    return {"game_id": gid, "date": date, "edge": edge, "result": result, "units": units,
            "status": "graded", "side": "home", "line_home": -1.0}


def test_summary_record_buckets_months_and_curve():
    led = ledger([
        _graded(1, "2026-12-13", 5.0, "win", T.WIN_UNITS),
        _graded(2, "2026-12-13", 1.0, "loss", -1.0),
        _graded(3, "2027-01-02", -9.0, "win", T.WIN_UNITS),
        _graded(4, "2027-01-02", 3.0, "push", 0.0),
        {"game_id": 5, "date": "2027-01-03", "edge": 2.0, "status": "pending", "result": None},
    ])
    s = T.summary(led)
    assert s["record"]["w"] == 2 and s["record"]["l"] == 1 and s["record"]["p"] == 1
    assert s["record"]["n"] == 4 and s["record"]["units"] == pytest.approx(0.82, abs=1e-9)
    assert s["record"]["win_pct"] == pytest.approx(2 / 3, abs=1e-4)
    assert s["pending"] == 1

    buckets = {b["edge"]: b for b in s["by_edge"]}
    assert [b["edge"] for b in s["by_edge"]] == list(T.EDGE_BUCKETS)
    assert buckets[0]["n"] == 4                      # every graded pick
    assert buckets[4]["n"] == 2                      # |edge| >= 4 drops the 1.0 and 3.0
    assert buckets[4]["n"] == 2 and buckets[4]["w"] == 2
    assert buckets[8]["n"] == 1                      # the -9.0 counts by magnitude

    assert [m["month"] for m in s["by_month"]] == ["2026-12", "2027-01"]
    assert s["by_month"][0]["units"] == pytest.approx(-0.09, abs=1e-9)
    assert s["curve"] == [["2026-12-13", -0.09, 2], ["2027-01-02", 0.82, 2]]


def test_summary_of_an_empty_ledger():
    s = T.summary(ledger())
    assert s["record"]["n"] == 0 and s["record"]["units"] == 0.0
    assert s["record"]["win_pct"] is None and s["record"]["roi"] is None
    assert s["curve"] == [] and s["by_month"] == []
    assert all(b["n"] == 0 for b in s["by_edge"])


def test_payload_shape_is_newest_first(tmp_path):
    path = tmp_path / "picks_ledger.json"
    led = ledger([
        {**_graded(1, "2026-12-13", 5.0, "win", T.WIN_UNITS), "tip": "2026-12-13T23:00Z"},
        {**_graded(2, "2026-12-14", 3.0, "loss", -1.0), "tip": "2026-12-14T23:00Z"},
    ])
    T.save_ledger(path, led)
    p = T.payload("mbb", path)
    assert [e["game_id"] for e in p["entries"]] == [2, 1]
    assert p["meta"]["cap"] == 12.0 and p["meta"]["price"] == -110
    assert p["meta"]["break_even"] == pytest.approx(0.5236, abs=1e-4)
    assert p["meta"]["start"] == "2026-12-13" and p["meta"]["n"] == 2
    assert p["record"]["w"] == 1 and p["record"]["l"] == 1


# ---------------------------------------------------------------- file I/O

def test_load_ledger_of_a_missing_file_is_empty(tmp_path):
    led = T.load_ledger(tmp_path / "nope.json", "wbb")
    assert led == {"league": "wbb", "start": T.START_DATE, "price": -110, "entries": []}


def test_load_ledger_refuses_to_clobber_a_broken_file(tmp_path):
    p = tmp_path / "picks_ledger.json"
    p.write_text("{not json")
    with pytest.raises(RuntimeError):
        T.load_ledger(p, "wbb")


def test_save_then_load_round_trips(tmp_path):
    p = tmp_path / "picks_ledger.json"
    led = ledger(one_game())
    T.save_ledger(p, led)
    back = T.load_ledger(p, "mbb")
    assert back["entries"] == led["entries"]
    assert "updated" in back


def test_finals_from_schedule():
    s = pd.DataFrame([
        {"game_id": 1, "status_type_name": "STATUS_FINAL", "home_score": 70, "away_score": 61},
        {"game_id": 2, "status_type_name": "STATUS_SCHEDULED", "home_score": None, "away_score": None},
        {"game_id": 3, "status_type_name": "STATUS_CANCELED", "home_score": None, "away_score": None},
        {"game_id": 4, "status_type_name": "STATUS_FINAL", "home_score": None, "away_score": None},
    ])
    f = T.finals_from_schedule(s)
    assert f[1] == {"status": "final", "home": 70.0, "away": 61.0}
    assert 2 not in f and 4 not in f
    assert f[3] == {"status": "canceled"}


def test_record_picks_end_to_end_with_injected_inputs(tmp_path, monkeypatch):
    """The shell: candidates -> append -> save, with no network and no parquet."""
    path = tmp_path / "picks_ledger.json"
    s = sched([(101, "2026-12-13T23:00Z", 1, 2, "STATUS_SCHEDULED"),
               (102, "2026-12-13T23:30Z", 3, 4, "STATUS_SCHEDULED"),
               (103, "2026-12-13T23:30Z", 1, 3, "STATUS_SCHEDULED")])
    odds = {"101": {"spread": -3.0}, "102": {"spread": -20.0}, "103": {"spread": 8.0}}
    monkeypatch.setattr(T.S, "game_projection", lambda mi, h, a, n: (2.0, 140.0))
    added = T.record_picks("mbb", 2027, sched=s, odds=odds, mi={"d1": D1}, now=NOW, path=path)
    assert [e["game_id"] for e in added] == [101, 103]      # 102 is outside the cap
    assert len(T.record_picks("mbb", 2027, sched=s, odds=odds, mi={"d1": D1},
                              now=NOW, path=path)) == 0    # idempotent same day
    assert len(T.load_ledger(path, "mbb")["entries"]) == 2


def test_grade_shell_uses_injected_finals(tmp_path, monkeypatch):
    path = tmp_path / "picks_ledger.json"
    T.save_ledger(path, ledger(one_game(spread=-3.0, margin=2.0)))
    done = T.grade("mbb", finals={101: {"status": "final", "home": 80.0, "away": 70.0}},
                   now=NOW, path=path)
    assert len(done) == 1
    assert T.load_ledger(path, "mbb")["entries"][0]["result"] == "win"
    assert T.grade("mbb", finals={}, now=NOW, path=path) == []   # nothing left pending
