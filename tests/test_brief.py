"""Unit tests for the Daily Brief generator (hoops.brief)."""
import pandas as pd
import pytest

from hoops import brief as B


# ---------------------------------------------------------------- game score

def test_game_score_hand_math():
    # 31 pts on 12/20 FG, 5/6 FT, 3 ORB, 6 DRB, 2 STL, 4 AST, 1 BLK, 3 PF, 2 TOV
    # 31 + 0.4*12 - 0.7*20 - 0.4*(6-5) + 0.7*3 + 0.3*6 + 2 + 0.7*4 + 0.7*1 - 0.4*3 - 2
    # = 31 + 4.8 - 14 - 0.4 + 2.1 + 1.8 + 2 + 2.8 + 0.7 - 1.2 - 2 = 27.6
    g = B.game_score(pts=31, fgm=12, fga=20, ftm=5, fta=6, orb=3, drb=6,
                     stl=2, ast=4, blk=1, pf=3, tov=2)
    assert g == pytest.approx(27.6)


def test_game_score_empty_line_is_zero():
    assert B.game_score(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0) == 0.0


# ---------------------------------------------------------------- surprises

def test_surprise_row_shock_and_upset():
    # model liked home by 3.5; home lost by 8 -> shock 11.5, upset
    r = B.surprise_row(401001, home=24, away=99, hs=70, as_=78, proj=-3.5 + 7.0,
                       line=-4.0)
    assert r["actual"] == -8
    assert r["shock"] == pytest.approx(abs(-8 - 3.5))
    assert r["upset"] is True
    assert r["line"] == -4.0
    assert r["gid"] == "401001"


def test_surprise_row_favorite_covers_no_upset():
    r = B.surprise_row(401002, home=1, away=2, hs=90, as_=60, proj=12.0, line=10.5)
    assert r["actual"] == 30
    assert r["shock"] == pytest.approx(18.0)
    assert r["upset"] is False


def test_surprise_row_null_line_and_pickem():
    # no closing line -> null; proj exactly 0 -> nobody was the model favorite
    r = B.surprise_row(401003, home=1, away=2, hs=66, as_=60, proj=0.0, line=None)
    assert r["line"] is None
    assert r["upset"] is False
    assert r["shock"] == pytest.approx(6.0)
    r2 = B.surprise_row(401004, home=1, away=2, hs=60, as_=66, proj=2.0,
                        line=float("nan"))
    assert r2["line"] is None
    assert r2["upset"] is True


# ---------------------------------------------------------------- the night

def _sched(rows):
    cols = ["game_id", "status_type_name", "game_date", "home_id", "away_id",
            "home_score", "away_score", "neutral_site"]
    return pd.DataFrame(rows, columns=cols)


def test_latest_final_day_picks_newest_final():
    sc = _sched([
        [1, "STATUS_FINAL", "2026-12-08", 10, 20, 70, 60, False],
        [2, "STATUS_FINAL", "2026-12-09", 10, 30, 80, 75, False],
        [3, "STATUS_SCHEDULED", "2026-12-10", 20, 30, None, None, False],
    ])
    assert B.latest_final_day(sc) == "2026-12-09"
    night = B.night_finals(sc, "2026-12-09")
    assert list(night["game_id"]) == [2]


def test_latest_final_day_no_finals():
    sc = _sched([[3, "STATUS_SCHEDULED", "2026-12-10", 20, 30, None, None, False]])
    assert B.latest_final_day(sc) is None


def test_run_empty_night_payload():
    """A season with no finals yields a valid payload with empty arrays and
    never touches the model (cfg/io/pbox/tbox stay unused)."""
    sc = _sched([[3, "STATUS_SCHEDULED", "2026-12-10", 20, 30, None, None, False]])
    p = B.run("wbb", 2027, None, None, None, None, sc)
    assert p["performances"] == [] and p["surprises"] == []
    assert p["meta"]["day"] is None and p["meta"]["n_final"] == 0
    assert p["meta"]["gmsc"] == B.GMSC_FORMULA


# ---------------------------------------------------------------- performances

def _pbox_row(gid, aid, team, opp, **kw):
    base = dict(game_id=gid, athlete_id=aid, athlete_display_name=f"P{aid}",
                team_id=team, opponent_team_id=opp, did_not_play=False,
                minutes=30.0, points=10, field_goals_made=4, field_goals_attempted=8,
                free_throws_made=2, free_throws_attempted=2, offensive_rebounds=1,
                defensive_rebounds=4, rebounds=5, assists=3, steals=1, blocks=0,
                turnovers=2, fouls=2)
    base.update(kw)
    return base


def test_performances_sorted_and_capped():
    rows = [_pbox_row(100, i, 1, 2, points=10 + i) for i in range(5)]
    rows.append(_pbox_row(100, 99, 2, 1, did_not_play=True))     # excluded
    rows.append(_pbox_row(100, 98, 2, 1, minutes=0.0))           # excluded
    rows.append(_pbox_row(200, 50, 3, 4, points=40))             # not that night
    pb = pd.DataFrame(rows)
    out = B.performances(pb, gids={100}, top=3)
    assert len(out) == 3
    assert [r["id"] for r in out] == [4, 3, 2]  # highest points -> highest gmsc
    top = out[0]
    assert top["gid"] == "100" and top["pts"] == 14 and top["reb"] == 5
    assert top["gmsc"] == pytest.approx(round(B.game_score(
        14, 4, 8, 2, 2, 1, 4, 1, 3, 0, 2, 2), 1))
    # dictated fields all present
    for k in ("id", "team_id", "opp_id", "gid", "pts", "reb", "ast", "stl",
              "blk", "min", "gmsc"):
        assert k in top
