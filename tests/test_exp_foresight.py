"""Synthetic tests for `hoops.exp.foresight`.

Nothing here reads the data lake: every frame is hand-built so the expected
minute shares, ranks and absence streaks can be checked by arithmetic.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hoops.exp import foresight as F  # noqa: E402


# --------------------------------------------------------------------- helpers

def make_log(minutes_by_game, team_id=1, season=2020, start="2019-11-05",
             spine=None, names=None):
    """A player-game log from `{athlete_id: [minutes per game, None = absent]}`.

    Game *g* is dated `start + 3g` days. `None` means the player has no row at
    all that game; `0.0` means a listed DNP (row present, `played = False`).
    """
    n_g = max(len(v) for v in minutes_by_game.values())
    dates = pd.to_datetime(start) + pd.to_timedelta(np.arange(n_g) * 3, unit="D")
    spine = [True] * n_g if spine is None else list(spine)
    rows = []
    for aid, mins in minutes_by_game.items():
        for g, m in enumerate(mins):
            if m is None:
                continue
            rows.append(dict(game_id=1000 + g, date=dates[g], season=season,
                             team_id=team_id, athlete_id=aid,
                             name=(names or {}).get(aid, f"P{aid}"),
                             played=bool(m > 0), minutes=(float(m) if m > 0 else np.nan),
                             spine=spine[g]))
    return pd.DataFrame(rows), dates


# ------------------------------------------------------- rotation_from_log


def test_min_share_is_minutes_over_team_minutes_and_sums_to_one():
    log, dates = make_log({1: [30, 30, 30], 2: [20, 20, 20], 3: [10, 10, 10]})
    rot = F.rotation_from_log(log, dates[2] + pd.Timedelta(days=1))
    assert rot["min_share"].sum() == pytest.approx(1.0)
    shares = dict(zip(rot.athlete_id, rot.min_share))
    assert shares[1] == pytest.approx(30 / 60)
    assert shares[3] == pytest.approx(10 / 60)
    # descending by share
    assert list(rot.athlete_id) == [1, 2, 3]


def test_as_of_is_strictly_before():
    log, dates = make_log({1: [30, 30], 2: [10, 10]})
    # asking at the date of game 1 sees only game 0
    rot = F.rotation_from_log(log, dates[1])
    assert int(rot.loc[rot.athlete_id == 1, "games_played"].iloc[0]) == 1
    # asking at the first game's own date sees nothing at all
    assert F.rotation_from_log(log, dates[0]).empty


def test_window_keeps_only_the_last_n_games():
    # player 2 only plays in the first two games; a 3-game window forgets him
    log, dates = make_log({1: [20] * 6, 2: [20, 20, None, None, None, None]})
    after = dates[5] + pd.Timedelta(days=1)
    wide = F.rotation_from_log(log, after, window_games=8)
    narrow = F.rotation_from_log(log, after, window_games=3)
    assert set(wide.athlete_id) == {1, 2}
    assert set(narrow.athlete_id) == {1}


def test_games_played_counts_appearances_not_rows_and_last_seen_is_a_date():
    log, dates = make_log({1: [20, 0.0, 20]})      # middle game is a listed DNP
    rot = F.rotation_from_log(log, dates[2] + pd.Timedelta(days=1))
    assert int(rot.games_played.iloc[0]) == 2
    assert rot.last_seen.iloc[0] == dates[2]
    assert rot.minutes.iloc[0] == pytest.approx(40.0)


def test_rotation_is_leak_free_future_rows_cannot_change_it():
    log, dates = make_log({1: [30, 30, 30], 2: [10, 10, 10]})
    cut = dates[1]
    before = F.rotation_from_log(log, cut)
    tampered = log.copy()
    tampered.loc[tampered.date >= cut, "minutes"] = 99.0
    after = F.rotation_from_log(tampered, cut)
    pd.testing.assert_frame_equal(before, after)


def test_thresholds_filter_the_rotation():
    mins = {i: [30] * 4 for i in range(1, 6)}
    mins[9] = [5] * 4                              # 5 / 155 = 3.2 % of the minutes
    log, dates = make_log(mins)
    rot = F.rotation_from_log(log, dates[3] + pd.Timedelta(days=1),
                              min_share=F.ROTATION_MIN_SHARE, min_games=3)
    assert set(rot.athlete_id) == {1, 2, 3, 4, 5}


# --------------------------------------------------------- absences_from_log


def _absences(minutes_by_game, **kw):
    log, dates = make_log(minutes_by_game, **{k: v for k, v in kw.items()
                                              if k in ("spine", "names")})
    return F.absences_from_log(log, **{k: v for k, v in kw.items()
                                       if k not in ("spine", "names")}), dates


def test_a_rotation_player_who_misses_one_game_gets_exactly_one_row():
    # 5 starters at 30, one of them misses game 4 (0-indexed) and comes back
    mins = {i: [30] * 8 for i in range(1, 6)}
    mins[1] = [30, 30, 30, 30, None, 30, 30, 30]
    ab, dates = _absences(mins)
    assert len(ab) == 1
    r = ab.iloc[0]
    assert r.athlete_id == 1
    assert r.date == dates[4]
    # trailing window = games 0-3: 120 of his, 600 team minutes
    assert r.trailing_min_share == pytest.approx(120 / 600)
    assert r.trailing_games == 4
    assert r.consecutive_games_missed_so_far == 1
    assert r.absence_streak_len == 1
    assert bool(r.returned_later_that_season)
    assert not bool(r.permanent)
    assert r.absence_type == "one_off"
    assert bool(r.top3)


def test_below_threshold_players_are_not_in_the_catalog():
    mins = {i: [30] * 8 for i in range(1, 6)}
    mins[9] = [4, 4, 4, 4, None, 4, 4, 4]          # ~2.6 % of team minutes
    ab, _ = _absences(mins)
    assert ab.empty


def test_three_appearances_are_required():
    mins = {i: [30] * 8 for i in range(1, 6)}
    # appears twice, then disappears: never reaches ROTATION_MIN_GAMES
    mins[6] = [30, 30, None, None, None, None, None, None]
    ab, _ = _absences(mins)
    assert ab.empty
    mins[6] = [30, 30, 30, None, None, None, None, None]
    ab, _ = _absences(mins)
    assert len(ab) >= 1 and set(ab.athlete_id) == {6}


def test_streak_counters_and_the_fade_out_of_a_long_absence():
    mins = {i: [30] * 14 for i in range(1, 6)}
    mins[1] = [30] * 5 + [None] * 9                 # out from game 5 to the end
    ab, _ = _absences(mins)
    ab = ab.sort_values("date").reset_index(drop=True)
    assert list(ab.consecutive_games_missed_so_far) == list(range(1, len(ab) + 1))
    # the whole run is 9 games long, recorded on every row
    assert set(ab.absence_streak_len) == {9}
    # ...but he leaves the *trailing rotation* once the window forgets him, so the
    # catalog stops well before game 13
    assert len(ab) < 9
    assert ab.trailing_min_share.is_monotonic_decreasing
    assert (ab.trailing_min_share >= F.ROTATION_MIN_SHARE).all()
    assert bool(~ab.returned_later_that_season.any())
    assert set(ab.permanent) == {True}
    assert set(ab.absence_type) == {"permanent"}


def test_returned_later_that_season_distinguishes_injury_from_departure():
    base = {i: [30] * 10 for i in range(1, 6)}
    gone = {**base, 1: [30] * 5 + [None] * 5}
    back = {**base, 1: [30] * 5 + [None, None, 30, 30, 30]}
    ab_gone, _ = _absences(gone)
    ab_back, _ = _absences(back)
    assert set(ab_gone.returned_later_that_season) == {False}
    assert set(ab_back.returned_later_that_season) == {True}
    assert set(ab_back.absence_type) == {"multi_game"}


def test_season_over_is_a_permanent_absence_in_the_last_game():
    mins = {i: [30] * 6 for i in range(1, 6)}
    mins[1] = [30] * 5 + [None]
    ab, _ = _absences(mins)
    assert list(ab.absence_type) == ["season_over"]
    assert list(ab.team_games_left) == [0]


def test_listed_dnp_and_no_row_at_all_are_both_absences():
    mins = {i: [30] * 8 for i in range(1, 6)}
    mins[1] = [30, 30, 30, 30, 0.0, 30, 30, 30]     # explicit DNP row
    mins[2] = [30, 30, 30, 30, None, 30, 30, 30]    # not listed at all
    ab, _ = _absences(mins)
    assert set(ab.athlete_id) == {1, 2}
    assert set(ab.consecutive_games_missed_so_far) == {1}


def test_non_spine_games_feed_the_window_but_get_no_rows():
    mins = {i: [30] * 8 for i in range(1, 6)}
    mins[1] = [30, 30, 30, 30, None, None, 30, 30]
    spine = [True, True, True, True, False, True, True, True]
    ab, dates = _absences(mins, spine=spine)
    # the non-D1 game 4 is skipped...
    assert dates[4] not in set(ab.date)
    # ...but it still counted as a missed game, so game 5 is the second in a row
    r = ab[ab.date == dates[5]].iloc[0]
    assert r.consecutive_games_missed_so_far == 2
    assert r.absence_streak_len == 2


def test_trailing_rank_orders_by_trailing_share():
    mins = {1: [34] * 6, 2: [32] * 6, 3: [30] * 6, 4: [28] * 6, 5: [26] * 6}
    mins[3] = [30, 30, 30, 30, None, 30]
    ab, _ = _absences(mins)
    assert int(ab.trailing_rank.iloc[0]) == 3
    assert bool(ab.top3.iloc[0])
    mins = {1: [34] * 6, 2: [32] * 6, 3: [30] * 6, 4: [28] * 6, 5: [26] * 6}
    mins[5] = [26, 26, 26, 26, None, 26]
    ab, _ = _absences(mins)
    assert int(ab.trailing_rank.iloc[0]) == 5
    assert not bool(ab.top3.iloc[0])


def test_include_present_returns_the_whole_rotation_panel():
    mins = {i: [30] * 6 for i in range(1, 6)}
    mins[1] = [30, 30, 30, 30, None, 30]
    panel = F.absences_from_log(make_log(mins)[0], include_present=True)
    assert "absent" in panel.columns
    assert panel.absent.sum() == 1
    # 5 rotation players x the games where the window has >= 3 appearances
    assert len(panel) > 5
    assert set(panel.loc[~panel.absent, "absence_type"]) == {"present"}
    rate = F.share_decile_stats(panel=panel)
    assert rate["absences"].sum() == 1


def test_absences_requires_the_expected_columns():
    with pytest.raises(ValueError):
        F.absences_from_log(pd.DataFrame({"game_id": [1]}))


# --------------------------------------------------------------- the accessor


def _fixture_foresight():
    mins = {i: [30] * 8 for i in range(1, 6)}
    mins[1] = [30, 30, 30, 30, None, 30, 30, 30]
    mins[6] = [10] * 8
    log, dates = make_log(mins, team_id=1, season=2020)
    other, _ = make_log({i: [30] * 8 for i in range(11, 17)}, team_id=2, season=2020)
    pg = pd.concat([log, other], ignore_index=True)
    ab = F.absences_from_log(pg)
    return F.Foresight(player_games=pg, absences=ab), pg, dates


def test_dressed_is_who_actually_played_both_teams():
    fs, pg, dates = _fixture_foresight()
    d = fs.dressed(1004)                      # the game player 1 missed
    assert set(d) == {1, 2}
    assert 1 not in d[1]
    assert {2, 3, 4, 5, 6} <= d[1]
    assert len(d[2]) == 6
    m = fs.dressed_minutes(1004)
    assert m[1][6] == pytest.approx(10.0)
    assert sum(m[2].values()) == pytest.approx(180.0)


def test_dressed_raises_for_an_unknown_game():
    fs, _, _ = _fixture_foresight()
    with pytest.raises(KeyError):
        fs.dressed(999999)


def test_expected_absences_and_absent_share():
    fs, _, _ = _fixture_foresight()
    ab = fs.expected_absences(1004)
    assert list(ab.athlete_id) == [1]
    assert fs.absent_share(1004, 1) == pytest.approx(float(ab.trailing_min_share.iloc[0]))
    assert fs.absent_share(1004, 2) == 0.0
    assert fs.expected_absences(1003).empty
    assert fs.absent_share(1003, 1) == 0.0


def test_rotation_before_matches_rotation_from_log_and_is_empty_at_season_start():
    """The cached numpy fast path must agree with the readable reference, at
    every date and every window length."""
    fs, pg, dates = _fixture_foresight()
    team = pg[pg.team_id == 1]
    for w in (1, 2, 3, 8, 50):
        for d in list(dates) + [dates[-1] + pd.Timedelta(days=1)]:
            got = fs.rotation_before(1, d, window_games=w, season=2020)
            want = F.rotation_from_log(team, d, window_games=w)
            pd.testing.assert_frame_equal(got, want, check_dtype=False)
    assert fs.rotation_before(1, dates[0], season=2020).empty


def test_rotation_arrays_before_agrees_with_the_frame_version():
    fs, pg, dates = _fixture_foresight()
    for d in list(dates) + [dates[-1] + pd.Timedelta(days=1)]:
        a = fs.rotation_arrays_before(1, d, season=2020)
        f = fs.rotation_before(1, d, season=2020)
        np.testing.assert_array_equal(a["athlete_id"], f["athlete_id"].to_numpy())
        np.testing.assert_allclose(a["min_share"], f["min_share"].to_numpy())
        np.testing.assert_array_equal(a["games_played"], f["games_played"].to_numpy())


def test_rotation_before_infers_the_season_from_the_date():
    fs, pg, dates = _fixture_foresight()
    # dates start 2019-11-05, which is season 2020
    assert len(fs.rotation_before(1, dates[4])) == 6


def test_rotation_matrix_before_stacks_teams():
    fs, _, dates = _fixture_foresight()
    m = fs.rotation_matrix_before([1, 2], dates[4])
    assert set(m.team_id) == {1, 2}
    assert m.groupby("team_id")["min_share"].sum().round(6).eq(1.0).all()


def test_season_stats_counts_team_games_and_rates():
    fs, pg, dates = _fixture_foresight()
    games = pd.DataFrame({"game_id": [1000 + g for g in range(8)],
                          "season": 2020, "home_id": 1, "away_id": 2})
    st = F.season_stats(absences=fs._ab_all, games=games)
    assert int(st.loc[2020, "team_games"]) == 16
    assert int(st.loc[2020, "absences"]) == 1
    assert st.loc[2020, "pct_any"] == pytest.approx(100 / 16)
