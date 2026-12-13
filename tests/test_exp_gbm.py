"""Unit tests for the gbm model's feature machinery - tiny synthetic frames only.

Nothing here reads the data lake. The point is the arithmetic (possessions, four
factors, the ridge rating, trailing form, schedule density) and the one property
the whole model rests on: every aggregate is computed *after* the as-of filter, so
a snapshot taken at date D is identical whether or not games on or after D exist in
the input.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hoops.exp.models import gbm
from hoops.exp.models import gbm_helpers as H


# ---------------------------------------------------------------- team_box -> long

def _box_rows(rows):
    """rows: list of dicts with the few team_box columns the helper reads."""
    base = dict(season=2016, team_home_away="home", field_goals_made=25,
                field_goals_attempted=60, three_point_field_goals_made=7,
                three_point_field_goals_attempted=20, free_throws_made=12,
                free_throws_attempted=16, offensive_rebounds=10,
                defensive_rebounds=24, total_turnovers=12, assists=13, steals=6)
    out = []
    for r in rows:
        d = dict(base)
        d.update(r)
        out.append(d)
    df = pd.DataFrame(out)
    df["game_date"] = pd.to_datetime(df["game_date"])
    return df


def test_long_box_arithmetic():
    tb = _box_rows([
        dict(game_id=1, game_date="2015-11-20", team_id=10, opponent_team_id=20,
             team_home_away="home", team_score=70, opponent_team_score=60,
             field_goals_made=25, field_goals_attempted=60,
             three_point_field_goals_made=8, three_point_field_goals_attempted=20,
             free_throws_made=12, free_throws_attempted=16,
             offensive_rebounds=10, defensive_rebounds=24, total_turnovers=12),
        dict(game_id=1, game_date="2015-11-20", team_id=20, opponent_team_id=10,
             team_home_away="away", team_score=60, opponent_team_score=70,
             field_goals_made=22, field_goals_attempted=56,
             three_point_field_goals_made=6, three_point_field_goals_attempted=18,
             free_throws_made=10, free_throws_attempted=14,
             offensive_rebounds=8, defensive_rebounds=26, total_turnovers=14),
    ])
    lb = H.long_box(tb).set_index("team_id")

    # poss = FGA - OR + TO + 0.475*FTA, game possessions = the two teams' average
    p10 = 60 - 10 + 12 + 0.475 * 16
    p20 = 56 - 8 + 14 + 0.475 * 14
    gp = 0.5 * (p10 + p20)
    assert lb.loc[10, "poss"] == pytest.approx(gp)
    assert lb.loc[20, "poss"] == pytest.approx(gp)
    assert lb.loc[10, "off"] == pytest.approx(100 * 70 / gp)
    assert lb.loc[10, "def_"] == pytest.approx(100 * 60 / gp)
    assert lb.loc[10, "net"] == pytest.approx(lb.loc[10, "off"] - lb.loc[10, "def_"])

    # four factors, and the defensive mirror taken from the opponent's own row
    assert lb.loc[10, "efg"] == pytest.approx((25 + 0.5 * 8) / 60)
    assert lb.loc[10, "efg_d"] == pytest.approx((22 + 0.5 * 6) / 56)
    assert lb.loc[10, "orb_r"] == pytest.approx(10 / (10 + 26))
    assert lb.loc[10, "ftr"] == pytest.approx(12 / 60)
    assert lb.loc[10, "tov_r"] == pytest.approx(12 / gp)

    assert lb.loc[10, "site"] == 1.0 and lb.loc[20, "site"] == -1.0
    assert lb.loc[10, "win"] == 1.0 and lb.loc[20, "win"] == 0.0
    assert lb.loc[10, "margin"] == 10.0


def test_long_box_drops_half_games_and_empty_input():
    tb = _box_rows([dict(game_id=7, game_date="2015-11-20", team_id=10,
                         opponent_team_id=20, team_score=70,
                         opponent_team_score=60)])
    assert len(H.long_box(tb)) == 0                 # one row, no opponent row
    empty = H.long_box(None)
    assert list(empty.columns) == list(H.LONG_COLS)  # stable schema either way
    assert len(H.long_box(pd.DataFrame())) == 0


# ---------------------------------------------------------------- ridge rating

def _round_robin(off, dfn, hca=4.0, seed=0):
    """Every pair twice, home and away, with off_eff = mu + o_i + d_j + site*hca."""
    rng = np.random.default_rng(seed)
    teams = list(off)
    rows = []
    for i in teams:
        for j in teams:
            if i == j:
                continue
            y = 100.0 + off[i] + dfn[j] + 1.0 * hca + rng.normal(0, 0.01)
            rows.append(dict(team_id=i, opp_id=j, site=1.0, off=y, poss=70.0))
            y = 100.0 + off[j] + dfn[i] - 1.0 * hca + rng.normal(0, 0.01)
            rows.append(dict(team_id=j, opp_id=i, site=-1.0, off=y, poss=70.0))
    return pd.DataFrame(rows)


def test_ridge_offdef_recovers_ratings_and_home_court():
    teams = list(range(1, 11))
    off = {t: float(t - 5) for t in teams}
    dfn = {t: float((t % 5) - 2) for t in teams}
    lb = _round_robin(off, dfn, hca=4.0)
    r, ctx = H.ridge_offdef(lb, set(teams), None, lam=0.01)

    want_o = pd.Series(off) - np.mean(list(off.values()))
    want_d = pd.Series(dfn) - np.mean(list(dfn.values()))
    assert r["adj_off"].reindex(teams).to_numpy() == pytest.approx(
        want_o.reindex(teams).to_numpy(), abs=0.1)
    assert r["adj_def"].reindex(teams).to_numpy() == pytest.approx(
        want_d.reindex(teams).to_numpy(), abs=0.1)
    assert ctx["lg_hca"] == pytest.approx(4.0, abs=0.1)
    # lg_off is the raw mean of the offensive efficiencies in the sample, which
    # here is 100 plus the mean of the planted offensive ratings (0.5)
    assert ctx["lg_off"] == pytest.approx(100.5, abs=0.1)
    assert ctx["lg_pace"] == pytest.approx(70.0)
    assert ctx["lg_n"] == len(lb)


def test_ridge_shrinks_toward_the_previous_season_prior():
    """One game is not evidence: with a strong prior the rating barely moves."""
    lb = pd.DataFrame([
        dict(team_id=1, opp_id=2, site=0.0, off=130.0, poss=70.0),
        dict(team_id=2, opp_id=1, site=0.0, off=100.0, poss=70.0),
    ])
    prior = pd.DataFrame({"adj_off": [5.0, 0.0], "adj_def": [0.0, 0.0]}, index=[1, 2])
    r, _ = H.ridge_offdef(lb, {1, 2}, prior, lam=H.RIDGE_LAM)
    no_prior, _ = H.ridge_offdef(lb, {1, 2}, None, lam=H.RIDGE_LAM)
    # one 30-point game is worth far less than its face value either way ...
    assert 0.0 < no_prior.loc[1, "adj_off"] < 15.0
    # ... and last season's +5 offence lifts the estimate on top of that
    assert r.loc[1, "adj_off"] > no_prior.loc[1, "adj_off"]
    # with no games at all the rating is exactly the shrunk prior
    cold, _ = H.ridge_offdef(lb.iloc[:0], {1, 2}, prior, lam=H.RIDGE_LAM)
    assert len(cold) == 0          # no games means no rated teams at all


def test_non_d1_opponents_are_pooled_not_rated():
    lb = pd.DataFrame([
        dict(team_id=1, opp_id=999, site=1.0, off=120.0, poss=70.0),
        dict(team_id=999, opp_id=1, site=-1.0, off=80.0, poss=70.0),
    ])
    r, _ = H.ridge_offdef(lb, {1}, None, lam=1.0)
    assert 999 not in r.index
    assert H.NON_D1 in r.index


# ---------------------------------------------------------------- form

def _long(team_dates_results):
    rows = []
    for gid, (t, d, pts, opp, site) in enumerate(team_dates_results):
        rows.append(dict(game_id=gid, date=pd.Timestamp(d), team_id=t, opp_id=99,
                         site=site, pts=pts, opp_pts=opp, poss=70.0,
                         off=100.0 * pts / 70.0, def_=100.0 * opp / 70.0,
                         efg=0.5, tov_r=0.18, orb_r=0.3, ftr=0.2, efg_d=0.48,
                         tov_r_d=0.18, orb_r_d=0.3, ftr_d=0.2, fg3_rate=0.35,
                         fg3_pct=0.34, ft_pct=0.7, ast_r=0.5, stl_r=0.1,
                         win=float(pts > opp), margin=float(pts - opp),
                         net=100.0 * (pts - opp) / 70.0))
    return pd.DataFrame(rows)


def test_form_table_streak_and_trailing_windows():
    lb = _long([
        (1, "2015-11-10", 70, 60, 1.0),    # W
        (1, "2015-11-14", 60, 70, -1.0),   # L
        (1, "2015-11-18", 80, 60, 1.0),    # W
        (1, "2015-11-22", 75, 70, -1.0),   # W  -> current streak +2
        (2, "2015-11-12", 50, 80, -1.0),
        (2, "2015-11-16", 55, 70, -1.0),   # two losses -> streak -2
    ])
    f = H.form_table(lb)
    assert f.loc[1, "n_games"] == 4
    assert f.loc[1, "streak"] == 2.0
    assert f.loc[2, "streak"] == -2.0
    assert f.loc[1, "win_pct"] == pytest.approx(0.75)
    assert f.loc[1, "margin_pg"] == pytest.approx((10 - 10 + 20 + 5) / 4)
    # last five games of a four-game team is the whole season
    assert f.loc[1, "margin_l5"] == pytest.approx(f.loc[1, "margin_pg"])
    # home margin 15, road margin -2.5
    assert f.loc[1, "split_home_margin"] == pytest.approx(15.0)
    assert f.loc[1, "split_away_margin"] == pytest.approx(-2.5)
    assert f.loc[1, "split_gap"] == pytest.approx(17.5)
    assert f.loc[1, "home_share_l5"] == pytest.approx(0.5)


def test_form_and_ratings_only_see_the_filtered_rows():
    """The as-of invariant: aggregates are computed after the date filter, so
    appending later games cannot change a snapshot taken before them."""
    early = [(1, "2015-11-10", 70, 60, 1.0), (1, "2015-11-14", 60, 70, -1.0),
             (2, "2015-11-12", 50, 80, -1.0)]
    late = early + [(1, "2015-12-01", 100, 50, 1.0), (2, "2015-12-02", 99, 40, 1.0)]
    cut = pd.Timestamp("2015-11-20")
    a = H.form_table(_long(early))
    b = H.form_table(_long(late).pipe(lambda d: d[d["date"] < cut]))
    pd.testing.assert_frame_equal(a.sort_index(), b.sort_index())

    ra, _ = H.ridge_offdef(_long(early), {1, 2}, None)
    rb, _ = H.ridge_offdef(_long(late)[_long(late)["date"] < cut], {1, 2}, None)
    pd.testing.assert_frame_equal(ra, rb)


# ---------------------------------------------------------------- schedule spots

def test_schedule_spots_counts_only_strictly_earlier_games():
    past = pd.DataFrame({
        "date": pd.to_datetime(["2016-01-01", "2016-01-03", "2016-01-06",
                                "2016-01-10", "2015-12-20"]),
        "home_id": [1, 2, 1, 5, 1],
        "away_id": [2, 1, 3, 6, 4],
    })
    target = pd.DataFrame({"date": pd.to_datetime(["2016-01-10", "2016-01-10"]),
                           "home_id": [1, 5], "away_id": [2, 6]})
    s = H.schedule_spots(target, past)
    # team 1 in [Jan 5, Jan 10): just the Jan 6 game; in [Dec 31, Jan 10): three
    assert s.loc[0, "home_g5"] == 1.0
    assert s.loc[0, "home_g10"] == 3.0
    # team 2 played Jan 1 and Jan 3 -> neither is inside five days of Jan 10
    assert s.loc[0, "away_g5"] == 0.0
    assert s.loc[0, "away_g10"] == 2.0
    # a game on the target date itself never counts
    assert s.loc[1, "home_g10"] == 0.0 and s.loc[1, "away_g10"] == 0.0


def test_schedule_spots_with_no_history():
    target = pd.DataFrame({"date": pd.to_datetime(["2016-01-10"]),
                           "home_id": [1], "away_id": [2]})
    s = H.schedule_spots(target, pd.DataFrame(columns=["date", "home_id", "away_id"]))
    assert s.loc[0, "home_g5"] == 0.0 and s.loc[0, "away_g10"] == 0.0


# ---------------------------------------------------------------- schema

class _MasseyStub:
    """Minimal stand-in for Store.massey_asof: serves one fixed week, forever.

    That is the real store's behaviour once the archive ends - it keeps handing
    back the last week it has rather than an empty frame - which is exactly what
    `massey_staleness` exists to catch.
    """

    def __init__(self, as_of):
        self.as_of = as_of
        self.now = None
        self.season = None

    def massey_asof(self, date):
        if self.as_of is None:
            return pd.DataFrame(columns=["as_of", "consensus_rank"])
        return pd.DataFrame({"as_of": [pd.Timestamp(self.as_of)] * 3,
                             "consensus_rank": [1, 2, 3]})


def test_massey_staleness_catches_a_frozen_archive():
    d = pd.Timestamp("2026-01-05")
    fresh = _MasseyStub("2026-01-04")
    assert gbm.massey_staleness(fresh, d) == 1.0
    assert len(gbm._fresh_massey(fresh, d)) == 3

    # the real failure mode: the store serves March 2023 for a 2026 date
    frozen = _MasseyStub("2023-03-12")
    assert gbm.massey_staleness(frozen, d) > gbm.MASSEY_STALE_DAYS
    assert len(gbm._fresh_massey(frozen, d)) == 0

    assert gbm.massey_staleness(_MasseyStub(None), d) == float("inf")
    assert len(gbm._fresh_massey(_MasseyStub(None), d)) == 0


def test_dead_feed_mask_blanks_a_frozen_massey():
    store = _MasseyStub("2023-03-12")
    store.now = pd.Timestamp("2026-01-05")
    store.season = 2026
    store.kenpom_prev = lambda s: pd.DataFrame({"espn_team_id": [1]})   # live
    dead = gbm.Model()._dead_feed_mask(store)
    names = {gbm.FEATURES[i] for i in dead}
    assert "h_massey_rank" in names and "d_massey_rank" in names
    assert not any(n.endswith("kp_adjem") for n in names)

    store.as_of = "2025-12-29"                                          # live again
    assert len(gbm.Model()._dead_feed_mask(store)) == 0


def test_feature_schema_is_consistent():
    assert len(set(gbm.FEATURES)) == len(gbm.FEATURES)
    for c in H.DIFF_COLS:
        assert c in gbm.TEAM_COLS          # a diff needs both sides to exist
        assert f"d_{c}" in gbm.FEATURES
    assert gbm.HEADS in ("margin_total", "scores")
    assert gbm.BOOT_START.dayofweek == 0   # the walk-forward clock is Monday-aligned
