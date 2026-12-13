"""Tests for the box-impact rating lane - synthetic frames only, no data lake.

The three things that have to be true for the lane's claims to mean anything:

1. the **aggregation identity** - a team's per-100 profile is the
   possession-weighted mean of its players' profiles, which is what makes it
   legitimate to fit the box map at team level and apply it to one player;
2. the **minutes arithmetic** - `water_fill` agrees with
   `hoops.project.allocate_minutes`, and taking a player out moves a team's
   rating by exactly his value times the minutes he loses plus the value of
   whoever absorbs them;
3. **as-of honesty** - a rating at date D cannot be changed by a game on or
   after D, and the two twins differ only in who is projected to play.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hoops.exp import players_box as PB
from hoops.exp import players_box_helpers as H
from hoops.project import allocate_minutes


# ------------------------------------------------------------------ minutes


def test_water_fill_matches_allocate_minutes():
    rng = np.random.default_rng(3)
    for _ in range(40):
        n = int(rng.integers(5, 14))
        share = rng.random(n) * 0.2
        ids = list(range(n))
        mpg = {i: float(share[i] * 200) for i in ids}
        out = set(int(i) for i in np.nonzero(rng.random(n) < 0.2)[0])
        ref = allocate_minutes(mpg, out=out)
        mine = H.water_fill(share, np.isin(ids, list(out)), cap=H.MAX_MINUTES)
        assert np.allclose([ref[i] for i in ids], mine, atol=1e-6)


def test_water_fill_fills_exactly_200_and_respects_the_cap():
    share = np.array([0.9, 0.05, 0.03, 0.02, 0.02, 0.02, 0.02, 0.02])
    m = H.water_fill(share, cap=34.0)
    assert m.sum() == pytest.approx(200.0)
    assert m.max() <= 34.0 + 1e-9
    assert H.water_fill(np.zeros(4)).sum() == 0.0        # nobody available


def test_water_fill_redistributes_an_absent_players_minutes():
    share = np.full(8, 0.125)
    base = H.water_fill(share, cap=40.0)
    short = H.water_fill(share, np.arange(8) == 0, cap=40.0)
    assert base.sum() == pytest.approx(200.0)
    assert short.sum() == pytest.approx(200.0)
    assert base[1] == pytest.approx(25.0)                # 200 over eight
    assert short[0] == 0.0
    assert short[1] == pytest.approx(200.0 / 7)          # 200 over seven of them


# --------------------------------------------------------- aggregation identity


def _fake_team(rng, n_players=9, pace=70.0):
    """One team-season: player rows whose possession-weighted mean is the team."""
    poss = rng.random(n_players) * 200 + 20
    rows = {c: rng.random(n_players) * 30 for c in H.RATE_STATS}
    rows["poss"] = poss
    return pd.DataFrame(rows).assign(pace=pace)


def test_team_profile_is_the_possession_weighted_mean():
    rng = np.random.default_rng(11)
    t = _fake_team(rng)
    counts = {c: t[c] for c in H.RATE_STATS}             # treat as raw counts
    w = t["poss"] / t["poss"].sum()
    for c in H.RATE_STATS:
        rate = 100.0 * counts[c] / t["poss"]
        team_rate = 100.0 * counts[c].sum() / t["poss"].sum()
        assert float((w * rate).sum()) == pytest.approx(team_rate)


def test_box_map_team_design_reproduces_the_weighted_profile():
    """With one role block a team's design row *is* its standardised profile, so
    the map's team prediction equals the weighted mean of its player values."""
    rng = np.random.default_rng(5)
    feats = list(H.RATE_STATS)
    X = pd.DataFrame(rng.normal(size=(60, len(feats))), columns=feats)
    w = rng.random(60)
    grp = np.repeat(np.arange(6), 10)
    w = w / pd.Series(w).groupby(grp).transform("sum").to_numpy()   # sums to 1
    role = np.zeros(60, dtype=np.int64)
    y = pd.Series(rng.normal(size=6), index=np.arange(6))
    m = H.BoxMap(feats, n_blocks=1, alpha=1.0).fit(X, w, role, grp, y, y,
                                                   min_rows=5)
    assert m.ok
    vo, _ = m.player_values(X, role)
    team_from_players = pd.Series(vo * w).groupby(grp).sum().to_numpy()
    D, groups = m.team_design(X, w, role, grp)
    team_direct = D @ m.theta_o
    assert np.allclose(team_from_players, team_direct, atol=1e-9)


def test_role_blocks_keep_the_identity_and_split_the_coefficients():
    rng = np.random.default_rng(6)
    feats = list(H.RATE_STATS)
    X = pd.DataFrame(rng.normal(size=(90, len(feats))), columns=feats)
    grp = np.repeat(np.arange(9), 10)
    w = rng.random(90)
    w = w / pd.Series(w).groupby(grp).transform("sum").to_numpy()
    role = np.tile([0, 1, 2], 30)
    y = pd.Series(rng.normal(size=9), index=np.arange(9))
    m = H.BoxMap(feats, n_blocks=3, alpha=1.0).fit(X, w, role, grp, y, y,
                                                   min_rows=5)
    assert m.ok
    vo, _ = m.player_values(X, role)
    team_from_players = pd.Series(vo * w).groupby(grp).sum().to_numpy()
    D, _ = m.team_design(X, w, role, grp)
    assert np.allclose(team_from_players, D @ m.theta_o, atol=1e-9)
    assert len(m.coefs()) == 3 * len(feats)


def test_role_of_buckets_by_minutes():
    r = H.role_of([2.0, 14.0, 20.0, 30.0], 3)
    assert list(r) == [0, 1, 1, 2]
    assert list(H.role_of([2.0, 30.0], 1)) == [0, 0]


# ------------------------------------------------------------------ the ridge


def test_per100_ridge_recovers_planted_effects():
    """Three teams, scores built from known offence/defence and a known home edge."""
    off = {1: 6.0, 2: 0.0, 3: -6.0}
    dfn = {1: 3.0, 2: 0.0, 3: -3.0}
    L, hca = 100.0, 4.0
    rows = []
    gid = 0
    for h in (1, 2, 3):
        for a in (1, 2, 3):
            if h == a:
                continue
            for _ in range(40):
                gid += 1
                rows.append({"game_id": gid, "home_id": h, "away_id": a,
                             "home_p100": L + hca / 2 + off[h] - dfn[a],
                             "away_p100": L - hca / 2 + off[a] - dfn[h],
                             "neutral": False, "w": 0.7})
    fit = H.per100_ridge(pd.DataFrame(rows), lam=0.01)
    assert fit.hca == pytest.approx(hca, abs=0.1)
    net = fit.net()
    assert net[1] - net[3] == pytest.approx((6 + 3) - (-6 - 3), abs=0.5)
    assert fit.level == pytest.approx(L, abs=0.5)


def test_per100_ridge_prior_mean_is_what_shrinkage_pulls_toward():
    g = pd.DataFrame({"game_id": [1], "home_id": [1], "away_id": [2],
                      "home_p100": [100.0], "away_p100": [100.0],
                      "neutral": [True], "w": [0.7]})
    fit = H.per100_ridge(g, lam=1e6, prior_o={1: 5.0, 2: -5.0}, level=100.0)
    assert fit.off[1] == pytest.approx(5.0, abs=1e-3)
    assert fit.off[2] == pytest.approx(-5.0, abs=1e-3)


def test_per100_ridge_empty_input_is_safe():
    fit = H.per100_ridge(pd.DataFrame())
    assert fit.off == {} and np.isfinite(fit.level)


# ------------------------------------------------------------------ utilities


def test_shrink_rates_pulls_small_samples_to_the_league_line():
    lg = np.array([20.0])                       # league rate, per 100 possessions
    tot = np.array([[400.0], [20.0]])           # both ran at a raw rate of 40
    denom = np.array([1000.0, 50.0])
    out = H.shrink_rates(tot, denom, lg, pseudo=100.0)
    assert out[0, 0] == pytest.approx(100 * (400 + 20) / 1100, rel=1e-6)
    assert 20.0 < out[1, 0] < out[0, 0] < 40.0  # the 50-possession sample shrinks more


def test_week_of_season_counts_from_the_first_game_and_caps():
    first = pd.Timestamp("2015-11-13")
    wk = H.week_of_season([first, first + pd.Timedelta(days=8),
                           first + pd.Timedelta(days=400)], first)
    assert list(wk) == [0, 1, 10]


# --------------------------------------------------------------- the engine


class _StubFS:
    """A `Foresight` stand-in with a hand-written rotation and dressed list."""

    def __init__(self, rotation, dressed=None):
        self.rotation = rotation            # {team_id: {athlete_id: share}}
        self._dressed = dressed or {}

    def rotation_arrays_before(self, team_id, date, window_games=8, season=None):
        rot = self.rotation.get(int(team_id), {})
        ids = np.array(sorted(rot), dtype=np.int64)
        sh = np.array([rot[int(i)] for i in ids], dtype=float)
        order = np.argsort(-sh, kind="stable")
        return {"athlete_id": ids[order], "min_share": sh[order],
                "games_played": np.full(len(ids), 8, dtype=np.int64),
                "minutes": sh[order] * 1600}

    def dressed(self, game_id):
        return self._dressed.get(int(game_id), {})


def _stub_engine(rotation, dressed=None, **kw):
    eng = PB.BoxEngine.__new__(PB.BoxEngine)
    for k, v in vars(PB.BoxEngine).items():
        if k.isupper():
            setattr(eng, k, v)
    for k, v in kw.items():
        setattr(eng, k, v)
    eng.foresight = bool(dressed)
    eng.fs = _StubFS(rotation, dressed)
    ath = np.array(sorted({a for r in rotation.values() for a in r}), dtype=np.int64)

    class _L:
        pass
    eng.L = _L()
    eng.L.ath = ath
    eng.L.posg = np.zeros(len(ath), dtype=np.int64)
    eng._o_imp = np.zeros(len(ath))
    eng._d_imp = np.zeros(len(ath))
    eng._min_cache = {}
    eng.now = pd.Timestamp("2016-01-04")
    eng.season = 2016
    eng.off_hat = {}
    eng.dfn_hat = {}
    eng.roster_season = {}
    return eng


ROT = {7: {101: 0.17, 102: 0.16, 103: 0.15, 104: 0.14, 105: 0.13,
           106: 0.10, 107: 0.08, 108: 0.07}}


def test_blind_minutes_fill_200_and_ignore_the_box_score():
    eng = _stub_engine(ROT)
    idx, mins = eng.minutes(7, 12345)
    assert mins.sum() == pytest.approx(200.0)
    # the same answer whatever game id is asked for: blind mode never looks
    assert np.allclose(eng.minutes(7, 999)[1], mins)


def test_foresight_minutes_zero_the_undressed_and_reallocate():
    dressed = {55: {7: {101, 102, 103, 104, 106, 107, 108}}}      # 105 did not dress
    eng = _stub_engine(ROT, dressed)
    idx, mins = eng.minutes(7, 55)
    assert mins.sum() == pytest.approx(200.0)
    pos = {int(a): m for a, m in zip(eng.L.ath[idx], mins)}
    assert pos[105] == 0.0
    blind = _stub_engine(ROT)
    bpos = dict(zip(blind.L.ath[blind.minutes(7, None)[0]], blind.minutes(7, None)[1]))
    assert pos[101] >= bpos[101]                           # absorbed some minutes
    assert pos[107] > bpos[107]


def test_foresight_ignores_a_bench_absence_below_the_floor():
    dressed = {55: {7: {101, 102, 103, 104, 105, 106, 107}}}      # 108 at 0.07
    eng = _stub_engine(ROT, dressed, ABS_MIN_SHARE=0.09)
    pos = dict(zip(eng.L.ath[eng.minutes(7, 55)[0]], eng.minutes(7, 55)[1]))
    assert pos[eng.L.ath[list(eng.L.ath).index(108)]] > 0.0


def test_taking_a_player_out_moves_the_team_by_his_value_and_his_replacements():
    """The availability response is arithmetic, not a fitted coefficient."""
    eng = _stub_engine(ROT, {55: {7: set(ROT[7]) - {101}}})
    ai = {int(a): i for i, a in enumerate(eng.L.ath)}
    eng._o_imp[ai[101]] = 4.0        # a star
    eng._o_imp[ai[108]] = -2.0       # the man at the end of the bench
    eng.foresight = False
    full_o, _ = eng.roster_strength(7, None)
    eng.foresight = True
    eng._min_cache = {}
    short_o, _ = eng.roster_strength(7, 55)
    assert short_o < full_o                      # losing a +4 player hurts
    idx, mins = eng.minutes(7, 55)
    w = mins / 40.0
    assert short_o == pytest.approx(float((w * eng._o_imp[idx]).sum()))


def test_team_rating_is_off_hat_plus_the_lineup_deviation():
    eng = _stub_engine(ROT)
    eng.off_hat = {7: 5.0}
    eng.dfn_hat = {7: -1.0}
    eng.roster_season = {7: (2.0, 0.5)}
    idx, mins = eng.minutes(7, None)
    ro, rd = eng.roster_strength(7, None)
    o, d = eng.team_rating(7, None)
    assert o == pytest.approx(5.0 + eng.LINEUP_W * (ro - 2.0))
    assert d == pytest.approx(-1.0 + eng.LINEUP_W * (rd - 0.5))


def test_an_unknown_team_falls_back_to_league_average():
    eng = _stub_engine(ROT)
    assert eng.team_rating(999, None) == (0.0, 0.0)


# ------------------------------------------------------------- as-of honesty


def test_accumulator_only_sees_rows_before_the_clock():
    """`_Acc.add_rows` is fed a slice, and the slice is chosen by `searchsorted`
    on a date-sorted array - so a game on the clock date is excluded."""
    dates = np.array(["2016-01-01", "2016-01-05", "2016-01-10"],
                     dtype="datetime64[ns]")
    r = {"ai": np.array([0, 0, 0], np.int32), "oi": np.zeros(3, np.int32),
         "minutes": np.array([10.0, 20.0, 30.0], np.float32),
         "poss": np.array([10.0, 20.0, 30.0], np.float32),
         "gpace": np.full(3, 70.0, np.float32),
         "starter": np.array([True, True, True]),
         "stats": np.ones((3, len(H.RATE_STATS))), "date": dates}
    hi = int(np.searchsorted(dates, np.datetime64("2016-01-05"), side="left"))
    assert hi == 1                              # the game *on* the clock is out
    acc = PB._Acc(1)
    acc.add_rows(r, slice(0, hi), np.zeros(1), np.zeros(1))
    assert acc.minutes[0] == pytest.approx(10.0)
    acc2 = PB._Acc(1)
    acc2.add_rows(r, slice(0, 3), np.zeros(1), np.zeros(1))
    assert acc2.minutes[0] == pytest.approx(60.0)
    assert acc.games[0] == 1 and acc2.games[0] == 3


def test_accumulator_decay_is_a_scaling_of_every_field():
    acc = PB._Acc(2)
    acc.minutes[:] = [10.0, 20.0]
    acc.stats[:] = 2.0
    acc.scale(0.5)
    assert list(acc.minutes) == [5.0, 10.0]
    assert acc.stats[0, 0] == pytest.approx(1.0)


def test_accumulator_total_is_history_plus_current_and_does_not_mutate():
    h, c = PB._Acc(1), PB._Acc(1)
    h.minutes[0] = 4.0
    c.minutes[0] = 6.0
    t = h.total_with(c)
    assert t.minutes[0] == pytest.approx(10.0)
    assert h.minutes[0] == pytest.approx(4.0)   # inputs untouched


def test_engine_rejects_a_clock_that_moves_backwards():
    eng = _stub_engine(ROT)
    eng.now = pd.Timestamp("2016-02-01")
    with pytest.raises(ValueError):
        PB.BoxEngine.advance(eng, "2016-01-01")


def test_unknown_knob_is_refused():
    with pytest.raises(AttributeError):
        PB.BoxEngine(nonsense_knob=1)


def test_snapshot_dates_span_the_season_in_order():
    d = PB._snapshot_dates(2024)
    assert [x.year for x in d] == [2023, 2023, 2024, 2024, 2024, 2024]
    assert d == sorted(d)


def test_model_wrappers_declare_their_channel():
    from hoops.exp.models import pbox_blind, pbox_fore
    assert pbox_blind.MODEL_FORESIGHT is False
    assert pbox_fore.MODEL_FORESIGHT is True
    assert pbox_blind.Model.FORESIGHT is False
    assert pbox_fore.Model.FORESIGHT is True
