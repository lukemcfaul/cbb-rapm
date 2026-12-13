"""Synthetic tests for the with/without (on-off) rating lane.

Nothing here reads the data lake: every frame is hand-built and small enough to
reason about. The properties that matter are (a) the baseline ridge recovers
planted team strengths, (b) the absence design matrix has the right signs,
(c) the shrinkage does what empirical Bayes says it should, (d) the fit is
strictly as-of, and (e) the panel's streak counters and rotation thresholds
match a game log you can read by eye.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hoops.exp import players_onoff as O
from hoops.exp import players_onoff_eval as E


# --------------------------------------------------------------- helpers

def _games(rows):
    """rows: (game_id, date, season, home, away, hs, as_, neutral)"""
    df = pd.DataFrame(rows, columns=["game_id", "date", "season", "home_id",
                                     "away_id", "home_score", "away_score", "neutral"])
    df["date"] = pd.to_datetime(df["date"])
    df["conf_game"] = False
    df["rest_home"] = df["rest_away"] = 3.0
    df["spread_close"] = np.nan
    df["total_close"] = np.nan
    df["line_source"] = None
    return df


def _round_robin(strength: dict, season=2020, start="2020-01-01", reps=20,
                 hca=0.0, noise=0.0, seed=0):
    """Every ordered pair plays `reps` times; margin = strength diff + hca."""
    rng = np.random.default_rng(seed)
    rows, gid = [], 1
    d0 = pd.Timestamp(start)
    teams = list(strength)
    for r in range(reps):
        for i, h in enumerate(teams):
            for a in teams[i + 1:]:
                m = strength[h] - strength[a] + hca + (rng.normal(0, noise) if noise else 0)
                rows.append((gid, d0 + pd.Timedelta(days=gid), season, h, a,
                             70 + m, 70, False))
                gid += 1
                m2 = strength[a] - strength[h] + hca
                rows.append((gid, d0 + pd.Timedelta(days=gid), season, a, h,
                             70 + m2, 70, False))
                gid += 1
    return _games(rows)


# ====================================================== the baseline team ridge


def test_team_ridge_recovers_planted_strengths_and_home_court():
    strength = {1: 10.0, 2: 0.0, 3: -10.0, 4: 4.0}
    g = _round_robin(strength, hca=3.0)
    m = O.TeamRidge(lam=1e-6, halflife=1e9).fit(g, g["date"].max() + pd.Timedelta(days=1))
    assert m.n_fit == len(g)
    assert m.hca == pytest.approx(3.0, abs=0.05)
    r = {t: m.r[m.idx[t]] for t in strength}
    centred = {t: r[t] - np.mean(list(r.values())) for t in r}
    for t, s in strength.items():
        assert centred[t] == pytest.approx(s - np.mean(list(strength.values())), abs=0.1)


def test_team_ridge_predicts_the_planted_margin_and_respects_neutral():
    g = _round_robin({1: 8.0, 2: 0.0, 3: -8.0}, hca=4.0)
    m = O.TeamRidge(lam=1e-6, halflife=1e9).fit(g, g["date"].max() + pd.Timedelta(days=1))
    frame = _games([(99, "2020-03-01", 2020, 1, 3, 0, 0, False),
                    (98, "2020-03-01", 2020, 1, 3, 0, 0, True)])
    pm, _ = m.predict(frame)
    assert pm[0] == pytest.approx(16.0 + 4.0, abs=0.2)     # hosting
    assert pm[1] == pytest.approx(16.0, abs=0.2)           # neutral: no home edge


def test_team_ridge_unknown_team_is_league_average_not_a_crash():
    g = _round_robin({1: 5.0, 2: 0.0, 3: -5.0})
    m = O.TeamRidge(lam=1.0).fit(g, g["date"].max() + pd.Timedelta(days=1))
    frame = _games([(1000, "2020-03-01", 2020, 1, 777, 0, 0, True)])
    pm, pt = m.predict(frame)
    assert np.isfinite(pm[0]) and np.isfinite(pt[0])
    assert abs(pm[0]) <= O.MARGIN_CLIP


def test_team_ridge_unfitted_falls_back_to_a_flat_home_edge():
    m = O.TeamRidge()
    frame = _games([(1, "2020-03-01", 2020, 1, 2, 0, 0, False),
                    (2, "2020-03-01", 2020, 1, 2, 0, 0, True)])
    pm, _ = m.predict(frame)
    assert pm[0] == pytest.approx(3.5) and pm[1] == pytest.approx(0.0)


# ==================================================== the prior design and signs


def test_prior_features_columns_and_public_cap():
    Z = O.prior_features([0.1, 0.2], [1, 9], [0, 99])
    assert Z.shape == (2, 4)
    assert (Z[:, 0] == 1).all()                     # the per-absent-player constant
    assert Z[0, 2] == pytest.approx(0.1)            # top-3 interaction on, share-scaled
    assert Z[1, 2] == 0.0                           # rank 9 is not top 3
    assert Z[1, 3] == O.PUBLIC_CAP                  # a 99-game streak is capped


def _events(rows, resid):
    """rows: (game_id, athlete_id, share, rank, miss_before, side)"""
    ev = pd.DataFrame(rows, columns=["game_id", "athlete_id", "share", "rank",
                                     "miss_before", "side"])
    ev["x"] = -ev["side"]
    ev["date"] = pd.Timestamp("2020-01-01")
    ev["season"] = 2020
    ev["resid"] = ev["game_id"].map(resid)
    return ev


def test_event_matrix_signs_home_absence_negative_away_positive():
    ev = _events([(1, 50, 0.15, 1, 0, 1),        # home team's player out
                  (2, 50, 0.15, 1, 0, -1)],      # away team's player out
                 {1: -3.0, 2: +3.0})
    gids, X, players, Z, resid = O.event_matrix(ev)
    assert list(players) == [50]
    assert X.toarray().ravel().tolist() == [-1.0, 1.0]
    assert Z[0, 1] == pytest.approx(-0.15) and Z[1, 1] == pytest.approx(0.15)
    assert resid.tolist() == [-3.0, 3.0]


def test_event_matrix_sums_two_absences_in_one_game():
    ev = _events([(1, 50, 0.15, 1, 0, 1), (1, 51, 0.10, 4, 0, 1)], {1: -5.0})
    gids, X, players, Z, resid = O.event_matrix(ev)
    assert len(gids) == 1 and len(resid) == 1
    assert sorted(X.toarray().ravel().tolist()) == [-1.0, -1.0]
    assert Z[0, 1] == pytest.approx(-0.25)          # the shares add
    assert Z[0, 0] == pytest.approx(-2.0)           # two per-player constants


def test_fit_prior_recovers_a_planted_scalar_rule():
    rng = np.random.default_rng(3)
    rows, resid = [], {}
    for i in range(4000):
        share = float(rng.uniform(0.06, 0.2))
        side = 1 if i % 2 else -1
        x = -side
        rows.append((i, 100 + i % 50, share, 2, 0, side))
        resid[i] = x * 9.0 * share                  # exactly k = 9, no noise
    ev = _events(rows, resid)
    _, _, _, Z, r = O.event_matrix(ev)
    k = O.fit_prior(Z, r, np.ones(len(r)), scalar_only=True)
    assert k[O.SCALAR_COL] == pytest.approx(9.0, abs=0.05)
    assert k[0] == 0.0 and k[2] == 0.0              # the other columns stay switched off


# ========================================================== shrinkage behaviour


def _planted_player_events(impacts, n_each=40, sigma=0.0, seed=1):
    rng = np.random.default_rng(seed)
    rows, resid, gid = [], {}, 0
    for aid, imp in impacts.items():
        for j in range(n_each):
            side = 1 if j % 2 else -1
            x = -side
            rows.append((gid, aid, 0.12, 3, 0, side))
            resid[gid] = x * imp + (rng.normal(0, sigma) if sigma else 0.0)
            gid += 1
    return _events(rows, resid)


def test_fit_deltas_recovers_planted_player_impacts_with_a_weak_penalty():
    ev = _planted_player_events({1: 4.0, 2: -2.0, 3: 0.0})
    _, X, players, Z, r = O.event_matrix(ev)
    delta, n_eff = O.fit_deltas(X, r, np.ones(len(r)), lam=1e-6)
    got = dict(zip(players, delta))
    assert got[1] == pytest.approx(4.0, abs=0.01)
    assert got[2] == pytest.approx(-2.0, abs=0.01)
    assert got[3] == pytest.approx(0.0, abs=0.01)
    assert set(n_eff.tolist()) == {40.0}


def test_fit_deltas_shrinks_toward_zero_by_n_over_n_plus_lambda():
    ev = _planted_player_events({1: 4.0}, n_each=10)
    _, X, players, Z, r = O.event_matrix(ev)
    lam = 30.0
    delta, n_eff = O.fit_deltas(X, r, np.ones(len(r)), lam=lam)
    assert delta[0] == pytest.approx(4.0 * 10 / (10 + lam), rel=1e-6)
    assert n_eff[0] == pytest.approx(10.0)


def test_eb_tau2_finds_planted_between_player_spread_and_floors_when_there_is_none():
    rng = np.random.default_rng(5)
    impacts = {i: float(rng.normal(0, 3.0)) for i in range(400)}
    ev = _planted_player_events(impacts, n_each=12, sigma=10.0, seed=6)
    _, X, _, _, r = O.event_matrix(ev)
    sigma2, tau2 = O.eb_tau2(X, r, np.ones(len(r)))
    assert sigma2 == pytest.approx(100 + 9, rel=0.3)
    assert tau2 == pytest.approx(9.0, rel=0.5)      # ceiling is 9.0, planted sd is 3

    flat = _planted_player_events({i: 0.0 for i in range(400)}, n_each=12,
                                  sigma=10.0, seed=7)
    _, Xf, _, _, rf = O.event_matrix(flat)
    _, tau2f = O.eb_tau2(Xf, rf, np.ones(len(rf)))
    assert tau2f == pytest.approx(O.TAU2_FLOOR, abs=0.5)


def test_eb_tau2_declines_to_guess_on_a_tiny_sample():
    ev = _planted_player_events({1: 4.0}, n_each=3)
    _, X, _, _, r = O.event_matrix(ev)
    _, tau2 = O.eb_tau2(X, r, np.ones(len(r)))
    assert tau2 == O.TAU2_FLOOR                     # < 30 players with >= 2 events


# ================================================================== as-of rules


def test_fit_asof_ignores_events_on_or_after_the_as_of_date():
    ev = _planted_player_events({1: 3.0, 2: -3.0}, n_each=200, sigma=5.0)
    ev["date"] = pd.Timestamp("2020-01-01") + pd.to_timedelta(
        np.arange(len(ev)) // 4, unit="D")
    cut = pd.Timestamp("2020-02-01")
    early = O.fit_asof(ev, cut, min_events=10)
    # the same frame with the future rewritten to nonsense must give the same fit
    poisoned = ev.copy()
    mask = poisoned["date"] >= cut
    poisoned.loc[mask, "resid"] = 999.0
    also = O.fit_asof(poisoned, cut, min_events=10)
    assert np.allclose(early.coef, also.coef)
    assert np.allclose(early.delta, also.delta)
    assert early.n_events == also.n_events < len(ev)


def test_fit_asof_returns_none_before_there_is_anything_to_fit():
    ev = _planted_player_events({1: 3.0}, n_each=5)
    assert O.fit_asof(ev, pd.Timestamp("2019-01-01"), min_events=10) is None


def test_fit_asof_decays_old_events():
    """An old event and a new one with opposite signs: the recent one wins."""
    ev = _events([(1, 7, 0.12, 3, 0, 1), (2, 7, 0.12, 3, 0, 1)], {1: -10.0, 2: +10.0})
    ev.loc[0, "date"] = pd.Timestamp("2010-01-01")      # ancient, cost 10
    ev.loc[1, "date"] = pd.Timestamp("2020-01-01")      # recent, gain 10
    fit = O.fit_asof(ev, pd.Timestamp("2020-06-01"), halflife=365.0, lam=1.0,
                     min_events=1)
    assert fit.delta[0] < 0      # the recent (negative-impact) event dominates


# ======================================================== the rotation panel


def _log(rows):
    """rows: (game_id, date, athlete_id, minutes or None)"""
    df = pd.DataFrame(rows, columns=["game_id", "date", "athlete_id", "minutes"])
    df["date"] = pd.to_datetime(df["date"])
    df["played"] = df["minutes"].notna()
    df["spine"] = True
    df["season"] = 2020
    df["team_id"] = 1
    return df


def test_panel_flags_absences_streaks_and_the_rotation_bar():
    # five players at 40 minutes each = 200 team minutes, share 0.20 apiece.
    # player 5 misses games 4 and 5, comes back for game 6.
    rows = []
    for g in range(1, 7):
        for a in range(1, 6):
            out = (a == 5 and g in (4, 5))
            rows.append((g, f"2020-01-0{g}", a, None if out else 40.0))
    panel = O._panel_one_team(_log(rows), 2020, 1, window=10, min_share=0.06,
                              min_games=2)
    p5 = panel[panel["athlete_id"] == 5].sort_values("game_id")
    # game 1 and 2 are below min_games (he has 0 then 1 trailing appearances)
    assert p5["game_id"].tolist() == [3, 4, 5, 6]
    assert p5["absent"].tolist() == [False, True, True, False]
    assert p5["miss_through"].tolist() == [0, 1, 2, 0]
    assert p5["miss_before"].tolist() == [0, 0, 1, 2]
    # his trailing share decays while he is out, and everyone is ranked by share
    assert p5.loc[p5["game_id"] == 4, "share"].iloc[0] == pytest.approx(0.2)
    assert p5.loc[p5["game_id"] == 6, "share"].iloc[0] < 0.2
    assert panel.loc[panel["game_id"] == 6, "rank"].min() == 1


def test_panel_excludes_players_under_the_minute_share_floor():
    rows = []
    for g in range(1, 6):
        rows.append((g, f"2020-01-0{g}", 1, 190.0))       # a hog
        rows.append((g, f"2020-01-0{g}", 2, 10.0))        # 5 % share
    panel = O._panel_one_team(_log(rows), 2020, 1, window=10, min_share=0.06,
                              min_games=2)
    assert set(panel["athlete_id"]) == {1}


def test_panel_keeps_a_listed_dnp_and_a_missing_row_as_the_same_absence():
    rows = []
    for g in range(1, 6):
        for a in (1, 2, 3):
            rows.append((g, f"2020-01-0{g}", a, 60.0))
    # game 6: player 3 is listed as a DNP (minutes None), player 2 has no row
    rows += [(6, "2020-01-06", 1, 100.0), (6, "2020-01-06", 3, None)]
    panel = O._panel_one_team(_log(rows), 2020, 1, window=10, min_share=0.06,
                              min_games=2)
    g6 = panel[panel["game_id"] == 6].set_index("athlete_id")
    assert bool(g6.loc[2, "absent"]) and bool(g6.loc[3, "absent"])


# ============================================================ the predictor


def _stub_onoff(foresight: bool, delta: dict, coef=(0.0, 20.0, 0.0, 0.0)):
    m = O.OnOff(foresight=foresight)
    snapshot = pd.Timestamp("2020-01-06")
    m._snap = pd.DataFrame({"season": 2020, "snapshot": snapshot,
                            "athlete_id": list(delta),
                            "delta": list(delta.values()),
                            "n_eff": 10.0, "shrink": 0.5})
    m._prior = pd.DataFrame([{"season": 2020, "snapshot": snapshot,
                              **dict(zip(O.PRIOR_NAMES, coef)), "scalar_k": coef[1],
                              "sigma2": 120.0, "tau2": 1.0, "lam": 120.0,
                              "n_events": 1000, "n_games": 900}])
    m._blind = pd.DataFrame({"season": [2020], "snapshot": [snapshot],
                             "team_id": [1], "athlete_id": [50], "share": [0.15],
                             "rank": [1], "miss_streak": [2]})
    m._rates = pd.DataFrame({"season": 2020, "k": [0, 1, 2, 3],
                             "p_out": [0.02, 0.6, 0.7, 0.8], "n": 1})
    return m, snapshot


class _FakeStore:
    def __init__(self, now, season):
        self.now, self.season = pd.Timestamp(now), season


def test_blind_adjustment_is_negative_for_the_home_team_and_scaled_by_probability():
    m, snap = _stub_onoff(False, {50: 0.0})
    gm = pd.DataFrame({"game_id": [1, 2], "home_id": [1, 2], "away_id": [2, 1]})
    adj = m.adjustment(_FakeStore(snap, 2020), gm)
    # prior = 20 * 0.15 = 3.0 points, times p(out | 2 games missed) = 0.7
    assert adj.loc[1] == pytest.approx(-3.0 * 0.7)
    assert adj.loc[2] == pytest.approx(+3.0 * 0.7)


def test_blind_adjustment_adds_the_player_specific_delta():
    m, snap = _stub_onoff(False, {50: 1.0})
    gm = pd.DataFrame({"game_id": [1], "home_id": [1], "away_id": [2]})
    adj = m.adjustment(_FakeStore(snap, 2020), gm)
    assert adj.loc[1] == pytest.approx(-(3.0 + 1.0) * 0.7)
    m2, _ = _stub_onoff(False, {50: 1.0})
    m2.use_delta = False
    assert m2.adjustment(_FakeStore(snap, 2020), gm).loc[1] == pytest.approx(-3.0 * 0.7)


def test_blind_adjustment_is_zero_when_nobody_is_known_to_be_missing():
    m, snap = _stub_onoff(False, {50: 0.0})
    gm = pd.DataFrame({"game_id": [1], "home_id": [7], "away_id": [8]})
    assert m.adjustment(_FakeStore(snap, 2020), gm).loc[1] == 0.0


def test_scalar_only_mode_uses_k_times_share_and_nothing_else():
    m, snap = _stub_onoff(False, {50: 0.0}, coef=(5.0, 20.0, 7.0, 1.0))
    m.scalar_only = True
    gm = pd.DataFrame({"game_id": [1], "home_id": [1], "away_id": [2]})
    adj = m.adjustment(_FakeStore(snap, 2020), gm)
    assert adj.loc[1] == pytest.approx(-(20.0 * 0.15) * 0.7)


def test_clip_low_floors_a_negative_impact():
    m, snap = _stub_onoff(False, {50: -10.0})
    gm = pd.DataFrame({"game_id": [1], "home_id": [1], "away_id": [2]})
    assert m.adjustment(_FakeStore(snap, 2020), gm).loc[1] > 0     # unclipped: a gain
    m.clip_low = 0.0
    assert m.adjustment(_FakeStore(snap, 2020), gm).loc[1] == 0.0


# ================================================================ ATS grading


def test_ats_block_arithmetic_matches_a_hand_counted_book():
    bets = pd.DataFrame({"date": pd.to_datetime(["2020-01-01"] * 3 + ["2020-01-02"] * 2),
                         "margin": [1.0, -1.0, 0.0, 2.0, 3.0]})
    r = E.ats_block(bets, n_boot=200)
    assert r["bets"] == 5 and r["decided"] == 4 and r["pushes"] == 1
    assert r["wins"] == 3 and r["losses"] == 1
    assert r["pct"] == pytest.approx(75.0)
    assert r["roi_pct"] == pytest.approx(round(100 * (3 * 10 / 11 - 1) / 5, 2))
    assert 0.0 <= r["p_above_breakeven"] <= 1.0


def test_ats_block_on_an_empty_book():
    assert E.ats_block(pd.DataFrame({"date": [], "margin": []}))["bets"] == 0


def test_break_even_is_the_minus_110_number():
    assert E.BREAK_EVEN == pytest.approx(0.523810, abs=1e-6)


# ====================================================== recurrence (blind channel)


def test_recurrence_rates_use_only_earlier_seasons():
    panel = pd.DataFrame({
        "season": [2018] * 4 + [2019] * 4,
        "athlete_id": [1, 1, 2, 2] * 2,
        "miss_before": [0, 1, 0, 1] * 2,
        # 2018: a player who missed one game always misses the next.
        # 2019: he never does. A 2019 rating may only see the 2018 behaviour.
        "absent": [False, True, False, True, False, False, False, False]})
    r = O.recurrence_rates(panel, seasons=(2019,))
    assert float(r.loc[r["k"] == 1, "p_out"].iloc[0]) == pytest.approx(1.0)
    assert float(r.loc[r["k"] == 0, "p_out"].iloc[0]) == pytest.approx(0.0)
