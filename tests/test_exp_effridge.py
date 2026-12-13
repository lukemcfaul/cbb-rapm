"""Unit tests for the adjusted-efficiency ridge (hoops.exp.models.effridge).

Tiny synthetic frames and a hand-rolled store stub only - nothing here reads the
data lake, so these run in CI whether or not `data/mbb/` exists.
"""
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from hoops.exp.models import effridge as E


# ---------------------------------------------------------------- helpers

def _tbox(rows) -> pd.DataFrame:
    """(game_id, team_id, date, pts, home/away, opp_id, opp_pts, fga, orb, to, fta)."""
    df = pd.DataFrame(rows, columns=[
        "game_id", "team_id", "game_date", "team_score", "team_home_away",
        "opponent_team_id", "opponent_team_score", "field_goals_attempted",
        "offensive_rebounds", "total_turnovers", "free_throws_attempted"])
    df["game_date"] = pd.to_datetime(df["game_date"])
    df["season"] = 2020
    return df.assign(poss=E._poss(df))


def _spine(rows) -> pd.DataFrame:
    """(game_id, date, home, away, hs, as, neutral, conf, poss) -> a spine frame."""
    df = pd.DataFrame(rows, columns=["game_id", "date", "home_id", "away_id",
                                     "home_score", "away_score", "neutral",
                                     "conf_game", "poss"])
    df["date"] = pd.to_datetime(df["date"])
    df["season"] = 2020
    return df[E.SPINE_COLS]


class _Store:
    """The three accessors effridge uses, over frames held in memory."""

    def __init__(self, games, tbox, pre=None, now="2020-01-06", season=2020):
        self._games, self._tbox, self._pre = games, tbox, pre
        self.now, self.season = pd.Timestamp(now), season
        self.asked = []

    def games_before(self, date):
        self.asked.append(("games", pd.Timestamp(date)))
        assert pd.Timestamp(date) <= self.now, "looked past the window start"
        return self._games[self._games["date"] < pd.Timestamp(date)].copy()

    def team_box_before(self, date, seasons=None, columns=None):
        self.asked.append(("tbox", pd.Timestamp(date)))
        assert pd.Timestamp(date) <= self.now, "looked past the window start"
        assert max(seasons or [self.season]) <= self.season, "future season"
        tb = self._tbox
        return tb[tb["game_date"] < pd.Timestamp(date)].copy()

    def preseason(self, season):
        """The real store always returns one row per D1 team of `season`."""
        assert season <= self.season
        return self._pre

    def torvik_prev(self, season):              # pragma: no cover - not used in tests
        raise AssertionError("torvik_prev should not be reached in these tests")


# ---------------------------------------------------------------- possessions

def test_poss_matches_the_house_estimator():
    tb = _tbox([(1, 10, "2020-01-01", 70, "home", 20, 65, 60, 10, 12, 25)])
    assert E._poss(tb).iloc[0] == pytest.approx(60 - 10 + 12 + 0.44 * 25)


def test_game_poss_is_the_mean_of_the_two_sides():
    tb = _tbox([(1, 10, "2020-01-01", 70, "home", 20, 65, 60, 10, 12, 0),
                (1, 20, "2020-01-01", 65, "away", 10, 70, 58, 6, 10, 0)])
    q = E._game_poss(tb)
    assert q.loc[1] == pytest.approx(((60 - 10 + 12) + (58 - 6 + 10)) / 2)


# ---------------------------------------------------------------- the solver

def test_ridge_with_no_rows_returns_the_prior_untouched():
    prior = np.array([1.0, 2.0, 3.0])
    out = E._ridge(sparse.csr_matrix((0, 3)), np.zeros(0), np.zeros(0),
                   prior, np.ones(3))
    assert out.tolist() == prior.tolist()


def test_ridge_shrinks_toward_the_prior_not_toward_zero():
    """One observation, y = 10, a single column, prior 4, penalty 1: the answer is
    the precision-weighted average of the datum and the prior, 7."""
    X = sparse.csr_matrix(np.ones((1, 1)))
    out = E._ridge(X, np.array([10.0]), np.array([1.0]),
                   np.array([4.0]), np.array([1.0]))
    assert out[0] == pytest.approx(7.0)


def test_ridge_recovers_an_unpenalised_least_squares_fit():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4))
    beta = np.array([1.0, -2.0, 0.5, 3.0])
    y = X @ beta
    out = E._ridge(sparse.csr_matrix(X), y, np.ones(60), np.zeros(4),
                   np.full(4, 1e-10))
    assert out == pytest.approx(beta, abs=1e-6)


# ---------------------------------------------------------------- designs

def test_eff_design_is_two_rows_per_game_with_the_right_blocks():
    ix = E._Index([10, 20], team_hca=False)
    g = _spine([(1, "2020-01-01", 10, 20, 70, 60, False, True, 68.0)])
    X, y, w, keep = E._eff_design(g, ix)
    A = X.toarray()
    assert A.shape == (2, ix.size)
    assert y == pytest.approx([100 * 70 / 68, 100 * 60 / 68])
    assert A[0, 0] == 1 and A[1, 0] == 1            # intercept on both rows
    assert A[0, 1] == 1 and A[1, 1] == 0            # home-offense bump, home row only
    assert A[0, 2] == 0 and A[1, 2] == 1            # away-offense bump, away row only
    assert A[0, 3] == 1 and A[1, 3] == 1            # conference indicator on both
    assert A[0, ix.off0 + 0] == 1 and A[0, ix.def0 + 1] == 1    # home O vs away D
    assert A[1, ix.off0 + 1] == 1 and A[1, ix.def0 + 0] == 1    # away O vs home D


def test_site_weight_scales_the_home_edge_by_venue_and_conference():
    """A neutral venue keeps only `hca_neutral_mult` of the league edge, a
    non-conference venue gets `hca_nc_mult` of it, a conference venue all of it."""
    w = E._site_weight([True, False, False], [False, False, True])
    assert w.tolist() == [P_NEU(), P_NC(), 1.0]


def P_NEU():
    return float(E.P["hca_neutral_mult"])


def P_NC():
    return float(E.P["hca_nc_mult"])


def test_eff_design_zeroes_the_site_terms_when_the_neutral_edge_is_switched_off():
    ix = E._Index([10, 20], team_hca=True)
    g = _spine([(1, "2020-01-01", 10, 20, 70, 60, True, False, 68.0)])
    E.P.update(hca_neutral_mult=0.0)
    try:
        A = E._eff_design(g, ix)[0].toarray()
    finally:
        E.P.update(hca_neutral_mult=0.2)
    assert A[:, 1].sum() == 0 and A[:, 2].sum() == 0
    assert A[:, ix.hdev0:].sum() == 0               # no per-team home edge either


def test_eff_design_skips_games_whose_teams_are_not_indexed():
    ix = E._Index([10, 20], team_hca=False)
    g = _spine([(1, "2020-01-01", 10, 20, 70, 60, False, False, 68.0),
                (2, "2020-01-02", 10, 99, 70, 60, False, False, 68.0)])
    X, y, w, keep = E._eff_design(g, ix)
    assert keep.tolist() == [True, False]
    assert X.shape[0] == 2                          # one game, two rows


def test_pace_ridge_recovers_planted_log_tempos():
    """poss = pace_h * pace_a / lg_pace is additive in logs, so the ridge should
    read the planted team tempos straight back out of a synthetic round robin."""
    teams = [10, 20, 30, 40, 50, 60]
    truth = dict(zip(teams, [0.10, 0.05, 0.0, -0.05, -0.10, 0.0]))
    rows, gid = [], 0
    for h in teams:
        for a in teams:
            if h == a:
                continue
            gid += 1
            q = 68.0 * np.exp(truth[h] + truth[a])
            rows.append((gid, "2020-01-01", h, a, 70, 70, True, False, q))
    g = _spine(rows)
    ix = E._Index(teams, team_hca=False)
    prior = np.zeros(3 + ix.n)
    prior[0] = np.log(68.0)
    pen = np.full(3 + ix.n, 1e-8)
    b = E._fit_pace(g, ix, prior, pen, 0.0, "2020-02-01")
    got = dict(zip(ix.teams, b[3:] - b[3:].mean()))
    want = {t: truth[t] - np.mean(list(truth.values())) for t in teams}
    for t in teams:
        assert got[t] == pytest.approx(want[t], abs=1e-6)


def test_eff_ridge_recovers_planted_offense_and_defense():
    teams = [10, 20, 30, 40, 50, 60]
    off = dict(zip(teams, [6.0, 3.0, 0.0, -3.0, -6.0, 0.0]))
    dfn = dict(zip(teams, [-4.0, 2.0, 0.0, 4.0, -2.0, 0.0]))
    rows, gid = [], 0
    for h in teams:
        for a in teams:
            if h == a:
                continue
            gid += 1
            q = 100.0            # 100 possessions: efficiency == points
            rows.append((gid, "2020-01-01", h, a,
                         105 + off[h] + dfn[a], 105 + off[a] + dfn[h],
                         True, False, q))
    g = _spine(rows)
    ix = E._Index(teams, team_hca=False)
    prior = np.zeros(ix.size)
    prior[0] = 100.0
    pen = np.full(ix.size, 1e-8)
    pen[0] = 1e-10
    b = E._fit_eff(g, ix, prior, pen, 0.0, "2020-02-01")
    f = E._Fit(ix, b, np.zeros(3 + ix.n))
    net = f.net()
    want = np.array([off[t] - dfn[t] for t in teams])
    assert (net.to_numpy() - net.mean()) == pytest.approx(want - want.mean(), abs=1e-6)


# ---------------------------------------------------------------- buy games

def test_buy_games_orients_the_pooled_sub_d1_opponent():
    tb = _tbox([(7, 10, "2020-01-01", 95, "home", 999, 55, 60, 10, 12, 0),
                (7, 999, "2020-01-01", 55, "away", 10, 95, 50, 5, 20, 0)])
    out = E._buy_games(tb, pd.Index([], dtype="int64"), {10})
    assert len(out) == 1
    r = out.iloc[0]
    assert r["home_id"] == 10 and r["away_id"] == E.NON_D1
    assert r["home_score"] == 95 and r["away_score"] == 55
    assert bool(r["neutral"]) is False


def test_buy_games_never_re_adds_a_game_the_canonical_table_already_has():
    """The canonical table drops forfeits and duplicate listings; those rows are
    still in the box score, so the filter has to be on D1-vs-sub-D1, not just on
    'absent from the table'."""
    tb = _tbox([(7, 10, "2020-01-01", 95, "home", 20, 55, 60, 10, 12, 0),
                (7, 20, "2020-01-01", 55, "away", 10, 95, 50, 5, 20, 0)])
    assert len(E._buy_games(tb, pd.Index([], dtype="int64"), {10, 20})) == 0
    assert len(E._buy_games(tb, pd.Index([7]), {10})) == 0


# ---------------------------------------------------------------- site terms

def test_hca_split_sums_to_the_league_edge():
    E.P.update(lg_hca=5.0, hca_split=0.7)
    try:
        a, b = E._hca_split()
        assert a == pytest.approx(3.5) and b == pytest.approx(-1.5)
        assert a - b == pytest.approx(5.0)          # the margin effect
    finally:
        E.P.update(lg_hca=4.7, hca_split=0.6)


# ---------------------------------------------------------------- features

def test_pre_features_impute_low_rather_than_dropping_teams():
    pre = pd.DataFrame({"espn_team_id": [10, 20],
                        "ret_min_share": [0.8, np.nan],
                        "recruit_points": [500.0, np.nan],
                        "ap_preseason": [3.0, np.nan],
                        "portal_net": [2.0, np.nan],
                        "portal_in_rating": [0.9, np.nan],
                        "recruit_points_247": [np.nan, np.nan]})
    f = E._pre_features(pre, None)
    assert list(f.index) == [10, 20]
    assert f.notna().all().all()
    assert f.loc[10, "ap"] > f.loc[20, "ap"] == 0.0     # unranked scores 0


# ---------------------------------------------------------------- end to end

def _round_robin_store(now="2020-02-03"):
    """Six teams, a double round robin through January, team 10 best, 60 worst."""
    teams = [10, 20, 30, 40, 50, 60]
    rating = dict(zip(teams, [10.0, 6.0, 2.0, -2.0, -6.0, -10.0]))
    games, box, gid = [], [], 0
    day = pd.Timestamp("2020-01-01")
    for h in teams:
        for a in teams:
            if h == a:
                continue
            gid += 1
            d = day + pd.Timedelta(days=gid % 28)
            hs = 70 + int(round((rating[h] - rating[a]) / 2 + 2))
            as_ = 70 - int(round((rating[h] - rating[a]) / 2 - 2))
            games.append((gid, d, h, a, hs, as_, False, False, np.nan))
            for t, o, pts, opp, ha in ((h, a, hs, as_, "home"), (a, h, as_, hs, "away")):
                box.append((gid, t, d, pts, ha, o, opp, 60, 10, 12, 0))
    g = _spine(games).drop(columns=["poss"])
    pre = pd.DataFrame({"espn_team_id": teams, "ret_min_share": 0.5,
                        "recruit_points": np.nan, "ap_preseason": np.nan,
                        "portal_net": np.nan, "portal_in_rating": np.nan,
                        "recruit_points_247": np.nan})
    return _Store(g, _tbox(box), pre=pre, now=now), rating


def test_predict_returns_scores_for_every_game_and_ranks_the_teams_right():
    store, rating = _round_robin_store()
    E.P.update(preseason_adj=False, nond1=0.0, torvik_w=0.0, ret_pen_slope=0.0)
    try:
        m = E.Model()
        m.fit(store)
        ask = pd.DataFrame({"game_id": [901, 902], "date": pd.Timestamp("2020-02-05"),
                            "season": 2020, "home_id": [10, 60], "away_id": [60, 10],
                            "neutral": False, "conf_game": False,
                            "rest_home": 2.0, "rest_away": 2.0})
        out = m.predict(store, ask)
        assert list(out.columns) == ["game_id", "pred_home", "pred_away"]
        assert len(out) == 2 and out[["pred_home", "pred_away"]].notna().all().all()
        # the best team hosting the worst is a big favourite; reverse the venue and
        # the sign flips but the two margins differ by exactly twice the home edge
        m1 = out.loc[0, "pred_home"] - out.loc[0, "pred_away"]
        m2 = out.loc[1, "pred_home"] - out.loc[1, "pred_away"]
        assert m1 > 10 > 0 > m2 and m1 > -m2
        hca_pts = (m1 + m2) / 2
        assert hca_pts == pytest.approx(E.P["lg_hca"] * 68.0 / 100.0, rel=0.25)
        # and the scores should be in the right neighbourhood, not raw efficiencies
        assert 55 < out["pred_home"].min() and out["pred_home"].max() < 100
    finally:
        E.P.update(preseason_adj=True, nond1=0.25, torvik_w=0.40, ret_pen_slope=1.0)


def test_predict_only_ever_asks_the_store_for_the_window_start():
    store, _ = _round_robin_store()
    E.P.update(preseason_adj=False, nond1=0.0, torvik_w=0.0, ret_pen_slope=0.0)
    try:
        m = E.Model()
        m.fit(store)
        ask = pd.DataFrame({"game_id": [901], "date": pd.Timestamp("2020-02-05"),
                            "season": 2020, "home_id": [10], "away_id": [20],
                            "neutral": False, "conf_game": False,
                            "rest_home": 2.0, "rest_away": 2.0})
        m.predict(store, ask)
    finally:
        E.P.update(preseason_adj=True, nond1=0.25, torvik_w=0.40, ret_pen_slope=1.0)
    assert store.asked, "the model read nothing at all"
    assert {d for _, d in store.asked} == {store.now}


def test_an_empty_history_falls_back_to_the_prior_without_blowing_up():
    store, _ = _round_robin_store(now="2019-12-30")     # clock before any game
    E.P.update(preseason_adj=False, nond1=0.0, torvik_w=0.0, ret_pen_slope=0.0)
    try:
        m = E.Model()
        m.fit(store)
        ask = pd.DataFrame({"game_id": [901], "date": pd.Timestamp("2019-12-31"),
                            "season": 2020, "home_id": [10], "away_id": [20],
                            "neutral": False, "conf_game": False,
                            "rest_home": np.nan, "rest_away": np.nan})
        out = m.predict(store, ask)
    finally:
        E.P.update(preseason_adj=True, nond1=0.25, torvik_w=0.40, ret_pen_slope=1.0)
    assert len(out) == 1 and out[["pred_home", "pred_away"]].notna().all().all()
    assert 50 < out.loc[0, "pred_home"] < 95
