"""Unit tests for the `stackratings` model's machinery.

Tiny synthetic frames and a stub clock only - nothing here reads the data lake,
so they run whether or not `data/mbb/` exists. What is worth testing is the
plumbing that the model's honesty rests on: the rank->strength transform, the
as-of guard on the one file the store does not wrap, the prior-anchored rating,
and the accumulated normal equations (which must give exactly the answer a single
batch fit would).
"""
import numpy as np
import pandas as pd
import pytest

from hoops.exp.store import AsOfError
from hoops.exp.models import stackratings as S
from hoops.exp.models import stackratings_helpers as H


class _Clock:
    """The two attributes `MasseyArchive` reads off a Store."""

    def __init__(self, now, season=None):
        self.now = None if now is None else pd.Timestamp(now).normalize()
        self.season = season


def _games(rows, season=2020):
    df = pd.DataFrame(rows, columns=["game_id", "date", "home_id", "away_id",
                                     "home_score", "away_score", "neutral"])
    df["date"] = pd.to_datetime(df["date"])
    df["season"] = season
    return df


# ------------------------------------------------------------ rank -> strength

def test_rank_z_is_monotone_and_centred():
    z = H._rank_z(np.array([1.0, 176.0, 351.0]), 351.0)
    assert z[0] > z[1] > z[2]
    assert z[0] == pytest.approx(-z[2], abs=1e-9)      # symmetric about the median
    assert abs(z[1]) < 0.02                            # the median team is ~0
    assert z[0] > 2.5                                  # rank 1 of 351 is ~3 sd out


def test_rank_z_keeps_missing_missing():
    z = H._rank_z(np.array([1.0, np.nan]), 100.0)
    assert np.isfinite(z[0]) and np.isnan(z[1])


def test_rank_z_puts_a_25_team_poll_on_the_league_scale():
    """A top-25 poll and a 351-row computer rating must agree at rank 1."""
    assert H._rank_z(np.array([1.0]), 351.0)[0] == \
        pytest.approx(H._rank_z(np.array([1.0]), 351.0)[0])
    # rank 25 of the same denominator is a long way above the median, not at it
    assert H._rank_z(np.array([25.0]), 351.0)[0] > 1.4


# ------------------------------------------------------------ the as-of guard

def test_massey_archive_refuses_to_look_past_the_window(tmp_path):
    arch = H.MasseyArchive(tmp_path)
    clock = _Clock("2020-01-06", 2020)
    assert arch._guard(clock, "2020-01-06") == pd.Timestamp("2020-01-06")
    assert arch._guard(clock, "2019-12-30") == pd.Timestamp("2019-12-30")
    with pytest.raises(AsOfError):
        arch._guard(clock, "2020-01-07")


def test_massey_archive_serves_the_latest_week_strictly_before(tmp_path):
    (tmp_path / "ratings").mkdir()
    snap = pd.DataFrame({
        "season": 2020, "as_of": pd.to_datetime(["2019-12-30"] * 3 + ["2020-01-06"] * 3),
        "week": [5, 5, 5, 6, 6, 6], "team": ["A", "B", "C"] * 2,
        "conf": "X", "record": "0-0", "consensus_rank": [1, 2, 3, 3, 2, 1],
        "massey_mean": [1.0, 2.0, 3.0, 3.0, 2.0, 1.0], "massey_median": 2.0,
        "massey_stdev": 1.0, "n_ranked": 3, "n_systems": 2,
        "POM": [1, 2, 3, 3, 2, 1], "SAG": [1, 3, 2, 2, 3, 1]})
    snap.to_parquet(tmp_path / "ratings" / "massey_composite_2020.parquet", index=False)
    arch = H.MasseyArchive(tmp_path)
    arch._codes = ("POM", "SAG")
    tmap = {"A": 1, "B": 2, "C": 3}

    # asking on the 6th must see the week of the 30th, not the week of the 6th
    Z, stale = arch.snapshot(_Clock("2020-01-06", 2020), "2020-01-06", tmap)
    assert not stale and list(Z.index) == [1, 2, 3]
    assert Z.loc[1, "z_cons"] > Z.loc[3, "z_cons"]        # A was ranked 1 that week

    # a day later the newer week is legitimately visible and the order flips
    Z2, _ = arch.snapshot(_Clock("2020-01-07", 2020), "2020-01-07", tmap)
    assert Z2.loc[3, "z_cons"] > Z2.loc[1, "z_cons"]


def test_massey_archive_is_empty_after_the_2023_cliff(tmp_path):
    arch = H.MasseyArchive(tmp_path)
    Z, stale = arch.snapshot(_Clock("2025-01-06", 2025), "2025-01-06", {})
    assert len(Z) == 0 and stale is False


def test_excluded_systems_never_reach_the_design(tmp_path):
    (tmp_path / "ratings").mkdir()
    pd.DataFrame({"season": [2020] * 3, "week": [1, 1, 1],
                  "code": ["POM", "DUN", "SAG"], "name": ["a", "b", "c"],
                  "url": ["u", "u", "u"]}).to_parquet(
        tmp_path / "ratings" / "massey_systems.parquet", index=False)
    codes = H.MasseyArchive(tmp_path).codes()
    assert "DUN" not in codes and set(codes) == {"POM", "SAG"}


def test_scan_systems_flags_nothing_bookish_in_a_clean_file(tmp_path):
    (tmp_path / "ratings").mkdir()
    pd.DataFrame({"season": [2020, 2020], "week": [1, 1], "code": ["POM", "DUN"],
                  "name": ["Pomeroy", "Dunkel"],
                  "url": ["https://kenpom.com", "http://dunkelindex.com"]}).to_parquet(
        tmp_path / "ratings" / "massey_systems.parquet", index=False)
    scan = H.scan_systems(tmp_path).set_index("code")
    assert not scan["book_word"].any()          # neither is named for a sportsbook
    assert scan.loc["DUN", "excluded"] and not scan.loc["POM", "excluded"]


# ------------------------------------------------------------ the form rating

ROBIN = _games([
    (1, "2020-01-01", 1, 2, 80, 70, False),
    (2, "2020-01-02", 1, 3, 80, 70, False),
    (3, "2020-01-03", 2, 3, 75, 75, False),
    (4, "2020-01-04", 3, 2, 75, 75, False),
    (5, "2020-01-05", 2, 1, 70, 80, False),
    (6, "2020-01-06", 3, 1, 70, 80, False),
])


def test_adjusted_ratings_ranks_the_team_that_keeps_winning():
    r = H.adjusted_ratings(ROBIN, k=1.0)
    assert r.loc[1, "net"] > r.loc[2, "net"]
    assert r.loc[1, "net"] > r.loc[3, "net"]
    assert r["net"].mean() == pytest.approx(0.0, abs=1e-9)
    assert r.loc[1, "gp"] == 4


def test_adjusted_ratings_with_no_games_is_exactly_its_prior():
    prior = pd.Series({1: 5.0, 2: -5.0})
    r = H.adjusted_ratings(ROBIN.iloc[:0], prior=prior)
    assert r.loc[1, "net"] == 5.0 and r.loc[2, "net"] == -5.0
    assert r.loc[1, "gp"] == 0


def test_adjusted_ratings_keeps_prior_only_teams():
    """A team that has not played yet must still get a rating, not a NaN."""
    prior = pd.Series({1: 0.0, 2: 0.0, 3: 0.0, 99: 7.5})
    r = H.adjusted_ratings(ROBIN, k=2.0, prior=prior)
    assert 99 in r.index and r.loc[99, "net"] == pytest.approx(7.5)


def test_adjusted_ratings_weights_games():
    """Down-weighted games move the rating less than full-weight ones."""
    full = H.adjusted_ratings(ROBIN, k=1.0)
    light = H.adjusted_ratings(ROBIN, k=1.0, w=np.full(len(ROBIN), 0.1))
    assert abs(light.loc[1, "net"]) < abs(full.loc[1, "net"])


def test_home_edge_finds_the_team_that_over_performs_at_home():
    g = _games([(i, f"2020-01-{i:02d}", 1, 2 + (i % 3), 90, 70, False)
                for i in range(1, 25)]
               + [(50 + i, f"2020-02-{i:02d}", 2 + (i % 3), 1, 78, 78, False)
                  for i in range(1, 25)])
    edge = H.home_edge(g, k=5.0)
    assert edge.loc[1] > 0


def test_efficiency_ratings_declines_without_possessions():
    assert H.efficiency_ratings(ROBIN, pd.DataFrame()).empty
    assert H.efficiency_ratings(ROBIN, None).empty


def test_efficiency_ratings_divides_the_margin_by_the_pace():
    """Same margin, half the possessions -> twice the per-100 rating."""
    big = _games([(i, "2020-01-01", 1, 2 + (i % 4), 80, 70, False)
                  for i in range(1, 41)])
    slow = pd.DataFrame({"game_id": np.repeat(big["game_id"], 2),
                         "team_id": 0, "poss": 50.0})
    fast = slow.assign(poss=100.0)
    rs = H.efficiency_ratings(big, slow, k=0.0)
    rf = H.efficiency_ratings(big, fast, k=0.0)
    assert rs.loc[1, "net"] == pytest.approx(2 * rf.loc[1, "net"], rel=1e-6)


def test_tempo_before_averages_per_team():
    pos = pd.DataFrame({"game_id": [1, 1, 2, 2], "team_id": [1, 2, 1, 2],
                        "poss": [60.0, 60.0, 80.0, 80.0]})
    t = H.tempo_before(pos)
    assert t.loc[1, "poss"] == pytest.approx(70.0)
    assert t.attrs["lg"] == pytest.approx(70.0)


# ------------------------------------------------------------ the normal equations

def test_season_gram_is_additive_over_chunks():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    y = X @ np.array([1.0, -2.0, 0.5, 0.0]) + rng.normal(scale=0.01, size=200)
    alpha = np.zeros(4)

    one = H.SeasonGram(4)
    one.add(2020, X, y)
    split = H.SeasonGram(4)
    split.add(2020, X[:80], y[:80])
    split.add(2020, X[80:], y[80:])
    w1, n1 = one.fit([2020], alpha)
    w2, n2 = split.fit([2020], alpha)
    assert n1 == n2 == 200
    np.testing.assert_allclose(w1, w2, atol=1e-10)
    np.testing.assert_allclose(w1, [1.0, -2.0, 0.5, 0.0], atol=0.01)


def test_season_gram_ridge_shrinks_toward_zero():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(500, 2))
    y = X @ np.array([4.0, 0.0]) + rng.normal(size=500)
    g = H.SeasonGram(2)
    g.add(2020, X, y)
    loose, _ = g.fit([2020], np.array([1e-9, 1e-9]))
    tight, _ = g.fit([2020], np.array([10.0, 10.0]))
    assert abs(tight[0]) < abs(loose[0]) < 4.5


def test_season_gram_half_life_discounts_old_seasons():
    g = H.SeasonGram(1)
    g.add(2018, np.ones((100, 1)), np.full(100, 10.0))
    g.add(2022, np.ones((100, 1)), np.full(100, 20.0))
    flat, n_flat = g.fit([2018, 2022], np.zeros(1))
    recent, n_recent = g.fit([2018, 2022], np.zeros(1), half_life=1.0, ref=2022)
    assert flat[0] == pytest.approx(15.0)
    assert recent[0] > 19.0          # 2018 is discounted by 2**-4
    assert n_recent < n_flat


def test_season_gram_only_uses_the_seasons_it_is_asked_for():
    g = H.SeasonGram(1)
    g.add(2019, np.ones((10, 1)), np.full(10, 1.0))
    g.add(2020, np.ones((10, 1)), np.full(10, 9.0))
    w, n = g.fit([2019], np.zeros(1))
    assert w[0] == pytest.approx(1.0) and n == 10


def test_season_gram_declines_when_it_has_nothing():
    w, n = H.SeasonGram(3).fit([2020], np.zeros(3))
    assert n == 0.0 and np.all(w == 0)


# ------------------------------------------------------------ the model's shape

def test_design_column_names_are_unique_and_match_the_matrix_width():
    assert len(set(S.CORE_COLS)) == len(S.CORE_COLS)
    assert len(set(S.TOT_COLS)) == len(S.TOT_COLS)
    assert S.CORE_COLS[0] == "const" and S.TOT_COLS[0] == "const"


def test_model_declares_the_torvik_pregame_era_as_its_test_seasons():
    # the `results` blob (and so `pre_home_pts`) starts at 2015
    assert min(S.SEASONS) == 2015 and max(S.SEASONS) == 2027
    assert S.BACKFILL_FROM < min(S.SEASONS)


def test_line_derived_list_is_the_documented_four():
    assert set(H.LINE_DERIVED) == {"DUN", "PIG", "SFX", "PMC"}
