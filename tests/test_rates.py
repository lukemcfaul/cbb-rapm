"""Unit tests for the on-floor rate skills (hoops.rates)."""
import numpy as np
import pandas as pd
import pytest

from hoops import rates as R


def _stints():
    return pd.DataFrame({
        "game_id": [101, 101],
        "seconds": [1200.0, 1200.0],
        "home_lineup": [[1, 2, 3, 4, 5], [1, 2, 3, 4, 6]],
        "away_lineup": [[11, 12, 13, 14, 15], [11, 12, 13, 14, 15]],
        "home_fga": [40.0, 30.0], "home_efgm": [22.0, 15.0], "home_fta": [10.0, 20.0],
        "home_to": [8.0, 6.0], "home_oreb": [6.0, 4.0], "home_dreb": [20.0, 16.0],
        "home_poss": [50.0, 40.0],
        "away_fga": [38.0, 32.0], "away_efgm": [18.0, 14.0], "away_fta": [12.0, 8.0],
        "away_to": [10.0, 6.0], "away_oreb": [4.0, 6.0], "away_dreb": [24.0, 20.0],
        "away_poss": [52.0, 44.0],
    })


def _pbox():
    # player 1 carries the hand-math line; 5 and 6 are below the minutes floor
    rows = []

    def add(aid, team, minutes, fga=8, fgm=4, tpm=1, fta=4, ast=2, tov=3,
            orb=1, drb=4, stl=1, blk=0, game=101):
        rows.append(dict(athlete_id=aid, team_id=team, game_id=game, did_not_play=False,
                         minutes=float(minutes), field_goals_attempted=fga, field_goals_made=fgm,
                         three_point_field_goals_made=tpm, free_throws_attempted=fta,
                         assists=ast, turnovers=tov, offensive_rebounds=orb,
                         defensive_rebounds=drb, steals=stl, blocks=blk))
    add(1, 1, 200, fga=20, fgm=10, tpm=2, fta=10, ast=5, tov=4, orb=3, drb=9, stl=3, blk=2)
    add(2, 1, 200, tov=1)
    add(3, 1, 200, tov=8)
    add(4, 1, 200)
    add(5, 1, 20)
    add(6, 1, 20)
    for aid in (11, 12, 13, 14, 15):
        add(aid, 2, 200)
    # a game the lineup reconstruction excluded: must not count anywhere
    add(1, 1, 40, fga=100, drb=100, game=999)
    return pd.DataFrame(rows)


def _tbox():
    return pd.DataFrame({
        "game_id": [101, 101], "team_id": [1, 2],
        "field_goals_attempted": [70.0, 70.0], "field_goals_made": [35.0, 30.0],
        "three_point_field_goals_made": [4.0, 4.0],
        "three_point_field_goals_attempted": [12.0, 20.0],
    })


def test_onfloor_totals_accumulate():
    onf = R.onfloor_totals(_stints())
    p1 = onf.loc[1]   # both stints
    assert p1["tm_fga"] == 70 and p1["tm_fta"] == 30 and p1["tm_oreb"] == 10
    assert p1["opp_poss"] == 96 and p1["opp_dreb"] == 44 and p1["onsec"] == 2400
    p5 = onf.loc[5]   # first stint only
    assert p5["tm_fga"] == 40 and p5["opp_poss"] == 52
    p11 = onf.loc[11]  # away side mirrors
    assert p11["tm_fga"] == 70 and p11["opp_oreb"] == 10 and p11["opp_dreb"] == 36


def test_raw_rates_hand_math():
    out, _ = R.compute(_pbox(), _stints(), _tbox())
    p1 = out.loc[1]
    # usage: (20 + 0.44*10 + 4) / (70 + 0.44*30 + 14)
    assert p1["raw_usg"] == pytest.approx(100 * 28.4 / 97.2)
    # rebounding: boards per on-floor chance
    assert p1["raw_drb"] == pytest.approx(100 * 9 / (36 + 10))
    assert p1["raw_orb"] == pytest.approx(100 * 3 / (10 + 44))
    # eFG and FT rate are own-denominator
    assert p1["raw_efg"] == pytest.approx(100 * 11 / 20)
    assert p1["raw_ftr"] == pytest.approx(100 * 10 / 20)
    # assists per estimated teammate make: team ratio 35/37 x 37 efgm - own 10 FGM
    assert p1["raw_ast"] == pytest.approx(100 * 5 / 25)
    # steals per opponent possession; blocks per estimated opponent 2PA
    assert p1["raw_stl"] == pytest.approx(100 * 3 / 96)
    assert p1["raw_blk"] == pytest.approx(100 * 2 / (70 * (140 - 32) / 140))


def test_excluded_games_do_not_count():
    # player 1's game-999 line (100 FGA, 100 DRB) is outside the stint coverage
    out, _ = R.compute(_pbox(), _stints(), _tbox())
    assert out.at[1, "den_efg"] == 20
    assert out.at[1, "min_cov"] == 200
    assert out.at[1, "raw_drb"] < 30


def test_shrinkage_pulls_small_samples_toward_league():
    rng = np.random.default_rng(7)
    den = pd.Series(np.full(40, 200.0))
    num = pd.Series(rng.binomial(200, 0.2, size=40).astype(float))
    # same observed rate 0.5, tiny vs huge sample
    num.loc[40], den.loc[40] = 5.0, 10.0
    num.loc[41], den.loc[41] = 500.0, 1000.0
    q = pd.Series(True, index=num.index)
    sh, lg, k = R.shrink(num, den, q)
    assert lg == pytest.approx(num.sum() / den.sum(), abs=0.02)
    assert R.K_CLIP[0] <= k <= R.K_CLIP[1]
    # the big sample keeps more of its 0.5; the small one is pulled to the league
    assert abs(sh.loc[41] - 0.5) < abs(sh.loc[40] - 0.5)
    assert sh.loc[40] > lg  # but still above average
    # no information -> no estimate
    sh2, _, _ = R.shrink(pd.Series([3.0]), pd.Series([0.0]), pd.Series([False]))
    assert np.isnan(sh2.iloc[0])


def test_percentiles_floor_and_orientation():
    out, info = R.compute(_pbox(), _stints(), _tbox())
    # below the minutes floor: value exists, percentile does not
    assert np.isnan(out.at[5, "p_usg"]) and not np.isnan(out.at[5, "r_usg"])
    # TOV% is flipped: fewer turnovers -> higher percentile
    assert out.at[2, "p_tov"] > out.at[3, "p_tov"]
    assert out.at[2, "r_tov"] < out.at[3, "r_tov"]
    assert info["min"] == R.MIN_MINUTES


def test_descriptor_matches_export_columns():
    out, info = R.compute(_pbox(), _stints(), _tbox())
    keys = [d["key"] for d in info["list"]]
    assert keys == R.KEYS
    assert R.EXPORT_COLS == [f"r_{k}" for k in keys] + [f"p_{k}" for k in keys]
    for c in R.EXPORT_COLS:
        assert c in out.columns
    for d in info["list"]:
        assert {"key", "label", "desc", "unit", "hib", "lg", "k"} <= set(d)
        assert d["hib"] in (-1, 0, 1)
