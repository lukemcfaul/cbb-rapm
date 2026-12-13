"""Unit tests for the edge study (hoops.exp.edges).

Tiny synthetic frames only - nothing here reads the data lake, so these run in CI
whether or not `data/mbb/` exists. The two things worth testing are the betting
arithmetic (which is easy to get subtly wrong at -110, and where a sign slip
would invent alpha) and the walk-forward selection (whose whole value is that it
cannot see the season it is graded on).
"""
import numpy as np
import pandas as pd
import pytest

from hoops.exp import edges as E


# ---------------------------------------------------------------- betting math

def test_breakeven_is_eleven_twentyoneths():
    assert E.BREAKEVEN == pytest.approx(11 / 21)
    assert E.BREAKEVEN == pytest.approx(0.5238095, abs=1e-6)
    # one win and one loss at -110 loses money
    assert 1 * E.WIN_PROFIT - 1 < 0


def test_grade_hand_computed():
    #        side  cover   -> outcome
    side = np.array([1, -1, 1, -1, 0, 1])
    cover = np.array([3.0, -2.0, -4.0, 5.0, 9.0, 0.0])
    dates = np.array([0, 0, 1, 1, 1, 2])
    g = E.grade(side, cover, dates, n_dates=3)
    assert g["bets"] == 5                   # the side==0 row is not a bet
    assert g["wins"] == 2                   # rows 0 and 1
    assert g["losses"] == 2                 # rows 2 and 3
    assert g["pushes"] == 1                 # row 5, cover == 0
    assert g["win_pct"] == pytest.approx(0.5)
    assert g["profit"] == pytest.approx(2 * E.WIN_PROFIT - 2)
    assert g["roi"] == pytest.approx((2 * E.WIN_PROFIT - 2) / 5)
    assert g["n_dates"] == 3


def test_grade_no_bets_is_not_an_error():
    g = E.grade(np.zeros(4, int), np.ones(4), np.arange(4), 4)
    assert g["bets"] == 0 and g["profit"] == 0.0
    assert np.isnan(g["win_pct"])


def test_pushes_excluded_from_win_pct_but_counted_as_bets():
    side = np.array([1, 1, 1])
    cover = np.array([1.0, 0.0, -1.0])
    g = E.grade(side, cover, np.zeros(3, int), 1)
    assert (g["bets"], g["wins"], g["losses"], g["pushes"]) == (3, 1, 1, 1)
    assert g["win_pct"] == pytest.approx(0.5)
    assert g["profit"] == pytest.approx(E.WIN_PROFIT - 1)
    # ROI divides by all three bets, because the push did stake a unit
    assert g["roi"] == pytest.approx((E.WIN_PROFIT - 1) / 3)


def test_max_drawdown():
    assert E.max_drawdown(np.array([])) == 0.0
    assert E.max_drawdown(np.array([1.0, 1.0, 1.0])) == 0.0
    # peak 3 then down to -1 => drawdown 4
    assert E.max_drawdown(np.array([3.0, -2.0, -2.0, 1.0])) == pytest.approx(4.0)
    # a curve that only ever falls draws down from the 0 starting point
    assert E.max_drawdown(np.array([-1.0, -2.0])) == pytest.approx(3.0)


def test_clopper_pearson_brackets_the_point_estimate():
    lo, hi = E.clopper_pearson(60, 100)
    assert lo < 0.60 < hi
    assert 0.49 < lo < 0.51 and 0.69 < hi < 0.71
    assert E.clopper_pearson(0, 10)[0] == 0.0
    assert E.clopper_pearson(10, 10)[1] == 1.0
    assert all(np.isnan(x) for x in E.clopper_pearson(0, 0))


def test_metrics_from_tally_matches_grade():
    side = np.array([1, -1, 1, -1, 1, 1])
    cover = np.array([2.0, -3.0, -1.0, 4.0, 0.0, 5.0])
    g = E.grade(side, cover, np.zeros(6, int), 1)
    m = E.metrics_from_tally(np.array([float(g["wins"])]),
                             np.array([float(g["losses"])]),
                             np.array([float(g["pushes"])])).iloc[0]
    assert m["bets"] == g["bets"]
    assert m["win_pct"] == pytest.approx(g["win_pct"])
    assert m["roi"] == pytest.approx(g["roi"])
    assert m["profit"] == pytest.approx(g["profit"])


# ---------------------------------------------------------------- weighting

def test_decay_weights_anchor_and_halving():
    seas = np.array([2020, 2021, 2022, 2023])
    w = E.decay_weights(seas, 2023, 1.0)
    assert w[2] == pytest.approx(1.0)          # the most recent completed season
    assert w[1] == pytest.approx(0.5)          # one season older, half-life 1
    assert w[0] == pytest.approx(0.25)
    assert w[3] == 0.0                         # the target season itself is the future


def test_decay_weights_infinite_halflife_is_flat():
    seas = np.array([2015, 2020, 2024])
    w = E.decay_weights(seas, 2024, np.inf)
    assert list(w) == [1.0, 1.0, 0.0]


def test_decay_weights_never_weight_the_future():
    seas = np.array([2024, 2025, 2026])
    assert E.decay_weights(seas, 2024, 3.0).sum() == 0.0


def test_shrunk_pulls_toward_breakeven():
    # a tiny perfect record is pulled almost all the way back to the null
    assert E.shrunk(10, 0) < 0.56
    # a large record is barely moved
    assert E.shrunk(6000, 4000) > 0.59
    # an empty record scores exactly the null
    assert E.shrunk(0, 0) == pytest.approx(E.BREAKEVEN)
    # vectorised
    out = E.shrunk(np.array([10.0, 6000.0]), np.array([0.0, 4000.0]))
    assert out.shape == (2,) and out[1] > out[0]


# ---------------------------------------------------------------- panel pieces

def _panel(n_seasons=6, per_season=400, seed=0):
    """A synthetic edge panel: every column the strategy builders touch."""
    rng = np.random.default_rng(seed)
    rows = []
    for i, season in enumerate(range(2015, 2015 + n_seasons)):
        start = pd.Timestamp(f"{season - 1}-11-10")
        for j in range(per_season):
            rows.append({"game_id": i * 10_000 + j, "season": season,
                         "date": start + pd.Timedelta(days=int(j % 40))})
    p = pd.DataFrame(rows)
    n = len(p)
    p["neutral"] = rng.random(n) < 0.1
    p["conf_game"] = rng.random(n) < 0.5
    p["line_m"] = np.round(rng.normal(3, 9, n) * 2) / 2
    p["total_close"] = np.round(rng.normal(142, 10, n) * 2) / 2
    p["actual_m"] = p["line_m"] + rng.normal(0, 11, n)
    p["actual_t"] = p["total_close"] + rng.normal(0, 13, n)
    for m in E.BASE_MODELS + ("ensemble",):
        p[f"m_{m}"] = p["line_m"] + rng.normal(0, 3, n)
        p[f"t_{m}"] = p["total_close"] + rng.normal(0, 4, n)
    p["cons_m"] = p[[f"m_{m}" for m in E.BASE_MODELS]].median(axis=1)
    p["flip_suspect"] = E.flip_suspect(p)
    p["orient_suspect"] = E.orient_suspect(p)
    p["days_in"] = (p["date"] - p.groupby("season")["date"].transform("min")).dt.days * 1.0
    p["month"] = p["date"].dt.month
    p["tier"] = "consensus_sbro"
    p = p.sort_values(["date", "game_id"]).reset_index(drop=True)
    p["date_code"] = pd.factorize(p["date"])[0]
    return p


def test_edge_matrix_sign_convention():
    p = _panel(n_seasons=1, per_season=4)
    p.loc[0, "line_m"] = 3.0
    p.loc[0, "m_ensemble"] = 10.0
    p.loc[0, "t_ensemble"] = 150.0
    p.loc[0, "total_close"] = 140.0
    Es = E.edge_matrix(p, "spread")
    Et = E.edge_matrix(p, "total")
    # model likes the home side by 7 more than the market does
    assert Es.loc[0, "ensemble"] == pytest.approx(7.0)
    # and likes the over by 10
    assert Et.loc[0, "ensemble"] == pytest.approx(10.0)


def test_cover_signs_are_home_and_over_relative():
    p = _panel(n_seasons=1, per_season=3)
    p.loc[:, "line_m"] = 0.0
    p.loc[:, "actual_m"] = [5.0, -5.0, 0.0]
    p.loc[:, "total_close"] = 100.0
    p.loc[:, "actual_t"] = [101.0, 99.0, 100.0]
    sc = E.cover_signs(p)
    assert list(sc["spread"]) == [1, -1, 0]
    assert list(sc["total"]) == [1, -1, 0]


def test_sided_respects_threshold_and_playability():
    edge = np.array([5.0, -5.0, 1.0, np.nan])
    playable = np.array([True, True, True, True])
    s = E._sided(edge, 3.0, playable)
    assert list(s) == [1, -1, 0, 0]
    s = E._sided(edge, 3.0, np.array([False, True, True, True]))
    assert list(s) == [0, -1, 0, 0]


def test_flip_suspect_catches_the_mirror_and_spares_real_disagreement():
    p = pd.DataFrame({
        # an exact mirror of a 12-point consensus: flagged
        "line_m": [-12.0, 12.0, 1.0, -3.0],
        "cons_m": [12.0, 12.0, -1.0, 11.0],
        "neutral": [False, False, False, False],
    })
    flags = E.flip_suspect(p)
    assert list(flags) == [True,        # mirrored
                           False,       # line agrees with the consensus
                           False,       # mirrored but both are pick'em-sized
                           False]       # a real 14-point disagreement, not a mirror


def test_orient_suspect_is_neutral_site_only():
    p = pd.DataFrame({"line_m": [6.0, 6.0, 1.0],
                      "cons_m": [-6.0, -6.0, -6.0],
                      "neutral": [True, False, True]})
    assert list(E.orient_suspect(p)) == [True, False, False]


def test_screen_levels_are_nested():
    p = _panel(n_seasons=2, per_season=200)
    p.loc[0, ["line_m", "cons_m", "neutral"]] = [-12.0, 12.0, False]
    p.loc[1, ["line_m", "cons_m", "neutral"]] = [3.0, -9.0, True]
    p["flip_suspect"] = E.flip_suspect(p)
    p["orient_suspect"] = E.orient_suspect(p)
    p0 = E._playable(p, "spread", 0)
    p1 = E._playable(p, "spread", 1)
    p2 = E._playable(p, "spread", 2)
    assert p0.sum() > p1.sum() > p2.sum()
    assert p0[0] and not p1[0] and not p2[0]
    assert p1[1] and not p2[1]


def test_build_sides_shapes_and_names():
    p = _panel(n_seasons=2, per_season=200)
    cfg, side = E.build_sides(p, "spread", screen=2)
    assert len(cfg) == side.shape[1]
    assert side.dtype == np.int8
    assert set(np.unique(side)) <= {-1, 0, 1}
    names = {c["config"] for c in cfg}
    assert "spread:single:ensemble:x4" in names
    assert "spread:cons:all8:k8:x4" in names
    assert "spread:single:ensemble:x4:neutral" in names
    # a neutral-filtered config never bets a non-neutral game
    col = next(i for i, c in enumerate(cfg)
               if c["config"] == "spread:single:ensemble:x1:neutral")
    assert not side[~p["neutral"].to_numpy().astype(bool), col].any()
    # higher thresholds are nested subsets of lower ones
    lo = next(i for i, c in enumerate(cfg) if c["config"] == "spread:single:ensemble:x1")
    hi = next(i for i, c in enumerate(cfg) if c["config"] == "spread:single:ensemble:x5")
    assert ((side[:, hi] != 0) <= (side[:, lo] != 0)).all()


def test_totals_book_has_no_consensus_family():
    p = _panel(n_seasons=1, per_season=100)
    cfg, _ = E.build_sides(p, "total", screen=2)
    assert not any(c["family"] == "consensus" for c in cfg)


def test_tally_sums_to_grade():
    p = _panel(n_seasons=2, per_season=300)
    cfg, side, cover = E.all_strategies(p, None, screen=2)
    dcode = p["date_code"].to_numpy()
    t = E.tally(side, cover, dcode, int(dcode.max() + 1))
    j = next(i for i, c in enumerate(cfg["config"])
             if c == "spread:single:ensemble:x2")
    g = E.grade(side[:, j], cover[:, j], dcode)
    assert t["wins"][:, j].sum() == g["wins"]
    assert t["losses"][:, j].sum() == g["losses"]
    assert t["pushes"][:, j].sum() == g["pushes"]


# ---------------------------------------------------------------- walk-forward

def _two_model_panel():
    """`stackratings` predicts perfectly through 2019 then inverts; `bayes` the
    reverse. A selector that peeks would pick `bayes` for 2020."""
    p = _panel(n_seasons=8, per_season=600, seed=7)
    noise = np.random.default_rng(1).normal(0, 0.1, len(p))
    early = p["season"] <= 2019
    cov = p["actual_m"] - p["line_m"]                     # the realised cover
    good = p["line_m"] + np.sign(cov) * 8 + noise           # always on the right side
    bad = p["line_m"] - np.sign(cov) * 8 + noise            # always on the wrong one
    p["m_stackratings"] = np.where(early, good, bad)
    p["m_bayes"] = np.where(early, bad, good)
    p["cons_m"] = p[[f"m_{m}" for m in E.BASE_MODELS]].median(axis=1)
    p["flip_suspect"] = E.flip_suspect(p)
    p["orient_suspect"] = E.orient_suspect(p)
    return p


def test_walk_forward_cannot_see_the_season_it_grades():
    p = _two_model_panel()
    wf, meta, led = E.walk_forward(p, None, first_eval=2018, screen=0)
    single = wf[(wf["family"] == "single_spread") & (wf["halflife"] == "1")]
    by_season = single.set_index("season")
    # trained only on 2015-2017, where `stackratings` is the perfect one
    assert "stackratings" in by_season.loc[2018, "config"]
    assert by_season.loc[2018, "win_pct"] > 0.9
    # 2020 is still selected on the pre-2020 record, so it keeps the now-broken
    # model and gets destroyed. A look-ahead selector would have switched.
    assert "stackratings" in by_season.loc[2020, "config"]
    assert by_season.loc[2020, "win_pct"] < 0.1
    # and once the loss is in the training window it does switch
    assert "bayes" in by_season.loc[2022, "config"]
    assert by_season.loc[2022, "win_pct"] > 0.9


def test_walk_forward_ledger_matches_the_path():
    p = _two_model_panel()
    wf, meta, led = E.walk_forward(p, None, first_eval=2018, screen=0)
    row = wf[(wf["family"] == "single_spread") & (wf["halflife"] == "inf")
             & (wf["season"] == 2018)].iloc[0]
    cut = led[(led["family"] == "single_spread") & (led["halflife"] == "inf")
              & (led["season"] == 2018)]
    assert len(cut) == row["bets"]
    m = E.ledger_metrics(cut)
    assert m["wins"] == row["wins"] and m["losses"] == row["losses"]
    assert m["win_pct"] == pytest.approx(row["win_pct"])


def test_walk_forward_meta_halflife_only_uses_earlier_seasons():
    p = _two_model_panel()
    wf, meta, _ = E.walk_forward(p, None, first_eval=2018, screen=0)
    # the meta path cannot start until two honest seasons exist
    assert meta["season"].min() >= 2020
    assert set(meta["halflife"]) <= {"1", "2", "3", "5", "inf"}


def test_min_sel_bets_blocks_thin_configs():
    p = _panel(n_seasons=4, per_season=120)
    wf, _, _ = E.walk_forward(p, None, first_eval=2018, screen=2)
    # with so few games, every selected config still had to clear the floor
    assert (wf["train_wbets"] >= E.MIN_SEL_BETS).all()


def test_path_summary_pools_and_weights_recent_seasons():
    df = pd.DataFrame({"family": "f", "season": [2024, 2025, 2026],
                       "wins": [50, 50, 90], "losses": [50, 50, 10],
                       "pushes": [0, 0, 0], "profit": [0.0, 0.0, 70.0]})
    out = E.path_summary(df, ["family"]).iloc[0]
    assert out["bets"] == 300
    assert out["win_pct"] == pytest.approx(190 / 300)
    # the recency-weighted rate leans on 2026, so it must exceed the flat one
    assert out["recency_win_pct"] > out["win_pct"]


def test_reality_check_rejects_a_pure_noise_sweep():
    """200 coin-flip configs: the best one looks great, the reality check says no."""
    rng = np.random.default_rng(11)
    n_dates, n_cfg = 300, 200
    dw = rng.binomial(10, E.BREAKEVEN, size=(n_dates, n_cfg)).astype(float)
    dl = 10.0 - dw
    out = E._reality_check(dw, dl, np.array([f"c{i}" for i in range(n_cfg)]),
                           "synthetic", "spread", reps=300)
    assert out["best_win_pct"] > E.BREAKEVEN       # the max of 200 always looks good
    assert out["n_naive_p05"] > out["expected_naive_p05_by_chance"] / 4
    assert out["rc_p_value"] > 0.05                # ...and the reality check knows
    assert not out["rc_survives"]
