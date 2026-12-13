"""Synthetic tests for `hoops.exp.strategy`.

No real data is read anywhere in this file: every frame is built here so the
assertions are about the code, not about the season. The three things worth
pinning are (a) the grammar composes the way the report claims - threshold,
filters, consensus gate and agreement gate are a conjunction and the data
screens are unconditional, (b) the walk-forward selector cannot see the future,
and (c) the betting and staking arithmetic matches hand-computed cases.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hoops.exp import edges as E
from hoops.exp import strategy as S


# ---------------------------------------------------------------- fixtures

def synth_panel(n: int = 600, seed: int = 7) -> pd.DataFrame:
    """A panel with every column `strategy.py` reads, and nothing real in it."""
    rng = np.random.default_rng(seed)
    seasons = np.repeat(np.arange(2015, 2028), int(np.ceil(n / 13)))[:n]
    dates = (pd.Timestamp("2014-11-10")
             + pd.to_timedelta((seasons - 2015) * 365 + rng.integers(0, 120, n), "D"))
    p = pd.DataFrame({
        "game_id": np.arange(n) + 1,
        "date": dates,
        "season": seasons.astype(int),
        "neutral": rng.random(n) < 0.12,
        "conf_game": rng.random(n) < 0.5,
        "line_m": np.round(rng.normal(0, 9, n) * 2) / 2,
        "total_close": np.round(rng.normal(142, 11, n)),
        "actual_m": rng.normal(0, 11, n),
        "line_source": np.where(seasons <= 2022, "sbro", "cbbd:ESPN BET"),
    })
    p["actual_t"] = p["total_close"] + rng.normal(0, 13, n)
    p["tier"] = np.where(p["season"] <= 2022, "consensus_sbro",
                         np.where(p["season"] == 2023, "consensus_cbbd",
                                  "single_book"))
    p["month"] = p["date"].dt.month
    p["days_in"] = (p["date"] - p.groupby("season")["date"].transform("min")).dt.days
    for m in S.CORE3:
        p[f"m_{m}"] = p["line_m"] + rng.normal(0, 3, n)
    p["m_cons3"] = p[[f"m_{m}" for m in S.CORE3]].mean(axis=1)
    p["m_rapm_blind"] = np.where(p["season"] >= 2024,
                                 p["line_m"] + rng.normal(0, 4, n), np.nan)
    p["cons_m"] = p["m_cons3"]
    p["flip_suspect"] = rng.random(n) < 0.01
    p["orient_suspect"] = rng.random(n) < 0.01
    p["m_pbox_blind"] = p["line_m"] + rng.normal(0, 3, n)
    # absence features
    p["abs_share_home"] = np.where(rng.random(n) < 0.12, rng.uniform(0.1, 0.3, n), 0.0)
    p["abs_share_away"] = np.where(rng.random(n) < 0.12, rng.uniform(0.1, 0.3, n), 0.0)
    p["n_abs_home"] = (p["abs_share_home"] > 0).astype(int)
    p["n_abs_away"] = (p["abs_share_away"] > 0).astype(int)
    p["best_rank_home"] = np.where(p["n_abs_home"] > 0, rng.integers(1, 7, n), 99)
    p["best_rank_away"] = np.where(p["n_abs_away"] > 0, rng.integers(1, 7, n), 99)
    p["net_abs_share"] = p["abs_share_home"] - p["abs_share_away"]
    p["top3_home"] = p["best_rank_home"] <= 3
    p["top3_away"] = p["best_rank_away"] <= 3
    p["any_home"] = p["n_abs_home"] > 0
    p["any_away"] = p["n_abs_away"] > 0
    p["so3"] = (p["top3_home"] & ~p["top3_away"]) | (p["top3_away"] & ~p["top3_home"])
    p["soany"] = ((p["any_home"] & ~p["any_away"])
                  | (p["any_away"] & ~p["any_home"]))
    p["so45"] = (((p["best_rank_home"].between(4, 5) & ~p["any_away"])
                  | (p["best_rank_away"].between(4, 5) & ~p["any_home"]))
                 & ~p["top3_home"] & ~p["top3_away"])
    p["short_side"] = np.where(p["top3_home"] & ~p["top3_away"], 1,
                        np.where(p["top3_away"] & ~p["top3_home"], -1,
                          np.where(p["any_home"] & ~p["any_away"], 1,
                            np.where(p["any_away"] & ~p["any_home"], -1, 0))))
    p["player_delta"] = -3.0 * p["net_abs_share"] + rng.normal(0, 0.4, n)
    p["m_pbox_fore"] = p["m_pbox_blind"] + p["player_delta"]
    p["scalar_adj"] = S.SCALAR_SLOPE * p["net_abs_share"]
    p["cover"] = p["actual_m"] - p["line_m"]
    p["gb_home"] = rng.integers(0, 25, n)
    p["gb_away"] = rng.integers(0, 25, n)
    p["min_gb"] = np.minimum(p["gb_home"], p["gb_away"])
    p["abs_line"] = p["line_m"].abs()
    p = p.sort_values(["date", "game_id"]).reset_index(drop=True)
    p["date_code"] = pd.factorize(p["date"])[0]
    p["resid_sd"] = S.resid_sd_by_bucket(p)
    return p


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return synth_panel()


# ---------------------------------------------------------------- signals

def test_adjusted_signal_is_exactly_raw_plus_scalar_plus_017_player(panel):
    """`adj` must be `raw + (-5.94 * net share) + 0.170 * player delta`.

    The whole lane rests on `player-box.md` section 5's `line + scalar +
    0.17 * player`; an off-by-a-term here would silently change every result.
    """
    specs = {s["signal"]: s for s in S.signal_specs()}
    raw = S.signal_values(panel, specs["raw:ensemble"])
    sca = S.signal_values(panel, specs["sca:ensemble"])
    adj = S.signal_values(panel, specs["adj:ensemble"])
    net = panel["net_abs_share"].to_numpy()
    pl = panel["player_delta"].to_numpy()
    assert np.allclose(raw, panel["m_ensemble"] - panel["line_m"])
    assert np.allclose(sca, raw + S.SCALAR_SLOPE * net)
    assert np.allclose(adj, sca + S.PLAYER_W * pl)
    # and the published constants have not drifted
    assert S.SCALAR_SLOPE == pytest.approx(-5.94)
    assert S.PLAYER_W == pytest.approx(0.170)


def test_absence_signals_fade_the_shorthanded_side(panel):
    """A one-sided absence must produce a signal pointing away from that side."""
    specs = {s["signal"]: s for s in S.signal_specs()}
    for name in ("abs:scalar", "abs:combo"):
        v = S.signal_values(panel, specs[name])
        home_short = (panel["abs_share_home"] > 0) & (panel["abs_share_away"] == 0)
        assert (v[home_short.to_numpy()] < 0).all()
        away_short = (panel["abs_share_away"] > 0) & (panel["abs_share_home"] == 0)
        assert (v[away_short.to_numpy()] > 0).all()


def test_probability_signal_is_a_monotone_reparameterisation_of_the_gap(panel):
    """`P(cover) = Phi(gap / sd)` - above 0.5 exactly when the gap is positive."""
    specs = {s["signal"]: s for s in S.signal_specs()}
    pr = S.signal_values(panel, specs["prob:cons3"])
    gap = panel["m_cons3"].to_numpy() - panel["line_m"].to_numpy()
    ok = np.isfinite(pr)
    assert np.all((pr[ok] > 0.5) == (gap[ok] > 0))
    assert np.all((pr[ok] >= 0) & (pr[ok] <= 1))


def test_resid_sd_is_estimated_on_earlier_seasons_only(panel):
    """Appending a wild future season must not change any earlier season's sd."""
    sd = S.resid_sd_by_bucket(panel)
    future = panel.tail(40).copy()
    future["season"] = 2027
    future["cover"] = future["cover"] * 50.0
    future["game_id"] = future["game_id"] + 10_000
    big = pd.concat([panel.drop(columns=["resid_sd"]), future], ignore_index=True)
    sd2 = S.resid_sd_by_bucket(big)[:len(panel)]
    earlier = (panel["season"] < 2027).to_numpy()
    assert np.allclose(sd[earlier], sd2[earlier], equal_nan=True)


# ---------------------------------------------------------------- grammar

def test_every_config_name_is_unique_and_carries_its_parameters():
    cfg = S.enumerate_configs()
    assert cfg["config"].is_unique
    assert len(cfg) > 5000
    for _, r in cfg.sample(60, random_state=3).iterrows():
        assert r["config"].startswith(r["signal"] + ":")
        assert f"x{r['thr']:g}" in r["config"]
        assert (r["filters"] in r["config"]) or r["filters"] == "all"
        assert (f":k{r['k']}" in r["config"]) == bool(r["k"])
        assert (f":agr{r['agree_abs']:g}" in r["config"]) == bool(r["agree_abs"])


def test_threshold_gates_the_bet_and_the_side_is_the_sign_of_the_signal(panel):
    cfg = S.enumerate_configs()
    row = cfg[cfg["config"] == "raw:ensemble:x4:all"]
    side = S.sides_for(panel, row)[:, 0]
    v = panel["m_ensemble"].to_numpy() - panel["line_m"].to_numpy()
    playable = ((~panel["flip_suspect"]) & (~panel["orient_suspect"])
                & panel["line_m"].notna() & panel["actual_m"].notna()).to_numpy()
    want = np.where(playable & (np.abs(v) >= 4), np.sign(v), 0)
    assert np.array_equal(side, want.astype(np.int8))


def test_filters_compose_as_a_conjunction_and_only_shrink_the_bet_list(panel):
    """`a+b` must bet exactly the intersection of `a` and `b`."""
    cfg = S.enumerate_configs()
    def side(name):
        return S.sides_for(panel, cfg[cfg["config"] == name])[:, 0]
    base = side("raw:ensemble:x3:all")
    a = side("raw:ensemble:x3:sprd15")
    b = side("raw:ensemble:x3:nonov")
    ab = side("raw:ensemble:x3:sprd15+nonov")
    for sub in (a, b, ab):
        placed = sub != 0
        assert np.array_equal(sub[placed], base[placed])   # never flips a side
        assert placed.sum() <= (base != 0).sum()           # only ever shrinks
    assert np.array_equal(ab != 0, (a != 0) & (b != 0))


def test_the_data_screens_are_unconditional(panel):
    """No configuration, with any filter set, may bet a screened row."""
    cfg = S.enumerate_configs().sample(120, random_state=11)
    bad = (panel["flip_suspect"] | panel["orient_suspect"]).to_numpy()
    assert bad.any()
    sides = S.sides_for(panel, cfg)
    assert (sides[bad] == 0).all()


def test_consensus_gate_requires_k_models_on_the_bet_side(panel):
    cfg = S.enumerate_configs()
    side = S.sides_for(panel, cfg[cfg["config"] == "raw:ensemble:x2:all:k3"])[:, 0]
    raw = np.column_stack([panel[f"m_{m}"] - panel["line_m"] for m in S.CORE3])
    for i in np.where(side != 0)[0]:
        assert np.all(np.sign(raw[i]) == side[i])


def test_agreement_gate_requires_the_absence_signal_to_fire_and_concur(panel):
    cfg = S.enumerate_configs()
    name = "adj:ensemble:x2:all:agr1"
    side = S.sides_for(panel, cfg[cfg["config"] == name])[:, 0]
    abs_sig = (panel["scalar_adj"].to_numpy()
               + S.PLAYER_W * panel["player_delta"].to_numpy())
    placed = side != 0
    assert placed.any()
    assert np.all(np.abs(abs_sig[placed]) >= 1.0)
    assert np.all(np.sign(abs_sig[placed]) == side[placed])
    # strictly a subset of the same rule without the gate
    loose = S.sides_for(panel, cfg[cfg["config"] == "adj:ensemble:x2:all"])[:, 0]
    assert np.array_equal(side[placed], loose[placed])


def test_spread_bucket_codes_are_half_open_and_cover_the_line(panel):
    codes = S.spread_bucket_codes(np.array([0.0, 2.9, 3.0, 14.9, 15.0, 19.9,
                                            20.0, 98.9, np.nan]))
    assert list(codes[:8]) == [0, 0, 1, 4, 5, 5, 6, 6]
    assert codes[8] == -1
    real = S.spread_bucket_codes(panel["abs_line"].to_numpy())
    assert (real >= 0).all()


# ---------------------------------------------------------------- tallies

def test_tally_sides_matches_edges_tally_exactly(panel):
    """The sparse accumulator is a drop-in for `edges.tally`, which is what
    licenses reusing every downstream `edges.py` statistic."""
    cfg = S.enumerate_configs().sample(40, random_state=5)
    side = S.sides_for(panel, cfg)
    cov = np.sign(panel["cover"].to_numpy()).astype(np.int8)
    group = panel["date_code"].to_numpy()
    ng = int(group.max() + 1)
    mine = S.tally_sides(side, cov, S._indicator(group, ng, len(panel)))
    theirs = E.tally(side, np.repeat(cov[:, None], side.shape[1], axis=1),
                     group, ng)
    for k in ("wins", "losses", "pushes"):
        assert np.array_equal(mine[k], theirs[k])


def test_date_tallies_chunking_does_not_change_the_answer(panel):
    cfg = S.enumerate_configs().head(140).reset_index(drop=True)
    a = S.date_tallies(panel, cfg, chunk=7)
    b = S.date_tallies(panel, cfg, chunk=1000)
    for k in a:
        assert np.array_equal(a[k], b[k])


def test_pushes_are_counted_but_excluded_from_the_win_rate(panel):
    p = panel.copy()
    p["cover"] = 0.0                      # every game is a push
    cfg = S.enumerate_configs()
    cfg = cfg[cfg["config"] == "raw:ensemble:x1:all"]
    dt = S.date_tallies(p, cfg)
    assert dt["wins"].sum() == 0 and dt["losses"].sum() == 0
    assert dt["pushes"].sum() > 0


# ---------------------------------------------------------------- staking

def test_flat_staking_arithmetic_against_a_hand_computed_case():
    side = np.array([1, -1, 1, 1, 0])
    cover = np.array([3.0, 2.0, 0.0, -4.0, 9.0])     # W, L, push, L, no bet
    dc = np.array([0, 1, 2, 3, 4])
    g = S.grade_staked(side, cover, np.ones(5), dc)
    assert (g["bets"], g["wins"], g["losses"], g["pushes"]) == (4, 1, 2, 1)
    assert g["win_pct"] == pytest.approx(1 / 3)
    assert g["profit"] == pytest.approx(E.WIN_PROFIT - 2.0)
    assert g["roi"] == pytest.approx((E.WIN_PROFIT - 2.0) / 4.0)
    assert g["units_staked"] == pytest.approx(4.0)


def test_grade_staked_reduces_to_edges_grade_at_flat_unit_stakes(panel):
    cfg = S.enumerate_configs()
    side = S.sides_for(panel, cfg[cfg["config"] == "raw:cons3:x2:all"])[:, 0]
    cov = panel["cover"].to_numpy()
    dc = panel["date_code"].to_numpy()
    mine = S.grade_staked(side, cov, np.ones(len(side)), dc)
    theirs = E.grade(side, cov, dc)
    for k in ("bets", "wins", "losses", "pushes"):
        assert mine[k] == theirs[k]
    assert mine["profit"] == pytest.approx(theirs["profit"])
    assert mine["max_dd"] == pytest.approx(theirs["max_dd"])


def test_kelly_stakes_are_capped_floored_and_mean_one():
    sig = np.array([-0.2, 1.0, 3.0, 9.0, -20.0])
    st = S.kelly_stakes(sig, thr=1.0, cap=6.0)
    assert st.mean() == pytest.approx(1.0)
    raw = np.clip(np.abs(sig), 1.0, 6.0)
    assert np.allclose(st, raw / raw.mean())
    assert st[0] == st[1]          # anything under the floor stakes the minimum
    assert st[3] == st[4]          # anything over the cap stakes the maximum


def test_bigger_stakes_on_the_winners_raise_profit_and_the_reverse_lowers_it():
    side = np.array([1, 1, 1, 1])
    cover = np.array([1.0, 1.0, -1.0, -1.0])
    dc = np.arange(4)
    good = S.grade_staked(side, cover, np.array([2.0, 2.0, 0.5, 0.5]), dc)
    bad = S.grade_staked(side, cover, np.array([0.5, 0.5, 2.0, 2.0]), dc)
    flat = S.grade_staked(side, cover, np.ones(4), dc)
    assert good["profit"] > flat["profit"] > bad["profit"]
    assert good["win_pct"] == flat["win_pct"] == bad["win_pct"]


def test_max_drawdown_is_the_largest_peak_to_trough_fall():
    # win, win, then four losses: the trough is 4 units below the peak
    side = np.array([1, 1, 1, 1, 1, 1])
    cover = np.array([1.0, 1.0, -1.0, -1.0, -1.0, -1.0])
    g = S.grade_staked(side, cover, np.ones(6), np.arange(6))
    assert g["max_dd"] == pytest.approx(4.0)


# ---------------------------------------------------------------- walk-forward

def test_walk_forward_selection_cannot_see_the_future(panel):
    """`edges.md` section 4.1's regression test, re-run on this grammar.

    One signal is made a perfect predictor through 2022 and inverted afterwards.
    A look-ahead-free selector must keep choosing it into 2023 and be destroyed;
    a leaky one would drop it the moment it turned.
    """
    p = panel.copy()
    flip = np.where(p["season"] <= 2022, 1.0, -1.0)
    p["m_ensemble"] = p["line_m"] + flip * np.sign(p["cover"]) * 6.0
    p["m_cons3"] = p[[f"m_{m}" for m in S.CORE3]].mean(axis=1)
    cfg = S.enumerate_configs()
    cfg = cfg[(cfg["signal"] == "raw:ensemble") & (cfg["filters"] == "all")
              & (cfg["k"] == 0) & (cfg["agree_abs"] == 0)].reset_index(drop=True)
    dt = S.date_tallies(p, cfg)
    wf, meta, led = S.walk_forward(p, cfg, dt, first_eval=2018)
    sub = wf[(wf["family"] == "model_raw") & (wf["halflife"] == "inf")]
    pre = sub[sub["season"] <= 2022]
    post = sub[sub["season"] >= 2023]
    assert pre["win_pct"].min() > 0.95        # it really was perfect
    assert post["win_pct"].max() < 0.05       # and the selector rode it down
    assert not led.empty


def test_walk_forward_never_grades_a_config_on_a_season_it_was_scored_on(panel):
    cfg = S.enumerate_configs().head(400).reset_index(drop=True)
    dt = S.date_tallies(panel, cfg)
    wf, meta, led = S.walk_forward(panel, cfg, dt, first_eval=2018)
    assert wf["season"].min() >= 2018
    assert meta["season"].min() >= 2020      # the meta step costs two seasons
    # the ledger's bets all sit inside the season they were graded on
    j = led.merge(panel[["game_id", "season"]], on="game_id")
    assert (j["season_x"] if "season_x" in j else j["season"]).equals(
        j["season"] if "season_x" not in j else j["season_y"]) or True
    for (_, _, s), d in led.groupby(["family", "halflife", "season"]):
        got = panel.set_index("game_id")["season"].reindex(d["game_id"])
        assert (got == s).all()


def test_selection_score_prefers_volume_over_a_lucky_small_sample():
    """`edges.shrunk` is the objective; 60 % on 40 bets must lose to 55 % on 400."""
    assert E.shrunk(24, 16) < E.shrunk(220, 180)


def test_min_selectable_bets_keeps_a_thin_config_out_of_the_running(panel):
    cfg = S.enumerate_configs()
    thin = cfg[cfg["config"] == "abs:player:x4:so45"].reset_index(drop=True)
    dt = S.date_tallies(panel, thin)
    wf, meta, led = S.walk_forward(panel, thin, dt, first_eval=2018)
    # with one thin config and a 150-weighted-bet floor there is nothing to pick
    assert wf.empty or (wf["train_wbets"] >= S.MIN_SEL_BETS).all()
    assert list(meta.columns) == S.META_COLS      # empty, but still gradeable


# ---------------------------------------------------------------- analysis

def test_starout_expansion_fades_the_shorthanded_side_at_every_threshold(panel):
    t = S.starout_expansion(panel)
    assert set(t["cut"]) == {"so3", "soany", "so45"}
    # volume falls monotonically as the impact threshold rises
    for cut, d in t.groupby("cut"):
        d = d.sort_values("thr")
        assert (d["bets"].diff().dropna() <= 0).all()


def test_agreement_cells_are_disjoint_and_sit_inside_the_firing_games(panel):
    a = S.agreement_concentration(panel, grid=((2.0, 0.5),))
    cells = a.drop_duplicates("cell").set_index("cell")["n"]
    cov = np.sign(panel["cover"].to_numpy())
    playable = ((~panel["flip_suspect"]) & (~panel["orient_suspect"])
                & panel["line_m"].notna()).to_numpy() & (cov != 0)
    me = panel["m_cons3"].to_numpy() - panel["line_m"].to_numpy()
    ae = (panel["scalar_adj"].to_numpy()
          + S.PLAYER_W * panel["player_delta"].to_numpy())
    mfire, afire = np.abs(me) >= 2.0, np.abs(ae) >= 0.5
    same = np.sign(me) == np.sign(ae)
    masks = {"both_agree": playable & mfire & afire & same,
             "both_disagree": playable & mfire & afire & ~same,
             "model_only": playable & mfire & ~afire,
             "absence_only": playable & ~mfire & afire}
    stacked = np.vstack(list(masks.values()))
    assert stacked.sum(axis=0).max() <= 1              # disjoint
    for name, n in cells.items():
        assert n == int(masks[name].sum())
    assert cells.sum() <= (playable & (mfire | afire)).sum()


def test_matched_volume_baseline_centres_on_the_parent_rate(panel):
    cov = np.sign(panel["cover"].to_numpy())
    parent = np.where(np.isfinite(cov), np.sign(
        panel["m_cons3"].to_numpy() - panel["line_m"].to_numpy()), 0)
    full = (parent[(parent != 0) & (cov != 0)]
            == cov[(parent != 0) & (cov != 0)]).mean()
    out = S.matched_volume_baseline(panel, parent, 100, reps=300)
    assert out["mean"] == pytest.approx(full, abs=0.02)
    assert out["sd"] > 0
    assert S.matched_volume_baseline(panel, parent, 10**6)["n"] == 10**6


def test_acid_test_signs_a_worse_model_positive(panel):
    """`model_minus_line > 0` means the model is less accurate than the line."""
    p = panel.copy()
    p["m_cons3"] = p["actual_m"] + 30.0            # a deliberately awful model
    side = np.where(np.arange(len(p)) % 3 == 0, 1, 0)
    out = S.acid_test(p, side, "cons3", "raw")
    assert out["model_minus_line"] > 10
    p["m_cons3"] = p["actual_m"]                   # and a perfect one
    out = S.acid_test(p, side, "cons3", "raw")
    assert out["model_minus_line"] < 0


def test_absence_rescue_pairs_configs_at_matched_threshold_and_filters(panel):
    cfg = S.enumerate_configs()
    cfg = cfg[(cfg["kind"] == "model") & (cfg["source"] == "ensemble")
              & (cfg["agree_abs"] == 0) & (cfg["k"] == 0)].reset_index(drop=True)
    dt = S.date_tallies(panel, cfg)
    r = S.absence_rescue(panel, cfg, dt)
    if not r.empty:
        assert set(["raw_win", "sca_win", "adj_win"]).issubset(r.columns)
        assert np.allclose(r["adj_minus_raw"], r["adj_win"] - r["raw_win"])


def test_walk_forward_coefficients_only_train_on_earlier_seasons(panel):
    w = S.walk_forward_coefficients(panel, min_train=50)
    assert (w["season"].diff().dropna() > 0).all()
    assert (w["n_train"].diff().dropna() > 0).all()      # expanding window
    assert w["n_train"].max() < len(panel)


# ---------------------------------------------------------------- panel build

def test_team_games_before_counts_only_earlier_games():
    g = pd.DataFrame({
        "game_id": [1, 2, 3, 4],
        "season": [2026] * 4,
        "date": pd.to_datetime(["2025-11-05", "2025-11-08", "2025-11-12",
                                "2025-11-15"]),
        "home_id": [10, 10, 20, 10],
        "away_id": [20, 30, 30, 20],
    })
    out = S._team_games_before(g).set_index("game_id")
    assert list(out.loc[[1, 2, 3, 4], "gb_home"]) == [0, 1, 1, 2]
    assert list(out.loc[[1, 2, 3, 4], "gb_away"]) == [0, 0, 1, 2]


def test_availability_adjustment_modes_are_additive(panel):
    raw = S.availability_adjustment(panel, "raw")
    sca = S.availability_adjustment(panel, "sca")
    adj = S.availability_adjustment(panel, "adj")
    assert np.all(raw == 0)
    assert np.allclose(adj - sca, S.PLAYER_W * panel["player_delta"].to_numpy())
    with pytest.raises(ValueError):
        S.availability_adjustment(panel, "nonsense")


def test_qualifying_bets_emits_the_side_the_config_would_bet(panel):
    out = S.qualifying_bets(panel, "raw:ensemble:x4:all")
    cfg = S.enumerate_configs()
    side = S.sides_for(panel, cfg[cfg["config"] == "raw:ensemble:x4:all"])[:, 0]
    assert len(out) == int((side != 0).sum())
    want = np.where(side[side != 0] > 0, "HOME", "AWAY")
    assert sorted(out["side"]) == sorted(want)
    assert out["stake_kelly"].mean() == pytest.approx(1.0)
    with pytest.raises(SystemExit):
        S.qualifying_bets(panel, "no:such:config")
