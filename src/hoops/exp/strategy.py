"""Strategy - combined betting rules: model gap + reliability filters + absences.

`edges.md` swept 776 model-vs-line strategies and found nothing that clears -110
with statistical support. This module asks the follow-up question: **does the
combination buy anything the parts do not?** Specifically

    bet when [adjusted model gap vs the line] >= X,
    subject to [reliability filters],
    incorporating [injury / absence information]

where the adjustment is the availability correction that `foresight-infra.md`
(-5.94 points of home margin per unit of net absent minute share) and
`player-box.md` (+0.170 of the player-specific `pbox_fore - pbox_blind` delta on
top of it) measured, and the filters include the user's hypothesis that the
models are untrustworthy on big spreads.

    cd src
    python3 -m hoops.exp.strategy panel     # strategy_panel.parquet
    python3 -m hoops.exp.strategy diag      # the spread-bucket reliability table
    python3 -m hoops.exp.strategy sweep     # in-sample grammar sweep + reality check
    python3 -m hoops.exp.strategy select    # the honest walk-forward path
    python3 -m hoops.exp.strategy report    # interactions, staking, the rulebook numbers
    python3 -m hoops.exp.strategy today --date 2026-12-10

Honesty
-------
Every protocol rule comes from `edges.md` and the machinery is imported from
`hoops.exp.edges` rather than re-implemented: `grade`, `shrunk`,
`decay_weights`, `clopper_pearson`, `max_drawdown`, `ledger_metrics`,
`path_summary`, `honest_strata`, `_cluster_ci`, `_reality_check`, the
`flip_suspect` / `orient_suspect` data screens (always on here) and the
`-110` arithmetic. Selection is expanding-window walk-forward; the in-sample
sweep is labelled exploratory everywhere; bootstraps cluster on date.

**Foresight warning.** Every signal with `adj`, `sca` or `abs` in its name reads
availability information that is derived from the box score of the game being
predicted (`absences.parquet`, `preds_pbox_fore.parquet`). Per
`foresight-infra.md` section 1 those rows are **not out of sample**. They are
graded here anyway - the point is to measure the ceiling of a perfect injury
desk - but no number from an absence-aware signal is a live expectation, and the
config names carry the mark so no table can hide it.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy import sparse, stats

from . import edges as E
from . import games as G
from . import metrics as M

# ---------------------------------------------------------------- constants

SCALAR_SLOPE = -5.94        # foresight-infra.md section 4.3: points of home margin
                            # per unit of (home absent share - away absent share)
PLAYER_W = 0.170            # player-box.md section 5: the joint-regression weight
                            # on (pbox_fore - pbox_blind) on top of the scalar

BREAKEVEN = E.BREAKEVEN     # 11/21 = 0.523810
WIN_PROFIT = E.WIN_PROFIT
BOOT_REPS = E.BOOT_REPS
RNG_SEED = 20261213
SEASONS = E.SEASONS
ERAS = E.ERAS

MIN_SEL_BETS = E.MIN_SEL_BETS
SHRINK_K = E.SHRINK_K
FIRST_EVAL = 2018

# the three models `bakeoff.md` ranked 1-2-3 pooled; `cons3` is their mean edge
CORE3 = ("ensemble", "bayes", "stackratings")
MODEL_SOURCES = ("ensemble", "bayes", "stackratings", "cons3", "rapm_blind")

# |spread| buckets for the reliability diagnostic (the user's 15-point hypothesis)
SPREAD_BUCKETS = ((0, 3), (3, 6), (6, 9), (9, 12), (12, 15), (15, 20), (20, 99))

# staking
KELLY_CAP = 6.0             # points of edge at which the stake stops growing
STAKE_CHUNK = 500           # configs per side-matrix chunk

PANEL = G.EXP / "strategy_panel.parquet"
DIAG = G.EXP / "strategy_diag.parquet"
SWEEP = G.EXP / "strategy_sweep.parquet"
REALITY = G.EXP / "strategy_reality.parquet"
WALKFWD = G.EXP / "strategy_walkforward.parquet"
SELECTED = G.EXP / "strategy_selected.parquet"
LEDGER = G.EXP / "strategy_bets.parquet"
INTERACT = G.EXP / "strategy_interactions.parquet"
SUMMARY = G.EXP / "strategy_summary.json"


# ---------------------------------------------------------------- panel

def _team_games_before(games: pd.DataFrame) -> pd.DataFrame:
    """Completed D1 games each side has played this season *before* this one.

    The cold-start gate. Counted off the D1-vs-D1 spine only, so a team whose
    first three games were guarantee games reads 0 here - that is the
    conservative direction for a gate whose job is to exclude teams the models
    have no in-season information about.
    """
    long = pd.concat([
        games[["game_id", "season", "date", "home_id"]].rename(columns={"home_id": "team_id"}),
        games[["game_id", "season", "date", "away_id"]].rename(columns={"away_id": "team_id"}),
    ])
    long = long.sort_values(["season", "team_id", "date", "game_id"])
    long["gb"] = long.groupby(["season", "team_id"]).cumcount()
    piv = long.set_index(["game_id", "team_id"])["gb"]
    out = pd.DataFrame({"game_id": games["game_id"].to_numpy()})
    for side, col in (("home", "home_id"), ("away", "away_id")):
        idx = pd.MultiIndex.from_arrays([games["game_id"].to_numpy(), games[col].to_numpy()])
        out[f"gb_{side}"] = piv.reindex(idx).to_numpy()
    return out


def _absence_features(games: pd.DataFrame) -> pd.DataFrame:
    """Per-game availability features from `absences.parquet`.

    One absence row per (game, team, rotation player who did not play). A team
    with no row has no absence, so every `*_share` is 0 and every `best_rank`
    is 99 for the overwhelming majority of team-games.
    """
    ab = pd.read_parquet(G.EXP / "absences.parquet")
    # section 4.2 of foresight-infra.md: `season_over` absences are contaminated
    # by reverse causation (you play a last game *because* you lost it) and are
    # excluded from every effect estimate there. Same here.
    ab = ab[ab["absence_type"] != "season_over"]
    agg = ab.groupby(["game_id", "team_id"]).agg(
        abs_share=("trailing_min_share", "sum"),
        n_abs=("athlete_id", "size"),
        best_rank=("trailing_rank", "min"),
    )
    out = pd.DataFrame({"game_id": games["game_id"].to_numpy()})
    for side, col in (("home", "home_id"), ("away", "away_id")):
        idx = pd.MultiIndex.from_arrays([games["game_id"].to_numpy(), games[col].to_numpy()])
        a = agg.reindex(idx)
        out[f"abs_share_{side}"] = a["abs_share"].fillna(0.0).to_numpy()
        out[f"n_abs_{side}"] = a["n_abs"].fillna(0).to_numpy()
        out[f"best_rank_{side}"] = a["best_rank"].fillna(99).to_numpy()
    return out


def _margin(name: str, game_ids: np.ndarray) -> np.ndarray:
    """Home-relative predicted margin of a `preds_<name>.parquet`, reindexed."""
    f = G.EXP / f"preds_{name}.parquet"
    if not f.exists():
        return np.full(len(game_ids), np.nan)
    q = pd.read_parquet(f)[["game_id", "pred_home", "pred_away"]]
    q = q.drop_duplicates("game_id", keep="last").set_index("game_id")
    return (q["pred_home"].reindex(game_ids).to_numpy()
            - q["pred_away"].reindex(game_ids).to_numpy())


def build_panel(cache: bool = True) -> pd.DataFrame:
    """`edges.load_panel()` plus availability, the player delta and the gates.

    The base panel - market numbers, outcomes, every bake-off model's margin,
    the two data-quality screens and the date clustering - is `edges.py`'s, read
    straight off its artefact. Nothing here modifies it.
    """
    p = E.load_panel()
    games = pd.read_parquet(G.GAMES_PATH)[
        ["game_id", "season", "home_id", "away_id", "date"]]
    games = games[games["season"].between(min(SEASONS), max(SEASONS))]
    gid = p["game_id"].to_numpy()

    for frame in (_absence_features(games), _team_games_before(games)):
        frame = frame.drop_duplicates("game_id").set_index("game_id")
        for c in frame.columns:
            p[c] = frame[c].reindex(gid).to_numpy()

    p["net_abs_share"] = p["abs_share_home"] - p["abs_share_away"]
    p["top3_home"] = p["best_rank_home"] <= 3
    p["top3_away"] = p["best_rank_away"] <= 3
    p["any_home"] = p["n_abs_home"] > 0
    p["any_away"] = p["n_abs_away"] > 0
    # one-sided cuts. `so3` is exactly `player-box.md` section 6's population -
    # "that side is missing a top-3 trailing-minutes player and the opponent is
    # not" - and `soany` / `so45` are the volume expansions the brief asks for.
    p["so3"] = ((p["top3_home"] & ~p["top3_away"])
                | (p["top3_away"] & ~p["top3_home"]))
    p["soany"] = (p["any_home"] & ~p["any_away"]) | (p["any_away"] & ~p["any_home"])
    p["so45"] = (((p["best_rank_home"].between(4, 5) & ~p["any_away"])
                  | (p["best_rank_away"].between(4, 5) & ~p["any_home"]))
                 & ~p["top3_home"] & ~p["top3_away"])
    # +1 when the home side is the shorthanded one, -1 when the away side is,
    # 0 when neither or both. The fade bets `-short_side`.
    p["short_side"] = np.where(p["top3_home"] & ~p["top3_away"], 1,
                        np.where(p["top3_away"] & ~p["top3_home"], -1,
                          np.where(p["any_home"] & ~p["any_away"], 1,
                            np.where(p["any_away"] & ~p["any_home"], -1, 0))))

    for name in ("pbox_blind", "pbox_fore", "rapm_blind"):
        p[f"m_{name}"] = _margin(name, gid)
    # player-specific availability adjustment, in points of home margin
    p["player_delta"] = p["m_pbox_fore"] - p["m_pbox_blind"]
    p["scalar_adj"] = SCALAR_SLOPE * p["net_abs_share"]
    p["m_cons3"] = p[[f"m_{m}" for m in CORE3]].mean(axis=1)

    p["cover"] = p["actual_m"] - p["line_m"]
    p["min_gb"] = np.minimum(p["gb_home"], p["gb_away"])
    p["abs_line"] = p["line_m"].abs()
    if cache:
        p.to_parquet(PANEL, index=False)
    return p


def load_panel(rebuild: bool = False) -> pd.DataFrame:
    if rebuild or not PANEL.exists():
        return build_panel()
    return pd.read_parquet(PANEL)


# ---------------------------------------------------------------- signals

def availability_adjustment(panel: pd.DataFrame, mode: str) -> np.ndarray:
    """Points to add to a model's home-margin projection, per `mode`.

    * `raw` - nothing. The `edges.md` baseline.
    * `sca` - the minute-share scalar alone: `-5.94 * net_absent_share`.
    * `adj` - the scalar plus `0.170 *` the player-specific delta, which is the
      only combination `player-box.md` section 5 found defensible
      (`line + scalar + 0.17 * player`, never `line + player`).
    """
    if mode == "raw":
        return np.zeros(len(panel))
    sca = panel["scalar_adj"].fillna(0.0).to_numpy(float)
    if mode == "sca":
        return sca
    if mode == "adj":
        return sca + PLAYER_W * panel["player_delta"].fillna(0.0).to_numpy(float)
    raise ValueError(mode)


# per-signal threshold grids. Model gaps live on a 1-8 point scale; the pure
# absence signals are a one-point effect and need a finer one.
MODEL_THR = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
SCALAR_THR = (0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 2.50)
PLAYER_THR = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)


def signal_specs() -> list[dict]:
    """Every signal source: a name, how to compute it, and its threshold grid.

    A signal is always a **signed number in points of home margin**: positive
    means "the home side is worth more than the market says". The bet is
    `sign(signal)` when `abs(signal) >= X`, which makes model gaps, the
    availability scalar and the player-specific impact all one grammar.
    """
    out: list[dict] = []
    for src in MODEL_SOURCES:
        for mode in ("raw", "sca", "adj"):
            out.append({"signal": f"{mode}:{src}", "kind": "model",
                        "source": src, "mode": mode, "thr": MODEL_THR,
                        "foresight": mode != "raw"})
    out.append({"signal": "abs:scalar", "kind": "absence", "source": "scalar",
                "mode": "sca", "thr": SCALAR_THR, "foresight": True})
    out.append({"signal": "abs:player", "kind": "absence", "source": "player",
                "mode": "adj", "thr": PLAYER_THR, "foresight": True})
    out.append({"signal": "abs:combo", "kind": "absence", "source": "combo",
                "mode": "adj", "thr": SCALAR_THR, "foresight": True})
    out.append({"signal": "prob:cons3", "kind": "prob", "source": "cons3",
                "mode": "raw", "thr": (0.52, 0.53, 0.54, 0.55, 0.56, 0.58, 0.60),
                "foresight": False})
    out.append({"signal": "prob:adj_cons3", "kind": "prob", "source": "cons3",
                "mode": "adj", "thr": (0.52, 0.53, 0.54, 0.55, 0.56, 0.58, 0.60),
                "foresight": True})
    return out


def resid_sd_by_bucket(panel: pd.DataFrame) -> np.ndarray:
    """Walk-forward sd of (actual - line) by |spread| bucket, per game.

    The denominator of the probability framing `P(cover) = Phi(gap / sd)`. For
    evaluation season S the sd of each bucket is estimated on seasons strictly
    before S; seasons with no history fall back to the pooled early estimate.
    """
    b = spread_bucket_codes(panel["abs_line"].to_numpy(float))
    seas = panel["season"].to_numpy()
    cov = panel["cover"].to_numpy(float)
    ok = np.isfinite(cov)
    out = np.full(len(panel), np.nan)
    for S in SEASONS:
        tr = ok & (seas < S)
        if tr.sum() < 500:
            tr = ok & (seas <= S)          # season 2015 has no history
        tgt = seas == S
        for code in range(len(SPREAD_BUCKETS)):
            m = tr & (b == code)
            sd = float(np.std(cov[m])) if m.sum() >= 200 else float(np.std(cov[tr]))
            out[tgt & (b == code)] = sd
    return out


def signal_values(panel: pd.DataFrame, spec: dict) -> np.ndarray:
    """The signed signal, in points of home margin (or a probability for `prob`)."""
    kind, src, mode = spec["kind"], spec["source"], spec["mode"]
    if kind == "model":
        col = f"m_{src}"
        return (panel[col].to_numpy(float) + availability_adjustment(panel, mode)
                - panel["line_m"].to_numpy(float))
    if kind == "absence":
        sca = panel["scalar_adj"].fillna(0.0).to_numpy(float)
        pl = panel["player_delta"].fillna(0.0).to_numpy(float)
        if src == "scalar":
            return sca
        if src == "player":
            return pl
        return sca + PLAYER_W * pl
    if kind == "prob":
        gap = (panel[f"m_{src}"].to_numpy(float)
               + availability_adjustment(panel, mode)
               - panel["line_m"].to_numpy(float))
        sd = panel["resid_sd"].to_numpy(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            return stats.norm.cdf(np.where(sd > 0, gap / sd, np.nan))
    raise ValueError(kind)


# ---------------------------------------------------------------- filters

def spread_bucket_codes(abs_line: np.ndarray) -> np.ndarray:
    """Index into `SPREAD_BUCKETS`; -1 where the line is missing."""
    out = np.full(len(abs_line), -1)
    for i, (lo, hi) in enumerate(SPREAD_BUCKETS):
        out[(abs_line >= lo) & (abs_line < hi)] = i
    return out


def filter_masks(panel: pd.DataFrame) -> dict[str, np.ndarray]:
    """Named boolean masks. Every strategy is a conjunction of some of these."""
    al = panel["abs_line"].to_numpy(float)
    mon = panel["month"].to_numpy()
    tc = panel["total_close"].to_numpy(float)
    med = float(np.nanmedian(tc))
    f: dict[str, np.ndarray] = {}
    # the user's hypothesis, as a family of ceilings
    for x in (9, 12, 15, 20):
        f[f"sprd{x}"] = al <= x
    f["sprdlo"] = al <= 6
    # season phase
    f["nonov"] = mon != 11
    f["nov"] = mon == 11
    f["janon"] = np.isin(mon, [1, 2, 3, 4])
    # cold start
    f["mg5"] = panel["min_gb"].to_numpy(float) >= 5
    f["mg10"] = panel["min_gb"].to_numpy(float) >= 10
    # context
    f["nonneutral"] = ~panel["neutral"].to_numpy().astype(bool)
    f["nonconf"] = ~panel["conf_game"].to_numpy().astype(bool)
    f["lowtot"] = tc <= med
    f["hitot"] = tc > med
    f["multibook"] = panel["tier"].isin(["consensus_sbro", "consensus_cbbd"]).to_numpy()
    f["singlebook"] = (panel["tier"] == "single_book").to_numpy()
    # availability cuts (one-sided, per foresight-infra.md section 4.2)
    f["so3"] = panel["so3"].to_numpy().astype(bool)
    f["soany"] = panel["soany"].to_numpy().astype(bool)
    f["so45"] = panel["so45"].to_numpy().astype(bool)
    return f


# Filter *combinations* are the searched space. Each entry is a conjunction of
# names from `filter_masks` plus an optional `k` of the top-3 direction
# consensus. They are enumerated here rather than discovered later so the
# reality check and the walk-forward selector both have to pay for them.
MODEL_COMBOS: tuple[tuple[str, ...], ...] = (
    (),
    ("sprdlo",), ("sprd9",), ("sprd12",), ("sprd15",), ("sprd20",),
    ("nonov",), ("nov",), ("janon",),
    ("mg5",), ("mg10",),
    ("nonneutral",), ("nonconf",), ("lowtot",), ("hitot",),
    ("multibook",), ("singlebook",),
    ("sprd15", "nonov"), ("sprd15", "nov"), ("sprd15", "janon"),
    ("sprd15", "mg5"), ("sprd15", "mg10"), ("sprd15", "nonneutral"),
    ("sprd15", "lowtot"), ("sprd15", "hitot"), ("sprd15", "nonconf"),
    ("sprd12", "nonov"), ("sprd12", "mg5"), ("sprd12", "janon"),
    ("sprd20", "nonov"), ("sprd20", "mg5"),
    ("sprd9", "nonov"), ("sprd9", "mg5"),
    ("sprd15", "nonov", "mg5"), ("sprd15", "nonov", "nonneutral"),
    ("sprd15", "mg5", "nonneutral"), ("sprd12", "nonov", "mg5"),
    ("sprd15", "janon", "mg5"),
    ("so3",), ("soany",), ("sprd15", "soany"),
)
CONSENSUS_K = (0, 2, 3)        # 0 = off; 2 or 3 of the three core models agree

# the direction-agreement gate: require the availability signal
# (`scalar + 0.17 * player`) to fire at this many points AND to point the same
# way as the model gap. 0 is off. Searched on a short filter list and two
# sources only, to keep the combinatorial price honest rather than ruinous.
AGREE_ABS = (0.0, 0.5, 1.0)
AGREE_SOURCES = ("ensemble", "cons3")
AGREE_COMBOS: tuple[tuple[str, ...], ...] = (
    (), ("sprd15",), ("sprd12",), ("nonov",), ("janon",), ("mg5",),
    ("so3",), ("soany",), ("sprd15", "so3"), ("sprd15", "soany"),
    ("sprd15", "mg5"), ("nonov", "mg5"),
)

# the probability framing is a re-parameterisation of the same gap, so it is
# searched over the simple filters only rather than the whole combination tree
PROB_COMBOS: tuple[tuple[str, ...], ...] = (
    (), ("sprd9",), ("sprd12",), ("sprd15",), ("sprd20",),
    ("nonov",), ("nov",), ("janon",), ("mg5",), ("mg10",),
    ("nonneutral",), ("nonconf",), ("multibook",), ("singlebook",),
    ("sprd15", "nonov"), ("sprd15", "mg5"), ("sprd15", "janon"),
)

ABS_COMBOS: tuple[tuple[str, ...], ...] = (
    (), ("so3",), ("soany",), ("so45",),
    ("sprd15",), ("sprd15", "so3"), ("sprd15", "soany"),
    ("nonov",), ("nonov", "so3"), ("janon", "so3"),
    ("mg5",), ("mg5", "so3"), ("so3", "nonneutral"),
    ("so3", "singlebook"), ("so3", "multibook"), ("sprd20", "so3"),
    ("so3", "mg5", "sprd15"),
)


def enumerate_configs() -> pd.DataFrame:
    """The whole searched grammar as one table: signal x threshold x filters x k."""
    rows = []
    for spec in signal_specs():
        combos = {"absence": ABS_COMBOS, "prob": PROB_COMBOS}.get(
            spec["kind"], MODEL_COMBOS)
        ks = CONSENSUS_K if spec["kind"] == "model" else (0,)
        for combo in combos:
            for k in ks:
                if k and len(combo) > 1:
                    continue   # the consensus gate only crosses the simple filters
                for thr in spec["thr"]:
                    tag = "+".join(combo) if combo else "all"
                    kt = f":k{k}" if k else ""
                    rows.append({
                        "config": f"{spec['signal']}:x{thr:g}:{tag}{kt}",
                        "signal": spec["signal"], "kind": spec["kind"],
                        "source": spec["source"], "mode": spec["mode"],
                        "thr": float(thr), "filters": tag, "k": k,
                        "agree_abs": 0.0,
                        "n_filters": len(combo),
                        "has_sprd": any(f.startswith("sprd") for f in combo),
                        "foresight": bool(spec["foresight"]),
                    })
        if spec["kind"] == "model" and spec["source"] in AGREE_SOURCES:
            for combo in AGREE_COMBOS:
                for ag in AGREE_ABS[1:]:
                    for thr in spec["thr"]:
                        tag = "+".join(combo) if combo else "all"
                        rows.append({
                            "config": f"{spec['signal']}:x{thr:g}:{tag}:agr{ag:g}",
                            "signal": spec["signal"], "kind": spec["kind"],
                            "source": spec["source"], "mode": spec["mode"],
                            "thr": float(thr), "filters": tag, "k": 0,
                            "agree_abs": float(ag),
                            "n_filters": len(combo),
                            "has_sprd": any(f.startswith("sprd") for f in combo),
                            # the agreement gate reads availability, so even a
                            # `raw:` model gap becomes a foresight strategy here
                            "foresight": True,
                        })
    return pd.DataFrame(rows)


def _combo_tuple(tag: str) -> tuple[str, ...]:
    return () if tag == "all" else tuple(tag.split("+"))


def sides_for(panel: pd.DataFrame, cfg: pd.DataFrame,
              cache: dict | None = None) -> np.ndarray:
    """(n_games x n_configs) int8 side matrix for a block of configs.

    `side` is +1 to bet the home side, -1 the away side, 0 for no bet. The two
    `edges.py` data-quality screens and a present line are preconditions on
    every row, always - they are not a swept dimension here.
    """
    cache = cache if cache is not None else {}
    playable = (panel["line_m"].notna().to_numpy()
                & panel["actual_m"].notna().to_numpy()
                & ~panel["flip_suspect"].to_numpy()
                & ~panel["orient_suspect"].to_numpy())
    fm = cache.setdefault("filters", filter_masks(panel))
    specs = {s["signal"]: s for s in signal_specs()}
    sig_cache = cache.setdefault("signals", {})
    if "abs_sig" not in cache:
        cache["abs_sig"] = (panel["scalar_adj"].fillna(0).to_numpy(float)
                            + PLAYER_W * panel["player_delta"].fillna(0)
                            .to_numpy(float))
    abs_sig = cache["abs_sig"]
    if "agree" not in cache:
        raw = np.column_stack([panel[f"m_{m}"].to_numpy(float)
                               - panel["line_m"].to_numpy(float) for m in CORE3])
        cache["agree"] = ((raw > 0).sum(axis=1), (raw < 0).sum(axis=1))
    pos, neg = cache["agree"]

    cols = np.zeros((len(panel), len(cfg)), np.int8)
    for j, (_, r) in enumerate(cfg.iterrows()):
        name = r["signal"]
        if name not in sig_cache:
            sig_cache[name] = signal_values(panel, specs[name])
        v = sig_cache[name]
        if r["kind"] == "prob":
            side = np.where(np.isfinite(v) & (v >= r["thr"]), 1,
                            np.where(np.isfinite(v) & (v <= 1 - r["thr"]), -1, 0))
        else:
            side = np.where(np.isfinite(v) & (np.abs(v) >= r["thr"]),
                            np.sign(v), 0).astype(int)
        ok = playable.copy()
        for fname in _combo_tuple(r["filters"]):
            ok &= fm[fname]
        if r["k"]:
            ok &= np.where(side > 0, pos >= r["k"],
                           np.where(side < 0, neg >= r["k"], False))
        if r["agree_abs"]:
            ok &= (np.abs(abs_sig) >= r["agree_abs"]) & (
                np.sign(abs_sig) == side) & (side != 0)
        cols[:, j] = np.where(ok, side, 0).astype(np.int8)
    return cols


# ---------------------------------------------------------------- tallies

def _indicator(group: np.ndarray, n_groups: int, n_rows: int) -> sparse.csr_matrix:
    """Sparse (n_groups x n_rows) one-hot, so a tally is one matrix product."""
    return sparse.csr_matrix(
        (np.ones(n_rows), (group, np.arange(n_rows))),
        shape=(n_groups, n_rows))


def tally_sides(side: np.ndarray, cover_sign: np.ndarray,
                D: sparse.csr_matrix) -> dict[str, np.ndarray]:
    """Per-group wins / losses / pushes for every config.

    Identical semantics to `edges.tally` with a one-dimensional `cover` - the
    sign of (actual - market) is the same for every strategy on a given game, so
    there is no need to materialise it per config. A sparse indicator product
    replaces `np.add.at`, which is what makes a several-thousand-config sweep
    affordable; `tests/test_exp_strategy.py` pins the two against each other.
    """
    bet = side != 0
    sc = cover_sign[:, None]
    dec = bet & (sc != 0)
    win = dec & (side == sc)
    return {"wins": np.asarray(D @ win.astype(np.float64)),
            "losses": np.asarray(D @ (dec & ~win).astype(np.float64)),
            "pushes": np.asarray(D @ (bet & (sc == 0)).astype(np.float64))}


def date_tallies(panel: pd.DataFrame, cfg: pd.DataFrame,
                 chunk: int = STAKE_CHUNK) -> dict[str, np.ndarray]:
    """Per-date wins/losses/pushes for the whole grammar, built in config blocks.

    Everything downstream - per-season tallies for the selector, era and tier
    segments, the cluster bootstrap and the reality check - is a cheap product
    on these three (n_dates x n_configs) matrices.
    """
    dcode = panel["date_code"].to_numpy()
    nd = int(dcode.max() + 1)
    D = _indicator(dcode, nd, len(panel))
    cover_sign = np.sign(panel["cover"].fillna(0.0).to_numpy(float)).astype(np.int8)
    # float64, deliberately: every downstream step is `counts @ tally`, and a
    # float32 store would make numpy allocate a 140 MB upcast copy on each of
    # the ~30,000 bootstrap products.
    out = {k: np.zeros((nd, len(cfg)), np.float64)
           for k in ("wins", "losses", "pushes")}
    cache: dict = {}
    for a in range(0, len(cfg), chunk):
        b = min(a + chunk, len(cfg))
        side = sides_for(panel, cfg.iloc[a:b], cache)
        t = tally_sides(side, cover_sign, D)
        for k in out:
            out[k][:, a:b] = t[k]
    return out


def date_to_group(panel: pd.DataFrame, col: str) -> tuple[np.ndarray, list]:
    """Map each date onto a value of `col`. Only valid for date-aligned columns
    (season, and therefore era and - in this data - line-source tier)."""
    d = panel.groupby("date_code")[col].agg(lambda s: s.iloc[0])
    nd = int(panel["date_code"].max() + 1)
    vals = sorted(pd.unique(d.dropna()))
    code = np.full(nd, -1)
    code[d.index.to_numpy()] = [vals.index(v) for v in d.to_numpy()]
    return code, vals


# ---------------------------------------------------------------- diagnostic

def spread_bucket_diag(panel: pd.DataFrame, source: str = "ensemble") -> pd.DataFrame:
    """The user's 15-point hypothesis, measured before it is trusted.

    Per |spread| bucket and era: how accurate the model is, how biased, its
    calibration slope, and how a bet on its disagreement actually does. If the
    models really fall apart above 15 points, this table has to show it as
    *relative* degradation against the line - absolute MAE rises with the spread
    for everybody, including the market, so the line's own column is the
    control.
    """
    d = panel[panel["line_m"].notna() & panel["actual_m"].notna()].copy()
    d = d[~d["flip_suspect"] & ~d["orient_suspect"]]
    d["pred"] = d[f"m_{source}"]
    d["edge"] = d["pred"] - d["line_m"]
    d["bucket"] = spread_bucket_codes(d["abs_line"].to_numpy(float))
    rows = []
    for seg, rng in [("pooled", range(2015, 2028))] + list(ERAS.items()):
        s = d[d["season"].isin(list(rng))]
        for code, (lo, hi) in enumerate(SPREAD_BUCKETS):
            x = s[s["bucket"] == code]
            if len(x) < 50:
                continue
            act = x["actual_m"].to_numpy(float)
            pred = x["pred"].to_numpy(float)
            line = x["line_m"].to_numpy(float)
            cov = x["cover"].to_numpy(float)
            edge = x["edge"].to_numpy(float)
            sl = np.polyfit(pred, act, 1)[0] if len(x) > 30 else np.nan
            r = {"segment": seg, "bucket": f"{lo}-{hi}" if hi < 99 else "20+",
                 "n": len(x),
                 "model_mae": float(np.mean(np.abs(act - pred))),
                 "line_mae": float(np.mean(np.abs(cov))),
                 "model_bias": float(np.mean(act - pred)),
                 "line_bias": float(np.mean(cov)),
                 "cal_slope": float(sl),
                 "resid_sd": float(np.std(cov)),
                 "mean_abs_edge": float(np.mean(np.abs(edge)))}
            r["model_minus_line"] = r["model_mae"] - r["line_mae"]
            inc = M.incremental(line, pred, act)
            r["reg_model"] = inc["reg_model"]
            r["reg_model_t"] = inc["reg_model_t"]
            for thr in (2.0, 4.0):
                m = np.abs(edge) >= thr
                dec = m & (cov != 0)
                w = int((np.sign(cov[dec]) == np.sign(edge[dec])).sum())
                r[f"ats{thr:g}_bets"] = int(dec.sum())
                r[f"ats{thr:g}_win"] = w / dec.sum() if dec.sum() else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- sweep

def _segments(panel: pd.DataFrame) -> dict[str, np.ndarray]:
    """Date-level masks. Season determines era and (in this data) line tier."""
    scode, svals = date_to_group(panel, "season")
    seg = {"pooled": np.ones(len(scode), bool)}
    for name, rng in ERAS.items():
        seg[f"era:{name}"] = np.isin([svals[c] if c >= 0 else -1 for c in scode],
                                     list(rng))
    tcode, tvals = date_to_group(panel, "tier")
    for t in ("consensus_sbro", "consensus_cbbd", "single_book"):
        if t in tvals:
            seg[f"tier:{t}"] = np.array([c >= 0 and tvals[c] == t for c in tcode])
    return seg


def run_sweep(panel: pd.DataFrame, cfg: pd.DataFrame, dt: dict[str, np.ndarray],
              reps: int = BOOT_REPS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The exploratory, in-sample sweep plus a reality check per segment/family.

    In-sample by construction: the configuration is chosen by looking at the
    answer. Published as exploratory only; section 4 of the report is the honest
    number.
    """
    segs = _segments(panel)
    sweeps, reality = [], []
    for name, mask in segs.items():
        W = dt["wins"][mask].sum(axis=0)
        L = dt["losses"][mask].sum(axis=0)
        P = dt["pushes"][mask].sum(axis=0)
        m = E.metrics_from_tally(W, L, P)
        m.insert(0, "segment", name)
        m = pd.concat([cfg.reset_index(drop=True), m], axis=1)
        if name == "pooled":
            m["boot_lo"], m["boot_hi"] = E._cluster_ci(
                dt["wins"], dt["losses"], max(reps // 4, 50))
        sweeps.append(m)
    # the reality check is run per family of strategies actually searched, so
    # the multiple-testing price is paid at the granularity a reader would use
    fams = {"all": np.ones(len(cfg), bool),
            "leakfree": ~cfg["foresight"].to_numpy(),
            "model_raw": ((cfg["mode"] == "raw") & (cfg["kind"] == "model")
                          & (cfg["agree_abs"] == 0)).to_numpy(),
            "model_adj": ((cfg["mode"] == "adj") & (cfg["kind"] == "model")
                          & (cfg["agree_abs"] == 0)).to_numpy(),
            "absence": (cfg["kind"] == "absence").to_numpy(),
            "agreement_gate": (cfg["agree_abs"] > 0).to_numpy()}
    for seg in ("pooled", "era:2024-2027", "tier:consensus_sbro"):
        if seg not in segs:
            continue
        mask = segs[seg]
        for fam, sel in fams.items():
            reality.append({"family": fam, **E._reality_check(
                dt["wins"][mask][:, sel], dt["losses"][mask][:, sel],
                cfg.loc[sel, "config"].to_numpy(), seg, "spread", reps)})
    return pd.concat(sweeps, ignore_index=True), pd.DataFrame(reality)


# ---------------------------------------------------------------- walk-forward

# The comparison families deliberately exclude the agreement gate (`agr*`),
# which reads availability and is therefore not a model-only strategy; it is
# reported as its own family so the three `mode` families stay a clean A/B/C of
# "no adjustment / scalar / scalar + player" at matched grammar.
FAMILIES = {
    "model_raw": lambda c: (c["kind"] == "model") & (c["mode"] == "raw")
                           & (c["agree_abs"] == 0),
    "model_scalar": lambda c: (c["kind"] == "model") & (c["mode"] == "sca")
                              & (c["agree_abs"] == 0),
    "model_adj": lambda c: (c["kind"] == "model") & (c["mode"] == "adj")
                           & (c["agree_abs"] == 0),
    "absence_only": lambda c: c["kind"] == "absence",
    "prob": lambda c: c["kind"] == "prob",
    "leakfree_any": lambda c: ~c["foresight"],
    "combined_any": lambda c: c["config"].notna(),
    # the user's 15-point hypothesis, graded honestly: the identical grammar
    # with and without a |spread| ceiling available to the selector
    "agreement_gate": lambda c: c["agree_abs"] > 0,
    "leakfree_sprdcap": lambda c: ~c["foresight"] & c["has_sprd"],
    "leakfree_nocap": lambda c: ~c["foresight"] & ~c["has_sprd"],
}


def walk_forward(panel: pd.DataFrame, cfg: pd.DataFrame,
                 dt: dict[str, np.ndarray],
                 first_eval: int = FIRST_EVAL) -> tuple[pd.DataFrame, pd.DataFrame,
                                                        pd.DataFrame]:
    """The honest path, `edges.py` section 4.1's protocol applied to this grammar.

    At evaluation season S a config's score is `edges.shrunk` applied to its
    recency-weighted record on seasons **strictly before** S; configs with fewer
    than `MIN_SEL_BETS` weighted decided bets are not selectable; the winner is
    graded on S alone. The half-life is then itself chosen walk-forward from the
    per-half-life honest paths of earlier seasons, so the fully honest path
    starts two seasons later.
    """
    scode, svals = date_to_group(panel, "season")
    svals = [int(v) for v in svals]
    nS = len(svals)
    Agg = _indicator(np.where(scode >= 0, scode, 0), nS, len(scode))
    Agg = Agg.multiply((scode >= 0).astype(float)).tocsr()
    SW = np.asarray(Agg @ dt["wins"])
    SL = np.asarray(Agg @ dt["losses"])
    seas = panel["season"].to_numpy()
    dcode = panel["date_code"].to_numpy()
    n_dates = int(dcode.max() + 1)
    cache: dict = {}

    rows, ledger = [], []
    for fam, pred in FAMILIES.items():
        sel = pred(cfg).to_numpy()
        if not sel.any():
            continue
        names = cfg.loc[sel, "config"].to_numpy()
        sub = cfg.loc[sel].reset_index(drop=True)
        w_, l_ = SW[:, sel], SL[:, sel]
        for hl, tag in zip(E.HALFLIVES, ("1", "2", "3", "5", "inf")):
            for S in svals:
                if S < first_eval:
                    continue
                wts = E.decay_weights(np.array(svals, float), S, hl)
                ww, wl = wts @ w_, wts @ l_
                eligible = (ww + wl) >= MIN_SEL_BETS
                if not eligible.any():
                    continue
                score = np.where(eligible, E.shrunk(ww, wl), -np.inf)
                j = int(np.argmax(score))
                side = sides_for(panel, sub.iloc[[j]], cache)[:, 0]
                in_season = seas == S
                g = E.grade(np.where(in_season, side, 0),
                            panel["cover"].fillna(0.0).to_numpy(float),
                            dcode, n_dates)
                rows.append({"family": fam, "halflife": tag, "season": int(S),
                             "config": str(names[j]),
                             "train_score": float(score[j]),
                             "train_wbets": float(ww[j] + wl[j]),
                             **{k: g[k] for k in ("bets", "wins", "losses",
                                                  "pushes", "win_pct", "profit",
                                                  "roi", "max_dd")}})
                bet = in_season & (side != 0)
                if bet.any():
                    v = signal_values(panel, {s["signal"]: s for s in signal_specs()}
                                      [sub.iloc[j]["signal"]])
                    ledger.append(pd.DataFrame({
                        "family": fam, "halflife": tag, "season": int(S),
                        "config": str(names[j]),
                        "game_id": panel["game_id"].to_numpy()[bet],
                        "date_code": dcode[bet],
                        "side": side[bet].astype(np.int8),
                        "cover": np.sign(panel["cover"].to_numpy(float)[bet]
                                         ).astype(np.int8),
                        "signal": v[bet]}))
    wf = pd.DataFrame(rows)
    led = (pd.concat(ledger, ignore_index=True) if ledger
           else pd.DataFrame(columns=["family", "halflife", "season", "config",
                                      "game_id", "date_code", "side", "cover",
                                      "signal"]))
    meta = _meta_select(wf)
    return wf, meta, led


META_COLS = ["family", "season", "halflife", "config", "bets", "wins",
             "losses", "pushes", "win_pct", "profit", "roi"]


def _meta_select(wf: pd.DataFrame) -> pd.DataFrame:
    """Choose the half-life walk-forward too, from earlier honest seasons only."""
    if wf.empty:
        return pd.DataFrame(columns=META_COLS)
    out = []
    for fam, sub in wf.groupby("family"):
        for S in sorted(sub["season"].unique()):
            hist = sub[sub["season"] < S]
            if hist["season"].nunique() < 2:
                continue
            sc = hist.groupby("halflife").apply(
                lambda d: E.shrunk(d["wins"].sum(), d["losses"].sum()),
                include_groups=False)
            hl = sc.idxmax()
            row = sub[(sub["season"] == S) & (sub["halflife"] == hl)]
            if row.empty:
                continue
            r = row.iloc[0]
            out.append({"family": fam, "season": int(S), "halflife": hl,
                        "config": r["config"], "bets": r["bets"], "wins": r["wins"],
                        "losses": r["losses"], "pushes": r["pushes"],
                        "win_pct": r["win_pct"], "profit": r["profit"],
                        "roi": r["roi"]})
    return pd.DataFrame(out, columns=META_COLS)


# ---------------------------------------------------------------- staking

def grade_staked(side: np.ndarray, cover: np.ndarray, stake: np.ndarray,
                 date_code: np.ndarray) -> dict:
    """Score a bet list under variable stakes. Flat staking is `stake = 1`.

    Kelly-lite here is `stake = clip(abs(signal), 1, cap) / mean(...)`,
    normalised so the mean stake is one unit - that way the flat and staked
    ledgers risk the same total and their ROIs are comparable. ROI is profit
    divided by **units staked**, not by bets.
    """
    side = np.asarray(side)
    bet = side != 0
    sc = np.sign(cover)
    dec = bet & (sc != 0)
    win = dec & (side == sc)
    loss = dec & ~win
    st = np.where(bet, stake, 0.0)
    staked = float(st.sum())
    profit = float((st * win).sum() * WIN_PROFIT - (st * loss).sum())
    codes, inv = np.unique(date_code[bet], return_inverse=True)
    unit = (np.where(win, WIN_PROFIT, 0.0) - np.where(loss, 1.0, 0.0))[bet] * st[bet]
    by_date = np.bincount(inv, weights=unit, minlength=len(codes))
    return {"bets": int(bet.sum()), "units_staked": staked,
            "wins": int(win.sum()), "losses": int(loss.sum()),
            "pushes": int((bet & (sc == 0)).sum()),
            "win_pct": float(win.sum() / max(win.sum() + loss.sum(), 1)),
            "profit": profit, "roi": profit / max(staked, 1e-9),
            "max_dd": E.max_drawdown(by_date)}


def kelly_stakes(signal: np.ndarray, thr: float, cap: float = KELLY_CAP) -> np.ndarray:
    """`clip(abs(signal), thr, cap)` normalised to a mean of one unit."""
    s = np.clip(np.abs(signal), thr, cap)
    return s / max(float(np.mean(s)), 1e-9)


def staking_table(led: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Flat vs Kelly-lite on each honest path, with units per season."""
    if led.empty:
        return pd.DataFrame()
    rows = []
    seas = panel.set_index("game_id")["season"]
    L = led.copy()
    L["season"] = seas.reindex(L["game_id"]).to_numpy()
    for fam, d in L.groupby("family"):
        thr = float(np.nanpercentile(np.abs(d["signal"]), 1)) if len(d) else 1.0
        for mode in ("flat", "kelly"):
            st = (np.ones(len(d)) if mode == "flat"
                  else kelly_stakes(d["signal"].to_numpy(float), max(thr, 0.01)))
            g = grade_staked(d["side"].to_numpy(), d["cover"].to_numpy(), st,
                             d["date_code"].to_numpy())
            g["units_per_season"] = g["profit"] / max(d["season"].nunique(), 1)
            rows.append({"family": fam, "staking": mode, **g})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- interactions

def matched_volume_baseline(panel: pd.DataFrame, parent: np.ndarray,
                            n: int, reps: int = 2000) -> dict:
    """Mean and sd of the win rate of `n` bets drawn at random from a parent pool.

    `parent` is a side vector over the whole panel (the unfiltered rule). The
    comparison `player-box.md` section 6 used, and the one that says whether a
    selector is picking winners or merely picking fewer games.
    """
    cov = np.sign(panel["cover"].fillna(0.0).to_numpy(float))
    m = (parent != 0) & (cov != 0)
    wins = (parent[m] == cov[m]).astype(float)
    if len(wins) < n or n == 0:
        return {"n": int(n), "mean": float("nan"), "sd": float("nan")}
    rng = np.random.default_rng(RNG_SEED + 11)
    draws = np.array([wins[rng.choice(len(wins), n, replace=False)].mean()
                      for _ in range(reps)])
    return {"n": int(n), "pool": int(len(wins)), "mean": float(draws.mean()),
            "sd": float(draws.std()), "p5": float(np.percentile(draws, 5)),
            "p95": float(np.percentile(draws, 95))}


def acid_test(panel: pd.DataFrame, side: np.ndarray, source: str,
              mode: str) -> dict:
    """On a strategy's own bet subset, is the adjusted model closer to the truth
    than the line is? A strategy whose model is a point-plus worse is selecting
    disagreement, per `edges.md` section 7.2, and will not hold."""
    m = (side != 0)
    if m.sum() < 50:
        return {"n": int(m.sum())}
    pred = (panel[f"m_{source}"].to_numpy(float)
            + availability_adjustment(panel, mode))
    act = panel["actual_m"].to_numpy(float)
    line = panel["line_m"].to_numpy(float)
    m = m & np.isfinite(pred) & np.isfinite(act) & np.isfinite(line)
    return {"n": int(m.sum()),
            "model_mae": float(np.mean(np.abs(act[m] - pred[m]))),
            "line_mae": float(np.mean(np.abs(act[m] - line[m]))),
            "model_minus_line": float(np.mean(np.abs(act[m] - pred[m]))
                                      - np.mean(np.abs(act[m] - line[m])))}


def absence_rescue(panel: pd.DataFrame, cfg: pd.DataFrame,
                   dt: dict[str, np.ndarray]) -> pd.DataFrame:
    """Does the availability correction rescue model-edge betting?

    Pairs every `raw:<src>:xX:<filters>` config with the `sca:` and `adj:`
    configs that differ only in the adjustment, so the comparison is at matched
    threshold, matched filters and near-matched volume.
    """
    key = cfg["config"].str.split(":", n=1).str[1]
    cfg = cfg.assign(_key=key)
    W = dt["wins"].sum(axis=0)
    L = dt["losses"].sum(axis=0)
    idx = {(r["mode"], r["_key"]): i for i, r in cfg.iterrows()
           if r["kind"] == "model"}
    rows = []
    for (mode, k), i in idx.items():
        if mode != "raw":
            continue
        rec = {"key": k, "thr": cfg.iloc[i]["thr"],
               "filters": cfg.iloc[i]["filters"]}
        ok = True
        for m in ("raw", "sca", "adj"):
            j = idx.get((m, k))
            if j is None or (W[j] + L[j]) < 200:
                ok = False
                break
            rec[f"{m}_bets"] = int(W[j] + L[j])
            rec[f"{m}_win"] = float(W[j] / (W[j] + L[j]))
        if ok:
            rec["sca_minus_raw"] = rec["sca_win"] - rec["raw_win"]
            rec["adj_minus_raw"] = rec["adj_win"] - rec["raw_win"]
            rows.append(rec)
    return pd.DataFrame(rows)


def starout_expansion(panel: pd.DataFrame) -> pd.DataFrame:
    """`player-box.md` section 6's star-out sweep, and the volume expansions.

    Fade the shorthanded side when the player-specific impact clears a
    threshold. `so3` reproduces the published 53.47 % / 61.28 % result; `soany`
    and `so45` are the volume expansions the brief asks about - does the
    selector still work when it is allowed to rank rank-4/5 absences and
    every-rotation-absence games as well as top-3 ones?
    """
    cov = np.sign(panel["cover"].fillna(0.0).to_numpy(float))
    playable = (panel["line_m"].notna().to_numpy()
                & ~panel["flip_suspect"].to_numpy()
                & ~panel["orient_suspect"].to_numpy() & (cov != 0))
    fm = filter_masks(panel)
    pl = panel["player_delta"].fillna(0.0).to_numpy(float)
    short = panel["short_side"].to_numpy(float)
    # how much worse the foresight twin thinks the shorthanded side is, in
    # points of that side's own margin: `player-box.md` section 6's `impact`
    impact = -short * pl
    fade = -short
    live = (panel["season"] >= 2024).to_numpy()
    rows = []
    for cut in ("so3", "soany", "so45"):
        base = playable & fm[cut] & (short != 0) & np.isfinite(pl)
        for thr in (-99.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0):
            m = base & (impact >= thr)
            if m.sum() < 10:
                continue
            w = int((fade[m] == cov[m]).sum())
            lo, hi = E.clopper_pearson(w, int(m.sum()))
            ml = m & live
            rows.append({"cut": cut, "thr": thr, "bets": int(m.sum()),
                         "fade_win_pct": w / m.sum(), "ci_lo": lo, "ci_hi": hi,
                         "live_bets": int(ml.sum()),
                         "live_win_pct": float((fade[ml] == cov[ml]).mean())
                         if ml.sum() else np.nan})
    return pd.DataFrame(rows)


def agreement_concentration(panel: pd.DataFrame,
                            grid: tuple[tuple[float, float], ...] =
                            ((2.0, 0.5), (3.0, 0.5), (2.0, 1.0), (3.0, 1.0))
                            ) -> pd.DataFrame:
    """Does requiring the model gap and the absence signal to *agree* concentrate
    wins?

    Four populations per (model threshold, absence threshold): both signals fire
    and point the same way, both fire and point opposite ways, only the model
    fires, only the absence signal fires. Each cell is graded on the side that
    defines it (the disagreement cell twice, once per side), so a cell is never
    scored against a signal that did not fire in it.
    """
    cov = np.sign(panel["cover"].fillna(0.0).to_numpy(float))
    playable = (panel["line_m"].notna().to_numpy()
                & ~panel["flip_suspect"].to_numpy()
                & ~panel["orient_suspect"].to_numpy() & (cov != 0))
    me = panel["m_cons3"].to_numpy(float) - panel["line_m"].to_numpy(float)
    ae = (panel["scalar_adj"].fillna(0).to_numpy(float)
          + PLAYER_W * panel["player_delta"].fillna(0).to_numpy(float))
    rows = []
    for model_thr, abs_thr in grid:
        mfire = np.isfinite(me) & (np.abs(me) >= model_thr)
        afire = np.isfinite(ae) & (np.abs(ae) >= abs_thr)
        same = np.sign(me) == np.sign(ae)
        cells = [
            ("both_agree", playable & mfire & afire & same, [("model", me)]),
            ("both_disagree", playable & mfire & afire & ~same,
             [("model", me), ("absence", ae)]),
            ("model_only", playable & mfire & ~afire, [("model", me)]),
            ("absence_only", playable & ~mfire & afire, [("absence", ae)]),
        ]
        for name, m, sides in cells:
            for side_name, sv in sides:
                if m.sum() < 20:
                    continue
                w = int((np.sign(sv[m]) == cov[m]).sum())
                lo, hi = E.clopper_pearson(w, int(m.sum()))
                rows.append({"model_thr": model_thr, "abs_thr": abs_thr,
                             "cell": name, "bet_side_from": side_name,
                             "n": int(m.sum()), "win_pct": w / max(m.sum(), 1),
                             "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def coefficient_sensitivity(panel: pd.DataFrame, source: str = "cons3",
                            thr: float = 3.0, cut: tuple[str, ...] = ("sprd12",),
                            agree_abs: float = 0.5) -> pd.DataFrame:
    """Is the headline combined rule an artefact of the two imported constants?

    `-5.94` and `+0.170` are published in-sample numbers. This grades the same
    rule under the published pair, the walk-forward refit (scalar refit on
    seasons strictly before each evaluation season, player weight refit jointly
    on the affected games of those seasons), half strength and no adjustment at
    all.
    """
    wfc = walk_forward_coefficients(panel).set_index("season")
    seas = panel["season"].to_numpy()
    net = panel["net_abs_share"].fillna(0.0).to_numpy(float)
    pl = panel["player_delta"].fillna(0.0).to_numpy(float)
    wf_sca = np.array([wfc["scalar_slope"].get(s, SCALAR_SLOPE) for s in seas])
    wf_pw = np.array([wfc["joint_player"].get(s, PLAYER_W) for s in seas])
    variants = {
        "published (-5.94, 0.170)": SCALAR_SLOPE * net + PLAYER_W * pl,
        "walk-forward refit": wf_sca * net + wf_pw * pl,
        "half strength": 0.5 * (SCALAR_SLOPE * net + PLAYER_W * pl),
        "scalar only, published": SCALAR_SLOPE * net,
        "none (raw model gap)": np.zeros(len(panel)),
    }
    cov = np.sign(panel["cover"].fillna(0.0).to_numpy(float))
    playable = (panel["line_m"].notna().to_numpy()
                & ~panel["flip_suspect"].to_numpy()
                & ~panel["orient_suspect"].to_numpy() & (cov != 0))
    fm = filter_masks(panel)
    base = playable
    for f in cut:
        base = base & fm[f]
    # the agreement gate is held fixed at the published constants: it is a
    # separate decision (does an absence of this size point the same way?) and
    # varying it as well would confound the two questions
    abs_sig_pub = (panel["scalar_adj"].fillna(0).to_numpy(float)
                   + PLAYER_W * panel["player_delta"].fillna(0).to_numpy(float))
    live = (panel["season"] >= 2024).to_numpy()
    gap0 = panel[f"m_{source}"].to_numpy(float) - panel["line_m"].to_numpy(float)
    rows = []
    for name, adj in variants.items():
        g = gap0 + adj
        m = base & np.isfinite(g) & (np.abs(g) >= thr)
        if agree_abs:
            m = m & (np.abs(abs_sig_pub) >= agree_abs) & (
                np.sign(abs_sig_pub) == np.sign(g))
        w = int((np.sign(g[m]) == cov[m]).sum())
        lo, hi = E.clopper_pearson(w, int(m.sum()))
        ml = m & live
        rows.append({"adjustment": name, "bets": int(m.sum()),
                     "win_pct": w / max(m.sum(), 1), "ci_lo": lo, "ci_hi": hi,
                     "live_bets": int(ml.sum()),
                     "live_win_pct": float((np.sign(g[ml]) == cov[ml]).mean())
                     if ml.sum() else np.nan})
    return pd.DataFrame(rows)


def walk_forward_coefficients(panel: pd.DataFrame,
                              min_train: int = 2000) -> pd.DataFrame:
    """Refit the two imported constants season by season on history only.

    `-5.94` and `+0.170` are published in-sample numbers. If the walk-forward
    refits wander, every `sca`/`adj` result is partly an in-sample flatter.
    """
    rows = []
    seas = panel["season"].to_numpy()
    ok = (panel["line_m"].notna() & panel["actual_m"].notna()).to_numpy()
    cov = panel["cover"].to_numpy(float)
    net = panel["net_abs_share"].fillna(0.0).to_numpy(float)
    pl = panel["player_delta"].fillna(0.0).to_numpy(float)
    for S in SEASONS:
        tr = ok & (seas < S) & np.isfinite(cov)
        if tr.sum() < min_train:
            continue
        b_sca = float(np.polyfit(net[tr], cov[tr], 1)[0])
        aff = tr & (np.abs(net) > 1e-9)
        X = np.column_stack([np.ones(aff.sum()),
                             SCALAR_SLOPE * net[aff], pl[aff]])
        coef, *_ = np.linalg.lstsq(X, cov[aff], rcond=None)
        rows.append({"season": int(S), "n_train": int(tr.sum()),
                     "scalar_slope": b_sca, "joint_scalar": float(coef[1]),
                     "joint_player": float(coef[2]), "n_affected": int(aff.sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- rulebook

def rulebook_config() -> dict:
    """The pre-committed spec, read back out of the honest path by `report`.

    Two entries, because the two are different products: `primary` is the best
    honest family overall (it reads availability, so paper-trading it needs a
    real injury desk) and `leakfree` is the best rule that needs nothing but the
    line and the models.
    """
    if not SELECTED.exists():
        return {}
    sel = pd.read_parquet(SELECTED)
    out: dict = {}
    for label, fam in (("primary", "agreement_gate"), ("leakfree", "leakfree_any")):
        d = sel[sel["family"] == fam]
        if d.empty:
            continue
        pick = d.groupby("config")[["wins", "losses", "bets"]].sum()
        pick["score"] = E.shrunk(pick["wins"].to_numpy(), pick["losses"].to_numpy())
        pick = pick.sort_values(["score", "bets"], ascending=False)
        w, l = float(d["wins"].sum()), float(d["losses"].sum())
        live = d[d["season"] >= 2024]
        out[label] = {
            "config": str(pick.index[0]),
            "family": fam,
            "seasons_graded": int(d["season"].nunique()),
            "honest_bets": int(d["bets"].sum()),
            "honest_win_pct": w / max(w + l, 1),
            "bets_per_season": float(d["bets"].sum() / max(d["season"].nunique(), 1)),
            "live_bets": int(live["bets"].sum()),
            "live_win_pct": float(live["wins"].sum()
                                  / max(live["wins"].sum() + live["losses"].sum(), 1)),
        }
    return out


def qualifying_bets(panel: pd.DataFrame, config: str,
                    date: str | None = None) -> pd.DataFrame:
    """Emit the bets one config would place, optionally on one date.

    The `today` command. Against a live slate the same call needs, for that
    date: `games.parquet` rows with `spread_close` (tonight's closing number),
    the `preds_*.parquet` rows for the signal's model, and - for any `sca`/`adj`
    signal - an availability forecast standing in for the foresight columns.
    """
    cfg = enumerate_configs()
    hit = cfg[cfg["config"] == config]
    if hit.empty:
        raise SystemExit(f"unknown config {config!r}")
    side = sides_for(panel, hit)[:, 0]
    sig = signal_values(panel, {s["signal"]: s for s in signal_specs()}
                        [hit.iloc[0]["signal"]])
    m = side != 0
    if date:
        m &= (panel["date"].dt.strftime("%Y-%m-%d") == date).to_numpy()
    out = panel.loc[m, ["game_id", "date", "season", "line_m", "abs_line",
                        "net_abs_share", "player_delta"]].copy()
    out["side"] = np.where(side[m] > 0, "HOME", "AWAY")
    out["signal"] = sig[m]
    out["stake_flat"] = 1.0
    out["stake_kelly"] = np.clip(np.abs(sig[m]), hit.iloc[0]["thr"], KELLY_CAP)
    out["stake_kelly"] /= max(float(out["stake_kelly"].mean()), 1e-9)
    return out.sort_values("date")


# ---------------------------------------------------------------- CLI

def _print(df: pd.DataFrame, n: int = 25, cols: list[str] | None = None) -> None:
    d = df if cols is None else df[[c for c in cols if c in df.columns]]
    print(d.head(n).to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["panel", "diag", "sweep", "select",
                                    "report", "today"])
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--reps", type=int, default=BOOT_REPS)
    ap.add_argument("--date", type=str, default=None)
    ap.add_argument("--config", type=str, default=None)
    a = ap.parse_args(argv)

    if a.cmd == "panel":
        p = build_panel()
        print(f"panel {len(p):,} games -> {PANEL}")
        print(p.groupby("season")[["line_m", "net_abs_share", "player_delta",
                                   "m_rapm_blind"]].count().to_string())
        return

    panel = load_panel(a.rebuild)
    panel["resid_sd"] = resid_sd_by_bucket(panel)

    if a.cmd == "diag":
        d = spread_bucket_diag(panel)
        d.to_parquet(DIAG, index=False)
        for seg in ["pooled"] + [f"{k}" for k in ERAS]:
            s = d[d.segment == seg]
            print(f"\n== |spread| reliability, {seg} ==")
            _print(s, 10, ["bucket", "n", "model_mae", "line_mae",
                           "model_minus_line", "model_bias", "cal_slope",
                           "reg_model", "reg_model_t", "resid_sd",
                           "ats2_bets", "ats2_win", "ats4_bets", "ats4_win"])
        return

    cfg = enumerate_configs()
    print(f"grammar: {len(cfg):,} configurations")

    if a.cmd == "sweep":
        dt = date_tallies(panel, cfg)
        sweep, reality = run_sweep(panel, cfg, dt, a.reps)
        sweep.to_parquet(SWEEP, index=False)
        reality.to_parquet(REALITY, index=False)
        for seg in ("pooled", "era:2024-2027"):
            s = sweep[(sweep.segment == seg) & (sweep.bets >= 300)]
            for lab, sub in (("leak-free", s[~s.foresight]),
                             ("all (foresight included)", s)):
                print(f"\n== IN-SAMPLE (exploratory) {seg}, {lab} ==")
                _print(sub.sort_values("win_pct", ascending=False), 12,
                       ["config", "bets", "wins", "losses", "win_pct",
                        "ci_lo", "ci_hi", "boot_lo", "boot_hi", "roi"])
        print("\n== REALITY CHECK (per searched family) ==")
        _print(reality, 40, ["family", "segment", "n_configs", "best_config",
                             "best_win_pct", "best_bets", "n_naive_p05",
                             "expected_naive_p05_by_chance", "best_z",
                             "bonferroni_z", "rc_p_value", "rc_survives"])
        return

    if a.cmd == "select":
        dt = date_tallies(panel, cfg)
        wf, meta, led = walk_forward(panel, cfg, dt)
        wf.to_parquet(WALKFWD, index=False)
        meta.to_parquet(SELECTED, index=False)
        led.to_parquet(LEDGER, index=False)
        print("\n== honest path, family x half-life ==")
        _print(E.path_summary(wf, ["family", "halflife"]), 60)
        print("\n== fully honest path (half-life also walk-forward) ==")
        _print(E.path_summary(meta, ["family"]), 20)
        print("\n== live era 2024-2027 ==")
        _print(E.path_summary(meta[meta.season >= 2024], ["family"]), 20)
        print("\n== date-clustered bootstrap, fully honest ==")
        _print(E.honest_strata(panel, E.meta_ledger(meta, led), by=["family"]), 60)
        return

    if a.cmd == "report":
        for f in (SWEEP, SELECTED):
            if not f.exists():
                raise SystemExit("run `sweep` and `select` first")
        sweep = pd.read_parquet(SWEEP)
        meta = pd.read_parquet(SELECTED)
        led = pd.read_parquet(LEDGER)
        reality = pd.read_parquet(REALITY)
        dt = date_tallies(panel, cfg)
        mled = E.meta_ledger(meta, led)
        strata = E.honest_strata(panel, mled, by=["family"])
        resc = absence_rescue(panel, cfg, dt)
        resc.to_parquet(INTERACT, index=False)
        agree = agreement_concentration(panel)
        wfc = walk_forward_coefficients(panel)
        stake = staking_table(mled, panel)

        print("\n== walk-forward refit of the two imported constants ==")
        _print(wfc, 20)
        print("\n== does the availability adjustment rescue model-edge betting? "
              "(matched threshold+filters, in-sample) ==")
        print(f"configs paired: {len(resc)};  "
              f"scalar beats raw in {100 * (resc.sca_minus_raw > 0).mean():.1f} % "
              f"(mean {100 * resc.sca_minus_raw.mean():+.2f} pts); "
              f"adj beats raw in {100 * (resc.adj_minus_raw > 0).mean():.1f} % "
              f"(mean {100 * resc.adj_minus_raw.mean():+.2f} pts)")
        _print(resc.sort_values("adj_minus_raw", ascending=False), 10)
        soe = starout_expansion(panel)
        print("\n== star-out selector: does it survive volume expansion? "
              "(in-sample, foresight) ==")
        _print(soe, 40)
        print("\n== model gap and absence signal: does agreement concentrate wins? ==")
        _print(agree, 20)
        cs = coefficient_sensitivity(panel)
        print("\n== is the combined rule an artefact of the two constants? "
              "(adj:cons3:x3:sprd12:agr0.5, in-sample) ==")
        _print(cs, 10)
        print("\n== staking ==")
        _print(stake, 30)
        print("\n== fully honest path, date-clustered, by era and tier ==")
        _print(strata, 60)

        # acid test on each honest family's own bets
        acid = []
        for fam, d in mled.groupby("family"):
            ids = set(d["game_id"])
            side = np.where(panel["game_id"].isin(ids).to_numpy(), 1, 0)
            row = cfg[cfg["config"] == d["config"].iloc[-1]]
            src = row.iloc[0]["source"] if len(row) else "cons3"
            mode = row.iloc[0]["mode"] if len(row) else "raw"
            src = src if f"m_{src}" in panel.columns else "cons3"
            acid.append({"family": fam, **acid_test(panel, side, src, mode)})
        print("\n== acid test: model vs line accuracy on the bet subset ==")
        _print(pd.DataFrame(acid), 20)

        # volume-matched baselines: the same number of bets drawn at random
        # from the unfiltered parent pool each honest family lives inside
        fm = filter_masks(panel)
        cov = np.sign(panel["cover"].fillna(0.0).to_numpy(float))
        playable = (panel["line_m"].notna().to_numpy()
                    & ~panel["flip_suspect"].to_numpy()
                    & ~panel["orient_suspect"].to_numpy())
        parents = {
            "every lined game (bet the cons3 side)": np.where(
                playable, np.sign(panel["m_cons3"].to_numpy(float)
                                  - panel["line_m"].to_numpy(float)), 0),
            "flat fade of every one-sided top-3 absence": np.where(
                playable & fm["so3"],
                np.sign(panel["player_delta"].fillna(0.0).to_numpy(float)), 0),
            "flat fade of every one-sided rotation absence": np.where(
                playable & fm["soany"],
                np.sign(panel["scalar_adj"].fillna(0.0).to_numpy(float)), 0),
        }
        vm = []
        for fam, d in mled.groupby("family"):
            for pname, parent in parents.items():
                vm.append({"family": fam, "parent": pname,
                           **matched_volume_baseline(panel, parent, len(d))})
        vm = pd.DataFrame(vm)
        print("\n== volume-matched baselines ==")
        _print(vm, 40)
        summary_vm = json.loads(vm.to_json(orient="records"))

        summary = {
            "break_even": BREAKEVEN,
            "n_configs": int(len(cfg)),
            "diag": json.loads(pd.read_parquet(DIAG).to_json(orient="records"))
            if DIAG.exists() else [],
            "honest_by_family": json.loads(
                E.path_summary(meta, ["family"]).to_json(orient="records")),
            "honest_live": json.loads(
                E.path_summary(meta[meta.season >= 2024], ["family"])
                .to_json(orient="records")),
            "honest_strata": json.loads(strata.to_json(orient="records")),
            "reality": json.loads(reality.to_json(orient="records")),
            "staking": json.loads(stake.to_json(orient="records")),
            "rescue_summary": {
                "n_pairs": int(len(resc)),
                "sca_beats_raw_pct": float(100 * (resc.sca_minus_raw > 0).mean()),
                "adj_beats_raw_pct": float(100 * (resc.adj_minus_raw > 0).mean()),
                "mean_sca_minus_raw": float(resc.sca_minus_raw.mean()),
                "mean_adj_minus_raw": float(resc.adj_minus_raw.mean())},
            "agreement": json.loads(agree.to_json(orient="records")),
            "starout_expansion": json.loads(soe.to_json(orient="records")),
            "coefficient_sensitivity": json.loads(cs.to_json(orient="records")),
            "wf_coefficients": json.loads(wfc.to_json(orient="records")),
            "acid": acid,
            "volume_matched": summary_vm,
            "rulebook": rulebook_config(),
        }
        SUMMARY.write_text(json.dumps(summary, indent=2))
        print(f"\nwrote {SUMMARY}")
        return

    if a.cmd == "today":
        rb = rulebook_config()
        config = a.config or (rb.get("primary") or {}).get("config")
        if not config:
            raise SystemExit("no config: pass --config or run `select` first")
        out = qualifying_bets(panel, config, a.date)
        print(f"rulebook config: {config}")
        if out.empty:
            print("no qualifying bets" + (f" on {a.date}" if a.date else ""))
            return
        _print(out, 50, ["date", "game_id", "side", "line_m", "signal",
                         "stake_flat", "stake_kelly"])
        print(f"\n{len(out):,} qualifying bets"
              + (f" on {a.date}" if a.date else " over the whole panel"))
        return


if __name__ == "__main__":
    main()
