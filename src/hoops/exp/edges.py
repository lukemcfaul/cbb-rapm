"""Edges - do model-vs-market disagreements beat the closing line at -110?

The bake-off answered "whose projection is most accurate". This module answers a
different and much easier question to get wrong: **if a model disagrees with the
closing number by X points, is betting that disagreement profitable?**

    cd src
    python3 -m hoops.exp.edges panel        # build/cache the edge panel
    python3 -m hoops.exp.edges sweep        # in-sample sweep + reality-check bootstrap
    python3 -m hoops.exp.edges select       # walk-forward strategy selection (the honest path)
    python3 -m hoops.exp.edges report       # context splits, era/source tables, verdict numbers

Conventions
-----------
`games.spread_close` is **home-relative, negative = home favored**, so the
market's implied home margin is `line_m = -spread_close` (harness.md section 1).
A bet on the home side wins when `actual_margin > line_m`, loses when
`actual_margin < line_m` and pushes on equality. Totals: the market number is
`total_close`, an over bet wins when `actual_total > total_close`.

Every bet is one flat unit at **-110**: a win returns +10/11 units of profit, a
loss -1, a push 0. Break-even win rate is 11/21 = **52.381 %**.

Honesty machinery
-----------------
* `sweep` is exploratory and **in-sample by construction** - it is the thing that
  manufactures fake edges, so every one of its tables is labelled as such and it
  ships with a White/Hansen reality-check bootstrap (resample game *dates*,
  recompute the whole sweep, look at the distribution of the maximum) which says
  how good the best config would look if nothing worked at all.
* `select` is the honest number. For each evaluation season it scores every
  config on seasons **strictly before** that season, picks one, and grades that
  pick on the held-out season. The half-life of the recency weighting used for
  scoring is itself chosen walk-forward, from the per-half-life honest paths of
  earlier seasons only.
* All bootstraps cluster on **date**: same-day games share line-move,
  injury-news and model-state information.

Recency weighting
-----------------
Every fit and every selection score weights season `s` by
`0.5 ** ((S - 1 - s) / halflife)` where `S` is the season being predicted, so the
most recent completed season gets weight 1 and older ones decay. Half-lives
swept: 1, 2, 3, 5 and infinity (flat). The same decay drives the recency-weighted
re-stack of the eight models (`restack_h*`), the residual learner's sample
weights, and the ranking used to answer "what performs best".
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import games as G
from . import metrics as M

# ---------------------------------------------------------------- constants

BASE_MODELS = ("elo", "effridge", "statespace", "gbm", "stackratings",
               "players", "fourfactors", "bayes")
HALFLIVES: tuple[float, ...] = (1.0, 2.0, 3.0, 5.0, np.inf)
RESTACKS = tuple(f"restack_h{_hl_tag}" for _hl_tag in ("1", "2", "3", "5", "inf"))
SOURCES = BASE_MODELS + ("ensemble",) + RESTACKS

SEASONS = tuple(range(2015, 2028))
PRICE = -110.0
WIN_PROFIT = 100.0 / 110.0          # profit on a 1-unit win at -110
BREAKEVEN = 110.0 / 210.0           # 0.523809...

THRESHOLDS = tuple(range(1, 11))    # the X in "model disagrees with the line by >= X"
CONS_THRESHOLDS = tuple(range(1, 9))
RL_THRESHOLDS = (0.52, 0.53, 0.54, 0.55, 0.56, 0.58, 0.60)

SUBSETS = {
    "all8": BASE_MODELS,
    # the three the bake-off ranked 1-2-3 pooled
    "core3": ("stackratings", "bayes", "ensemble"),
    # the four with no exposure to the retrospective ret_min_share feature
    "clean4": ("stackratings", "gbm", "players", "fourfactors"),
    # the four still carrying information past the closing line at t>3 in the live regime
    "live4": ("stackratings", "bayes", "gbm", "fourfactors"),
}

ERAS = {"2015-2019": range(2015, 2020),
        "2020-2023": range(2020, 2024),
        "2024-2027": range(2024, 2028)}

# line_source tiers. Only 2015-2022 (SBRO) and 2023 (CBBD consensus) are
# multi-book consensus closes; 2024-2027 is a *single* book - ESPN BET through
# 2025 and part of 2026, Draft Kings for the rest of 2026 and all of 2027. The
# brief's "2026-2027 CBBD consensus" is not what the data says; see report.
TIERS = {"sbro": "consensus_sbro", "cbbd:consensus": "consensus_cbbd"}

MIN_SEL_BETS = 150.0        # weighted bets a config needs to be selectable
SHRINK_K = 250.0            # pseudo-bets pulling a config's win% to break-even
BOOT_REPS = 2000
RNG_SEED = 20261212

PANEL = G.EXP / "edges_panel.parquet"
SWEEP = G.EXP / "edges_sweep.parquet"
REALITY = G.EXP / "edges_reality.parquet"
WALKFWD = G.EXP / "edges_walkforward.parquet"
SELECTED = G.EXP / "edges_selected.parquet"
CONTEXT = G.EXP / "edges_context.parquet"
LEDGER = G.EXP / "edges_bets.parquet"
SUMMARY = G.EXP / "edges_summary.json"


# ---------------------------------------------------------------- betting math

def decay_weights(seasons: np.ndarray, target: int, halflife: float) -> np.ndarray:
    """`0.5 ** ((target - 1 - season) / halflife)`; flat ones when halflife is inf.

    The most recent *completed* season (target - 1) gets weight 1.0. Seasons at
    or after `target` get weight 0 - they are the future and must never be fit on.
    """
    seasons = np.asarray(seasons, float)
    w = np.where(seasons < target, 1.0, 0.0)
    if not np.isinf(halflife):
        age = (target - 1.0) - seasons
        w = w * np.power(0.5, np.maximum(age, 0.0) / float(halflife))
    return w


def clopper_pearson(wins: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact binomial 95 % interval. (0,1) at n == 0."""
    if n <= 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if wins == 0 else float(stats.beta.ppf(alpha / 2, wins, n - wins + 1))
    hi = 1.0 if wins == n else float(stats.beta.ppf(1 - alpha / 2, wins + 1, n - wins))
    return lo, hi


def max_drawdown(profit_by_date: np.ndarray) -> float:
    """Largest peak-to-trough fall of the cumulative unit curve, in units."""
    if len(profit_by_date) == 0:
        return 0.0
    cum = np.cumsum(profit_by_date)
    return float(np.max(np.maximum.accumulate(np.concatenate([[0.0], cum])) -
                        np.concatenate([[0.0], cum])))


def grade(side: np.ndarray, cover: np.ndarray, date_code: np.ndarray,
          n_dates: int | None = None) -> dict:
    """Score one strategy. `side` in {-1,0,+1} (0 = no bet), `cover` = actual - market.

    +1 means "bet the over / the home side", i.e. the side that needs
    `cover > 0`. Pushes (`cover == 0`) are counted but excluded from win%.
    """
    side = np.asarray(side)
    bet = side != 0
    n_bets = int(bet.sum())
    out = {"bets": n_bets, "wins": 0, "losses": 0, "pushes": 0,
           "win_pct": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"),
           "profit": 0.0, "roi": float("nan"), "max_dd": 0.0, "n_dates": 0}
    if n_bets == 0:
        return out
    sc = np.sign(cover)
    push = bet & (sc == 0)
    dec = bet & (sc != 0)
    win = dec & (side == sc)
    out["wins"] = int(win.sum())
    out["losses"] = int(dec.sum() - win.sum())
    out["pushes"] = int(push.sum())
    n_dec = out["wins"] + out["losses"]
    if n_dec:
        out["win_pct"] = out["wins"] / n_dec
        out["ci_lo"], out["ci_hi"] = clopper_pearson(out["wins"], n_dec)
    out["profit"] = out["wins"] * WIN_PROFIT - out["losses"]
    out["roi"] = out["profit"] / n_bets
    nd = int(n_dates if n_dates is not None else (date_code.max() + 1))
    unit = np.where(win, WIN_PROFIT, 0.0) - np.where(dec & ~win, 1.0, 0.0)
    by_date = np.bincount(date_code[bet], weights=unit[bet], minlength=nd)
    out["max_dd"] = max_drawdown(by_date)
    out["n_dates"] = int(len(np.unique(date_code[bet])))
    return out


def shrunk(wins: float, losses: float, k: float = SHRINK_K,
           p0: float = BREAKEVEN) -> float:
    """Win rate pulled toward break-even by `k` pseudo-bets.

    The selection objective. Raw win% would hand the pick to whichever config
    managed 60 % on 40 bets; shrinking toward the no-edge null makes a config
    earn its rank with volume as well as rate.
    """
    n = np.asarray(wins, float) + np.asarray(losses, float)
    out = (np.asarray(wins, float) + k * p0) / np.where(n + k > 0, n + k, 1.0)
    out = np.where(n + k > 0, out, p0)
    return out if out.ndim else float(out)


# ---------------------------------------------------------------- panel

def _wridge(X: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float = 1.0) -> np.ndarray:
    """Weighted ridge with an unpenalised intercept. Returns [const, *coef]."""
    X1 = np.column_stack([np.ones(len(X)), X])
    A = X1.T @ (X1 * w[:, None])
    b = X1.T @ (y * w)
    pen = np.eye(A.shape[1]) * lam
    pen[0, 0] = 0.0
    return np.linalg.solve(A + pen, b)


def _add_restacks(panel: pd.DataFrame) -> pd.DataFrame:
    """Recency-weighted ridge re-stack of the eight base models, walk-forward.

    For evaluation season S the stack is fit on every game of seasons < S with
    season weights `0.5 ** ((S-1-s)/halflife)`, then applied to S. Season 2015
    has no history and stays NaN. Margin and total are stacked separately.
    """
    mcols = [f"m_{m}" for m in BASE_MODELS]
    tcols = [f"t_{m}" for m in BASE_MODELS]
    ok = panel[mcols + tcols].notna().all(axis=1) & panel["actual_m"].notna()
    seas = panel["season"].to_numpy()
    for hl, tag in zip(HALFLIVES, ("1", "2", "3", "5", "inf")):
        mo = np.full(len(panel), np.nan)
        to = np.full(len(panel), np.nan)
        for S in SEASONS:
            tgt = seas == S
            if not tgt.any():
                continue
            w = decay_weights(seas, S, hl) * ok.to_numpy()
            if w.sum() < 500:
                continue
            tr = w > 0
            Xm = panel.loc[tr, mcols].to_numpy(float)
            Xt = panel.loc[tr, tcols].to_numpy(float)
            cm = _wridge(Xm, panel.loc[tr, "actual_m"].to_numpy(float), w[tr])
            ct = _wridge(Xt, panel.loc[tr, "actual_t"].to_numpy(float), w[tr])
            Pm = panel.loc[tgt, mcols].to_numpy(float)
            Pt = panel.loc[tgt, tcols].to_numpy(float)
            mo[tgt] = cm[0] + Pm @ cm[1:]
            to[tgt] = ct[0] + Pt @ ct[1:]
        panel[f"m_restack_h{tag}"] = mo
        panel[f"t_restack_h{tag}"] = to
    return panel


FLIP_MIRROR_TOL = 3.0      # how close to the exact mirror counts as mirrored
FLIP_MIN_ABS = 5.0         # a pick'em cannot be mirrored
FLIP_MIN_GAP = 8.0         # and the stored line must be miles from the consensus


def flip_suspect(panel: pd.DataFrame) -> np.ndarray:
    """Lines that look like the **negative** of the model consensus.

    `harness.md` section 1(a): CBBD ships sign-flipped spreads and ~0.3 % of
    lined games still carry one after the vote repair - the single-provider
    seasons (2024, 2025, and the Draft Kings rows of 2026-2027) get **no**
    repair at all, because there is no second provider to outvote. A mirrored
    price is not a price: every model disagrees with it enormously and then
    "wins" the bet, which is how a data error turns into fake alpha.

    The screen uses only pregame information - the stored line and the eight
    models' medians - so it is something you could actually apply live, and it
    is a data-quality guard rather than a tuned parameter. Measured on the
    panel it flags 0.15 % of lined games overall but **56 % of the games where
    the ensemble disagrees with the line by more than 10 points**, and on those
    the line's own MAE is 18.0 against the model's 10.7.
    """
    line = panel["line_m"].to_numpy(float)
    cons = panel["cons_m"].to_numpy(float)
    return ((np.abs(line + cons) <= FLIP_MIRROR_TOL)
            & (np.abs(line) >= FLIP_MIN_ABS)
            & (np.abs(line - cons) >= FLIP_MIN_GAP)
            & np.isfinite(line) & np.isfinite(cons))


ORIENT_MIN_ABS = 2.0


def orient_suspect(panel: pd.DataFrame) -> np.ndarray:
    """Neutral-site games where the line and the models pick **opposite winners**.

    At a neutral site "nobody is the host and ESPN's home/away choice is
    arbitrary" (harness.md section 5), so a spread joined onto the wrong side of
    the pair is not detectable by the CBBD provider vote - and the panel shows
    exactly that fingerprint. The line/consensus opposite-winner rate is
    **3.18 % at neutral sites (241 of 7,574) against 0.57 % elsewhere (299 of
    52,321)**, and on the flagged neutral games the line's own MAE is **14.6**
    points where the model consensus manages 10.0. On the flagged *non-neutral*
    games - the control - the line's MAE is a normal **8.9** and the consensus is
    *worse* at 9.7, i.e. those are genuine disagreements that the market wins.

    The 5.6x excess is specific to the venue flag, which is the signature of an
    orientation error rather than of alpha. Flagged rows are 0.40 % of lined
    games but **45 % of the games where four models agree on a 6-point
    neutral-site disagreement**, and the pooled sweep's single best configuration
    is built mostly out of them (78.5 % win rate on the flagged half, 62.6 % on
    the rest).
    """
    line = panel["line_m"].to_numpy(float)
    cons = panel["cons_m"].to_numpy(float)
    neutral = panel["neutral"].to_numpy().astype(bool)
    return (neutral & (np.sign(line) != np.sign(cons))
            & (np.abs(line) >= ORIENT_MIN_ABS) & (np.abs(cons) >= ORIENT_MIN_ABS)
            & np.isfinite(line) & np.isfinite(cons))


def build_panel(cache: bool = True) -> pd.DataFrame:
    """One row per 2015-2027 game: market numbers, outcomes, every model's margin
    and total, plus the context columns the strategies and splits need."""
    g = pd.read_parquet(G.GAMES_PATH if hasattr(G, "GAMES_PATH") else G.EXP / "games.parquet")
    g = g[g["season"].between(min(SEASONS), max(SEASONS))].copy()
    p = pd.DataFrame({
        "game_id": g["game_id"].to_numpy(),
        "date": g["date"].to_numpy(),
        "season": g["season"].to_numpy(),
        "neutral": g["neutral"].to_numpy(),
        "conf_game": g["conf_game"].to_numpy(),
        "line_m": -g["spread_close"].to_numpy(float),
        "total_close": g["total_close"].to_numpy(float),
        "actual_m": (g["home_score"] - g["away_score"]).to_numpy(float),
        "actual_t": (g["home_score"] + g["away_score"]).to_numpy(float),
        "line_source": g["line_source"].to_numpy(),
    })
    src = p["line_source"].fillna("none")
    p["tier"] = np.where(src.isin(["sbro"]), "consensus_sbro",
                 np.where(src.str.startswith("cbbd:consensus"), "consensus_cbbd",
                 np.where(src == "none", "none", "single_book")))
    first = p.groupby("season")["date"].transform("min")
    p["days_in"] = (p["date"] - first).dt.days.astype(float)
    p["month"] = p["date"].dt.month
    for name in BASE_MODELS + ("ensemble",):
        f = G.EXP / f"preds_{name}.parquet"
        q = pd.read_parquet(f)[["game_id", "pred_home", "pred_away"]]
        q = q.drop_duplicates("game_id", keep="last").set_index("game_id")
        idx = p["game_id"].to_numpy()
        p[f"m_{name}"] = q["pred_home"].reindex(idx).to_numpy() - q["pred_away"].reindex(idx).to_numpy()
        p[f"t_{name}"] = q["pred_home"].reindex(idx).to_numpy() + q["pred_away"].reindex(idx).to_numpy()
    p = _add_restacks(p)
    p["cons_m"] = p[[f"m_{m}" for m in BASE_MODELS]].median(axis=1)
    p["flip_suspect"] = flip_suspect(p)
    p["orient_suspect"] = orient_suspect(p)
    p = p.sort_values(["date", "game_id"]).reset_index(drop=True)
    p["date_code"] = pd.factorize(p["date"])[0]
    if cache:
        p.to_parquet(PANEL, index=False)
    return p


def load_panel(rebuild: bool = False) -> pd.DataFrame:
    if rebuild or not PANEL.exists():
        return build_panel()
    return pd.read_parquet(PANEL)


# ---------------------------------------------------------------- strategies

def edge_matrix(panel: pd.DataFrame, book: str) -> pd.DataFrame:
    """Signed edge per source: model's number minus the market's.

    Spreads are on the home-margin scale (+ = the model likes the home side);
    totals are model total minus market total (+ = the model likes the over).
    """
    pre, mkt = ("m_", "line_m") if book == "spread" else ("t_", "total_close")
    out = {}
    for s in SOURCES:
        col = f"{pre}{s}"
        if col in panel.columns:
            out[s] = panel[col].to_numpy(float) - panel[mkt].to_numpy(float)
    return pd.DataFrame(out, index=panel.index)


def _sided(edge: np.ndarray, thr: float, playable: np.ndarray) -> np.ndarray:
    side = np.sign(edge)
    side = np.where(playable & np.isfinite(edge) & (np.abs(edge) >= thr), side, 0.0)
    return side.astype(np.int8)


SCREENS = {0: "none", 1: "mirror", 2: "mirror+neutral_orient"}


def _playable(panel: pd.DataFrame, book: str, screen: int) -> np.ndarray:
    """Games a strategy is allowed to bet. `screen` is a data-quality level:
    0 = take every stored line at face value, 1 = drop exact mirrors,
    2 = also drop the neutral-site orientation suspects. Level 2 is the default
    everywhere that matters; level 0 is kept only as the contamination
    diagnostic."""
    mkt = "line_m" if book == "spread" else "total_close"
    ok = panel[mkt].notna().to_numpy() & panel["actual_m"].notna().to_numpy()
    if screen >= 1:
        ok = ok & ~panel["flip_suspect"].to_numpy()
    if screen >= 2:
        ok = ok & ~panel["orient_suspect"].to_numpy()
    return ok


# Context filters, swept as a strategy dimension rather than discovered after
# the fact - that way the multiple-testing accounting and the walk-forward
# selection both cover them. `nov` is calendar November, which the bake-off
# identified as the market's thinnest information window; `neutral` is the
# nominal-neutral site, where six of eight models carry a residual home bias and
# the market does not; `nonconf` is everything before conference play.
FILTER_SOURCES = ("ensemble", "restack_h3", "stackratings", "bayes")


def _filters(panel: pd.DataFrame) -> dict[str, np.ndarray]:
    nb = np.ones(len(panel), bool)
    return {"": nb,
            "neutral": panel["neutral"].to_numpy().astype(bool),
            "nov": (panel["month"] == 11).to_numpy(),
            "nonconf": ~panel["conf_game"].to_numpy().astype(bool)}


def build_sides(panel: pd.DataFrame, book: str,
                screen: int = 2) -> tuple[list[dict], np.ndarray]:
    """Every candidate strategy for one book as a (n_games x n_configs) side matrix."""
    E = edge_matrix(panel, book)
    playable = _playable(panel, book, screen)
    filt = _filters(panel)
    cfgs: list[dict] = []
    cols: list[np.ndarray] = []

    for s in E.columns:
        e = E[s].to_numpy()
        for fname, fmask in filt.items():
            if fname and s not in FILTER_SOURCES:
                continue
            tag = f":{fname}" if fname else ""
            for thr in THRESHOLDS:
                cfgs.append({"config": f"{book}:single:{s}:x{thr}{tag}", "book": book,
                             "family": "single", "source": s, "k": 0,
                             "thr": float(thr), "filter": fname})
                cols.append(_sided(e, thr, playable & fmask))

    if book == "spread":
        for sub, members in SUBSETS.items():
            members = [m for m in members if m in E.columns]
            sub_e = E[members].to_numpy()
            n_ok = np.isfinite(sub_e).sum(axis=1)
            # unlined games make every member's edge NaN at once, so a plain mean
            # is the nanmean and `n_ok` is what actually gates the bet
            mean_e = sub_e.mean(axis=1)
            sgn = np.sign(mean_e)
            agree = (np.sign(sub_e) == sgn[:, None]).sum(axis=1)
            ks = range(max(2, (len(members) + 1) // 2), len(members) + 1)
            for k in ks:
                base = playable & (n_ok == len(members)) & (agree >= k)
                for fname, fmask in filt.items():
                    if fname and k != len(members):
                        continue          # filters only on the strictest k
                    tag = f":{fname}" if fname else ""
                    ok = base & fmask
                    for thr in CONS_THRESHOLDS:
                        cfgs.append({"config": f"spread:cons:{sub}:k{k}:x{thr}{tag}",
                                     "book": book, "family": "consensus",
                                     "source": sub, "k": k, "thr": float(thr),
                                     "filter": fname})
                        cols.append(_sided(np.where(ok, mean_e, np.nan), thr, ok))
    return cfgs, np.column_stack(cols) if cols else np.zeros((len(panel), 0), np.int8)


# ------------------------------------------------- residual learner (family d)

RL_FEATS_NUM = ["mean_edge", "abs_mean_edge", "sd_edge", "n_agree", "line_abs",
                "line_signed", "total_lvl", "days_in"]


def _rl_design(panel: pd.DataFrame) -> pd.DataFrame:
    E = edge_matrix(panel, "spread")[list(BASE_MODELS)]
    X = pd.DataFrame(index=panel.index)
    for m in BASE_MODELS:
        X[f"e_{m}"] = E[m]
    arr = E.to_numpy()
    X["mean_edge"] = arr.mean(axis=1)
    X["abs_mean_edge"] = np.abs(arr.mean(axis=1))
    X["sd_edge"] = arr.std(axis=1)
    X["n_agree"] = (np.sign(arr) == np.sign(arr.mean(axis=1))[:, None]).sum(axis=1)
    X["line_signed"] = panel["line_m"]
    X["line_abs"] = panel["line_m"].abs()
    X["total_lvl"] = panel["total_close"].fillna(panel["total_close"].mean())
    X["days_in"] = panel["days_in"]
    X["neutral"] = panel["neutral"].astype(float)
    X["conf_game"] = panel["conf_game"].astype(float)
    for t in ("consensus_sbro", "consensus_cbbd", "single_book"):
        X[f"tier_{t}"] = (panel["tier"] == t).astype(float)
    return X


def fit_residual_learners(panel: pd.DataFrame) -> pd.DataFrame:
    """Walk-forward P(home covers) from the disagreement pattern.

    Fit on every lined, non-push game of seasons < S with exponential season
    decay weights; predict season S. Two learners: a standardised logistic
    regression (all five half-lives) and a histogram gradient-boosted tree
    (half-lives 2, 5, flat). Season index is deliberately **not** a feature -
    recency enters only through the sample weights, so the model is never asked
    to extrapolate a trend off the end of its training range.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = _rl_design(panel)
    cover = (panel["actual_m"] - panel["line_m"]).to_numpy(float)
    y = (cover > 0).astype(int)
    # Mirrored and mis-oriented lines are excluded from the FIT as well as from
    # betting: left in, they teach the learner that a huge disagreement is a
    # free win, which is the artefact rather than the signal.
    usable = (panel["line_m"].notna() & panel["actual_m"].notna()
              & X.notna().all(axis=1)
              & ~panel["flip_suspect"] & ~panel["orient_suspect"]).to_numpy() \
        & (cover != 0)
    seas = panel["season"].to_numpy()
    Xa = X.to_numpy(float)
    specs = ([("logit", hl, tag) for hl, tag in
              zip(HALFLIVES, ("1", "2", "3", "5", "inf"))]
             + [("gbdt", hl, tag) for hl, tag in
                zip((2.0, 5.0, np.inf), ("2", "5", "inf"))])
    out = pd.DataFrame(index=panel.index)
    for kind, hl, tag in specs:
        col = np.full(len(panel), np.nan)
        for S in SEASONS:
            tgt = (seas == S)
            w = decay_weights(seas, S, hl) * usable
            if (w > 0).sum() < 4000 or len(np.unique(seas[w > 0])) < 2:
                continue
            tr = w > 0
            if kind == "logit":
                mdl = make_pipeline(StandardScaler(),
                                    LogisticRegression(C=0.1, max_iter=2000))
            else:
                mdl = HistGradientBoostingClassifier(
                    max_depth=3, max_iter=200, learning_rate=0.05,
                    min_samples_leaf=200, l2_regularization=1.0,
                    random_state=RNG_SEED)
            try:
                if kind == "logit":
                    mdl.fit(Xa[tr], y[tr],
                            logisticregression__sample_weight=w[tr])
                else:
                    mdl.fit(Xa[tr], y[tr], sample_weight=w[tr])
            except Exception:                                   # pragma: no cover
                continue
            pred_rows = tgt & X.notna().all(axis=1).to_numpy()
            if pred_rows.any():
                col[pred_rows] = mdl.predict_proba(Xa[pred_rows])[:, 1]
        out[f"rl_{kind}_h{tag}"] = col
    return out


def rl_sides(panel: pd.DataFrame, rl: pd.DataFrame,
             screen: int = 2) -> tuple[list[dict], np.ndarray]:
    playable = _playable(panel, "spread", screen)
    cfgs, cols = [], []
    for c in rl.columns:
        p = rl[c].to_numpy(float)
        for thr in RL_THRESHOLDS:
            side = np.where(np.isfinite(p) & playable & (p >= thr), 1.0,
                     np.where(np.isfinite(p) & playable & (p <= 1 - thr), -1.0, 0.0))
            cfgs.append({"config": f"spread:rl:{c}:p{thr}", "book": "spread",
                         "family": "rl", "source": c, "k": 0, "thr": float(thr),
                         "filter": ""})
            cols.append(side.astype(np.int8))
    return cfgs, np.column_stack(cols) if cols else np.zeros((len(panel), 0), np.int8)


# ---------------------------------------------------------------- tallies

def cover_signs(panel: pd.DataFrame) -> dict[str, np.ndarray]:
    """sign(actual - market) per book, as int8. NaN markets become 0 (= push),
    which is harmless because an unplayable game never carries a side."""
    out = {}
    for book, a, m in (("spread", "actual_m", "line_m"),
                       ("total", "actual_t", "total_close")):
        d = (panel[a] - panel[m]).to_numpy(float)
        out[book] = np.where(np.isfinite(d), np.sign(d), 0.0).astype(np.int8)
    return out


def all_strategies(panel: pd.DataFrame, rl: pd.DataFrame | None = None,
                   screen: int = 2):
    """(config records, side matrix, cover-sign matrix) for both books.

    `cover` is stored as the **sign** of (actual - market) rather than the raw
    number: grading only ever needs the sign, and an int8 matrix keeps the
    ~1,000-config sweep inside a couple of hundred megabytes.
    """
    sc = cover_signs(panel)
    cfgs, mats, covers = [], [], []
    for book in ("spread", "total"):
        c, S = build_sides(panel, book, screen)
        cfgs += c
        mats.append(S)
        covers.append(np.repeat(sc[book][:, None], len(c), axis=1))
    if rl is not None and len(rl.columns):
        c, S = rl_sides(panel, rl, screen)
        cfgs += c
        mats.append(S)
        covers.append(np.repeat(sc["spread"][:, None], len(c), axis=1))
    return pd.DataFrame(cfgs), np.column_stack(mats), np.column_stack(covers)


def tally(side: np.ndarray, cover: np.ndarray, group: np.ndarray,
          n_groups: int) -> dict[str, np.ndarray]:
    """Per-group (season, date, ...) wins / losses / pushes for every config.

    `side`, `cover` are (n_games x n_configs); returns (n_groups x n_configs)
    integer matrices. This is the only expensive step and everything downstream
    - weighted selection scores, era tables, the cluster bootstrap - is a cheap
    matrix product on its output.
    """
    bet = side != 0
    sc = np.sign(cover)
    dec = bet & (sc != 0)
    win = dec & (side == sc)
    push = bet & (sc == 0)
    out = {}
    for name, mat in (("wins", win), ("losses", dec & ~win), ("pushes", push)):
        acc = np.zeros((n_groups, side.shape[1]))
        np.add.at(acc, group, mat.astype(np.float64))
        out[name] = acc
    return out


def metrics_from_tally(wins: np.ndarray, losses: np.ndarray,
                       pushes: np.ndarray) -> pd.DataFrame:
    dec = wins + losses
    bets = dec + pushes
    profit = wins * WIN_PROFIT - losses
    with np.errstate(invalid="ignore", divide="ignore"):
        wp = np.where(dec > 0, wins / np.maximum(dec, 1), np.nan)
        roi = np.where(bets > 0, profit / np.maximum(bets, 1), np.nan)
    lo, hi = np.full(len(wins), np.nan), np.full(len(wins), np.nan)
    for i in range(len(wins)):
        if dec[i] > 0:
            lo[i], hi[i] = clopper_pearson(int(round(wins[i])), int(round(dec[i])))
    return pd.DataFrame({"bets": bets, "wins": wins, "losses": losses,
                         "pushes": pushes, "win_pct": wp, "ci_lo": lo, "ci_hi": hi,
                         "profit": profit, "roi": roi})


# ---------------------------------------------------------------- sweep

def _segment_masks(panel: pd.DataFrame) -> dict[str, np.ndarray]:
    seg = {"pooled": np.ones(len(panel), bool)}
    for name, rng in ERAS.items():
        seg[f"era:{name}"] = panel["season"].isin(list(rng)).to_numpy()
    for t in ("consensus_sbro", "consensus_cbbd", "single_book"):
        seg[f"tier:{t}"] = (panel["tier"] == t).to_numpy()
    seg["live:single_book"] = ((panel["tier"] == "single_book")
                               & panel["season"].between(2024, 2027)).to_numpy()
    return seg


def run_sweep(panel: pd.DataFrame, rl: pd.DataFrame | None,
              reps: int = BOOT_REPS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The exploratory, in-sample sweep, run twice: with the mirrored-line screen
    on (the real strategy space) and off (the contamination diagnostic)."""
    dcode = panel["date_code"].to_numpy()
    n_dates = int(dcode.max() + 1)
    segs = _segment_masks(panel)
    sweeps, reality = [], []

    for screen in (2, 1, 0):
        cfg, side, cover = all_strategies(panel, rl, screen)
        for seg_name, mask in segs.items():
            t = tally(side[mask], cover[mask], dcode[mask], n_dates)
            tot = {k: v.sum(axis=0) for k, v in t.items()}
            m = metrics_from_tally(tot["wins"], tot["losses"], tot["pushes"])
            m.insert(0, "segment", seg_name)
            m.insert(0, "screen", screen)
            m = pd.concat([cfg.reset_index(drop=True), m], axis=1)
            if seg_name == "pooled":
                win = (side != 0) & (cover == side)
                loss = (side != 0) & (cover != side) & (cover != 0)
                unit = np.where(win, WIN_PROFIT, 0.0) - np.where(loss, 1.0, 0.0)
                by_date = np.zeros((n_dates, side.shape[1]))
                np.add.at(by_date, dcode, unit)
                cum = np.cumsum(by_date, axis=0)
                m["max_dd"] = (np.maximum.accumulate(cum, axis=0) - cum).max(axis=0)
                m["boot_lo"], m["boot_hi"] = _cluster_ci(t["wins"], t["losses"],
                                                         max(reps // 4, 50))
            sweeps.append(m)
        for seg_name in ("pooled", "era:2024-2027", "tier:consensus_sbro",
                         "live:single_book"):
            mask = segs[seg_name]
            t = tally(side[mask], cover[mask], dcode[mask], n_dates)
            for book in ("spread", "total"):
                sel = (cfg["book"] == book).to_numpy()
                reality.append({"screen": screen,
                                **_reality_check(t["wins"][:, sel], t["losses"][:, sel],
                                                 cfg.loc[sel, "config"].to_numpy(),
                                                 seg_name, book, reps)})
    return pd.concat(sweeps, ignore_index=True), pd.DataFrame(reality)


def _cluster_ci(dw: np.ndarray, dl: np.ndarray, reps: int,
                alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Percentile CI for each config's win rate, resampling **dates**."""
    rng = np.random.default_rng(RNG_SEED)
    nd = dw.shape[0]
    lo = np.full(dw.shape[1], np.nan)
    hi = np.full(dw.shape[1], np.nan)
    draws = np.empty((reps, dw.shape[1]))
    for r in range(reps):
        cnt = np.bincount(rng.integers(0, nd, nd), minlength=nd).astype(float)
        w = cnt @ dw
        l = cnt @ dl
        with np.errstate(invalid="ignore", divide="ignore"):
            draws[r] = np.where(w + l > 0, w / np.maximum(w + l, 1), np.nan)
    ok = np.isfinite(draws).sum(axis=0) > reps * 0.5
    lo[ok] = np.nanpercentile(draws[:, ok], 100 * alpha / 2, axis=0)
    hi[ok] = np.nanpercentile(draws[:, ok], 100 * (1 - alpha / 2), axis=0)
    return lo, hi


def _reality_check(dw: np.ndarray, dl: np.ndarray, names: np.ndarray,
                   segment: str, book: str, reps: int) -> dict:
    """White's reality check / Hansen SPA, date-clustered.

    Statistic per config: `win% - 52.381 %`. Resample dates with replacement,
    recompute the whole sweep, centre each config on its observed statistic and
    take the maximum across configs. The resulting distribution is what the
    *best of this many configs* looks like when nothing works. `p_rc` is the
    share of resamples whose centred maximum exceeds the observed maximum.
    """
    rng = np.random.default_rng(RNG_SEED + 7)
    nd = dw.shape[0]
    W, L = dw.sum(axis=0), dl.sum(axis=0)
    eligible = (W + L) >= 200
    if eligible.sum() == 0:
        return {"segment": segment, "book": book, "n_configs": 0}
    obs = np.where(eligible, W / np.maximum(W + L, 1) - BREAKEVEN, -np.inf)
    best_i = int(np.argmax(obs))
    V = float(obs[best_i])
    maxes = np.empty(reps)
    for r in range(reps):
        cnt = np.bincount(rng.integers(0, nd, nd), minlength=nd).astype(float)
        w = cnt @ dw
        l = cnt @ dl
        n = w + l
        with np.errstate(invalid="ignore", divide="ignore"):
            stat = np.where(eligible & (n > 0), w / np.maximum(n, 1) - BREAKEVEN, np.nan)
        maxes[r] = np.nanmax(np.where(eligible, stat - obs, np.nan))
    # how many configs clear p<0.05 one-sided vs break-even by a naive test
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(eligible, (W / np.maximum(W + L, 1) - BREAKEVEN) /
                     np.sqrt(BREAKEVEN * (1 - BREAKEVEN) / np.maximum(W + L, 1)), np.nan)
    n_cfg = int(eligible.sum())
    crit = float(np.percentile(maxes, 95))
    return {"segment": segment, "book": book, "n_configs": n_cfg,
            "best_config": str(names[best_i]),
            "best_win_pct": float(W[best_i] / max(W[best_i] + L[best_i], 1)),
            "best_bets": float(W[best_i] + L[best_i]),
            "best_excess": V,
            "n_naive_p05": int(np.nansum(z > 1.645)),
            "expected_naive_p05_by_chance": round(0.05 * n_cfg, 1),
            "bonferroni_z": float(stats.norm.ppf(1 - 0.05 / max(n_cfg, 1))),
            "best_z": float(z[best_i]),
            "rc_p_value": float(np.mean(maxes >= V)),
            "rc_crit_95": crit,
            "rc_crit_win_pct": crit + BREAKEVEN,
            "rc_survives": bool(V > crit)}


# ---------------------------------------------------------------- walk-forward

FAMILIES = {
    "single_spread": lambda c: (c["book"] == "spread") & (c["family"] == "single"),
    "consensus_spread": lambda c: (c["book"] == "spread") & (c["family"] == "consensus"),
    "residual_learner": lambda c: c["family"] == "rl",
    "any_spread": lambda c: c["book"] == "spread",
    "totals": lambda c: c["book"] == "total",
    "any": lambda c: c["config"].notna(),
}


def walk_forward(panel: pd.DataFrame, rl: pd.DataFrame | None,
                 first_eval: int = 2018, screen: int = 2
                 ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The honest path. For each family and half-life, re-select every season.

    At evaluation season S the score of a config is its `shrunk` win rate on
    seasons < S under `decay_weights(.., S, halflife)`; configs with fewer than
    `MIN_SEL_BETS` weighted decided bets are not selectable. The winner is then
    graded on S alone, which it has never been scored on.

    Returns (per-season path, meta-selected path, per-bet ledger). The ledger is
    what makes the honest path re-gradeable: it carries every individual bet so
    the path can be bootstrapped by date and split by era and line source.
    """
    cfg, side, cover = all_strategies(panel, rl, screen)
    seas = panel["season"].to_numpy()
    scode, suniq = pd.factorize(pd.Series(seas), sort=True)
    t = tally(side, cover, scode, len(suniq))
    SW, SL, SP = t["wins"], t["losses"], t["pushes"]
    dcode = panel["date_code"].to_numpy()
    n_dates = int(dcode.max() + 1)

    rows, ledger = [], []
    for fam, pred in FAMILIES.items():
        sel = pred(cfg).to_numpy()
        names = cfg.loc[sel, "config"].to_numpy()
        w_, l_, p_ = SW[:, sel], SL[:, sel], SP[:, sel]
        for hl, tag in zip(HALFLIVES, ("1", "2", "3", "5", "inf")):
            for S in suniq:
                if S < first_eval:
                    continue
                wts = decay_weights(suniq, S, hl)
                ww, wl = wts @ w_, wts @ l_
                eligible = (ww + wl) >= MIN_SEL_BETS
                if not eligible.any():
                    continue
                score = np.where(eligible, shrunk(ww, wl), -np.inf)
                j = int(np.argmax(score))
                col = np.where(sel)[0][j]
                in_season = seas == S
                g = grade(side[in_season, col], cover[in_season, col],
                          dcode[in_season], n_dates)
                rows.append({"family": fam, "halflife": tag, "season": int(S),
                             "config": str(names[j]),
                             "train_score": float(score[j]),
                             "train_wbets": float(ww[j] + wl[j]),
                             **{k: g[k] for k in ("bets", "wins", "losses", "pushes",
                                                  "win_pct", "profit", "roi", "max_dd")}})
                bet = in_season & (side[:, col] != 0)
                if bet.any():
                    ledger.append(pd.DataFrame({
                        "family": fam, "halflife": tag, "season": int(S),
                        "config": str(names[j]),
                        "game_id": panel["game_id"].to_numpy()[bet],
                        "date_code": dcode[bet],
                        "side": side[bet, col],
                        "cover": cover[bet, col]}))
    wf = pd.DataFrame(rows)
    led = (pd.concat(ledger, ignore_index=True) if ledger
           else pd.DataFrame(columns=["family", "halflife", "season", "config",
                                      "game_id", "date_code", "side", "cover"]))

    # meta-selection of the half-life, itself walk-forward over the honest paths
    meta = []
    for fam in FAMILIES:
        sub = wf[wf["family"] == fam]
        if sub.empty:
            continue
        seasons = sorted(sub["season"].unique())
        for S in seasons:
            hist = sub[sub["season"] < S]
            if hist["season"].nunique() < 2:
                continue
            sc = (hist.groupby("halflife")
                      .apply(lambda d: shrunk(d["wins"].sum(), d["losses"].sum()),
                             include_groups=False))
            hl = sc.idxmax()
            row = sub[(sub["season"] == S) & (sub["halflife"] == hl)]
            if row.empty:
                continue
            r = row.iloc[0]
            meta.append({"family": fam, "season": int(S), "halflife": hl,
                         "config": r["config"], "bets": r["bets"], "wins": r["wins"],
                         "losses": r["losses"], "pushes": r["pushes"],
                         "win_pct": r["win_pct"], "profit": r["profit"],
                         "roi": r["roi"]})
    return wf, pd.DataFrame(meta), led


def ledger_metrics(led: pd.DataFrame) -> dict:
    """Grade a slice of the bet ledger, with a date-clustered bootstrap CI."""
    if led.empty:
        return {"bets": 0}
    side = led["side"].to_numpy()
    cov = led["cover"].to_numpy()
    dec = cov != 0
    win = dec & (side == cov)
    w, l = int(win.sum()), int((dec & ~win).sum())
    lo, hi = clopper_pearson(w, w + l)
    codes, inv = np.unique(led["date_code"].to_numpy(), return_inverse=True)
    dw = np.bincount(inv, weights=win.astype(float), minlength=len(codes))
    dl = np.bincount(inv, weights=(dec & ~win).astype(float), minlength=len(codes))
    rng = np.random.default_rng(RNG_SEED + 3)
    draws = np.empty(BOOT_REPS)
    for r in range(BOOT_REPS):
        cnt = np.bincount(rng.integers(0, len(codes), len(codes)),
                          minlength=len(codes)).astype(float)
        bw, bl = cnt @ dw, cnt @ dl
        draws[r] = bw / max(bw + bl, 1e-9)
    profit = w * WIN_PROFIT - l
    return {"bets": int(len(led)), "wins": w, "losses": l,
            "pushes": int((~dec).sum()),
            "win_pct": w / max(w + l, 1), "ci_lo": lo, "ci_hi": hi,
            "clu_lo": float(np.percentile(draws, 2.5)),
            "clu_hi": float(np.percentile(draws, 97.5)),
            "p_cluster_gt_breakeven": float(np.mean(draws > BREAKEVEN)),
            "profit": profit, "roi": profit / max(len(led), 1),
            "max_dd": max_drawdown(np.bincount(
                inv, weights=np.where(win, WIN_PROFIT, 0.0)
                             - np.where(dec & ~win, 1.0, 0.0),
                minlength=len(codes)))}


def path_summary(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Pool an honest path: totals plus the exact CI and a recency-weighted win%."""
    out = []
    for key, d in df.groupby(by, dropna=False):
        w, l, p = d["wins"].sum(), d["losses"].sum(), d["pushes"].sum()
        lo, hi = clopper_pearson(int(w), int(w + l))
        # recency-weighted win% (half-life 3 seasons, anchored on the last season)
        wt = decay_weights(d["season"].to_numpy(), int(d["season"].max()) + 1, 3.0)
        rw = float((wt @ d["wins"].to_numpy()) /
                   max(wt @ (d["wins"] + d["losses"]).to_numpy(), 1e-9))
        rec = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        rec.update({"seasons": int(d["season"].nunique()), "bets": int(w + l + p),
                    "wins": int(w), "losses": int(l), "pushes": int(p),
                    "win_pct": float(w / max(w + l, 1)), "ci_lo": lo, "ci_hi": hi,
                    "recency_win_pct": rw,
                    "profit": float(d["profit"].sum()),
                    "roi": float(d["profit"].sum() / max(w + l + p, 1))})
        out.append(rec)
    return pd.DataFrame(out).sort_values("recency_win_pct", ascending=False)


# ---------------------------------------------------------------- context

def honest_strata(panel: pd.DataFrame, led: pd.DataFrame,
                  by: list[str] | None = None) -> pd.DataFrame:
    """The honest path, bootstrapped by date and cut by era and line source.

    Takes the half-life that the meta-selection would have landed on for each
    family (the one with the best honest record on earlier seasons) and grades
    only the bets that half-life's path actually placed.
    """
    by = list(by or ["family", "halflife"])
    if led.empty:
        return pd.DataFrame()
    keys = panel.set_index("game_id")[["season", "tier", "line_m", "month"]]
    L = led.join(keys, on="game_id", rsuffix="_g")
    rows = []
    for key, d in L.groupby(by):
        head = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        cuts = {"all": d}
        for name, rng in ERAS.items():
            cuts[f"era:{name}"] = d[d["season"].isin(list(rng))]
        for t in d["tier"].dropna().unique():
            cuts[f"tier:{t}"] = d[d["tier"] == t]
        for name, cut in cuts.items():
            if len(cut) < 25:
                continue
            rows.append({**head, "stratum": name, **ledger_metrics(cut)})
    return pd.DataFrame(rows)


def meta_ledger(meta: pd.DataFrame, led: pd.DataFrame) -> pd.DataFrame:
    """The bets of the fully-honest path - half-life chosen walk-forward too."""
    keys = meta[["family", "season", "halflife"]].drop_duplicates()
    return led.merge(keys, on=["family", "season", "halflife"], how="inner")


def context_tables(panel: pd.DataFrame, rl: pd.DataFrame | None,
                   configs: list[str], screen: int = 2) -> pd.DataFrame:
    """Where the (non-)edge lives: month, favourite/dog, side, edge size, total."""
    cfg, side, cover = all_strategies(panel, rl, screen)
    dcode = panel["date_code"].to_numpy()
    nd = int(dcode.max() + 1)
    splits: dict[str, np.ndarray] = {}
    mon = panel["month"].to_numpy()
    for lbl, mm in (("Nov", [11]), ("Dec", [12]), ("Jan", [1]), ("Feb", [2]),
                    ("Mar+", [3, 4])):
        splits[f"month:{lbl}"] = np.isin(mon, mm)
    lm = panel["line_m"].to_numpy()
    splits["home_fav"] = lm > 0
    splits["home_dog"] = lm < 0
    splits["line|<=4"] = np.abs(lm) <= 4
    splits["line|4-10"] = (np.abs(lm) > 4) & (np.abs(lm) <= 10)
    splits["line|>10"] = np.abs(lm) > 10
    tc = panel["total_close"].to_numpy()
    med = np.nanmedian(tc)
    splits["total<=med"] = tc <= med
    splits["total>med"] = tc > med
    splits["neutral"] = panel["neutral"].to_numpy().astype(bool)
    splits["conf_game"] = panel["conf_game"].to_numpy().astype(bool)
    splits["nonconf"] = ~panel["conf_game"].to_numpy().astype(bool)

    rows = []
    for name in configs:
        hit = np.where(cfg["config"].to_numpy() == name)[0]
        if not len(hit):
            continue
        col = int(hit[0])
        s, c = side[:, col], cover[:, col]
        for lbl, mask in list(splits.items()) + [("all", np.ones(len(panel), bool))]:
            g = grade(np.where(mask, s, 0), c, dcode, nd)
            rows.append({"config": name, "split": lbl, **g})
        # side of the bet
        for lbl, mask in (("bet_home/over", s > 0), ("bet_away/under", s < 0)):
            g = grade(np.where(mask, s, 0), c, dcode, nd)
            rows.append({"config": name, "split": lbl, **g})
    return pd.DataFrame(rows)


def flip_table(panel: pd.DataFrame, source: str = "ensemble") -> pd.DataFrame:
    """|edge| bucket x era: how often the line is a mirror, and what that does.

    The decisive column is `line_mae` against `model_mae`. Where the line's own
    error explodes to 18 points while the model's stays at 11, the "line" is not
    a price and the win rate on it is an artefact.
    """
    d = panel[panel["line_m"].notna()].copy()
    d["edge"] = d[f"m_{source}"] - d["line_m"]
    d["ae"] = d["edge"].abs()
    d["cover"] = d["actual_m"] - d["line_m"]
    d["bucket"] = pd.cut(d["ae"], [0, 2, 4, 6, 8, 10, 1000],
                         labels=["0-2", "2-4", "4-6", "6-8", "8-10", "10+"])
    rows = []
    for seg, rng in [("pooled", range(2015, 2028))] + list(ERAS.items()):
        s = d[d["season"].isin(list(rng))]
        for b, x in s.groupby("bucket", observed=True):
            dec = x["cover"] != 0
            scr = ~x["flip_suspect"] & ~x["orient_suspect"]
            win = (np.sign(x.loc[dec, "cover"]) == np.sign(x.loc[dec, "edge"])).mean()
            rows.append({"segment": seg, "bucket": str(b), "n": len(x),
                         "win_pct": float(win),
                         "flip_pct": 100.0 * float(x["flip_suspect"].mean()),
                         "line_mae": float(x["cover"].abs().mean()),
                         "model_mae": float((x["actual_m"] - x[f"m_{source}"]).abs().mean()),
                         "orient_pct": 100.0 * float(x["orient_suspect"].mean()),
                         "win_pct_screened": float(
                             (np.sign(x.loc[dec & scr, "cover"]) ==
                              np.sign(x.loc[dec & scr, "edge"])).mean())})
    return pd.DataFrame(rows)


def incremental_by_era(panel: pd.DataFrame) -> pd.DataFrame:
    """`actual ~ 1 + line + model` per era - the cleanest "is there information"."""
    rows = []
    for s in SOURCES:
        col = f"m_{s}"
        if col not in panel.columns:
            continue
        for seg, rng in [("pooled", range(2015, 2028))] + list(ERAS.items()):
            d = panel[panel["season"].isin(list(rng))]
            d = d[d["line_m"].notna() & d[col].notna()]
            if len(d) < 500:
                continue
            r = M.incremental(d["line_m"].to_numpy(float), d[col].to_numpy(float),
                              d["actual_m"].to_numpy(float))
            rows.append({"source": s, "segment": seg, "n": len(d), **r})
    return pd.DataFrame(rows)


def no_vig_check(panel: pd.DataFrame, rl: pd.DataFrame | None,
                 configs: list[str], screen: int = 2) -> pd.DataFrame:
    """On each strategy's own bet subset, is the model actually more accurate
    than the line? If not, the "edge" is disagreement selection, not skill."""
    cfg, side, _ = all_strategies(panel, rl, screen)
    rows = []
    for name in configs:
        hit = np.where(cfg["config"].to_numpy() == name)[0]
        if not len(hit):
            continue
        rec = cfg.iloc[int(hit[0])]
        src = rec["source"]
        pre = "m_" if rec["book"] == "spread" else "t_"
        mkt = "line_m" if rec["book"] == "spread" else "total_close"
        act = "actual_m" if rec["book"] == "spread" else "actual_t"
        col = f"{pre}{src}"
        if col not in panel.columns:              # consensus / rl: use the mean of the 8
            members = SUBSETS.get(src, BASE_MODELS)
            mod = panel[[f"{pre}{m}" for m in members]].mean(axis=1).to_numpy(float)
        else:
            mod = panel[col].to_numpy(float)
        m = (side[:, int(hit[0])] != 0) & np.isfinite(mod)
        if m.sum() < 50:
            continue
        a = panel.loc[m, act].to_numpy(float)
        line = panel.loc[m, mkt].to_numpy(float)
        rows.append({"config": name, "n": int(m.sum()),
                     "model_mae": float(np.mean(np.abs(a - mod[m]))),
                     "line_mae": float(np.mean(np.abs(a - line))),
                     "model_minus_line": float(np.mean(np.abs(a - mod[m]))
                                                - np.mean(np.abs(a - line)))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- CLI

def _rl_path() -> Path:
    return G.EXP / "edges_rl.parquet"


def load_rl(panel: pd.DataFrame, rebuild: bool = False) -> pd.DataFrame:
    p = _rl_path()
    if p.exists() and not rebuild:
        rl = pd.read_parquet(p)
        if len(rl) == len(panel):
            return rl
    rl = fit_residual_learners(panel)
    rl.to_parquet(p, index=False)
    return rl


def _print(df: pd.DataFrame, n: int = 20, cols: list[str] | None = None) -> None:
    d = df if cols is None else df[cols]
    print(d.head(n).to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["panel", "sweep", "select", "report"])
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--reps", type=int, default=BOOT_REPS)
    a = ap.parse_args(argv)

    if a.cmd == "panel":
        p = build_panel()
        print(f"panel {len(p):,} games -> {PANEL}")
        print(p.groupby("season")[["line_m", "total_close"]].count().to_string())
        return

    panel = load_panel(a.rebuild)
    rl = load_rl(panel, a.rebuild)

    if a.cmd == "sweep":
        sweep, reality = run_sweep(panel, rl, a.reps)
        sweep.to_parquet(SWEEP, index=False)
        reality.to_parquet(REALITY, index=False)
        for scr in (2, 1, 0):
            pooled = sweep[(sweep.segment == "pooled") & (sweep.bets >= 300)
                           & (sweep.screen == scr)]
            print(f"\n== IN-SAMPLE (exploratory) top spread configs, pooled, "
                  f"screen {scr} ({SCREENS[scr]}) ==")
            _print(pooled[pooled.book == "spread"]
                   .sort_values("win_pct", ascending=False), 12,
                   ["config", "bets", "wins", "losses", "pushes", "win_pct",
                    "ci_lo", "ci_hi", "boot_lo", "boot_hi", "roi", "max_dd"])
        pooled = sweep[(sweep.segment == "pooled") & (sweep.bets >= 300)
                       & (sweep.screen == 2)]
        print("\n== IN-SAMPLE top totals configs, pooled (screen 2) ==")
        _print(pooled[pooled.book == "total"].sort_values("win_pct", ascending=False),
               8, ["config", "bets", "win_pct", "ci_lo", "ci_hi", "roi"])
        live = sweep[(sweep.segment == "era:2024-2027") & (sweep.bets >= 200)
                     & (sweep.screen == 2) & (sweep.book == "spread")]
        print("\n== IN-SAMPLE top spread configs, live era 2024-2027 (screen 2) ==")
        _print(live.sort_values("win_pct", ascending=False), 12,
               ["config", "bets", "wins", "losses", "win_pct", "ci_lo", "ci_hi", "roi"])
        print("\n== REALITY CHECK ==")
        _print(reality, 20)
        return

    if a.cmd == "select":
        wf, meta, led = walk_forward(panel, rl)
        wf.to_parquet(WALKFWD, index=False)
        meta.to_parquet(SELECTED, index=False)
        led.to_parquet(LEDGER, index=False)
        print("\n== honest walk-forward path, by family x half-life ==")
        _print(path_summary(wf, ["family", "halflife"]), 40)
        print("\n== honest path with the half-life ALSO chosen walk-forward ==")
        _print(path_summary(meta, ["family"]), 20)
        print("\n== live era only (2024-2027) ==")
        _print(path_summary(meta[meta.season >= 2024], ["family"]), 20)
        print("\n== date-clustered bootstrap, fully honest path ==")
        _print(honest_strata(panel, meta_ledger(meta, led), by=["family"]), 60)
        print("\n== date-clustered bootstrap, fixed half-life paths ==")
        _print(honest_strata(panel, led), 80)
        return

    if a.cmd == "report":
        if not SWEEP.exists() or not SELECTED.exists():
            raise SystemExit("run `sweep` and `select` first")
        sweep = pd.read_parquet(SWEEP)
        wf = pd.read_parquet(WALKFWD)
        meta = pd.read_parquet(SELECTED)
        reality = pd.read_parquet(REALITY)
        led = pd.read_parquet(LEDGER)
        picks = sorted(set(meta["config"]) | set(
            sweep[(sweep.segment == "pooled") & (sweep.bets >= 500)
                  & (sweep.screen == 2)]
            .sort_values("win_pct", ascending=False)["config"].head(6)))
        ctx = context_tables(panel, rl, picks)
        ctx.to_parquet(CONTEXT, index=False)
        inc = incremental_by_era(panel)
        nv = no_vig_check(panel, rl, picks)
        strata = honest_strata(panel, led)
        mstrata = honest_strata(panel, meta_ledger(meta, led), by=["family"])
        print("\n== mirrored-line diagnostic ==")
        _print(flip_table(panel), 20)
        print("\n== incremental regression, actual ~ 1 + line + model ==")
        _print(inc.sort_values(["segment", "reg_model"], ascending=[True, False]), 60)
        print("\n== no-vig honesty check on the bet subsets ==")
        _print(nv, 30)
        print("\n== FULLY HONEST path (half-life also walk-forward), "
              "date-clustered, by era and line source ==")
        _print(mstrata, 60)
        print("\n== honest path at a fixed half-life, date-clustered ==")
        _print(strata, 80)
        print("\n== context splits ==")
        _print(ctx, 300, ["config", "split", "bets", "win_pct", "ci_lo", "ci_hi", "roi"])
        print("\n== reality check ==")
        _print(reality, 20)
        summary = {
            "break_even": BREAKEVEN,
            "honest_by_family": json.loads(
                path_summary(meta, ["family"]).to_json(orient="records")),
            "honest_live_era": json.loads(
                path_summary(meta[meta.season >= 2024], ["family"]).to_json(orient="records")),
            "honest_strata": json.loads(strata.to_json(orient="records")),
            "fully_honest_strata": json.loads(mstrata.to_json(orient="records")),
            "in_sample_best": json.loads(reality.to_json(orient="records")),
            "no_vig": json.loads(nv.to_json(orient="records")),
        }
        SUMMARY.write_text(json.dumps(summary, indent=2))
        print(f"\nwrote {SUMMARY}")


if __name__ == "__main__":
    main()
