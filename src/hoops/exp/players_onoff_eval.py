"""The measurement half of the on-off lane — every number in the report.

    cd src && python3 -m hoops.exp.players_onoff eval

Writes `data/mbb/exp/onoff_eval.json`. Four questions:

1. **blind vs foresight** — pooled / live-era / affected-games MAE, and the
   incremental regression against the closing line in both modes, plus the
   ablation ladder (baseline → role prior → player-specific).
2. **the central question** — out of sample, do player-specific impact estimates
   predict absence-game residuals better than `k × min_share`? A nested horse
   race on the as-of predictions, plus affected-games MAE, plus direction
   agreement, plus the empirical-Bayes variance components with a permutation
   null for "player identity carries no signal".
3. **ATS** — star-out fading against the 53.5 % flat-fade benchmark of
   `foresight-infra.md` §4.4, graded to `edges.md` honesty standards
   (-110 break-even 52.381 %, date-clustered bootstrap, no config search).
4. **reconciliation and face validity** — how much of the rating is minute
   share, who the estimates say matters most, and whether any low-minutes
   "ghost star" survives shrinkage.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import games as G
from . import harness as H
from . import metrics as M
from . import players_onoff as O
from .store import Store

LIVE_ERA = tuple(range(2024, 2028))
BREAK_EVEN = 11.0 / 21.0


# ------------------------------------------------------------------ small tools


def walk(obj, seasons, games: pd.DataFrame, store: Store | None = None) -> pd.DataFrame:
    """`harness.run` for an in-process model object (used for the ablations).

    Same protocol: Monday windows, the pregame columns only, clock at the window
    start. Kept here rather than in the harness because the ablations are
    measurements, not leaderboard entries.
    """
    store = Store(games) if store is None else store
    pregame = list(G.PREGAME_COLS)
    rows = []
    for season in seasons:
        for start, end in H.windows(games, season):
            win = games[(games["date"] >= start) & (games["date"] < end)
                        & (games["season"] == season)]
            if win.empty:
                continue
            store.set_now(start, season)
            out = obj.predict(store, win[pregame].reset_index(drop=True))
            if out is not None and len(out):
                rows.append(pd.DataFrame(out)[["game_id", "pred_home", "pred_away"]])
    preds = pd.concat(rows, ignore_index=True).drop_duplicates("game_id", keep="last")
    return preds.merge(games[["game_id", "season", "date"]], on="game_id", how="left")


def mae(a, b) -> float:
    return float(np.mean(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def ols(y, X, names):
    """OLS with classical standard errors; returns {name: (coef, se, t)}."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    dof = max(len(y) - X.shape[1], 1)
    cov = np.linalg.pinv(X.T @ X) * float(resid @ resid) / dof
    se = np.sqrt(np.diag(cov))
    return {n: {"coef": float(c), "se": float(s),
                "t": float(c / s) if s > 0 else float("nan")}
            for n, c, s in zip(names, coef, se)}


def ats_block(bets: pd.DataFrame, n_boot: int = 2000, seed: int = 7) -> dict:
    """Grade a flat -110 book. `bets` needs `date` and `margin` = (actual − market)
    in the direction of the bet; a positive margin wins, zero pushes.

    Honesty: the record is reported with the exact binomial-free clustered
    bootstrap of `edges.md` §4.2 — resample **dates**, not bets, because every
    bet on one date shares the same slate.
    """
    if bets.empty:
        return {"bets": 0}
    m = bets["margin"].to_numpy(float)
    win = m > 0
    push = m == 0
    dec = int((~push).sum())
    wins = int(win.sum())
    pct = wins / dec if dec else float("nan")
    roi = (wins * (10.0 / 11.0) - (dec - wins)) / len(m)
    rng = np.random.default_rng(seed)
    dates = bets["date"].to_numpy()
    uniq, inv = np.unique(dates, return_inverse=True)
    by_date = [np.nonzero(inv == i)[0] for i in range(len(uniq))]
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([by_date[i] for i in pick])
        mm = m[idx]
        d = (mm != 0).sum()
        if d:
            boots.append((mm > 0).sum() / d)
    boots = np.array(boots)
    z = ((pct - BREAK_EVEN) / np.sqrt(BREAK_EVEN * (1 - BREAK_EVEN) / dec)) if dec else np.nan
    return {"bets": int(len(m)), "decided": dec, "wins": wins, "losses": dec - wins,
            "pushes": int(push.sum()), "pct": round(100 * pct, 2),
            "roi_pct": round(100 * roi, 2), "z_vs_breakeven": round(float(z), 2),
            "p_above_breakeven": float((boots > BREAK_EVEN).mean()),
            "ci95": [round(100 * float(np.percentile(boots, 2.5)), 2),
                     round(100 * float(np.percentile(boots, 97.5)), 2)]}


def _scorecard(preds: pd.DataFrame, games: pd.DataFrame, subset=None) -> dict:
    g = games if subset is None else games[games["game_id"].isin(subset)]
    s = M.flat(M.score_preds(preds, g))
    keep = ("n_games", "margin_mae", "total_mae", "winner_pct", "cal_slope",
            "resid_sd", "home_bias", "n_lined", "line_margin_mae", "corr_with_line",
            "reg_model", "reg_model_se", "reg_model_t", "ats0_pct", "ats0_n",
            "ats4_pct", "ats4_n")
    return {k: (round(v, 4) if isinstance(v, float) else v)
            for k, v in s.items() if k in keep}


# =========================================================== 1. blind vs fore


def model_table(games: pd.DataFrame, seasons=O.TEST_SEASONS, force: bool = False) -> dict:
    """The ablation ladder, all on identical game sets."""
    base_only = O.OnOff(foresight=False, use_delta=False)
    base_only.adjustment = lambda store, gm: pd.Series(
        0.0, index=gm["game_id"].to_numpy())           # no availability channel at all
    variants = {
        "base_only": base_only,
        "blind_scalar": O.OnOff(foresight=False, scalar_only=True, use_delta=False),
        "blind_role": O.OnOff(foresight=False, use_delta=False),
        "blind": O.OnOff(foresight=False, use_delta=True),
        "fore_scalar": O.OnOff(foresight=True, scalar_only=True, use_delta=False),
        "fore_role": O.OnOff(foresight=True, use_delta=False),
        "fore": O.OnOff(foresight=True, use_delta=True),
    }
    preds = {}
    for name, obj in variants.items():
        # the foresight walks are the slow part of the pipeline; cache them so the
        # analysis can be re-run without re-walking 13 seasons seven times
        cache = G.EXP / f"onoff_abl_{name}.parquet"
        if cache.exists() and not force:
            preds[name] = pd.read_parquet(cache)
        else:
            preds[name] = walk(obj, seasons, games)
            preds[name].to_parquet(cache, index=False)
        print(f"  walked {name}: {len(preds[name]):,} preds", flush=True)

    # the affected sets are defined by **actual** availability so that every
    # variant is scored on exactly the same games
    panel = O.load_panel(columns=["game_id", "absent", "rank", "spine"])
    aff = panel[panel["absent"] & panel["spine"]]
    any_abs = set(aff["game_id"].unique())
    top3 = set(aff.loc[aff["rank"] <= 3, "game_id"].unique())

    out = {}
    live = games[games["season"].isin(LIVE_ERA)]
    for name, p in preds.items():
        out[name] = {
            "pooled": _scorecard(p, games),
            "live": _scorecard(p[p["season"].isin(LIVE_ERA)], live),
            "affected_any": _scorecard(p, games, any_abs),
            "affected_top3": _scorecard(p, games, top3),
        }
    out["_sets"] = {"n_any_absence": len(any_abs & set(games["game_id"])),
                    "n_top3_absence": len(top3 & set(games["game_id"]))}
    return out, preds


# ====================================================== 2. the central question


def asof_event_predictions(ev: pd.DataFrame, seasons=O.TEST_SEASONS) -> pd.DataFrame:
    """Per-game as-of predictions from the three competing rules.

    `scalar` = `k × min_share` (k itself fitted as-of, through the origin),
    `role` = the hierarchical prior, `player` = role + the shrunk per-player
    delta. Each game's numbers come from the snapshot fitted at that game's
    window start, so all three are genuinely out of sample.
    """
    snap = pd.read_parquet(O.SNAP_PATH)
    prior = pd.read_parquet(O.PRIOR_PATH)
    ev = ev[ev["season"].isin(seasons)].copy()
    ev["snapshot"] = ev["date"].map(H.monday_on_or_before)
    ev = ev.merge(prior, on=["season", "snapshot"], how="inner", suffixes=("", "_pr"))
    ev = ev.merge(snap[["snapshot", "athlete_id", "delta", "n_eff", "shrink"]],
                  on=["snapshot", "athlete_id"], how="left")
    ev[["delta", "n_eff", "shrink"]] = ev[["delta", "n_eff", "shrink"]].fillna(0.0)

    Z = O.prior_features(ev["share"].to_numpy(), ev["rank"].to_numpy(),
                         ev["miss_before"].to_numpy())
    coef = ev[list(O.PRIOR_NAMES)].to_numpy()
    ev["imp_role"] = (Z * coef).sum(axis=1)
    ev["imp_scalar"] = ev["scalar_k"].to_numpy() * ev["share"].to_numpy()
    ev["imp_player"] = ev["imp_role"] + ev["delta"]
    x = ev["x"].to_numpy(float)
    for c in ("scalar", "role", "player"):
        ev[f"pred_{c}"] = x * ev[f"imp_{c}"]
    g = ev.groupby("game_id").agg(
        date=("date", "first"), season=("season", "first"),
        resid=("resid", "first"), line_resid=("line_resid", "first"),
        base_margin=("base_margin", "first"), line_margin=("line_margin", "first"),
        actual_margin=("actual_margin", "first"),
        pred_scalar=("pred_scalar", "sum"), pred_role=("pred_role", "sum"),
        pred_player=("pred_player", "sum"),
        n_absent=("athlete_id", "size"), best_rank=("rank", "min"),
        max_share=("share", "max"), delta_abs=("delta", lambda s: s.abs().max()),
        n_eff=("n_eff", "max")).reset_index()
    return g, ev


def horse_race(g: pd.DataFrame) -> dict:
    """Does player-specific identification beat the scalar rule out of sample?"""
    out = {"n_games": int(len(g))}
    y = g["resid"].to_numpy(float)
    one = np.ones(len(g))
    ps, pr, pp = (g["pred_scalar"].to_numpy(float), g["pred_role"].to_numpy(float),
                  g["pred_player"].to_numpy(float))

    out["univariate"] = {
        "scalar": ols(y, np.column_stack([one, ps]), ["const", "scalar"])["scalar"],
        "role": ols(y, np.column_stack([one, pr]), ["const", "role"])["role"],
        "player": ols(y, np.column_stack([one, pp]), ["const", "player"])["player"],
    }
    # nested: does the role prior add to the scalar rule, and the player term to
    # the role prior? The increments are entered as their own regressors so each
    # coefficient is "how much of this increment is real".
    out["nested_role_over_scalar"] = ols(
        y, np.column_stack([one, ps, pr - ps]), ["const", "scalar", "role_increment"])
    out["nested_player_over_role"] = ols(
        y, np.column_stack([one, pr, pp - pr]), ["const", "role", "player_increment"])

    out["mae_on_affected"] = {
        "baseline": mae(g["actual_margin"], g["base_margin"]),
        "scalar": mae(g["actual_margin"], g["base_margin"] + ps),
        "role": mae(g["actual_margin"], g["base_margin"] + pr),
        "player": mae(g["actual_margin"], g["base_margin"] + pp),
    }
    lined = g[g["line_margin"].notna()]
    if len(lined) > 100:
        out["mae_vs_line_on_affected"] = {
            "line": mae(lined["actual_margin"], lined["line_margin"]),
            "line_plus_scalar": mae(lined["actual_margin"],
                                    lined["line_margin"] + lined["pred_scalar"]),
            "line_plus_role": mae(lined["actual_margin"],
                                  lined["line_margin"] + lined["pred_role"]),
            "line_plus_player": mae(lined["actual_margin"],
                                    lined["line_margin"] + lined["pred_player"]),
            "n": int(len(lined)),
        }
    # direction agreement of the player-specific increment
    d = pp - pr
    r = y - pr
    for thr in (0.0, 0.05, 0.1, 0.25):
        m = np.abs(d) > thr
        out.setdefault("direction_agreement", {})[f"|increment|>{thr}"] = {
            "n": int(m.sum()),
            "agree_pct": (round(100 * float(np.mean(np.sign(d[m]) == np.sign(r[m]))), 2)
                          if m.sum() else None)}
    return out


def variance_components(ev: pd.DataFrame, n_perm: int = 60, seed: int = 11) -> dict:
    """Empirical-Bayes variance components with a permutation null.

    The null shuffles **player identity within role strata** (share decile ×
    role band) across absence events, which destroys player identity while
    keeping every role, every date and every residual intact. If the real `tau2`
    is inside the permuted distribution, with/without data has learned nothing
    about *which* player it was.
    """
    gids, X, players, Z, resid = O.event_matrix(ev)
    w = np.ones(len(resid))
    coef = O.fit_prior(Z, resid, w)
    y = resid - Z @ coef
    sigma2, tau2 = O.eb_tau2(X, y, w)

    n_p = np.asarray(np.abs(X).sum(axis=0)).ravel()
    sums = np.asarray(X.multiply(y[:, None]).sum(axis=0)).ravel()
    ok = n_p >= 2
    terms = (sums[ok] / n_p[ok]) ** 2 - sigma2 / n_p[ok]
    se = float(np.std(terms, ddof=1) / np.sqrt(len(terms)))

    # Two permutation nulls, and the difference between them is the whole
    # confound. Both shuffle athlete ids across events and recompute tau2:
    #   `role`        — within (share decile × role band). Destroys player
    #                   identity, keeps role. If the real tau2 beats this null,
    #                   *something* about repeated absences by the same id is
    #                   predictive.
    #   `team_season` — within (team, season) as well. Also destroys the
    #                   player↔team-spell link, so if the real tau2 beats the
    #                   role null but not this one, what looked like a player
    #                   effect was a team-spell effect: the same team, the same
    #                   three weeks, one stale baseline.
    rng = np.random.default_rng(seed)
    role_strata = (pd.qcut(ev["share"], 10, labels=False, duplicates="drop").astype(str)
                   + "|" + (ev["rank"] <= 3).astype(str))
    ts_strata = (ev["team_id"].astype(str) + "|" + ev["season"].astype(str))
    perms = {}
    for key, strata in (("role", role_strata), ("team_season", ts_strata)):
        vals, ev2 = [], ev.copy()
        for _ in range(n_perm):
            ev2["athlete_id"] = (ev2.groupby(strata.to_numpy(), group_keys=False)
                                    ["athlete_id"]
                                    .transform(lambda s: rng.permutation(s.to_numpy())))
            _, Xp, _, _, _ = O.event_matrix(ev2)
            vals.append(O.eb_tau2(Xp, y, w)[1])
        perms[key] = np.array(vals)
    return {"sigma2": round(sigma2, 2), "sigma": round(float(np.sqrt(sigma2)), 2),
            "tau2": round(tau2, 4), "tau2_se": round(se, 4),
            "tau_points": round(float(np.sqrt(max(tau2, 0))), 3),
            "lam_implied": round(sigma2 / max(tau2, 1e-9), 1),
            "n_players_ge2": int(ok.sum()),
            "perm_role_mean": round(float(perms["role"].mean()), 4),
            "perm_role_p95": round(float(np.percentile(perms["role"], 95)), 4),
            "perm_role_p": float((perms["role"] >= tau2).mean()),
            "perm_team_season_mean": round(float(perms["team_season"].mean()), 4),
            "perm_team_season_p95": round(float(np.percentile(perms["team_season"], 95)), 4),
            "perm_team_season_p": float((perms["team_season"] >= tau2).mean()),
            "n_perm": n_perm,
            "events_needed_for_half_weight": round(sigma2 / max(tau2, 1e-9), 1)}


def line_target(g: pd.DataFrame) -> dict:
    """The same ratings re-measured against the **closing line's** residual.

    The ratings are constructed against the `TeamRidge` baseline, which prices no
    availability at all, so they are calibrated for a model that knows nothing —
    roughly 1.6× too big for a market that already prices about a third of the
    effect (`foresight-infra.md` §4.3: −9.56 vs −5.94 points per unit share).
    This block reports the shrink factor the line needs and what it buys.
    """
    out = {}
    for label, sub in (("all_absences", g),
                       ("top3_out", g[g["best_rank"] <= 3]),
                       ("rank1_out", g[g["best_rank"] == 1])):
        lined = sub[sub["line_margin"].notna()]
        if len(lined) < 200:
            continue
        y = lined["line_resid"].to_numpy(float)
        one = np.ones(len(lined))
        block = {"n": int(len(lined)), "line_mae": round(mae(y, 0.0), 4)}
        for col in ("scalar", "role", "player"):
            pcol = lined[f"pred_{col}"].to_numpy(float)
            fit = ols(y, np.column_stack([one, pcol]), ["const", col])[col]
            c = fit["coef"]
            block[col] = {**{k: round(v, 4) for k, v in fit.items()},
                          "mae_line_plus_full": round(mae(y, pcol), 4),
                          "mae_line_plus_scaled": round(mae(y, c * pcol), 4),
                          "gain_scaled": round(mae(y, 0.0) - mae(y, c * pcol), 4),
                          # the same correction against this lane's own baseline,
                          # on the identical games
                          "gain_vs_own_baseline": round(
                              mae(lined["actual_margin"], lined["base_margin"])
                              - mae(lined["actual_margin"],
                                    lined["base_margin"] + pcol), 4)}
        out[label] = block
    return out


# ======================================================================= 3. ATS


def ats_study(g: pd.DataFrame, games: pd.DataFrame, preds: dict,
              ev: pd.DataFrame) -> dict:
    """Star-out ATS: the flat fade, and whether player-specific sharpening helps.

    The fade bet is on the **opponent** of a team missing a top-3 rotation player
    when the other side is healthy — the `foresight-infra.md` §4.4 rule, which
    went 53.49 % on 7,256 bets with the shipped (tighter) rotation definition.

    Nine pre-specified cuts, no sweep: the flat fade at two rank cuts, and six
    splits of it by the size of the estimated impact (which is mostly minute
    share) and by the sign of the player-specific deviation (which is not).
    """
    out = {"break_even_pct": round(100 * BREAK_EVEN, 3)}
    e = ev[ev["line_margin"].notna()].copy()

    # one row per (game, side): the shorthanded side's own best absent rank
    side_best = (e.groupby(["game_id", "side"])
                  .agg(best_rank=("rank", "min"), share=("share", "sum"),
                       imp_player=("imp_player", "sum"), imp_role=("imp_role", "sum"),
                       date=("date", "first"), line_margin=("line_margin", "first"),
                       actual_margin=("actual_margin", "first")).reset_index())
    piv = (side_best.pivot_table(index="game_id", columns="side", values="best_rank")
                    .reindex(columns=[-1, 1]))
    for rank_cut, label in ((3, "top3"), (1, "rank1")):
        keep = side_best["best_rank"] <= rank_cut
        sub = side_best[keep]
        # the other side must be healthy, or the two cancel
        opp = np.array([piv.loc[gid, -side] if gid in piv.index else np.nan
                        for gid, side in zip(sub["game_id"], sub["side"].astype(int))])
        sub = sub[pd.isna(opp) | (opp > 3)]
        b = pd.DataFrame({
            "date": sub["date"].to_numpy(),
            # bet against the shorthanded side
            "margin": -sub["side"].to_numpy() * (sub["actual_margin"].to_numpy()
                                                 - sub["line_margin"].to_numpy()),
            "imp_player": sub["imp_player"].to_numpy(),
            "imp_role": sub["imp_role"].to_numpy()})
        out[f"flat_fade_{label}"] = ats_block(b)
        if len(b) > 400:
            med = b["imp_player"].median()
            out[f"fade_{label}_high_impact"] = ats_block(b[b["imp_player"] > med])
            out[f"fade_{label}_low_impact"] = ats_block(b[b["imp_player"] <= med])
            thr = b["imp_player"].quantile(0.75)
            out[f"fade_{label}_top_quartile_impact"] = ats_block(b[b["imp_player"] > thr])
            dd = b["imp_player"] - b["imp_role"]
            out[f"fade_{label}_delta_positive"] = ats_block(b[dd > 0])
            out[f"fade_{label}_delta_negative"] = ats_block(b[dd <= 0])

    # model-vs-line ATS on the affected games, all three availability modes
    lined = games[games["spread_close"].notna()][["game_id", "date", "spread_close",
                                                  "home_score", "away_score"]].copy()
    lined["line_margin"] = -lined["spread_close"]
    lined["actual_margin"] = lined["home_score"] - lined["away_score"]
    aff = set(g["game_id"])
    for name in ("blind", "fore", "base_only"):
        p = (preds[name][["game_id", "pred_home", "pred_away"]]
             .merge(lined, on="game_id", how="inner"))
        p = p[p["game_id"].isin(aff)]
        edge = (p["pred_home"] - p["pred_away"]) - p["line_margin"]
        for e_thr in (0, 2, 4):
            m = np.abs(edge) >= e_thr
            b = pd.DataFrame({"date": p.loc[m, "date"],
                              "margin": np.sign(edge[m]) * (p.loc[m, "actual_margin"]
                                                            - p.loc[m, "line_margin"])})
            out[f"{name}_vs_line_affected_edge{e_thr}"] = ats_block(b)
    return out


# ================================================ 4. reconciliation / validity


def reconciliation(ratings: pd.DataFrame, ev: pd.DataFrame) -> dict:
    r = ratings[ratings["latest"]]
    out = {
        "n_player_seasons": int(len(ratings)),
        "n_players_latest": int(len(r)),
        "corr_impact_share": round(float(r["impact"].corr(r["share"])), 4),
        "corr_impact_rank": round(float(r["impact"].corr(r["rank"])), 4),
        "corr_delta_share": round(float(r["delta"].corr(r["share"])), 4),
        "r2_impact_on_share": round(float(r["impact"].corr(r["share"]) ** 2), 4),
        "sd_impact": round(float(r["impact"].std()), 4),
        "sd_prior": round(float(r["prior"].std()), 4),
        "sd_delta": round(float(r["delta"].std()), 4),
        "delta_share_of_impact_sd": round(float(r["delta"].std() / r["impact"].std()), 4),
        "mean_shrink": round(float(r["shrink"].mean()), 5),
        "max_shrink": round(float(r["shrink"].max()), 5),
        "mean_n_absence_games": round(float(r["n_absence_games"].mean()), 2),
        "max_n_absence_games": int(r["n_absence_games"].max()),
        "lam_latest": round(float(r["lam"].iloc[0]), 1),
    }
    # empirical cost by role cell, which is what the prior is pooling
    cells = ev.assign(band=np.where(ev["rank"] <= 3, "top3",
                                    np.where(ev["rank"] <= 5, "4-5", "6+")),
                      shr=pd.cut(ev["share"], [0.06, 0.09, 0.12, 0.15, 0.21],
                                 right=False))
    tab = (cells.groupby(["shr", "band"], observed=True)
                .apply(lambda d: pd.Series({
                    "n": len(d),
                    # impact ≈ x·resid: for a single-absence game the design
                    # column is x = ±1, so the empirical cost of the cell is the
                    # mean of x·resid, positive = the team is worse without him
                    "mean_cost": float((d["x"] * d["resid"]).mean()),
                    "mean_cost_vs_line": float((d["x"] * d["line_resid"]).mean()),
                    "se": float(d["resid"].std() / np.sqrt(len(d)))}),
                   include_groups=False)
                .reset_index())
    tab = tab[tab["n"] >= 50].copy()
    tab["share_band"] = tab["shr"].astype(str)
    out["role_cells"] = json.loads(tab.drop(columns="shr").to_json(orient="records"))
    return out


def _team_names() -> pd.DataFrame:
    """espn team_id -> display name, from the most recent seasons on disk."""
    frames = []
    for season in (2027, 2026, 2020, 2015, 2010):
        path = G.RAW / f"teams_{season}.parquet"
        if path.exists():
            frames.append(pd.read_parquet(path, columns=["team_id", "display_name"]))
    if not frames:
        return pd.DataFrame({"team_id": pd.Series(dtype="int64"),
                             "team": pd.Series(dtype="object")})
    out = pd.concat(frames, ignore_index=True).drop_duplicates("team_id")
    return out.rename(columns={"display_name": "team"})


def face_validity(ev: pd.DataFrame) -> dict:
    """Who the estimates say matters most — on **one** retrospective yardstick.

    The shipped `ratings_onoff.parquet` is as-of, which is right for the model
    and wrong for a leaderboard: the prior coefficients and the shrinkage
    constant are fitted on a growing event pool, so an early-season row is
    under-shrunk relative to a late one and ranking the as-of `impact` column
    mostly ranks seasons. Here every player is priced from a **single fit on all
    2010-2027 events** — retrospective by construction, and labelled as such in
    the report. `shrink` is the share of his raw with/without signal that
    survived; with λ ≈ 77 and a median of 3 absence events, almost none does.
    """
    fit = O.fit_asof(ev, ev["date"].max() + pd.Timedelta(days=1))
    dm = fit.frame()
    prof = (ev.groupby("athlete_id")
              .agg(share=("share", "mean"), rank=("rank", "median"),
                   n_absence_games=("game_id", "size"),
                   season=("season", "max"), team_id=("team_id", "last"))
              .reset_index())
    prof = prof.merge(dm, on="athlete_id", how="inner")
    prof["prior"] = O.prior_features(prof["share"].to_numpy(), prof["rank"].to_numpy(),
                                     np.zeros(len(prof))) @ fit.coef
    prof["impact"] = prof["prior"] + prof["delta"]
    names = pd.read_parquet(O.NAMES_PATH)[["athlete_id", "name"]]
    prof = prof.merge(names, on="athlete_id", how="left").merge(
        _team_names(), on="team_id", how="left")
    cols = ["name", "team", "athlete_id", "season", "share", "rank",
            "n_absence_games", "shrink", "prior", "delta", "impact"]
    # at least three absence events, or the leaderboard is just "the fifteen
    # biggest minute-eaters who once missed a game" - which is the finding, but
    # makes for an uninformative table
    top = (prof[prof["n_absence_games"] >= 3]
           .sort_values("impact", ascending=False).head(15)[cols])
    # a "ghost star": outside the top 3 of his own rotation, enough events to be
    # worth looking at, and a positive player-specific deviation
    ghosts = (prof[(prof["rank"] >= 5) & (prof["n_absence_games"] >= 6)]
              .sort_values("delta", ascending=False).head(10)[cols])
    worst = prof.sort_values("delta").head(10)[cols]
    best = prof.sort_values("delta", ascending=False).head(10)[cols]
    return {"fit_lam": round(fit.lam, 1), "fit_tau2": round(fit.tau2, 4),
            "n_rated": int(len(prof)),
            "top15_impact": json.loads(top.round(3).to_json(orient="records")),
            "ghost_stars": json.loads(ghosts.round(3).to_json(orient="records")),
            "largest_positive_delta": json.loads(best.round(3).to_json(orient="records")),
            "largest_negative_delta": json.loads(worst.round(3).to_json(orient="records"))}


# ======================================================================== main


def main(out_path=O.EVAL_PATH, force: bool = False) -> dict:
    """`force=True` re-walks the seven ablation variants instead of reusing
    `onoff_abl_*.parquet`. **Pass it whenever the snapshots have been refitted** —
    the cache is keyed only by variant name, so a stale cache is silent."""
    games = G.load()
    games["date"] = pd.to_datetime(games["date"])
    ev = O.load_events()
    ratings = pd.read_parquet(O.RATINGS_PATH)

    print("[eval] walking the ablation ladder", flush=True)
    models, preds = model_table(games, force=force)
    print("[eval] as-of event predictions", flush=True)
    g, ev_asof = asof_event_predictions(ev)
    print("[eval] horse race", flush=True)
    race = horse_race(g)
    print("[eval] variance components + permutation null", flush=True)
    vc = variance_components(ev)
    vc_live = variance_components(ev[ev["season"] >= 2019], n_perm=30)
    print("[eval] ATS", flush=True)
    ats = ats_study(g, games, preds, ev_asof)
    print("[eval] reconciliation", flush=True)
    rec = reconciliation(ratings, ev)
    fv = face_validity(ev)
    print("[eval] the line as the target", flush=True)
    lt = line_target(g)

    res = {"models": models, "horse_race": race, "line_target": lt,
           "variance_components": vc,
           "variance_components_2019plus": vc_live, "ats": ats,
           "reconciliation": rec, "face_validity": fv,
           "event_counts": {"n_events": int(len(ev)),
                            "n_games": int(ev["game_id"].nunique()),
                            "n_players": int(ev["athlete_id"].nunique()),
                            "events_per_player": round(float(len(ev) /
                                                             ev["athlete_id"].nunique()), 3),
                            "by_season": json.loads(ev.groupby("season").size()
                                                    .to_json())}}
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(f"[eval] wrote {out_path}")
    return res


if __name__ == "__main__":
    import sys
    main(force="--force" in sys.argv[1:])
