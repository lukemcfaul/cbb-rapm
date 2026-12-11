#!/usr/bin/env python3
"""Run the full RAPM pipeline for one league-season.

Usage: python run.py --league wbb --season 2027 [--skip-fetch] [--refresh] [--reuse-stints]
                     [--lam-margin X --lam-od Y]
(season convention: 2027 == the 2026-27 season)

Leagues: wbb (women's, src/wbbrapm) and mbb (men's, src/mbbrapm). The site is built
separately for both leagues at once: `python build_site.py`.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from hoops import fetch as hfetch  # noqa: E402
from hoops import prior as hprior  # noqa: E402

# bound in main() once --league is known
io = lineups = rapm = stints = validate = None
MIN_SUBS_PER_GAME = PROCESSED_DIR = SeasonPaths = None


def bind_league(league: str) -> None:
    global io, lineups, rapm, stints, validate, MIN_SUBS_PER_GAME, PROCESSED_DIR, SeasonPaths
    pkg = f"{league}rapm"
    io, lineups, rapm, stints, validate = (
        importlib.import_module(f"{pkg}.{m}") for m in ("io", "lineups", "rapm", "stints", "validate"))
    cfg = importlib.import_module(f"{pkg}.config")
    MIN_SUBS_PER_GAME, PROCESSED_DIR, SeasonPaths = (
        cfg.MIN_SUBS_PER_GAME, cfg.PROCESSED_DIR, cfg.SeasonPaths)


def fetch(league: str, season: int, refresh: bool = False) -> None:
    hfetch.fetch(league, season, refresh=refresh)


def build_stints_for_season(season: int):
    paths = SeasonPaths(season)
    print("[load] reading raw extracts ...")
    pbp = io.load_pbp(paths)
    player_box = io.load_player_box(paths)
    game_dates = (
        player_box.drop_duplicates("game_id").set_index("game_id")["game_date"].astype(str).to_dict()
    )

    print("[lineups] reconstructing on-court lineups ...")
    starters, rosters, names = lineups.build_game_inputs(player_box)
    box_by_game = dict(tuple(player_box.groupby("game_id")))

    all_stints = []
    game_maes: dict[int, float] = {}
    qa_counts = dict(toggle_errors=0, forced_on=0, overfull=0, bad_starters=0, no_subs=0)
    t0 = time.time()
    n_games = pbp["game_id"].nunique()
    for k, (gid, gpbp) in enumerate(pbp.groupby("game_id", sort=False)):
        gid = int(gid)
        if (gpbp["type_text"] == "Substitution").sum() < MIN_SUBS_PER_GAME:
            qa_counts["no_subs"] += 1
            game_maes[gid] = float("nan")
            continue
        gl = lineups.reconstruct_game(gpbp, starters.get(gid, {}), rosters.get(gid, {}), names.get(gid, {}))
        if not gl.ok:
            qa_counts["bad_starters"] += 1
            game_maes[gid] = float("nan")
            continue
        qa_counts["toggle_errors"] += gl.n_toggle_errors
        qa_counts["forced_on"] += gl.n_forced_on
        qa_counts["overfull"] += gl.n_overfull
        game_maes[gid] = validate.game_minute_mae(gl.player_seconds, box_by_game[gid])
        df = stints.build_stints(gpbp, gl)
        if not df.empty:
            df["minute_mae"] = game_maes[gid]
            df["player_seconds"] = [gl.player_seconds] + [None] * (len(df) - 1)
            all_stints.append(df)
        if (k + 1) % 1000 == 0:
            print(f"  {k + 1}/{n_games} games ({time.time() - t0:.0f}s)")

    report = validate.reconciliation_report(game_maes)
    report["qa_counts"] = qa_counts
    if report["mean_mae_minutes"] is not None:
        print(f"[lineups] minute MAE mean={report['mean_mae_minutes']:.3f} "
              f"median={report['median_mae_minutes']:.3f} p95={report['p95_mae_minutes']:.3f}; "
              f"excluding {report['n_excluded']}/{report['n_games']} games")

    included = [g for g, m in game_maes.items()
                if pd.notna(m) and m <= report["threshold"] and g in game_dates]
    if not included:
        raise SystemExit(
            f"[lineups] no game passed QA for season {season} - the ESPN pbp for this "
            "season has no usable substitution data, so RAPM cannot be computed."
        )
    inc_dates = sorted(game_dates[g][:10] for g in included)
    report["included_games"] = len(included)
    report["included_date_range"] = [inc_dates[0], inc_dates[-1]]
    if report["n_excluded"] / report["n_games"] > 0.2:
        print(f"[lineups] WARNING: only {len(included)}/{report['n_games']} games usable; "
              f"ratings cover {inc_dates[0]} -> {inc_dates[-1]} only (partial-season coverage)")

    stint_df = pd.concat(all_stints, ignore_index=True)
    paths.lineup_report.parent.mkdir(parents=True, exist_ok=True)
    paths.lineup_report.write_text(json.dumps(report, indent=2))
    return stint_df, report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", choices=["wbb", "mbb"], required=True)
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--skip-fetch", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="re-download this season's raw data")
    ap.add_argument("--reuse-stints", action="store_true",
                    help="skip lineup reconstruction if stints for this season are cached")
    ap.add_argument("--lam-margin", type=float, default=None)
    ap.add_argument("--lam-od", type=float, default=None)
    args = ap.parse_args()
    bind_league(args.league)
    season = args.season
    paths = SeasonPaths(season)

    if not args.skip_fetch:
        fetch(args.league, season, refresh=args.refresh)

    seconds_path = PROCESSED_DIR / f"player_seconds_{season}.json"
    if args.reuse_stints and paths.stints.exists() and seconds_path.exists():
        print("[stints] reusing cached stints")
        model_stints = pd.read_parquet(paths.stints)
        player_seconds = {int(k): v for k, v in json.loads(seconds_path.read_text()).items()}
        lineup_report = json.loads(paths.lineup_report.read_text())
    else:
        stint_df, lineup_report = build_stints_for_season(season)

        # exclude games that failed minute reconciliation
        good = stint_df["minute_mae"] <= lineup_report["threshold"]
        player_seconds = {}
        for d in stint_df.loc[good & stint_df["player_seconds"].notna(), "player_seconds"]:
            for a, s in d.items():
                player_seconds[int(a)] = player_seconds.get(int(a), 0.0) + s
        model_stints = stint_df[good].drop(columns=["player_seconds"]).reset_index(drop=True)
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        model_stints.to_parquet(paths.stints)
        seconds_path.write_text(json.dumps(player_seconds))
    print(f"[stints] {len(model_stints)} stints from {model_stints['game_id'].nunique()} games")

    print("[rapm] building design matrices + fitting ...")
    player_box = io.load_player_box(paths)
    played = player_box[~player_box["did_not_play"].fillna(False)]
    athlete_team = (
        played.groupby("athlete_id")["team_id"].agg(lambda s: s.mode().iloc[0]).astype(int).to_dict()
    )
    d1_ids = io.d1_team_ids(paths)
    col_of, non_d1_col, d1_players = rapm.build_player_index(model_stints, athlete_team, d1_ids)
    print(f"  {len(d1_players)} D1 players, non-D1 collapsed to 1 column")

    coefs_by_model = rapm.fit_models_multi(model_stints, col_of, non_d1_col,
                                           lam_margin=args.lam_margin, lam_od=args.lam_od)
    ratings_by_model = {}
    for kind, kcoefs in coefs_by_model.items():
        kdecomp = rapm.decompose_ratings(model_stints, col_of, non_d1_col, kcoefs)
        kratings = rapm.assemble_ratings(kcoefs, d1_players, player_seconds, player_box,
                                         season, decomp=kdecomp)
        kratings.to_parquet(paths.ratings_for(kind))
        ratings_by_model[kind] = kratings
        print(f"[rapm] wrote {paths.ratings_for(kind)}")
    coefs = coefs_by_model["ridge"]
    ratings = ratings_by_model["ridge"]

    # prior-informed ridge: shrink toward last season's ratings (used by projections)
    prev_path = SeasonPaths(season - 1).ratings
    prior_coefs = None
    box_info = None
    if prev_path.exists():
        decay = hprior.DECAY[args.league]
        print(f"[rapm] fitting prior-informed ridge (prior = {season - 1} x {decay}) ...")
        prev = pd.read_parquet(prev_path, columns=["athlete_id", "rapm_margin", "orapm", "drapm", "minutes"])
        prior_coefs = hprior.fit_prior_models(rapm, model_stints, col_of, non_d1_col, prev, decay=decay)
        # newcomers (no rating last season) start from a box-score estimate instead of 0.
        # The penalty stays at the value cross-validation chose for the plain prior fit:
        # re-choosing it with box priors picks a heavier penalty that forecasts worse.
        box_info = None
        try:
            from hoops import boxprior
            prev_box = SeasonPaths(season - 1).player_box
            if not prev_box.exists():
                hfetch.download(hfetch.url_for(args.league, "player_box", season - 1), prev_box)
            box, bmodel = boxprior.newcomer_priors(prev, io.load_player_box(SeasonPaths(season - 1)),
                                                   player_box)
            print(f"[rapm] box-score prior: {len(box)} newcomers, mapping fit on {bmodel.n_train} "
                  f"{season - 1} players (R2 O {bmodel.r2['orapm']:.2f}, D {bmodel.r2['drapm']:.2f})")
            prior_coefs = hprior.fit_prior_models(
                rapm, model_stints, col_of, non_d1_col, prev, decay=decay, box=box,
                lam_margin=prior_coefs["lam_margin"], lam_od=prior_coefs["lam_od"])
            box_info = {"newcomers": len(box), "n_train": bmodel.n_train,
                        "r2_o": bmodel.r2["orapm"], "r2_d": bmodel.r2["drapm"]}
        except Exception as e:  # keep the plain prior if the box step can't run
            print(f"[rapm] box-score prior skipped: {e}")
        pdecomp = rapm.decompose_ratings(model_stints, col_of, non_d1_col, prior_coefs)
        pratings = rapm.assemble_ratings(prior_coefs, d1_players, player_seconds, player_box,
                                         season, decomp=pdecomp)
        pratings.to_parquet(paths.ratings_for("prior"))
        ratings_by_model["prior"] = pratings
        print(f"[rapm] wrote {paths.ratings_for('prior')}")

    print("[rapm] fitting skill-specific (four factor) ratings ...")
    from hoops import skills as hskills
    if hskills.has_components(model_stints):
        sk = hskills.fit(model_stints, col_of, non_d1_col, d1_players)
        sk.to_parquet(PROCESSED_DIR / f"skills_{season}.parquet")
    else:
        print("  cached stints have no box components; rerun without --reuse-stints")

    print("[rapm] fitting season-phase ratings ...")
    game_dates = (
        player_box.drop_duplicates("game_id").set_index("game_id")["game_date"].astype(str).to_dict()
    )
    phases = rapm.fit_phase_ratings(model_stints, col_of, non_d1_col,
                                    coefs["lam_od"], game_dates)
    phases.to_parquet(paths.phases)
    print(f"[rapm] wrote {paths.phases}")

    print("[validate] team aggregation sanity check ...")
    team_box = io.load_team_box(paths)
    d1_team_box = team_box[team_box["team_id"].isin(d1_ids)]
    sanity = validate.team_sanity_check(ratings, d1_team_box)
    model_comparison = {}
    for kind, kratings in ratings_by_model.items():
        ks = validate.team_sanity_check(kratings, d1_team_box)
        model_comparison[kind] = {
            "corr_net_margin": ks["pearson_rapm_vs_net_margin"],
            "corr_win_pct": ks["pearson_rapm_vs_win_pct"],
            "nonzero_players": int((kratings["rapm"] != 0).sum()),
            "n_players": len(kratings),
        }
        print(f"  {kind}: corr(net margin) = {ks['pearson_rapm_vs_net_margin']:.3f}, "
              f"nonzero {model_comparison[kind]['nonzero_players']}/{len(kratings)}")
    report = {
        "lineups": lineup_report,
        "model": {k: coefs[k] for k in ("hca_margin", "hca_od", "intercept_od",
                                        "lam_margin", "lam_od", "n_stints")},
        # the shared non-D1 column (one slot of a non-D1 lineup), for projections vs non-D1 teams
        "non_d1": {m: {"orapm": float(c["orapm"][-1]), "drapm": float(c["drapm"][-1]),
                       "hca_od": float(c["hca_od"]), "intercept_od": float(c["intercept_od"])}
                   for m, c in {**coefs_by_model,
                                **({"prior": prior_coefs} if prior_coefs else {})}.items()},
        "cv_scores": coefs.get("cv_scores", {}),
        "team_sanity": sanity,
        "model_comparison": model_comparison,
        "box_prior": box_info if prior_coefs else None,
    }
    paths.validation_report.write_text(json.dumps(report, indent=2, default=float))
    print(f"  corr(team RAPM, net margin) = {sanity['pearson_rapm_vs_net_margin']:.3f} "
          f"| corr(team RAPM, win%) = {sanity['pearson_rapm_vs_win_pct']:.3f} "
          f"| passed = {sanity['passed']}")

    print("[done] rebuild the site with: python build_site.py")


if __name__ == "__main__":
    main()
