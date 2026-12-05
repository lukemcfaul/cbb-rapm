"""Out-of-sample check of the score projections.

Refit the ratings on games before a cutoff date, then project every later D1-vs-D1
game with the same recipe the site uses (pre-cutoff average minutes of the players
who dressed, scaled to 200; pre-cutoff pace) and compare with the real margins.

    python -m hoops.backtest --league wbb --season 2027 --cutoff 2026-11-24

Writes data/<league>/processed/backtest_<season>.json, read by the site build.
"""
from __future__ import annotations

import argparse
import importlib
import json

import numpy as np
import pandas as pd

from . import prior as hprior
from . import project as P

DECAYS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]


def run(league: str, season: int, cutoff: str, decays=DECAYS) -> dict:
    pkg = f"{league}rapm"
    io = importlib.import_module(f"{pkg}.io")
    rapm = importlib.import_module(f"{pkg}.rapm")
    cfg = importlib.import_module(f"{pkg}.config")
    paths = cfg.SeasonPaths(season)
    val = json.loads(paths.validation_report.read_text())
    lam_m, lam_od = val["model"]["lam_margin"], val["model"]["lam_od"]

    stints = pd.read_parquet(paths.stints)
    pbox = io.load_player_box(paths)
    tbox = io.load_team_box(paths)
    d1 = io.d1_team_ids(paths)
    pbox["date"] = pbox["game_date"].astype(str).str[:10]
    tbox["date"] = tbox["game_date"].astype(str).str[:10]
    gdate = pbox.drop_duplicates("game_id").set_index("game_id")["date"].to_dict()

    train_games = {g for g, dt in gdate.items() if dt < cutoff}
    tr = stints[stints["game_id"].isin(train_games)].reset_index(drop=True)
    pre = pbox[pbox["date"] < cutoff]
    played = pre[~pre["did_not_play"].fillna(False) & (pre["minutes"].fillna(0) > 0)]
    athlete_team = played.groupby("athlete_id")["team_id"].agg(lambda s: s.mode().iloc[0]).astype(int).to_dict()
    col_of, non_d1_col, players = rapm.build_player_index(tr, athlete_team, d1)
    mpg = played.groupby("athlete_id")["minutes"].mean().to_dict()
    pace, lg_pace = P.pace_table(tbox[tbox["date"] < cutoff], d1)

    prev_path = cfg.SeasonPaths(season - 1).ratings
    prev = pd.read_parquet(prev_path) if prev_path.exists() else None

    # test set: D1 vs D1 games on/after the cutoff, one row per game (home side)
    post = tbox[(tbox["date"] >= cutoff) & tbox["team_id"].isin(d1) & tbox["opponent_team_id"].isin(d1)]
    home = post[post["team_home_away"] == "home"]
    gbox = pbox[pbox["date"] >= cutoff]
    gbox = gbox[~gbox["did_not_play"].fillna(False) & (gbox["minutes"].fillna(0) > 0)]
    dressed = gbox.groupby(["game_id", "team_id"])["athlete_id"].apply(list).to_dict()
    sched_path = paths.pbp.parent / f"schedule_{season}.parquet"
    neutral = {}
    if sched_path.exists():
        sc = pd.read_parquet(sched_path, columns=["game_id", "neutral_site"])
        neutral = dict(zip(sc["game_id"].astype(int), sc["neutral_site"].fillna(False).astype(bool)))

    out = {"cutoff": cutoff, "train_games": len(train_games), "variants": {}}
    for decay in (decays if prev is not None else [0.0]):
        # lambda is re-chosen by cross-validation on the training games for every
        # variant, the same way run.py fits the published ratings
        if decay == 0.0:
            c = rapm.fit_models(tr, col_of, non_d1_col, verbose=False)
        else:
            c = hprior.fit_prior_models(rapm, tr, col_of, non_d1_col, prev, decay=decay, verbose=False)
        o = {a: float(c["orapm"][i]) for a, i in col_of.items()}
        d = {a: float(c["drapm"][i]) for a, i in col_of.items()}
        hca = c["hca_od"]
        level = c["intercept_od"] + hca / 2.0
        preds, acts = [], []
        for r in home.itertuples(index=False):
            g, h, a = int(r.game_id), int(r.team_id), int(r.opponent_team_id)
            hp, ap = dressed.get((g, h)), dressed.get((g, a))
            if not hp or not ap or h not in pace or a not in pace:
                continue
            hm = P.allocate_minutes({p: mpg.get(p, 5.0) for p in hp})
            am = P.allocate_minutes({p: mpg.get(p, 5.0) for p in ap})
            hs, as_ = P.project(hm, am, o, d, pace[h], pace[a], lg_pace, level, hca,
                                neutral=neutral.get(g, False))
            preds.append(hs - as_)
            acts.append(float(r.team_score - r.opponent_team_score))
        key = "ridge" if decay == 0.0 else f"prior_{decay}"
        out["variants"][key] = P.summarize(np.array(preds), np.array(acts))
        out["variants"][key].update(decay=decay, lam_margin=c["lam_margin"], lam_od=c["lam_od"])
        v = out['variants'][key]
        print(f"{league} {season} {key:10s} mae={v['mae']:.2f} rmse={v['rmse']:.2f} win={v['winner_acc']:.3f} slope={v['slope']:.2f} lam={c['lam_margin']}/{c['lam_od']}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", required=True)
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--cutoff", required=True)
    a = ap.parse_args()
    res = run(a.league, a.season, a.cutoff)
    pri = {k: v for k, v in res["variants"].items()}
    best = min(pri, key=lambda k: pri[k]["mae"])
    res["best"] = best
    print(f"best by mean absolute error: {best} ({pri[best]['mae']:.2f})")
    cfg = importlib.import_module(f"{a.league}rapm.config")
    (cfg.PROCESSED_DIR / f"backtest_{a.season}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
