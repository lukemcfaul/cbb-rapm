"""Out-of-sample check of the score projections.

Refit the ratings on games before a cutoff date, then project every later D1-vs-D1
game with the same recipe the site uses (pre-cutoff average minutes of the players
who dressed, scaled to 200; pre-cutoff pace; the team home-court table from
hoops.hca, itself refit on pre-cutoff games only) and compare with the real margins.

    python -m hoops.backtest --league wbb --season 2027 --cutoff 2026-11-24

Writes data/<league>/processed/backtest_<season>.json, read by the site build.
"""
from __future__ import annotations

import argparse
import importlib
import json

import numpy as np
import pandas as pd

from . import hca as hca_mod
from . import prior as hprior
from . import project as P

DECAYS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
N_HCA_SEASONS = 4  # seasons of schedules behind the team home-court table


def run(league: str, season: int, cutoff: str, decays=DECAYS, variants=None) -> dict:
    """variants: optional list of (key, decay, box_mode, box_blend); box_mode is
    None (newcomers start at 0), "new" (box prior for newcomers) or "all"."""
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

    # team home-court table, fit on games strictly before the cutoff (the site's
    # projections use the same table from hoops.hca, converted to per-100 units)
    team_hca, lg_hca100 = {}, None
    try:
        hres = hca_mod.fit(league, list(range(season - N_HCA_SEASONS + 1, season + 1)),
                           cutoff=cutoff)
        lg_hca100, team_hca = hca_mod.team_hca100(hres, lg_pace)
    except Exception as e:  # noqa: BLE001 - fall back to the stint-fit HCA
        print(f"[backtest] team hca skipped ({e}); using the stint-fit HCA")

    out = {"cutoff": cutoff, "train_games": len(train_games),
           "hca": {"mode": "team" if team_hca else "stint", "lg_per100": lg_hca100},
           "variants": {}}
    if variants is None:
        d0 = hprior.DECAY[league]
        variants = [("ridge", 0.0, None, 0.0)]
        if prev is not None:
            variants += [(f"prior_{d}", d, None, 0.0) for d in dict.fromkeys([1.0, d0])]
            # "plain": the box fit reuses the plain prior's cross-validated lambdas,
            # exactly as run.py fits the published ratings
            variants += [(f"prior_{d0}+box", d0, "new", 0.0, "plain")]
        if decays is not DECAYS:  # explicit grid overrides the default short list
            variants = [("ridge" if d == 0.0 else f"prior_{d}", d, None, 0.0)
                        for d in (decays if prev is not None else [0.0])]
    box_cache = {}
    plain_lam = {}  # decay -> the plain prior fit's cross-validated lambdas
    for v in variants:
        key, decay, box_mode, blend = v[:4]
        lam = v[4] if len(v) > 4 else (None, None)
        if lam == "plain":
            lam = plain_lam.get(decay, (None, None))
        box_scale = v[5] if len(v) > 5 else 1.0
        # lambda is re-chosen by cross-validation on the training games for every
        # variant, the same way run.py fits the published ratings
        box = None
        if box_mode:
            if box_mode not in box_cache:
                from . import boxprior as BP
                prev_pbox = io.load_player_box(cfg.SeasonPaths(season - 1))
                model = BP.BoxModel().fit(BP.box_lines(prev_pbox), prev)
                lines = BP.box_lines(pbox, cutoff)
                pred = model.predict(lines)
                allb = {int(a): (float(r.orapm), float(r.drapm)) for a, r in pred.iterrows()}
                have = set(prev["athlete_id"].astype(int))
                box_cache["all"] = allb
                box_cache["new"] = {a: v for a, v in allb.items() if a not in have}
            box = box_cache["all"] if blend else box_cache["new"]
            box = {a: (o * box_scale, d * box_scale) for a, (o, d) in box.items()}
        if decay == 0.0 and not box_mode:
            c = rapm.fit_models(tr, col_of, non_d1_col, verbose=False)
        else:
            c = hprior.fit_prior_models(rapm, tr, col_of, non_d1_col, prev, lam[0], lam[1], decay=decay,
                                        verbose=False, box=box, box_blend=blend)
        if decay and not box_mode:
            plain_lam[decay] = (c["lam_margin"], c["lam_od"])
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
            hca_g = team_hca.get(h, lg_hca100) if lg_hca100 is not None else hca
            hs, as_ = P.project(hm, am, o, d, pace[h], pace[a], lg_pace, level, hca_g,
                                neutral=neutral.get(g, False))
            preds.append(hs - as_)
            acts.append(float(r.team_score - r.opponent_team_score))
        out["variants"][key] = P.summarize(np.array(preds), np.array(acts))
        out["variants"][key].update(decay=decay, box=box_mode, box_blend=blend,
                                    lam_margin=c["lam_margin"], lam_od=c["lam_od"])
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
