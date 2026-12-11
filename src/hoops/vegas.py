"""Compare the projections with the betting spread, out of sample.

ESPN's play-by-play feed carries the point spread its betting partner listed for each
game (home_team_spread: points the home team is favored by). For each weekly window
the site's model (ridge + last-season prior + box-score prior for newcomers) is refit
on games before the window and used to project every D1-vs-D1 game in it, then
compared with the line and the final margin on games that have a line.

Two minutes modes:
  dressed  pre-window average minutes of the players who actually played that game
           (the line also knows who's out, so this is the like-for-like comparison)
  roster   everyone on the roster at their average, no injury information (what the
           site shows before you mark anyone out)

    cd src && python -m hoops.vegas --league mbb --season 2027
"""
from __future__ import annotations

import argparse
import importlib
import json
import warnings

import numpy as np
import pandas as pd

from . import boxprior as BP
from . import prior as hprior
from . import project as P

warnings.filterwarnings("ignore")

WINDOWS = [("2026-11-15", "2026-11-22"), ("2026-11-22", "2026-11-29"), ("2026-11-29", "2026-12-06")]
EDGES = [0, 2, 4, 6, 8]


def lines(pbp_path) -> pd.DataFrame:
    p = pd.read_parquet(pbp_path, columns=["game_id", "game_spread_available", "home_team_spread", "game_play_number"])
    g = p.sort_values("game_play_number").groupby("game_id").last()
    g = g[g["game_spread_available"] == True]  # noqa: E712
    return g["home_team_spread"].astype(float).rename("line")


def run(league: str, season: int, windows=None, line_csv: str | None = None, line_col: str = "close",
        kind: str = "ridge", use_prior: bool = True) -> dict:
    """windows: list of (start, end) dates; line_csv: optional file of lines
    (game_id, open, close as home-team point spreads, negative = home favored)."""
    windows = windows or WINDOWS
    io = importlib.import_module(f"{league}rapm.io")
    rapm = importlib.import_module(f"{league}rapm.rapm")
    cfg = importlib.import_module(f"{league}rapm.config")
    paths, prevp = cfg.SeasonPaths(season), cfg.SeasonPaths(season - 1)
    stints = pd.read_parquet(paths.stints)
    pbox, tbox = io.load_player_box(paths), io.load_team_box(paths)
    d1 = io.d1_team_ids(paths)
    has_prev = prevp.ratings.exists() and use_prior
    prev = pd.read_parquet(prevp.ratings) if has_prev else None
    if has_prev:
        if not prevp.player_box.exists():
            from .fetch import download, url_for
            download(url_for(league, "player_box", season - 1), prevp.player_box)
        bmodel = BP.BoxModel().fit(BP.box_lines(io.load_player_box(prevp)), prev)
        have = set(prev["athlete_id"].astype(int))
    for df in (pbox, tbox):
        df["date"] = df["game_date"].astype(str).str[:10]
    gdate = pbox.drop_duplicates("game_id").set_index("game_id")["date"].to_dict()
    sc = pd.read_parquet(paths.pbp.parent / f"schedule_{season}.parquet", columns=["game_id", "neutral_site"])
    neutral = dict(zip(sc["game_id"].astype(int), sc["neutral_site"].fillna(False).astype(bool)))
    if line_csv:
        lc = pd.read_csv(line_csv)
        lc = lc.dropna(subset=[line_col])
        # file stores the home team's point spread (negative = home favored); flip to a margin
        line = pd.Series(-lc[line_col].astype(float).to_numpy(), index=lc["game_id"].astype(int))
    else:
        line = lines(paths.pbp)

    rows = []
    for start, end in windows:
        tr = stints[stints["game_id"].isin({g for g, d in gdate.items() if d < start})].reset_index(drop=True)
        pre = pbox[pbox["date"] < start]
        played = pre[~pre["did_not_play"].fillna(False) & (pre["minutes"].fillna(0) > 0)]
        team = played.groupby("athlete_id")["team_id"].agg(lambda s: s.mode().iloc[0]).astype(int).to_dict()
        last_team = played.sort_values("date").groupby("athlete_id")["team_id"].last().astype(int)
        mpg = played.groupby("athlete_id")["minutes"].mean().to_dict()
        roster = {t: list(g.index) for t, g in last_team.groupby(last_team)}
        col_of, nd1, _ = rapm.build_player_index(tr, team, d1)
        if has_prev:  # the site's model: last-season prior + box-score prior for newcomers
            if kind == "ridge":
                c0 = hprior.fit_prior_models(rapm, tr, col_of, nd1, prev, decay=hprior.DECAY[league], verbose=False)
            else:  # lasso / elastic net use calibrated alphas, so skip the ridge cross-validation
                c0 = {"lam_margin": 1000.0, "lam_od": 1000.0}
            # (ridge CV picks the penalty; lasso / elastic net use their calibrated alphas)
            lb = BP.box_lines(pbox, start)
            pred = bmodel.predict(lb[~lb.index.isin(have)])
            box = {int(a): (float(r.orapm), float(r.drapm)) for a, r in pred.iterrows()}
            c = hprior.fit_prior_models(rapm, tr, col_of, nd1, prev, c0["lam_margin"], c0["lam_od"],
                                        decay=hprior.DECAY[league], verbose=False, box=box, kind=kind)
        else:  # single-season fit (women's 2025-26 has no previous season to use as a prior)
            c = rapm.fit_models_multi(tr, col_of, nd1, verbose=False, models=[kind])[kind]
        o = {a: float(c["orapm"][i]) for a, i in col_of.items()}
        d = {a: float(c["drapm"][i]) for a, i in col_of.items()}
        level, hca = c["intercept_od"] + c["hca_od"] / 2, c["hca_od"]
        pace, lg = P.pace_table(tbox[tbox["date"] < start], d1)

        win = tbox[(tbox["date"] >= start) & (tbox["date"] < end) & tbox["team_id"].isin(d1)
                   & tbox["opponent_team_id"].isin(d1) & (tbox["team_home_away"] == "home")]
        gb = pbox[(pbox["date"] >= start) & (pbox["date"] < end)]
        gb = gb[~gb["did_not_play"].fillna(False) & (gb["minutes"].fillna(0) > 0)]
        dressed = gb.groupby(["game_id", "team_id"])["athlete_id"].apply(list).to_dict()
        for r in win.itertuples(index=False):
            g, h, a = int(r.game_id), int(r.team_id), int(r.opponent_team_id)
            if h not in pace or a not in pace:
                continue
            out = {"game_id": g, "window": start, "actual": float(r.team_score - r.opponent_team_score),
                   "line": float(line.get(g, np.nan))}
            for mode in ("dressed", "roster"):
                hp = dressed.get((g, h)) if mode == "dressed" else roster.get(h)
                ap = dressed.get((g, a)) if mode == "dressed" else roster.get(a)
                if not hp or not ap:
                    out[mode] = np.nan
                    continue
                hm = P.allocate_minutes({p: mpg.get(p, 5.0) for p in hp})
                am = P.allocate_minutes({p: mpg.get(p, 5.0) for p in ap})
                hs, as_ = P.project(hm, am, o, d, pace[h], pace[a], lg, level, hca, neutral=neutral.get(g, False))
                out[mode] = hs - as_
            rows.append(out)
        print(f"  {league} window {start}: {sum(1 for x in rows if x['window'] == start)} games", flush=True)
    df = pd.DataFrame(rows)
    res = summarize(df, league, season) if df["line"].notna().sum() > 10 else {"league": league, "season": season}
    res["windows"] = windows
    res["model"] = f"{kind}+prior+box" if has_prev else kind
    res["line_source"] = line_csv and f"{line_csv}:{line_col}" or "espn pbp"
    return res, df


def _acc(pred, act):
    e = act - pred
    return {"mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))),
            "winner": float(np.mean(np.sign(pred) == np.sign(act)))}


def summarize(df: pd.DataFrame, league: str, season: int) -> dict:
    res = {"league": league, "season": season, "windows": WINDOWS}
    lg = df.dropna(subset=["line", "dressed", "roster"])
    lg = lg[lg["actual"] != 0]
    res["n_with_line"] = int(len(lg))
    res["line"] = _acc(lg["line"].to_numpy(), lg["actual"].to_numpy())
    for mode in ("dressed", "roster"):
        res[mode] = _acc(lg[mode].to_numpy(), lg["actual"].to_numpy())
        res[mode]["corr_with_line"] = float(np.corrcoef(lg[mode], lg["line"])[0, 1])
        blend = 0.5 * lg[mode] + 0.5 * lg["line"]
        res[mode]["blend_50_50"] = _acc(blend.to_numpy(), lg["actual"].to_numpy())
        # does the model add anything the line doesn't have? actual ~ a + b*line + c*model
        X = np.column_stack([np.ones(len(lg)), lg["line"], lg[mode]])
        coef, *_ = np.linalg.lstsq(X, lg["actual"].to_numpy(), rcond=None)
        resid = lg["actual"].to_numpy() - X @ coef
        cov = np.linalg.inv(X.T @ X) * resid.var(ddof=3)
        res[mode]["regression"] = {"line": float(coef[1]), "model": float(coef[2]),
                                   "model_se": float(np.sqrt(cov[2, 2]))}
        # against the spread: bet the side the model prefers when it disagrees by >= edge
        ats = []
        diff = lg[mode] - lg["line"]
        cover = lg["actual"] - lg["line"]
        for e in EDGES:
            m = (diff.abs() >= max(e, 0.01)) & (cover != 0)
            wins = int((np.sign(diff[m]) == np.sign(cover[m])).sum())
            n = int(m.sum())
            ats.append({"edge": e, "bets": n, "wins": wins, "pct": wins / n if n else None})
        res[mode]["ats"] = ats
    # model-only accuracy on every game (incl. those without a line)
    allg = df.dropna(subset=["dressed"])
    res["all_games"] = {"n": int(len(allg)), **_acc(allg["dressed"].to_numpy(), allg["actual"].to_numpy())}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", required=True)
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--windows", nargs="*", help="start dates; each window runs to the next (last one: +7 days)")
    ap.add_argument("--lines", help="csv of lines (game_id, open, close)")
    ap.add_argument("--line-col", default="close")
    ap.add_argument("--tag", default="")
    ap.add_argument("--kind", default="ridge", choices=["ridge", "lasso", "enet"])
    ap.add_argument("--no-prior", action="store_true")
    a = ap.parse_args()
    windows = None
    if a.windows:
        ds = list(a.windows)
        ends = ds[1:] + [str((pd.Timestamp(ds[-1]) + pd.Timedelta(days=7)).date())]
        windows = list(zip(ds, ends))
    res, df = run(a.league, a.season, windows, a.lines, a.line_col, a.kind, not a.no_prior)
    cfg = importlib.import_module(f"{a.league}rapm.config")
    tag = f"_{a.tag}" if a.tag else ""
    (cfg.PROCESSED_DIR / f"vegas_{a.season}{tag}.json").write_text(json.dumps(res, indent=2))
    df.to_csv(cfg.PROCESSED_DIR / f"vegas_{a.season}{tag}_games.csv", index=False)
    print(json.dumps({k: v for k, v in res.items() if k not in ("windows",)}, indent=1))


if __name__ == "__main__":
    main()
