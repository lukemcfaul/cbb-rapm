"""Export model outputs for both leagues into the static site's data files.

The site (site/index.html + site/assets/) is a hand-written single-page app; this
module only writes its data, one folder per league-season:

    site/data/<w|m>/<season>/meta.js       constants for projections, validation, backtest
    site/data/<w|m>/<season>/players.js    every rated player, all models (columnar)
    site/data/<w|m>/<season>/teams.js      D1 teams: record, pace, rotation for projections, top lineups
    site/data/<w|m>/<season>/schedule.js   every game, played and upcoming
    site/data/<w|m>/<season>/box/<id>.js   one team's per-game minutes and points
    site/data/<w|m>/<season>/trends.js     first/second-half refits
    site/data/<w|m>/<season>/lineups.js    2- to 5-player combinations
    site/data/<w|m>/<season>/sim.js        Monte Carlo season simulations (current season; hoops.sim)
    site/data/<w|m>/<season>/marketeval.js model vs. betting market (current season; hoops.marketeval)
    site/data/<w|m>/history.js             each player's rating in every season
    site/data/<w|m>/tracker.js             forward pick ledger: picks recorded pregame (hoops.tracker)
    site/data/index.js                     which seasons exist

Each file is a script that calls FT.put(key, payload), so the site also works when
opened straight from disk (no fetch/CORS).

    python build_site.py
"""
from __future__ import annotations

import importlib
import json
import re
import shutil
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from . import profile as PR
from . import project as P
from . import rates as RT

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "site"
DATA = SITE / "data"
LEAGUES = {"wbb": "w", "mbb": "m"}
MODELS = ["ridge", "prior", "lasso", "enet"]
MODEL_LABELS = {
    "ridge": "Ridge (this season only)",
    "prior": "Ridge + prior (last season; box score for newcomers)",
    "lasso": "Lasso (sparse)",
    "enet": "Elastic net",
}
DECOMP = ["raw_off", "raw_def", "raw_net", "tm_off", "tm_def", "tm_net", "opp_off", "opp_def", "opp_net"]
LINEUP_MIN_POSS = 50
COMBO_MIN_POSS = {2: 100, 3: 75, 4: 50, 5: 50}


def _js(key: str, payload) -> str:
    return f"FT.put({json.dumps(key)},{json.dumps(payload, separators=(',', ':'), allow_nan=False)});\n"


def _write(path: Path, key: str, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_js(key, payload))


def _r(x, nd=2):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, nd) if np.isfinite(x) else None


def _s(x) -> str:
    return x if isinstance(x, str) else ""


def season_label(s: int) -> str:
    return f"{s - 1}–{str(s)[2:]}"


def league_ctx(league: str):
    pkg = f"{league}rapm"
    return (importlib.import_module(f"{pkg}.config"), importlib.import_module(f"{pkg}.io"))


def seasons_for(league: str) -> list[int]:
    cfg, _ = league_ctx(league)
    out = []
    for p in cfg.PROCESSED_DIR.glob("ratings_*.parquet"):
        m = re.fullmatch(r"ratings_(\d{4})\.parquet", p.name)
        if m:
            out.append(int(m.group(1)))
    return sorted(out)


# ---------------------------------------------------------------- players

def player_box_stats(pbox: pd.DataFrame) -> pd.DataFrame:
    played = pbox[~pbox["did_not_play"].fillna(False) & (pbox["minutes"].fillna(0) > 0)]
    g = played.sort_values("game_date").groupby("athlete_id")
    out = g.agg(
        gp=("game_id", "nunique"), mpg=("minutes", "mean"), ppg=("points", "mean"),
        rpg=("rebounds", "mean"), apg=("assists", "mean"),
        last_team=("team_id", "last"), jersey=("athlete_jersey", "last"),
        name=("athlete_display_name", "last"), pos=("athlete_position_abbreviation", "last"),
        has_headshot=("athlete_headshot_href", lambda s: bool(s.notna().any())),
    )
    return out


def export_players(league, season, cfg, pbox, outdir, ex=None):
    paths = cfg.SeasonPaths(season)
    base = pd.read_parquet(paths.ratings)
    box = player_box_stats(pbox)
    models = ["ridge"]
    frames = {"ridge": base.set_index("athlete_id")}
    for m in MODELS[1:]:
        p = paths.ratings_for(m)
        if p.exists():
            frames[m] = pd.read_parquet(p).set_index("athlete_id")
            models.append(m)

    cols = (["id", "name", "team_id", "pos", "jersey", "hs", "gp", "min", "mpg", "ppg", "rpg", "apg",
             "low", "rank"]
            + [f"{k}_{m}" for m in models for k in ("o", "d", "r")]
            + ["margin"] + DECOMP)
    xnum = {"wa": 2, "sfga": 0, "sq": 1, "sm": 1, "rim": 0, "mid": 0, "thr": 0, "ht": 0, "pro": 1, "prk": 0, "boxr": 1,
            **{c: 2 for c in PR.SKILL_COLS},
            **{c: 1 for c in RT.RATE_COLS}, **{c: 0 for c in RT.PCT_COLS}}
    xcols = [c for c in ["wa", *PR.SKILL_COLS, *RT.EXPORT_COLS, "sfga", "sq", "sm", "rim", "mid", "thr", "ht", "cls", "arch", "pro", "prk", "boxr"]
             if ex is not None and c in ex.columns]
    cols += xcols
    rows = []
    for aid, r in frames["ridge"].iterrows():
        b = box.loc[aid] if aid in box.index else None
        team_id = r["team_id"]
        if b is not None and pd.notna(b["last_team"]):
            team_id = b["last_team"]
        row = [
            int(aid), str(r["name"]) if pd.notna(r["name"]) else "",
            int(team_id) if pd.notna(team_id) else None,
            (r["position"] if pd.notna(r["position"]) else "") or "",
            (str(b["jersey"]) if b is not None and pd.notna(b["jersey"]) else ""),
            1 if (pd.notna(r.get("headshot")) and r.get("headshot")) else 0,
            int(r["games"]) if pd.notna(r["games"]) else 0,
            _r(r["minutes"], 0),
            _r(b["mpg"], 1) if b is not None else None,
            _r(b["ppg"], 1) if b is not None else None,
            _r(b["rpg"], 1) if b is not None else None,
            _r(b["apg"], 1) if b is not None else None,
            1 if r["low_sample"] else 0,
            int(r["rank"]),
        ]
        for m in models:
            f = frames[m]
            if aid in f.index:
                row += [_r(f.at[aid, "orapm"]), _r(f.at[aid, "drapm"]), _r(f.at[aid, "rapm"])]
            else:
                row += [None, None, None]
        row += [_r(r["rapm_margin"])] + [_r(r.get(k)) for k in DECOMP]
        for c in xcols:
            v = ex.at[aid, c]
            row.append((_s(v) if c == "cls" else int(v) if c == "arch" else _r(v, xnum[c])))
        rows.append(row)
    _write(outdir / "players.js", f"{LEAGUES[league]}/{season}/players", {"cols": cols, "rows": rows})
    return models, frames["ridge"]


# ---------------------------------------------------------------- teams

def _records(sched: pd.DataFrame, d1: set[int]) -> dict[int, dict]:
    fin = sched[sched["status_type_name"] == "STATUS_FINAL"]
    rec: dict[int, dict] = {}
    for r in fin.itertuples(index=False):
        try:
            h, a = int(r.home_id), int(r.away_id)
            hs, as_ = float(r.home_score), float(r.away_score)
        except (TypeError, ValueError):
            continue
        conf = bool(r.conference_competition) if pd.notna(r.conference_competition) else False
        for t, pf, pa in ((h, hs, as_), (a, as_, hs)):
            if t not in d1:
                continue
            d = rec.setdefault(t, dict(w=0, l=0, cw=0, cl=0, pf=0.0, pa=0.0, n=0))
            win = pf > pa
            d["w" if win else "l"] += 1
            if conf:
                d["cw" if win else "cl"] += 1
            d["pf"] += pf; d["pa"] += pa; d["n"] += 1
    return rec


def _top_lineups(stints: pd.DataFrame, team_id: int, last: dict[int, str], top_n: int = 5):
    frames = []
    for side, opp in (("home", "away"), ("away", "home")):
        sub = stints[stints[f"{side}_team_id"] == team_id]
        if sub.empty:
            continue
        frames.append(pd.DataFrame({
            "lineup": sub[f"{side}_lineup"].map(lambda l: tuple(sorted(int(a) for a in l))),
            "seconds": sub["seconds"], "pf": sub[f"{side}_pts"], "pa": sub[f"{opp}_pts"],
            "own": sub[f"{side}_poss"], "opp": sub[f"{opp}_poss"],
        }))
    if not frames:
        return []
    g = pd.concat(frames).groupby("lineup").sum()
    g = g[(g["own"] >= LINEUP_MIN_POSS) & (g["opp"] >= LINEUP_MIN_POSS)]
    if g.empty:
        return []
    g["ortg"] = 100 * g["pf"] / g["own"]
    g["drtg"] = 100 * g["pa"] / g["opp"]
    g["net"] = g["ortg"] - g["drtg"]
    g = g.sort_values("net", ascending=False).head(top_n)
    return [[list(lu), round((r.own + r.opp) / 2), round(r.seconds / 60),
             round(r.ortg, 1), round(r.drtg, 1), round(r.net, 1)] for lu, r in g.iterrows()]


def export_teams(league, season, cfg, io, pbox, tbox, sched, stints, ratings, outdir, prof=None):
    paths = cfg.SeasonPaths(season)
    teams = io.load_teams(paths)
    d1 = set(teams["team_id"].astype(int))
    pace, lg_pace = P.pace_table(tbox, d1)
    rec = _records(sched, d1)

    # actual efficiency (pts per 100 poss) from D1 team boxes
    tb = tbox[tbox["team_id"].isin(d1)].copy()
    tb["poss"] = P.team_possessions(tb)
    eff = tb.groupby("team_id").agg(pf=("team_score", "sum"), pa=("opponent_team_score", "sum"),
                                    poss=("poss", "sum"))

    # latest AP rank from the schedule (99 = unranked)
    sc = sched.sort_values("date")
    rank = {}
    for side in ("home", "away"):
        for tid, rk in zip(sc[f"{side}_id"], sc[f"{side}_current_rank"]):
            try:
                rank[int(tid)] = int(rk) if pd.notna(rk) and int(rk) <= 25 else None
            except (TypeError, ValueError):
                pass

    # rotation: players whose latest appearance is for the team; minutes = MPG
    played = pbox[~pbox["did_not_play"].fillna(False) & (pbox["minutes"].fillna(0) > 0)].copy()
    played["d"] = played["game_date"].astype(str).str[:10]
    team_dates = (pbox.assign(d=pbox["game_date"].astype(str).str[:10])
                  .drop_duplicates(["team_id", "game_id"]).groupby("team_id")["d"].apply(sorted).to_dict())
    last_team = played.sort_values("d").groupby("athlete_id")[["team_id", "d"]].last()
    st = played.groupby(["athlete_id", "team_id"]).agg(mpg=("minutes", "mean"), gp=("game_id", "nunique"),
                                                       last=("d", "max")).reset_index()
    st = st.merge(last_team["team_id"].rename("cur"), left_on="athlete_id", right_index=True)
    st = st[st["team_id"] == st["cur"]]

    last_names = {int(a): str(n).split()[-1] for a, n in zip(ratings.index, ratings["name"]) if pd.notna(n)}

    out = []
    for t in teams.itertuples(index=False):
        tid = int(t.team_id)
        r = rec.get(tid, dict(w=0, l=0, cw=0, cl=0, pf=0, pa=0, n=0))
        dates = team_dates.get(tid, [])
        roster = []
        for p in st[st["team_id"] == tid].itertuples(index=False):
            missed = sum(1 for d in dates if d > p.last)
            roster.append([int(p.athlete_id), round(float(p.mpg), 1), int(p.gp), missed])
        roster.sort(key=lambda x: -x[1])
        e = eff.loc[tid] if tid in eff.index else None
        out.append({
            "id": tid, "name": _s(t.display_name), "short": _s(getattr(t, "short_name", "")) or _s(t.display_name),
            "loc": _s(getattr(t, "location", "")), "abbr": _s(getattr(t, "abbreviation", "")),
            "color": _s(getattr(t, "color", "")), "conf": _s(getattr(t, "conference", "")),
            "w": r["w"], "l": r["l"], "cw": r["cw"], "cl": r["cl"],
            "margin": _r((r["pf"] - r["pa"]) / r["n"], 1) if r["n"] else None,
            "ortg": _r(100 * e["pf"] / e["poss"], 1) if e is not None and e["poss"] else None,
            "drtg": _r(100 * e["pa"] / e["poss"], 1) if e is not None and e["poss"] else None,
            "pace": _r(pace.get(tid, lg_pace), 1),
            "ap": rank.get(tid),
            "roster": roster,
            "lineups": [[[last_names.get(a, str(a)) for a in lu]] + rest
                        for lu, *rest in _top_lineups(stints, tid, last_names)],
        })
    if prof is not None:  # scouting reports
        try:
            ex, info, team_shots = prof
            box = player_box_stats(pbox)
            pl = ratings[["name", "rapm", "minutes"]].rename(columns={"minutes": "min"}).join(ex)
            pl["team_id"] = box["last_team"].reindex(pl.index).fillna(ratings["team_id"])
            pl["ppg"] = box["ppg"].reindex(pl.index); pl["mpg"] = box["mpg"].reindex(pl.index)
            names = [a["name"] for a in info.get("archetypes", [])]
            reports = PR.scouting_reports(out, PR.four_factors(tbox, d1), team_shots, pl, names, lg_pace)
            for t in out:
                t["report"] = reports.get(t["id"])
        except Exception as e:  # noqa: BLE001
            print(f"[site] scouting reports skipped: {e}")
    _write(outdir / "teams.js", f"{LEAGUES[league]}/{season}/teams",
           {"teams": out, "lg_pace": round(lg_pace, 2)})
    return d1, lg_pace


# ---------------------------------------------------------------- schedule / box

STATE = {"STATUS_FINAL": "F", "STATUS_SCHEDULED": "S", "STATUS_IN_PROGRESS": "S",
         "STATUS_HALFTIME": "S", "STATUS_END_PERIOD": "S", "STATUS_POSTPONED": "P",
         "STATUS_CANCELED": "C", "STATUS_DELAYED": "S"}


def export_schedule(league, season, sched, d1, outdir, lines=None):
    games, others = [], {}
    lines = lines if lines is not None else {}
    for r in sched.sort_values("date").itertuples(index=False):
        try:
            h, a = int(r.home_id), int(r.away_id)
        except (TypeError, ValueError):
            continue
        for tid, nm, logo in ((h, r.home_display_name, r.home_logo), (a, r.away_display_name, r.away_logo)):
            if tid not in d1:
                others[tid] = _s(nm)
        state = STATE.get(r.status_type_name, "S")
        fin = state == "F"
        games.append([
            int(r.game_id), str(r.date), h, a,
            1 if bool(r.neutral_site) else 0, state,
            int(float(r.home_score)) if fin and pd.notna(r.home_score) else None,
            int(float(r.away_score)) if fin and pd.notna(r.away_score) else None,
            1 if (pd.notna(r.conference_competition) and bool(r.conference_competition)) else 0,
            (r.broadcast_name or "") if isinstance(r.broadcast_name, str) else "",
            (r.notes_headline or "") if isinstance(r.notes_headline, str) else "",
            1 if r.season_type == 3 else 0,
            lines.get(int(r.game_id)),
        ])
    _write(outdir / "schedule.js", f"{LEAGUES[league]}/{season}/schedule", {
        "cols": ["id", "date", "home", "away", "neutral", "state", "hs", "as", "conf", "tv", "note", "post", "line"],
        "games": games, "others": {str(k): v for k, v in others.items()},
    })


def _margin_sd(cfg, season) -> float | None:
    """Residual spread of game margins from the newest backtest at or before `season`."""
    for s in range(season, season - 3, -1):
        p = cfg.PROCESSED_DIR / f"backtest_{s}.json"
        if p.exists():
            v = json.loads(p.read_text())["variants"]
            return float(np.mean([x["resid_sd"] for x in v.values() if x.get("resid_sd")]))
    return None


def export_shots(league, season, chart, ratings, pbox, outdir):
    """One file per team: each player's shot-chart bins (see shots.chart_bins)."""
    sdir = outdir / "shots"
    if sdir.exists():
        shutil.rmtree(sdir)
    if not chart:
        return
    box = player_box_stats(pbox)
    team = box["last_team"].reindex(ratings.index).fillna(ratings["team_id"])
    by_team: dict[int, dict] = {}
    for aid, bins in chart.items():
        t = team.get(aid)
        if pd.notna(t):
            by_team.setdefault(int(t), {})[str(aid)] = bins
    for t, d in by_team.items():
        _write(sdir / f"{t}.js", f"{LEAGUES[league]}/{season}/shots/{t}", d)


def export_odds(league, season, sched, outdir, latest):
    """Lines for upcoming games (current season only). Keeps the old file if ESPN is unreachable."""
    if not latest:
        return None
    from . import odds
    try:
        o = odds.upcoming(league, sched)
        _write(outdir / "odds.js", f"{LEAGUES[league]}/{season}/odds", o)
        print(f"[site] {league} odds: {len(o)} upcoming games with a line")
        return o
    except Exception as e:  # noqa: BLE001
        print(f"[site] {league} odds not updated: {type(e).__name__}")
        if not (outdir / "odds.js").exists():
            _write(outdir / "odds.js", f"{LEAGUES[league]}/{season}/odds", {})
        return None


def export_box(league, season, pbox, d1, outdir):
    bdir = outdir / "box"
    if bdir.exists():
        shutil.rmtree(bdir)
    played = pbox[~pbox["did_not_play"].fillna(False) & (pbox["minutes"].fillna(0) > 0)]
    for tid, g in played.groupby("team_id"):
        tid = int(tid)
        if tid not in d1:
            continue
        games = {}
        for gid, gg in g.groupby("game_id"):
            games[str(int(gid))] = [[int(r.athlete_id), int(r.minutes), int(r.points or 0)]
                                    for r in gg.sort_values("minutes", ascending=False).itertuples(index=False)]
        _write(bdir / f"{tid}.js", f"{LEAGUES[league]}/{season}/box/{tid}", games)


# ---------------------------------------------------------------- trends / lineups / history

def export_trends(league, season, cfg, outdir):
    paths = cfg.SeasonPaths(season)
    labels, players = [], {}
    if paths.phases.exists():
        ph = pd.read_parquet(paths.phases)
        lab = ph.drop_duplicates("phase").sort_values("phase")
        labels = [[r.start, r.end] for r in lab.itertuples(index=False)]
        for aid, grp in ph.sort_values("phase").groupby("athlete_id"):
            players[str(int(aid))] = [[_r(r.orapm), _r(r.drapm), _r(r.rapm), _r(r.minutes, 0)]
                                      for r in grp.itertuples(index=False)]
    _write(outdir / "trends.js", f"{LEAGUES[league]}/{season}/trends", {"labels": labels, "players": players})


def export_lineups(league, season, stints, ratings, outdir):
    last = {int(a): str(n).split()[-1] for a, n in zip(ratings.index, ratings["name"]) if pd.notna(n)}
    team_of = {int(a): int(t) for a, t in zip(ratings.index, ratings["team_id"]) if pd.notna(t)}
    agg: dict[tuple, list] = {}
    for s in stints.itertuples(index=False):
        for tid, lu, pf, pa, own, opp in (
            (s.home_team_id, s.home_lineup, s.home_pts, s.away_pts, s.home_poss, s.away_poss),
            (s.away_team_id, s.away_lineup, s.away_pts, s.home_pts, s.away_poss, s.home_poss),
        ):
            five = sorted(int(a) for a in lu)
            for k in (2, 3, 4, 5):
                for c in combinations(five, k):
                    a = agg.setdefault((int(tid), c), [0.0] * 5)
                    a[0] += s.seconds; a[1] += pf; a[2] += pa; a[3] += own; a[4] += opp
    combos: dict[str, list] = {}
    for (tid, c), (sec, pf, pa, own, opp) in agg.items():
        k = len(c)
        if own < COMBO_MIN_POSS[k] or opp < COMBO_MIN_POSS[k]:
            continue
        if not any(team_of.get(a) == tid for a in c):
            continue
        o, d = 100 * pf / own, 100 * pa / opp
        combos.setdefault(str(tid), []).append(
            [k, " · ".join(sorted(last.get(a, str(a)) for a in c)), round((own + opp) / 2),
             round(sec / 60), round(o, 1), round(d, 1), round(o - d, 1)])
    for v in combos.values():
        v.sort(key=lambda r: -r[6])
    _write(outdir / "lineups.js", f"{LEAGUES[league]}/{season}/lineups", {"combos": combos})


def export_history(league, seasons, cfg):
    frames = []
    for s in seasons:
        r = pd.read_parquet(cfg.SeasonPaths(s).ratings,
                            columns=["athlete_id", "season", "team_id", "team", "games", "minutes",
                                     "orapm", "drapm", "rapm", "rank"])
        frames.append(r)
    df = pd.concat(frames).sort_values(["athlete_id", "season"])
    hist = {}
    for aid, g in df.groupby("athlete_id"):
        hist[str(int(aid))] = [[int(r.season), _s(r.team),
                                int(r.games) if pd.notna(r.games) else 0, _r(r.minutes, 0),
                                _r(r.orapm), _r(r.drapm), _r(r.rapm), int(r["rank"])]
                               for _, r in g.iterrows()]
    _write(DATA / LEAGUES[league] / "history.js", f"{LEAGUES[league]}/history", hist)


# ---------------------------------------------------------------- meta

def export_meta(league, season, cfg, models, lg_pace, sched, updated, outdir, info=None):
    paths = cfg.SeasonPaths(season)
    val = json.loads(paths.validation_report.read_text())
    bt_path = cfg.PROCESSED_DIR / f"backtest_{season}.json"
    bt = json.loads(bt_path.read_text()) if bt_path.exists() else None
    proj_model = "prior" if "prior" in models else "ridge"
    sd = 12.0
    if bt:
        from .prior import DECAY
        key = "ridge"
        if proj_model == "prior":
            key = next((k for k, v in bt["variants"].items()
                        if v.get("decay") == DECAY[league] and v.get("box") == "new"), f"prior_{DECAY[league]}")
        sd = bt["variants"].get(key, {}).get("resid_sd", sd)
    consts = {}
    for m, c in val.get("non_d1", {}).items():
        consts[m] = {"level": round(c["intercept_od"] + c["hca_od"] / 2, 2), "hca": round(c["hca_od"], 2),
                     "nd1_o": round(c["orapm"], 2), "nd1_d": round(c["drapm"], 2)}
    # per-team home court (hoops.hca game-score fit) on the per-100 scale the
    # projection uses: home pts/100 get +hca_team[home]/2, away -hca_team[home]/2.
    # Absent (no hca.json yet), the front end falls back to consts[m].hca.
    hca100, hca_team = None, None
    hca_path = cfg.PROCESSED_DIR / "hca.json"
    if hca_path.exists():
        from . import hca as hca_mod
        lg100, team100 = hca_mod.team_hca100(json.loads(hca_path.read_text()), lg_pace)
        hca100, hca_team = lg100, {str(t): v for t, v in team100.items()}
    lr = val.get("lineups", {})
    fin = sched[sched["status_type_name"] == "STATUS_FINAL"]
    coverage = None
    if lr.get("n_games") and lr.get("n_excluded", 0) / lr["n_games"] > 0.2 and lr.get("included_date_range"):
        d0, d1 = lr["included_date_range"]
        coverage = {"games": lr.get("included_games"), "of": lr["n_games"], "start": d0, "end": d1}
    payload = {
        "league": LEAGUES[league], "season": season, "label": season_label(season),
        "models": [{"key": m, "label": MODEL_LABELS[m]} for m in models],
        "proj_model": proj_model,
        "prior_weight": __import__("hoops.prior", fromlist=["DECAY"]).DECAY[league] if "prior" in models else None, "consts": consts, "sd": round(sd, 2), "lg_pace": round(lg_pace, 2),
        "hca100": hca100, "hca_team": hca_team,
        "periods": 4 if league == "wbb" else 2,
        "coverage": coverage,
        "profile": info or {},
        "box_prior": val.get("box_prior"),
        "validation": {
            "corr_margin": _r(val["team_sanity"]["pearson_rapm_vs_net_margin"], 3),
            "corr_win": _r(val["team_sanity"]["pearson_rapm_vs_win_pct"], 3),
            "mae_min": _r(lr.get("mean_mae_minutes"), 2),
            "games": lr.get("n_games"), "excluded": lr.get("n_excluded"),
            "stints": int(val["model"]["n_stints"]),
            "lam_margin": val["model"]["lam_margin"], "lam_od": val["model"]["lam_od"],
            "hca_margin": _r(val["model"]["hca_margin"], 2),
            "date_range": lr.get("included_date_range"),
            "models": {k: {kk: _r(vv, 3) for kk, vv in v.items()} for k, v in val.get("model_comparison", {}).items()},
        },
        "backtest": bt,
        "games_played": int(len(fin)),
        "last_game": str(fin["date"].max())[:10] if len(fin) else None,
        "updated": updated,
    }
    _write(outdir / "meta.js", f"{LEAGUES[league]}/{season}/meta", payload)


def build_all(skip_lineups: bool = False, only: list[int] | None = None,
              skip_sims: bool = False, n_sims: int = 10_000) -> None:
    """Export every league-season (or just the seasons in `only`, keeping the
    other seasons' files as they are). History and the index always cover all."""
    DATA.mkdir(parents=True, exist_ok=True)
    updated = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    index = {}
    # team-specific home court (pooled over every season with a schedule) comes
    # first: export_meta, hoops.sim and the projections all read the fresh table
    from . import hca
    for league, code in LEAGUES.items():
        cfg, _ = league_ctx(league)
        try:
            res = hca.fit(league, hca.default_seasons(seasons_for(league)))
            _write(DATA / code / "hca.js", f"{code}/hca", res)
            cfg.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
            (cfg.PROCESSED_DIR / "hca.json").write_text(json.dumps(res, indent=1))
            print(f"[site] {league} home court: league {res['common']} pts over {res['games']} games")
        except Exception as e:  # noqa: BLE001
            print(f"[site] {league} home court skipped: {e}")
    for league, code in LEAGUES.items():
        cfg, io = league_ctx(league)
        seasons = seasons_for(league)
        index[code] = seasons
        for season in seasons:
            if only and season not in only:
                continue
            print(f"[site] {league} {season}")
            paths = cfg.SeasonPaths(season)
            outdir = DATA / code / str(season)
            pbox = io.load_player_box(paths)
            tbox = io.load_team_box(paths)
            sched = pd.read_parquet(paths.pbp.parent / f"schedule_{season}.parquet")
            stints = pd.read_parquet(paths.stints)
            ex = info = chart = None
            prof = None
            try:
                ridge = pd.read_parquet(paths.ratings).set_index("athlete_id")
                pp = paths.ratings_for("prior")
                proj = pd.read_parquet(pp).set_index("athlete_id") if pp.exists() else ridge
                d1_ = io.d1_team_ids(paths)
                pace_, lgp_ = P.pace_table(tbox, d1_)
                ex, info, chart, team_shots, _ = PR.build(league, season, cfg, io, pbox, tbox, sched, ridge, proj,
                                                          _margin_sd(cfg, season), pace_, lgp_, stints=stints)
                prof = (ex, info, team_shots)
            except Exception as e:  # noqa: BLE001
                print(f"[site] player profiles skipped: {e}")
            models, ratings = export_players(league, season, cfg, pbox, outdir, ex)
            d1, lg_pace = export_teams(league, season, cfg, io, pbox, tbox, sched, stints, ratings, outdir, prof)
            export_shots(league, season, chart, ratings, pbox, outdir)
            lines = {}
            try:  # the line ESPN listed for games already played (in the play-by-play feed)
                from .vegas import lines as _lines
                lines = {int(g): round(float(v), 1) for g, v in _lines(paths.pbp).items()}
            except Exception:  # noqa: BLE001
                pass
            export_schedule(league, season, sched, d1, outdir, lines)
            cur_odds = export_odds(league, season, sched, outdir, latest=season == seasons[-1])
            if season == seasons[-1] and not skip_sims:
                mi = None
                try:  # Monte Carlo season simulations (sim.js)
                    from . import sim as hsim
                    mi = hsim.export_sim(league, season, cfg, io, pbox, tbox, sched, outdir,
                                         n_sims=n_sims)
                except Exception as e:  # noqa: BLE001
                    print(f"[site] {league} season sims skipped: {e}")
                try:  # model vs. betting market (marketeval.js)
                    from . import marketeval as hmarket
                    hmarket.export_marketeval(league, season, cfg, io, pbox, tbox, sched,
                                              outdir, odds=cur_odds, mi=mi)
                except Exception as e:  # noqa: BLE001
                    print(f"[site] {league} market eval skipped: {e}")
                try:  # projected NCAA field + bracket simulation (bracket.js)
                    from . import bracket as hbracket
                    hbracket.export_bracket(league, season, cfg, io, pbox, tbox, sched,
                                            outdir, n_sims=n_sims, mi=mi)
                except Exception as e:  # noqa: BLE001
                    print(f"[site] {league} bracketology skipped: {e}")
                try:  # nightly recap: performances + surprises (brief.js)
                    from . import brief as hbrief
                    hbrief.export_brief(league, season, cfg, io, pbox, tbox, sched,
                                        outdir, mi=mi)
                except Exception as e:  # noqa: BLE001
                    print(f"[site] {league} daily brief skipped: {e}")
            export_box(league, season, pbox, d1, outdir)
            export_trends(league, season, cfg, outdir)
            if not skip_lineups or not (outdir / "lineups.js").exists():
                export_lineups(league, season, stints, ratings, outdir)
            export_meta(league, season, cfg, models, lg_pace, sched, updated, outdir, info)
        export_history(league, seasons, cfg)
        mk = cfg.PROCESSED_DIR / "market.json"
        if mk.exists():
            _write(DATA / code / "market.js", f"{code}/market", json.loads(mk.read_text()))
        try:  # forward pick ledger (tracker.js) — written by `python -m hoops.tracker`
            from . import tracker as htracker
            htracker.export_tracker(league, DATA / code)
        except Exception as e:  # noqa: BLE001
            print(f"[site] {league} pick tracker skipped: {e}")
    partial = {}
    for league, code in LEAGUES.items():
        cfg, _ = league_ctx(league)
        for season in index[code]:
            lr = json.loads(cfg.SeasonPaths(season).lineup_report.read_text())
            if lr.get("n_games") and lr.get("n_excluded", 0) / lr["n_games"] > 0.2:
                partial.setdefault(code, []).append(season)
    _write(DATA / "index.js", "index", {"seasons": index, "updated": updated, "partial": partial,
                                        "transfers": {"w": [2026]}})
    print(f"[site] wrote {DATA.relative_to(ROOT)}")
