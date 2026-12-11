"""Monte Carlo season simulations from the site's projection model.

For one league-season, build each team's strength exactly as the site's game
projections do (project.py: roster at season-average minutes filling 200,
O = sum ORAPM*min/40, D = sum DRAPM*min/40, pts/100 = level +- HCA_home/2 + O - D
with the home team's own home-court edge from hoops.hca, possessions from the
pace table, win prob = normal CDF(margin / sd)), then play
out every still-scheduled game N times with one joint Bernoulli draw per game
per simulation. Because every simulation plays the same games, within-conference
outcomes are properly correlated (a head-to-head win is the other team's loss).

Outputs, per D1 team: projected final wins (mean, sd, percentiles, full win
distribution), conference regular-season record, P(best conference record) and
P(top-4 conference finish). Standings ties are broken uniformly at random in
each simulation, which splits the probability evenly among tied teams in
expectation. Written to site/data/<l>/<season>/sim.js (key "<l>/<season>/sim").

    cd src && python -m hoops.sim --league wbb --season 2027 [--n 10000]
"""
from __future__ import annotations

import argparse
import importlib
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import project as P

N_SIMS = 10_000
PCTS = (5, 25, 50, 75, 95)
DEFAULT_SD = 12.0
# game states that still count as playable (site.STATE maps these to "S")
PLAYABLE = {"STATUS_SCHEDULED", "STATUS_IN_PROGRESS", "STATUS_HALFTIME",
            "STATUS_END_PERIOD", "STATUS_DELAYED"}
LEAGUES = {"wbb": "w", "mbb": "m"}


# ---------------------------------------------------------------- model view

def proj_sd(cfg, league: str, season: int, model: str) -> float:
    """Residual SD of game margins for the projection model (same pick as meta.js)."""
    p = cfg.PROCESSED_DIR / f"backtest_{season}.json"
    if not p.exists():
        return DEFAULT_SD
    variants = json.loads(p.read_text())["variants"]
    if model == "prior":
        from .prior import DECAY
        for v in variants.values():
            if v.get("decay") == DECAY[league] and v.get("box") == "new" and v.get("resid_sd"):
                return float(v["resid_sd"])
    v = variants.get("ridge", {})
    return float(v["resid_sd"]) if v.get("resid_sd") else DEFAULT_SD


def model_inputs(league: str, season: int, cfg, io, pbox: pd.DataFrame,
                 tbox: pd.DataFrame) -> dict:
    """Everything the projection model knows: per-team strengths, constants, pace.

    Team strength is "roster mode" (what the site shows before anyone is marked
    out): every player whose latest appearance is for the team, at season-average
    minutes, scaled to fill 200.
    """
    paths = cfg.SeasonPaths(season)
    val = json.loads(paths.validation_report.read_text())
    model = "prior" if (paths.ratings_for("prior").exists() and "prior" in val.get("non_d1", {})) \
        else "ridge"
    c = val["non_d1"][model]
    level, hca = float(c["intercept_od"]) + float(c["hca_od"]) / 2.0, float(c["hca_od"])
    r = pd.read_parquet(paths.ratings_for(model), columns=["athlete_id", "orapm", "drapm"])
    o = dict(zip(r["athlete_id"].astype(int), r["orapm"].astype(float)))
    d = dict(zip(r["athlete_id"].astype(int), r["drapm"].astype(float)))
    d1 = io.d1_team_ids(paths)
    pace, lg_pace = P.pace_table(tbox, d1)

    # per-team home court from the multi-season game-score fit (hoops.hca), in
    # per-100 units; falls back to the O/D fit's home coefficient if absent
    hca_team: dict[int, float] = {}
    hca_path = cfg.PROCESSED_DIR / "hca.json"
    if hca_path.exists():
        from . import hca as hca_mod
        lg100, hca_team = hca_mod.team_hca100(json.loads(hca_path.read_text()), lg_pace)
        hca = lg100

    played = pbox[~pbox["did_not_play"].fillna(False) & (pbox["minutes"].fillna(0) > 0)].copy()
    played["d"] = played["game_date"].astype(str).str[:10]
    mpg = {int(a): float(m) for a, m in played.groupby("athlete_id")["minutes"].mean().items()}
    last_team = played.sort_values("d").groupby("athlete_id")["team_id"].last().astype(int)
    roster = {int(t): [int(a) for a in g.index] for t, g in last_team.groupby(last_team)}
    off, dee = {}, {}
    for t in d1:
        ps = roster.get(t, [])
        mins = P.allocate_minutes({a: mpg.get(a, 5.0) for a in ps}) if ps else {}
        off[t], dee[t] = P.team_strength(mins, o, d)
    return {"model": model, "level": level, "hca": hca, "hca_team": hca_team,
            "sd": proj_sd(cfg, league, season, model),
            # a full lineup of the shared non-D1 column (five 40-minute slots)
            "nd1_off": 5.0 * float(c["orapm"]), "nd1_def": 5.0 * float(c["drapm"]),
            "d1": d1, "off": off, "def": dee, "o": o, "d": d,
            "mpg": mpg, "roster": roster, "pace": pace, "lg_pace": lg_pace}


def game_projection(mi: dict, home: int, away: int, neutral: bool,
                    oh: float | None = None, dh: float | None = None,
                    oa: float | None = None, da: float | None = None) -> tuple[float, float]:
    """Projected (home margin, total points). Non-D1 sides use the shared non-D1
    column for all five slots and league-average pace, exactly as the site does.
    Pass oh/dh (oa/da) to override a team's roster strength (e.g. dressed lineups)."""
    d1 = mi["d1"]
    oh = mi["off"].get(home, mi["nd1_off"]) if oh is None else oh
    dh = mi["def"].get(home, mi["nd1_def"]) if dh is None else dh
    oa = mi["off"].get(away, mi["nd1_off"]) if oa is None else oa
    da = mi["def"].get(away, mi["nd1_def"]) if da is None else da
    ph = mi["pace"].get(home, mi["lg_pace"]) if home in d1 else mi["lg_pace"]
    pa = mi["pace"].get(away, mi["lg_pace"]) if away in d1 else mi["lg_pace"]
    # same math as P.project, with the minute-weighted strengths already summed;
    # the HCA term is the home team's own edge (league value if unlisted)
    bump = 0.0 if neutral else mi.get("hca_team", {}).get(home, mi["hca"]) / 2.0
    poss = ph * pa / mi["lg_pace"]
    h100 = mi["level"] + bump + oh - da
    a100 = mi["level"] - bump + oa - dh
    return (h100 - a100) * poss / 100.0, (h100 + a100) * poss / 100.0


# ---------------------------------------------------------------- simulation core

def simulate_wins(p_home: np.ndarray, home_idx: np.ndarray, away_idx: np.ndarray,
                  n_teams: int, n_sims: int = N_SIMS, rng: np.random.Generator | None = None,
                  chunk: int = 2000) -> np.ndarray:
    """Play every game in every simulation; return (n_sims, n_teams) win counts.

    p_home[g] is the home win probability; home_idx/away_idx map each game to a
    tracked team column (-1 = untracked, e.g. a non-D1 opponent). Vectorized:
    Bernoulli draws (n_sims, n_games) times a one-hot (n_games, n_teams) map.
    """
    rng = rng or np.random.default_rng()
    g = len(p_home)
    wins = np.zeros((n_sims, n_teams), np.float32)
    if g == 0:
        return wins.astype(np.int32)
    h = np.zeros((g, n_teams), np.float32)
    a = np.zeros((g, n_teams), np.float32)
    rows = np.arange(g)
    mh, ma = home_idx >= 0, away_idx >= 0
    h[rows[mh], home_idx[mh]] = 1.0
    a[rows[ma], away_idx[ma]] = 1.0
    hm = h - a
    base = a.sum(axis=0)  # if the home side wins nothing, every away side wins
    p = p_home.astype(np.float32)
    for s in range(0, n_sims, chunk):
        n = min(chunk, n_sims - s)
        b = (rng.random((n, g), dtype=np.float32) < p).astype(np.float32)
        wins[s:s + n] = b @ hm + base
    return np.rint(wins).astype(np.int32)


def team_summary(wins: np.ndarray) -> dict:
    """Summary of one team's simulated win totals: mean, sd, percentiles, distribution."""
    pct = np.percentile(wins, PCTS)
    lo, hi = int(wins.min()), int(wins.max())
    counts = np.bincount(wins - lo, minlength=hi - lo + 1)
    return {"mean": float(wins.mean()), "sd": float(wins.std()),
            "pct": [int(round(x)) for x in pct],
            "lo": lo, "dist": (counts / len(wins)).tolist()}


def conf_standings(conf_wins: np.ndarray, conf_tot: np.ndarray,
                   groups: dict[str, list[int]],
                   rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """P(best conference regular-season record) and P(top-4 finish) per team.

    conf_wins: (n_sims, n_teams) final conference wins; conf_tot: (n_teams,) total
    conference games (fixed). Standings use winning percentage; ties are broken
    uniformly at random in each simulation (a tiny random jitter), which splits
    the probability evenly among tied teams in expectation.
    """
    rng = rng or np.random.default_rng()
    n_sims, n_teams = conf_wins.shape
    pct = conf_wins / np.maximum(conf_tot, 1)[None, :]
    title = np.zeros(n_teams)
    top4 = np.zeros(n_teams)
    for idx in groups.values():
        idx = np.asarray(idx)
        k = len(idx)
        sub = pct[:, idx] + rng.random((n_sims, k)) * 1e-9
        best = np.argmax(sub, axis=1)
        title[idx] = np.bincount(best, minlength=k) / n_sims
        if k <= 4:
            top4[idx] = 1.0
        else:
            fourth = np.partition(sub, k - 4, axis=1)[:, k - 4]
            top4[idx] = (sub >= fourth[:, None]).mean(axis=0)
    return title, top4


# ---------------------------------------------------------------- export

def _records(sched: pd.DataFrame, d1: set[int]) -> dict[int, dict]:
    """Current records from final games: overall, and regular-season conference."""
    fin = sched[sched["status_type_name"] == "STATUS_FINAL"]
    rec: dict[int, dict] = {}
    for r in fin.itertuples(index=False):
        try:
            h, a = int(r.home_id), int(r.away_id)
            hs, as_ = float(r.home_score), float(r.away_score)
        except (TypeError, ValueError):
            continue
        conf = (pd.notna(r.conference_competition) and bool(r.conference_competition)
                and r.season_type != 3)
        for t, win in ((h, hs > as_), (a, as_ > hs)):
            if t not in d1:
                continue
            d = rec.setdefault(t, {"w": 0, "l": 0, "cw": 0, "cl": 0})
            d["w" if win else "l"] += 1
            if conf:
                d["cw" if win else "cl"] += 1
    return rec


def remaining_games(sched: pd.DataFrame, d1: set[int]) -> list[dict]:
    """Still-playable games involving at least one D1 team."""
    out = []
    for r in sched.sort_values("date").itertuples(index=False):
        if r.status_type_name not in PLAYABLE:
            continue
        try:
            h, a = int(r.home_id), int(r.away_id)
        except (TypeError, ValueError):
            continue
        if h not in d1 and a not in d1:
            continue
        out.append({"home": h, "away": a,
                    "neutral": bool(r.neutral_site) if pd.notna(r.neutral_site) else False,
                    "conf": (pd.notna(r.conference_competition) and bool(r.conference_competition)
                             and r.season_type != 3)})
    return out


def run(league: str, season: int, cfg, io, pbox, tbox, sched,
        n_sims: int = N_SIMS, seed: int | None = None, mi: dict | None = None) -> tuple[dict, dict]:
    """Simulate the remaining season; returns (payload, model inputs)."""
    mi = mi or model_inputs(league, season, cfg, io, pbox, tbox)
    paths = cfg.SeasonPaths(season)
    teams = io.load_teams(paths)
    d1 = mi["d1"]
    tids = sorted(d1)
    col = {t: i for i, t in enumerate(tids)}
    conf_of = {int(t.team_id): (t.conference if isinstance(t.conference, str) else "")
               for t in teams.itertuples(index=False)}

    rec = _records(sched, d1)
    games = remaining_games(sched, d1)
    mu = np.array([game_projection(mi, g["home"], g["away"], g["neutral"])[0] for g in games])
    p_home = norm.cdf(mu / mi["sd"]) if len(games) else np.array([])
    home_idx = np.array([col.get(g["home"], -1) for g in games], dtype=int)
    away_idx = np.array([col.get(g["away"], -1) for g in games], dtype=int)
    is_conf = np.array([g["conf"] for g in games], dtype=bool)

    if seed is None:  # fresh draw each build; recorded in meta for reproducibility
        seed = int(np.random.SeedSequence().entropy % 2**31)
    rng = np.random.default_rng(seed)
    cur_w = np.array([rec.get(t, {}).get("w", 0) for t in tids])
    cur_cw = np.array([rec.get(t, {}).get("cw", 0) for t in tids])
    cur_cl = np.array([rec.get(t, {}).get("cl", 0) for t in tids])
    rem = np.bincount(home_idx[home_idx >= 0], minlength=len(tids)) \
        + np.bincount(away_idx[away_idx >= 0], minlength=len(tids))
    rem_c = np.bincount(home_idx[(home_idx >= 0) & is_conf], minlength=len(tids)) \
        + np.bincount(away_idx[(away_idx >= 0) & is_conf], minlength=len(tids))

    wins = simulate_wins(p_home, home_idx, away_idx, len(tids), n_sims, rng) + cur_w[None, :]
    cwins = simulate_wins(p_home[is_conf], home_idx[is_conf], away_idx[is_conf],
                          len(tids), n_sims, rng) + cur_cw[None, :]
    conf_tot = cur_cw + cur_cl + rem_c
    groups = {}
    for t in tids:
        c = conf_of.get(t, "")
        if c:
            groups.setdefault(c, []).append(col[t])
    title, top4 = conf_standings(cwins, conf_tot, groups, rng)

    rows, dist = [], {}
    for t in tids:
        i = col[t]
        r = rec.get(t, {"w": 0, "l": 0, "cw": 0, "cl": 0})
        s = team_summary(wins[:, i])
        has_conf = bool(conf_of.get(t, ""))
        rows.append([
            t, conf_of.get(t, ""),
            r["w"], r["l"], r["cw"], r["cl"], int(rem[i]), int(rem_c[i]),
            round(s["mean"], 2), round(s["sd"], 2), *s["pct"],
            round(float(cwins[:, i].mean()), 2), round(float(cwins[:, i].std()), 2),
            int(conf_tot[i]),
            round(float(title[i]), 4) if has_conf else None,
            round(float(top4[i]), 4) if has_conf else None,
        ])
        dist[str(t)] = [s["lo"], [round(p, 4) for p in s["dist"]]]
    payload = {
        "meta": {"n_sims": n_sims, "seed": int(seed),
                 "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                 "model": mi["model"], "sd": round(mi["sd"], 2),
                 "remaining_games": len(games),
                 "ties": "broken at random each simulation (splits probability evenly)"},
        "cols": ["id", "conf", "w", "l", "cw", "cl", "remG", "remConfG",
                 "mw", "sdw", "p5", "p25", "p50", "p75", "p95",
                 "mcw", "sdcw", "confG", "pTitle", "pTop4"],
        "teams": rows,
        "dist": dist,
    }
    return payload, mi


def export_sim(league, season, cfg, io, pbox, tbox, sched, outdir,
               n_sims: int = N_SIMS, seed: int | None = None) -> dict | None:
    """Build-time hook: write site/data/<l>/<season>/sim.js; returns model inputs
    so marketeval can reuse them."""
    from .site import _write
    payload, mi = run(league, season, cfg, io, pbox, tbox, sched, n_sims, seed)
    _write(outdir / "sim.js", f"{LEAGUES[league]}/{season}/sim", payload)
    print(f"[site] {league} sims: {payload['meta']['remaining_games']} remaining games "
          f"x {n_sims} sims (model {mi['model']}, sd {payload['meta']['sd']})")
    return mi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", choices=["wbb", "mbb"], required=True)
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--n", type=int, default=N_SIMS)
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    cfg = importlib.import_module(f"{a.league}rapm.config")
    io = importlib.import_module(f"{a.league}rapm.io")
    paths = cfg.SeasonPaths(a.season)
    pbox, tbox = io.load_player_box(paths), io.load_team_box(paths)
    sched = pd.read_parquet(paths.pbp.parent / f"schedule_{a.season}.parquet")
    from .site import DATA, LEAGUES as L
    export_sim(a.league, a.season, cfg, io, pbox, tbox, sched,
               DATA / L[a.league] / str(a.season), a.n, a.seed)


if __name__ == "__main__":
    main()
