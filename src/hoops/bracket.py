"""Bracketology: projected NCAA tournament field + full bracket simulation.

For one league-season, project the 68-team field and simulate the tournament:

1. SELECTION. One auto-bid per conference: the team most likely to finish with
   the best conference regular-season record, taken from the season simulation's
   pTitle (conference tournaments are not modeled; where the regular season is
   decided this is deterministic). At-larges fill the field to 68 by S-curve
   score = mean of two z-scores across D1 teams: the model net rating (roster
   O + D, points per 100 possessions vs. an average opponent) and WAB (wins
   above baseline: the team's actual wins minus the wins a top-25-level team --
   the mean net of teams ranked 21-30 -- would expect against the identical
   schedule, same venues, using the site's game projections). The next-best
   at-larges are the bubble (lastin / firstout / nextout, 4 each).

2. SEEDING. S-curve rank 1..68; seeds 1..16 snaked across 4 regions in
   true-seed order. First Four = the 4 lowest-ranked at-larges + the 4
   lowest-ranked auto-bids, paired adjacently by S-curve rank, each pair
   sharing the better team's seed line. No geography or conference-separation
   rules are applied.

3. SIMULATION. The full 67-game bracket is played N times with the same
   neutral-court projection math as hoops.sim (no HCA anywhere):
   P(win) = normalCDF(projected margin / sd). Output per team: probability of
   reaching the round of 64 (First Four), round of 32, Sweet 16, Elite 8,
   Final Four, title game, and of winning the title.

Written to site/data/<l>/<season>/bracket.js (key "<l>/<season>/bracket").

    cd src && python -m hoops.bracket --league wbb --season 2027 [--n 10000]
"""
from __future__ import annotations

import argparse
import importlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import sim as S

N_SIMS = 10_000
FIELD = 68
REGIONS = ["Region 1", "Region 2", "Region 3", "Region 4"]
# bracket order within a region: adjacent slots meet in the round of 64,
# adjacent winners meet in the round of 32, and so on (standard 1v16, 8v9, ...)
SEED_LINE = [1, 16, 8, 9, 5, 12, 4, 13, 6, 11, 3, 14, 7, 10, 2, 15]
# Final Four semifinals: region of the overall #1 vs region of the overall #4
# (snake puts #1 in region 0, #4 in region 3), and #2's region vs #3's region.
REGION_ORDER = [0, 3, 1, 2]
STAGES = ["r32", "s16", "e8", "f4", "f2", "champ"]  # after each knockout round

METHOD = ("Auto-bid: each conference's most likely regular-season champ (max pTitle "
          "from the season sim; conference tournaments not modeled). S-curve score = "
          "mean of z(net rating: roster O+D per 100 poss) and z(WAB: actual wins minus "
          "expected wins of a top-25 baseline team, mean net of teams 21-30, against "
          "the identical schedule and venues); top 68 with auto-bids locked in. Seeds "
          "1-16 snaked across 4 regions in true-seed order; First Four = 4 lowest-rank "
          "at-larges + 4 lowest-rank auto-bids, paired adjacently on the better team's "
          "seed line; no geography/conference-separation rules. All tournament games "
          "neutral (no HCA): P(win) = normalCDF(margin/sd).")


# ---------------------------------------------------------------- selection

def resume_scores(mi: dict, sched: pd.DataFrame) -> dict[int, dict]:
    """Per-D1-team resume: net rating, WAB, blended S-curve score, current record.

    Net rating = roster O + D (points per 100 possessions vs. an average team on
    a neutral court, the exact quantity the projection model uses). WAB = wins
    above baseline: sum over the team's completed games of
    (won - P(baseline team wins that game)), where the baseline is a top-25-level
    team (mean net of the teams ranked 21-30 by net) dropped into the same game:
    same opponent, same venue (HCA where the real game had it), via
    sim.game_projection with the team's side overridden. Score = mean of the two
    z-scores across all D1 teams.
    """
    d1 = sorted(mi["d1"])
    net = {t: mi["off"][t] + mi["def"][t] for t in d1}
    vals = sorted(net.values(), reverse=True)
    base = float(np.mean(vals[20:30])) if len(vals) >= 30 else float(np.mean(vals))
    wab = {t: 0.0 for t in d1}
    rec = {t: [0, 0] for t in d1}
    fin = sched[sched["status_type_name"] == "STATUS_FINAL"]
    for r in fin.itertuples(index=False):
        try:
            h, a = int(r.home_id), int(r.away_id)
            hs, as_ = float(r.home_score), float(r.away_score)
        except (TypeError, ValueError):
            continue
        if hs == as_:
            continue
        neutral = bool(r.neutral_site) if pd.notna(r.neutral_site) else False
        if h in wab:
            m, _ = S.game_projection(mi, h, a, neutral, oh=base, dh=0.0)
            wab[h] += float(hs > as_) - float(norm.cdf(m / mi["sd"]))
            rec[h][0 if hs > as_ else 1] += 1
        if a in wab:
            m, _ = S.game_projection(mi, h, a, neutral, oa=base, da=0.0)
            wab[a] += float(as_ > hs) - float(1.0 - norm.cdf(m / mi["sd"]))
            rec[a][0 if as_ > hs else 1] += 1
    nz = _zscores(np.array([net[t] for t in d1]))
    wz = _zscores(np.array([wab[t] for t in d1]))
    return {t: {"net": net[t], "wab": wab[t], "score": float((nz[i] + wz[i]) / 2.0),
                "w": rec[t][0], "l": rec[t][1]}
            for i, t in enumerate(d1)}


def _zscores(x: np.ndarray) -> np.ndarray:
    sd = float(x.std())
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


def pick_autobids(title_odds: dict[int, tuple[str, float]],
                  scores: dict[int, dict]) -> dict[str, int]:
    """One auto-bid per conference: max P(best regular-season record), S-curve
    score as the tiebreak. title_odds maps team id -> (conference, pTitle)."""
    best: dict[str, int] = {}
    for t, (conf, p) in title_odds.items():
        if not conf or p is None:
            continue
        cur = best.get(conf)
        if cur is None:
            best[conf] = t
            continue
        key = (p, scores.get(t, {}).get("score", -9e9))
        cur_key = (title_odds[cur][1], scores.get(cur, {}).get("score", -9e9))
        if key > cur_key:
            best[conf] = t
    return best


def select_field(scores: dict[int, dict], autobids: dict[str, int]) -> tuple[list[int], dict]:
    """68-team field in S-curve order (score desc) + bubble lists.

    Auto-bids are locked in; the remaining 68 - n_autobid spots go to the
    best-scored other teams. Bubble: lastin = the 4 weakest at-larges in the
    field, firstout/nextout = the next 8 at-larges out, all in score order.
    """
    auto = set(autobids.values())
    order = sorted(scores, key=lambda t: -scores[t]["score"])
    atl = [t for t in order if t not in auto][:FIELD - len(auto)]
    chosen = auto | set(atl)
    field = [t for t in order if t in chosen]
    out = [t for t in order if t not in chosen]
    bubble = {"lastin": atl[-4:], "firstout": out[:4], "nextout": out[4:8]}
    return field, bubble


# ---------------------------------------------------------------- seeding

def assign_seeds(field: list[int], auto: set[int]) -> tuple[dict[int, tuple[int, int]],
                                                            dict[tuple[int, int], tuple],
                                                            set[int]]:
    """Snake-seed the S-curve (field in score order) into 4 regions x 16 seeds.

    The 4 lowest-ranked at-larges and 4 lowest-ranked auto-bids are the First
    Four, paired adjacently by rank; each pair occupies one slot at the better
    team's position. Returns ({team: (seed, region)}, {(region, seed): unit},
    first-four team ids); a unit is (team,) or (team, team).
    """
    atl = [t for t in field if t not in auto]
    aut = [t for t in field if t in auto]
    pairs = {atl[-4]: atl[-3], atl[-2]: atl[-1], aut[-4]: aut[-3], aut[-2]: aut[-1]}
    ff = set(pairs) | set(pairs.values())
    skip = set(pairs.values())
    units = [(t, pairs[t]) if t in pairs else (t,) for t in field if t not in skip]
    assert len(units) == 64, f"expected 64 seed slots, got {len(units)}"
    seeds: dict[int, tuple[int, int]] = {}
    unit_at: dict[tuple[int, int], tuple] = {}
    for i, u in enumerate(units):
        line, j = i // 4, i % 4
        region = j if line % 2 == 0 else 3 - j  # snake
        unit_at[(region, line + 1)] = u
        for t in u:
            seeds[t] = (line + 1, region)
    return seeds, unit_at, ff


def build_slots(unit_at: dict[tuple[int, int], tuple]) -> list[tuple]:
    """The 64 bracket slots in play order: adjacent slots meet each round."""
    return [unit_at[(r, s)] for r in REGION_ORDER for s in SEED_LINE]


# ---------------------------------------------------------------- simulation

def win_matrix(mi: dict, ids: list[int]) -> np.ndarray:
    """Pairwise neutral-court win probabilities: W[i, j] = P(ids[i] beats ids[j])."""
    n = len(ids)
    m = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            mu, _ = S.game_projection(mi, ids[i], ids[j], neutral=True)
            m[i, j], m[j, i] = mu, -mu
    w = norm.cdf(m / mi["sd"])
    np.fill_diagonal(w, 0.5)
    return w


def simulate_bracket(W: np.ndarray, slots: list[tuple], n_sims: int = N_SIMS,
                     rng: np.random.Generator | None = None) -> dict[str, np.ndarray]:
    """Play the 68-team bracket n_sims times; return reach counts per stage.

    slots: 64 units in play order, each (i,) or (i, j) of team indices into W
    (a 2-team unit is a First Four game). Returns {"r64": ..., "r32": ...,
    "s16", "e8", "f4", "f2", "champ"}, each an (n_teams,) count of simulations
    in which the team reached that stage.
    """
    rng = rng or np.random.default_rng()
    n_teams = W.shape[0]
    cur = np.empty((n_sims, len(slots)), dtype=np.int64)
    for k, u in enumerate(slots):
        if len(u) == 1:
            cur[:, k] = u[0]
        else:
            a, b = u
            cur[:, k] = np.where(rng.random(n_sims) < W[a, b], a, b)
    counts = {"r64": np.bincount(cur.ravel(), minlength=n_teams)}
    for stage in STAGES:
        t1, t2 = cur[:, 0::2], cur[:, 1::2]
        cur = np.where(rng.random(t1.shape) < W[t1, t2], t1, t2)
        counts[stage] = np.bincount(cur.ravel(), minlength=n_teams)
    return counts


# ---------------------------------------------------------------- export

def run(league: str, season: int, cfg, io, pbox, tbox, sched,
        n_sims: int = N_SIMS, seed: int | None = None, mi: dict | None = None) -> dict:
    """Project the field, seed the bracket, simulate it; returns the payload."""
    if seed is None:  # fresh draw each build; recorded in meta for reproducibility
        seed = int(np.random.SeedSequence().entropy % 2**31)
    sim_payload, mi = S.run(league, season, cfg, io, pbox, tbox, sched,
                            n_sims=n_sims, seed=seed, mi=mi)
    cols = sim_payload["cols"]
    i_id, i_conf, i_title = cols.index("id"), cols.index("conf"), cols.index("pTitle")
    conf_of = {r[i_id]: r[i_conf] for r in sim_payload["teams"]}
    title_odds = {r[i_id]: (r[i_conf], r[i_title]) for r in sim_payload["teams"]}

    scores = resume_scores(mi, sched)
    autobids = pick_autobids(title_odds, scores)
    field, bubble = select_field(scores, autobids)
    auto = set(autobids.values())
    seeds, unit_at, ff = assign_seeds(field, auto)

    # --- validation
    assert len(field) == len(set(field)) == FIELD
    by_conf: dict[str, int] = {}
    for t in field:
        if t in auto:
            by_conf[conf_of[t]] = by_conf.get(conf_of[t], 0) + 1
    assert all(v == 1 for v in by_conf.values()) and len(by_conf) == len(autobids), \
        "every conference must have exactly one auto-bid in the field"

    idx = {t: i for i, t in enumerate(field)}
    W = win_matrix(mi, field)
    slots = [tuple(idx[t] for t in u) for u in build_slots(unit_at)]
    rng = np.random.default_rng(seed)
    counts = simulate_bracket(W, slots, n_sims, rng)
    assert int(counts["champ"].sum()) == n_sims

    rows, odds = [], {}
    for rank, t in enumerate(field, start=1):
        seed_no, region = seeds[t]
        sc = scores[t]
        rows.append({"id": t, "seed": seed_no, "region": region, "srank": rank,
                     "autobid": t in auto, "conf": conf_of.get(t, ""),
                     "firstfour": t in ff,
                     "score": round(sc["score"], 3), "net": round(sc["net"], 2),
                     "wab": round(sc["wab"], 2), "w": sc["w"], "l": sc["l"]})
        i = idx[t]
        odds[str(t)] = {k: round(float(counts[k][i]) / n_sims, 4)
                        for k in ["r64", *STAGES]}
    return {
        "meta": {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                 "n_sims": n_sims, "seed": int(seed), "method": METHOD,
                 "model": mi["model"], "sd": round(mi["sd"], 2),
                 "n_autobids": len(autobids), "n_atlarge": FIELD - len(autobids)},
        "regions": REGIONS,
        "field": rows,
        "odds": odds,
        "bubble": bubble,
    }


def export_bracket(league, season, cfg, io, pbox, tbox, sched, outdir,
                   n_sims: int = N_SIMS, seed: int | None = None,
                   mi: dict | None = None) -> dict:
    """Build-time hook: write site/data/<l>/<season>/bracket.js."""
    from .site import _write
    payload = run(league, season, cfg, io, pbox, tbox, sched, n_sims, seed, mi)
    _write(outdir / "bracket.js", f"{S.LEAGUES[league]}/{season}/bracket", payload)
    ones = [r["id"] for r in payload["field"] if r["seed"] == 1]
    print(f"[site] {league} bracketology: 68-team field "
          f"({payload['meta']['n_autobids']} auto-bids) x {n_sims} sims; 1-seeds {ones}")
    return payload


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
    export_bracket(a.league, a.season, cfg, io, pbox, tbox, sched,
                   DATA / L[a.league] / str(a.season), a.n, a.seed)


if __name__ == "__main__":
    main()
