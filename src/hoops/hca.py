"""Team-specific home-court advantage, from game results.

One regression over several seasons of final scores:

    home margin = rating(home team, season) − rating(away team, season)
                  + [not neutral] × (league HCA + team HCA deviation)

Each team-season gets its own strength rating (so a team that's simply good at home
because it's good everywhere doesn't look like it has a big home edge), and each
team gets one home-court deviation shared across seasons. Deviations are shrunk
toward 0 with a ridge penalty worth ALPHA "games of average home court", chosen by
cross-validation: a team with 15 home games keeps about 15/(15+ALPHA) of what its
raw numbers say. Non-D1 opponents share one rating per season. Margins are capped
at ±40 so a few 60-point buy games don't dominate.

    python -m hoops.hca --league wbb      (writes site/data/<w|m>/hca.js)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .fetch import build_teams, download, raw_dir, url_for

ROOT = Path(__file__).resolve().parents[2]
CAP = 40.0
RATING_ALPHA = 1.0  # light penalty on team-season ratings (keeps the system well-posed)
ALPHA_GRID = [2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 640.0]
RAW_ALPHA = 0.5  # nearly unshrunk fit, shown next to the estimate for comparison
CODE = {"wbb": "w", "mbb": "m"}


def default_seasons(rated: list[int], n: int = 4) -> list[int]:
    last = max(rated)
    return list(range(last - n + 1, last + 1))


def load_games(league: str, seasons: list[int],
               cutoff: str | None = None) -> tuple[pd.DataFrame, dict[int, set[int]]]:
    """All final games for `seasons`. With `cutoff` (YYYY-MM-DD), the latest
    season only keeps games before that date (used by the out-of-sample backtest)."""
    frames, d1 = [], {}
    for s in seasons:
        p = raw_dir(league) / f"schedule_{s}.parquet"
        if not p.exists():
            download(url_for(league, "schedule", s), p)
        tp = raw_dir(league) / f"teams_{s}.parquet"
        teams = pd.read_parquet(tp) if tp.exists() else build_teams(league, s)
        d1[s] = set(teams["team_id"].astype(int))
        sc = pd.read_parquet(p)
        sc = sc[sc["status_type_name"] == "STATUS_FINAL"].copy()
        sc["season"] = s
        frames.append(sc)
    g = pd.concat(frames, ignore_index=True)
    if cutoff:
        last = max(seasons)
        g = g[(g["season"] != last) | (g["date"].astype(str).str[:10] < cutoff)]
        g = g.reset_index(drop=True)
    for c in ("home_id", "away_id", "home_score", "away_score"):
        g[c] = pd.to_numeric(g[c], errors="coerce")
    g = g.dropna(subset=["home_id", "away_id", "home_score", "away_score"])
    g["home_id"] = g["home_id"].astype(int)
    g["away_id"] = g["away_id"].astype(int)
    g["neutral"] = g["neutral_site"].fillna(False).astype(bool)
    g["margin"] = (g["home_score"] - g["away_score"]).clip(-CAP, CAP)
    # keep games with at least one D1 team
    g = g[[h in d1[s] or a in d1[s] for h, a, s in zip(g["home_id"], g["away_id"], g["season"])]]
    return g.reset_index(drop=True), d1


def design(g: pd.DataFrame, d1: dict[int, set[int]]):
    ts_key = lambda t, s: (t if t in d1[s] else -1, s)  # non-D1 collapsed per season
    ts = sorted({ts_key(t, s) for t, s in zip(g["home_id"], g["season"])}
                | {ts_key(t, s) for t, s in zip(g["away_id"], g["season"])})
    ts_col = {k: i for i, k in enumerate(ts)}
    teams = sorted({t for s in d1 for t in d1[s]})
    hca_col = {t: len(ts) + 1 + i for i, t in enumerate(teams)}  # after the common HCA column
    n = len(ts) + 1 + len(teams)
    X = np.zeros((len(g), n))
    for i, (h, a, s, neu) in enumerate(zip(g["home_id"], g["away_id"], g["season"], g["neutral"])):
        X[i, ts_col[ts_key(h, s)]] += 1.0
        X[i, ts_col[ts_key(a, s)]] -= 1.0
        if not neu:
            X[i, len(ts)] = 1.0
            if h in hca_col:
                X[i, hca_col[h]] = 1.0
    pen = np.full(n, RATING_ALPHA)
    pen[len(ts)] = 1e-6  # common HCA: effectively unpenalized
    hca_idx = np.array(list(hca_col.values()))
    return X, ts_col, hca_col, pen, hca_idx, len(ts)


def solve(X, y, pen):
    A = X.T @ X + np.diag(pen)
    return np.linalg.solve(A, X.T @ y)


def team_hca100(res: dict, lg_pace: float) -> tuple[float, dict[int, float]]:
    """Convert the fitted per-game home edges (points) to the projection's
    per-100-possession scale at league pace: (league value, {team_id: value}).
    These are what the game projections use as each home team's HCA term."""
    lg = round(res["common"] * 100.0 / lg_pace, 2)
    return lg, {int(t["id"]): round(t["hca"] * 100.0 / lg_pace, 2) for t in res["teams"]}


def fit(league: str, seasons: list[int], cutoff: str | None = None) -> dict:
    g, d1 = load_games(league, seasons, cutoff)
    X, ts_col, hca_col, pen0, hidx, common = design(g, d1)
    y = g["margin"].to_numpy(float)

    rng = np.random.default_rng(7)
    fold = rng.integers(0, 5, len(g))
    cv = {}
    for a in ALPHA_GRID:
        pen = pen0.copy(); pen[hidx] = a
        err = 0.0
        for k in range(5):
            tr, te = fold != k, fold == k
            b = solve(X[tr], y[tr], pen)
            err += float(np.sum((y[te] - X[te] @ b) ** 2))
        cv[a] = err / len(g)
    alpha = min(cv, key=cv.get)
    pen = pen0.copy(); pen[hidx] = alpha
    b = solve(X, y, pen)
    pen_raw = pen0.copy(); pen_raw[hidx] = RAW_ALPHA
    b_raw = solve(X, y, pen_raw)
    resid = y - X @ b
    sigma = float(np.sqrt(np.mean(resid ** 2)))
    hca0 = float(b[common])

    latest = max(seasons)
    cur = g[g["season"] == latest]
    out = []
    for t in sorted(d1[latest]):
        if t not in hca_col:
            continue
        home = g[(g["home_id"] == t) & ~g["neutral"]]
        away = g[(g["away_id"] == t) & ~g["neutral"]]
        n_home = len(home)
        dev = float(b[hca_col[t]])
        raw = float(b_raw[common] + b_raw[hca_col[t]])
        ch = cur[(cur["home_id"] == t) & ~cur["neutral"]]
        ca = cur[(cur["away_id"] == t) & ~cur["neutral"]]
        out.append({
            "id": int(t), "hca": round(hca0 + dev, 2), "dev": round(dev, 2),
            "se": round(sigma / np.sqrt(n_home + alpha), 2), "n": int(n_home),
            "raw": round(raw, 2),
            # actual margins, all seasons used (home / true road games)
            "hm": round(float((home["home_score"] - home["away_score"]).mean()), 1) if n_home else None,
            "am": round(float((away["away_score"] - away["home_score"]).mean()), 1) if len(away) else None,
            "hw": int((ch["home_score"] > ch["away_score"]).sum()), "hl": int((ch["home_score"] < ch["away_score"]).sum()),
            "aw": int((ca["away_score"] > ca["home_score"]).sum()), "al": int((ca["away_score"] < ca["home_score"]).sum()),
        })
    return {"seasons": seasons, "common": round(hca0, 2), "alpha": alpha, "sigma": round(sigma, 2),
            "games": int(len(g)), "cv": {str(k): round(v, 2) for k, v in cv.items()}, "teams": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", choices=list(CODE), required=True)
    ap.add_argument("--seasons", type=int, nargs="+", default=[2024, 2025, 2026, 2027])
    a = ap.parse_args()
    res = fit(a.league, a.seasons)
    print(f"{a.league}: league HCA {res['common']} pts, alpha {res['alpha']}, sigma {res['sigma']}, "
          f"{res['games']} games, {len(res['teams'])} teams")
    from .site import DATA, _write
    _write(DATA / CODE[a.league] / "hca.js", f"{CODE[a.league]}/hca", res)
    (ROOT / "data" / a.league / "processed" / "hca.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
