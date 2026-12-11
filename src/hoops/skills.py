"""Skill-specific impact: the RAPM regression rerun on the four factors.

RAPM says how much a player moves the scoreboard; this says how. The same
ten-players-per-stint design is fit against four outcomes instead of points:

    shooting    effective FG% of the offense            (weight: field-goal attempts)
    turnovers   turnovers per 100 possessions           (weight: possessions)
    rebounding  offensive-rebound % of the offense      (weight: rebound chances)
    free throws free-throw attempts per 100 FGA         (weight: field-goal attempts)

Every player gets an offensive coefficient (effect on the own team's number) and a
defensive one (effect on the opponent's). All eight are reported so that positive is
good: e.g. `d_tov` is extra opponent turnovers forced, `d_reb` is opponent offensive
rebounds prevented. Units are percentage points (or per 100) for one player, like RAPM.

The ridge penalty (1000 for every factor) was chosen once by game-grouped
cross-validation on the 2025-26 season in both leagues, over 125-32000.

    cd src && python -m hoops.skills --league wbb --season 2027
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

STATS = ["efg", "tov", "orb", "ftr"]
# sign to apply so that positive = good, for (offense, defense)
SIGN = {"efg": (1, -1), "tov": (-1, 1), "orb": (1, -1), "ftr": (1, -1)}
OUT = {"efg": ("o_efg", "d_efg"), "tov": ("o_tov", "d_tov"), "orb": ("o_orb", "d_reb"), "ftr": ("o_ftr", "d_ftr")}
LAMBDAS = {"efg": 1000.0, "tov": 1000.0, "orb": 1000.0, "ftr": 1000.0}
GRID = [500.0, 1000.0, 2000.0, 4000.0, 8000.0]
NEEDED = ["home_fga", "home_efgm", "home_fta", "home_to", "home_oreb", "home_dreb"]


def has_components(stints: pd.DataFrame) -> bool:
    return all(c in stints.columns for c in NEEDED)


def build(stints: pd.DataFrame, col_of: dict[int, int], non_d1_col: int):
    """One row per (stint, offense side). Returns X and per-stat (y, w), plus game groups."""
    n = non_d1_col + 1
    rows, cols = [], []
    y = {k: [] for k in STATS}
    w = {k: [] for k in STATS}
    groups = []
    r = 0
    cidx = lambda lu: [col_of.get(int(a), non_d1_col) for a in lu]  # noqa: E731
    for s in stints.itertuples(index=False):
        for off, de, o, d, home in ((s.home_lineup, s.away_lineup, "home", "away", 1),
                                    (s.away_lineup, s.home_lineup, "away", "home", 0)):
            fga = getattr(s, f"{o}_fga"); poss = getattr(s, f"{o}_poss")
            oreb = getattr(s, f"{o}_oreb"); chances = oreb + getattr(s, f"{d}_dreb")
            if fga <= 0 and poss <= 0 and chances <= 0:
                continue
            for c in cidx(off):
                rows.append(r); cols.append(c)
            for c in cidx(de):
                rows.append(r); cols.append(n + c)
            if home:
                rows.append(r); cols.append(2 * n)
            y["efg"].append(100 * getattr(s, f"{o}_efgm") / fga if fga > 0 else 0.0); w["efg"].append(fga)
            y["tov"].append(100 * getattr(s, f"{o}_to") / poss if poss > 0 else 0.0); w["tov"].append(poss)
            y["orb"].append(100 * oreb / chances if chances > 0 else 0.0); w["orb"].append(chances)
            y["ftr"].append(100 * getattr(s, f"{o}_fta") / fga if fga > 0 else 0.0); w["ftr"].append(fga)
            groups.append(s.game_id)
            r += 1
    X = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(r, 2 * n + 1))
    return X, {k: (np.array(y[k]), np.array(w[k], dtype=float)) for k in STATS}, np.array(groups)


def cv(X, y, w, groups, grid=GRID, folds=3) -> dict[float, float]:
    keep = w > 0
    X, y, w, groups = X[keep], y[keep], w[keep], groups[keep]
    out = {}
    for lam in grid:
        sc = 0.0
        for tr, te in GroupKFold(n_splits=folds).split(X, y, groups):
            m = Ridge(alpha=lam, solver="sparse_cg").fit(X[tr], y[tr], sample_weight=w[tr])
            sc += float(np.average((y[te] - m.predict(X[te])) ** 2, weights=w[te]))
        out[lam] = sc / folds
    return out


def fit(stints: pd.DataFrame, col_of: dict[int, int], non_d1_col: int, players: list[int],
        lambdas: dict[str, float] | None = None) -> pd.DataFrame:
    lambdas = lambdas or LAMBDAS
    X, yw, _ = build(stints, col_of, non_d1_col)
    n = non_d1_col + 1
    out = pd.DataFrame({"athlete_id": players})
    idx = np.array([col_of[a] for a in players])
    for k in STATS:
        y, w = yw[k]
        keep = w > 0
        m = Ridge(alpha=lambdas[k], solver="sparse_cg").fit(X[keep], y[keep], sample_weight=w[keep])
        so, sd = SIGN[k]
        oc, dc = OUT[k]
        out[oc] = so * m.coef_[idx]
        out[dc] = sd * m.coef_[n + idx]
    return out


def run(league: str, season: int) -> pd.DataFrame | None:
    import importlib
    io = importlib.import_module(f"{league}rapm.io")
    rapm = importlib.import_module(f"{league}rapm.rapm")
    cfg = importlib.import_module(f"{league}rapm.config")
    paths = cfg.SeasonPaths(season)
    stints = pd.read_parquet(paths.stints)
    if not has_components(stints):
        print(f"[skills] {league} {season}: stints predate the box components; rerun run.py without --reuse-stints")
        return None
    pbox = io.load_player_box(paths)
    played = pbox[~pbox["did_not_play"].fillna(False)]
    team = played.groupby("athlete_id")["team_id"].agg(lambda x: x.mode().iloc[0]).astype(int).to_dict()
    col_of, nd1, players = rapm.build_player_index(stints, team, io.d1_team_ids(paths))
    out = fit(stints, col_of, nd1, players)
    out.to_parquet(cfg.PROCESSED_DIR / f"skills_{season}.parquet")
    print(f"[skills] wrote skills_{season}.parquet ({len(out)} players)")
    return out


if __name__ == "__main__":
    import argparse
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", required=True)
    ap.add_argument("--season", type=int, required=True)
    a = ap.parse_args()
    run(a.league, a.season)
