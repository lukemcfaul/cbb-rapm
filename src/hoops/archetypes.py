"""Offensive roles: k-means on offensive style, with fixed, named centroids.

Features are offense only: shot volume, three-point and free-throw rates, assists,
turnovers and offensive rebounds per 40, and the share of shots inside 10 feet and
from midrange. Ten clusters are fit once per league on a full season (2025-26; cluster
counts of 6-14 were compared, see METHODOLOGY section 21) and saved with hand-written names in
data/<league>/processed/archetypes.json; every other season is assigned to the
nearest saved centroid, so "Stretch big" means the same thing every year.

    cd src && python -m hoops.archetypes --league wbb --fit-season 2026   # refit (then rename!)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ["fga40", "tpr", "ftr", "ast40", "tov40", "orb40", "rim", "mid", "ht", "posn"]
POS_NUM = {"G": 0.0, "F": 1.0, "C": 2.0}  # listed position as a soft input; any position can land in any role
# Listed position gets half weight: at full weight the clusters split almost purely
# into guards vs forwards/centers, which defeats "any position can be any role".
WEIGHTS = {"posn": 0.5}
MIN_MINUTES = 150
K = 10


def height_inches(h) -> float:
    try:
        ft, inch = str(h).replace('"', "").split("'")
        return int(ft) * 12 + float(inch.strip() or 0)
    except Exception:  # noqa: BLE001
        return np.nan


def load_rosters(path) -> pd.DataFrame | None:
    """Roster bios with a numeric athlete_id, inches, and class year; None if absent."""
    if not Path(path).exists():
        return None
    r = pd.read_parquet(path)
    r["athlete_id"] = pd.to_numeric(r["athlete_id"], errors="coerce")
    r = r.dropna(subset=["athlete_id"]).astype({"athlete_id": int}).drop_duplicates("athlete_id")
    r["ht_in"] = r["height"].map(height_inches)
    r["cls"] = r["experience_display_value"].map(
        {"Freshman": "Fr", "Sophomore": "So", "Junior": "Jr", "Senior": "Sr"}).fillna("")
    return r


def features(pbox: pd.DataFrame, shot_summary: pd.DataFrame | None, rosters: pd.DataFrame | None) -> pd.DataFrame:
    pb = pbox[~pbox["did_not_play"].fillna(False) & (pbox["minutes"].fillna(0) > 0)]
    cols = ["minutes", "field_goals_attempted", "three_point_field_goals_attempted", "free_throws_attempted",
            "assists", "turnovers", "offensive_rebounds", "defensive_rebounds", "steals", "blocks"]
    t = pb.groupby("athlete_id")[cols].sum(min_count=1).fillna(0)
    m = t["minutes"].clip(lower=1)
    f = pd.DataFrame(index=t.index)
    f["min"] = t["minutes"]
    f["fga40"] = 40 * t["field_goals_attempted"] / m
    fga = t["field_goals_attempted"]
    f["tpr"] = (t["three_point_field_goals_attempted"] + 3 * 0.33) / (fga + 3)     # shrunk
    f["ftr"] = (t["free_throws_attempted"] + 3 * 0.30) / (fga + 3)
    for k, c in (("ast40", "assists"), ("tov40", "turnovers"), ("orb40", "offensive_rebounds"),
                 ("drb40", "defensive_rebounds"), ("stl40", "steals"), ("blk40", "blocks")):
        f[k] = 40 * t[c] / m
    f["rim"] = np.nan
    f["mid"] = np.nan
    if shot_summary is not None and len(shot_summary):
        f["rim"] = (shot_summary["rim_share"] + shot_summary["paint_share"]).reindex(f.index)
        f["mid"] = shot_summary["mid_share"].reindex(f.index)
    pos = pb.groupby("athlete_id")["athlete_position_abbreviation"].last().astype(str).str[-1:]
    f["posn"] = pos.map(POS_NUM).reindex(f.index)
    f["ht"] = np.nan
    if rosters is not None and len(rosters):
        f["ht"] = rosters.set_index("athlete_id")["ht_in"].reindex(f.index)
    # missing height: use the average for the listed position
    f["ht"] = f["ht"].fillna(f.groupby("posn")["ht"].transform("mean"))
    return f


def path(league: str) -> Path:
    return ROOT / "data" / league / "processed" / "archetypes.json"


def fit(f: pd.DataFrame, k: int = K, seed: int = 3) -> dict:
    from sklearn.cluster import KMeans
    d = f[f["min"] >= MIN_MINUTES].dropna(subset=["rim"])
    mu = d[FEATURES].mean(); sd = d[FEATURES].std().replace(0, 1)
    Z = ((d[FEATURES] - mu) / sd).fillna(0.0) * pd.Series({k: WEIGHTS.get(k, 1.0) for k in FEATURES})
    km = KMeans(n_clusters=k, n_init=30, random_state=seed).fit(Z, sample_weight=d["min"])
    return {"features": FEATURES, "mu": mu.to_dict(), "sd": sd.to_dict(),
            "weights": {k: WEIGHTS.get(k, 1.0) for k in FEATURES},
            "centroids": km.cluster_centers_.round(3).tolist(), "names": [f"Cluster {i}" for i in range(k)],
            "blurbs": [""] * k}


def assign(f: pd.DataFrame, model: dict) -> pd.Series:
    mu = pd.Series(model["mu"]); sd = pd.Series(model["sd"])
    wt = pd.Series({k: model.get("weights", {}).get(k, 1.0) for k in model["features"]})
    Z = (((f[model["features"]] - mu) / sd).fillna(0.0) * wt).to_numpy()
    C = np.array(model["centroids"])
    lab = np.argmin(((Z[:, None, :] - C[None, :, :]) ** 2).sum(-1), axis=1)
    out = pd.Series(lab, index=f.index)
    return out.where(f["min"] >= 40, -1)  # too little floor time to call a style


def load(league: str) -> dict | None:
    p = path(league)
    return json.loads(p.read_text()) if p.exists() else None
