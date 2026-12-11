"""Shot locations: shot quality, shot-making, zone profiles and chart bins.

ESPN gives every field-goal attempt an (x, y) spot: x runs 0-50 ft across the court,
y is feet out from the hoop line. Expected make probability comes from a lookup fit on
the league's own shots: shot family (at-rim finishes, two-point jumpers, threes) x
distance band. From it:

    shot quality  = expected eFG% of the shots a player takes (where they shoot from)
    shot making   = actual eFG% - expected eFG% (how well they convert those shots)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RIM_TYPES = {"LayUpShot", "DunkShot", "TipShot"}
BANDS = [0, 2, 4, 6, 8, 10, 13, 16, 19, 22, 24, 26, 28, 32, 200]
CELL = 2.5      # ft, chart bin size
NX, NY = 20, 14  # 50 ft wide x 35 ft deep
ZONES = ["rim", "paint", "mid", "three"]


def load(path) -> pd.DataFrame:
    s = pd.read_parquet(path)
    s = s[~s["type_text"].astype(str).str.contains("FreeThrow")]
    s = s[s["coordinate_x_raw"].between(0, 50) & s["coordinate_y_raw"].between(-6, 94)]
    s = s.dropna(subset=["athlete_id_1", "team_id"]).copy()
    s["athlete_id"] = s["athlete_id_1"].astype(int)
    s["team_id"] = s["team_id"].astype(int)
    s["x"] = s["coordinate_x_raw"].astype(float)
    s["y"] = s["coordinate_y_raw"].astype(float)
    s["dist"] = np.hypot(s["x"] - 25.0, s["y"])
    s["made"] = s["scoring_play"].fillna(False).astype(bool)
    s["three"] = s["score_value"] == 3
    s["fam"] = np.where(s["three"], "three", np.where(s["type_text"].isin(RIM_TYPES), "rim", "jump"))
    s["band"] = pd.cut(s["dist"], BANDS, labels=False, include_lowest=True)
    s["zone"] = np.where(s["three"], "three", np.where(s["dist"] < 4, "rim", np.where(s["dist"] < 10, "paint", "mid")))
    s["val"] = np.where(s["three"], 1.5, 1.0)  # eFG weight
    return s[s["dist"] < 47]


def fit_expected(s: pd.DataFrame) -> pd.Series:
    """P(make) by (family, distance band), shrunk toward the family average."""
    fam = s.groupby("fam")["made"].mean()
    g = s.groupby(["fam", "band"])["made"].agg(["sum", "count"])
    prior = g.index.get_level_values("fam").map(fam)
    return (g["sum"] + 50 * prior) / (g["count"] + 50)


def add_expected(s: pd.DataFrame, table: pd.Series) -> pd.DataFrame:
    key = pd.MultiIndex.from_arrays([s["fam"], s["band"]])
    s = s.copy()
    s["xp"] = table.reindex(key).to_numpy()
    s["xp"] = s["xp"].fillna(s["made"].mean())
    return s


def summarize(s: pd.DataFrame, by: str) -> pd.DataFrame:
    t = s.assign(mv=s["made"] * s["val"], xv=s["xp"] * s["val"]).groupby(by).agg(
        fga=("made", "size"), mv=("mv", "sum"), xv=("xv", "sum"))
    out = pd.DataFrame({"fga": t["fga"], "efg": 100 * t["mv"] / t["fga"], "xefg": 100 * t["xv"] / t["fga"]})
    out["make"] = out["efg"] - out["xefg"]
    z = s.groupby([by, "zone"]).agg(a=("made", "size"), m=("made", "sum")).unstack(fill_value=0)
    for zn in ZONES:
        a = z[("a", zn)] if ("a", zn) in z else 0
        m = z[("m", zn)] if ("m", zn) in z else 0
        out[f"{zn}_share"] = 100 * a / out["fga"]
        out[f"{zn}_fg"] = np.where(a > 0, 100 * m / np.maximum(a, 1), np.nan)
    return out


def chart_bins(s: pd.DataFrame) -> dict[int, list]:
    """{athlete_id: [[cell, attempts, makes, expected makes x10], ...]} on a 2.5 ft grid."""
    s = s[(s["y"] >= -5) & (s["y"] < -5 + NY * CELL)].copy()
    cx = np.clip((s["x"] // CELL).astype(int), 0, NX - 1)
    cy = np.clip(((s["y"] + 5) // CELL).astype(int), 0, NY - 1)
    s["cell"] = cy * NX + cx
    g = s.groupby(["athlete_id", "cell"]).agg(a=("made", "size"), m=("made", "sum"), x=("xp", "sum")).reset_index()
    out: dict[int, list] = {}
    for a, c, n, m, x in zip(g["athlete_id"], g["cell"], g["a"], g["m"], g["x"]):
        out.setdefault(int(a), []).append([int(c), int(n), int(m), int(round(10 * x))])
    return out


def team_profiles(s: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(offense, defense) shot profiles per team; defense = shots by opponents."""
    off = summarize(s, "team_id")
    teams = s.groupby("game_id")["team_id"].unique()
    pair = {}
    for gid, ts in teams.items():
        if len(ts) == 2:
            pair[(gid, int(ts[0]))] = int(ts[1]); pair[(gid, int(ts[1]))] = int(ts[0])
    d = s.copy()
    d["def_team"] = [pair.get((g, t)) for g, t in zip(d["game_id"], d["team_id"])]
    d = d.dropna(subset=["def_team"])
    d["def_team"] = d["def_team"].astype(int)
    return off, summarize(d, "def_team")
