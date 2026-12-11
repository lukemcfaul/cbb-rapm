"""On-floor rates: observed individual rates over on-floor opportunities.

The skill table the site shows. Unlike the four-factor skill RAPM (skills.py,
kept for reference), nothing here is regressed: regression credit is collinear
for teammates who always share the floor, so these are plain counts divided by
the opportunities that occurred while the player was out there.

Numerators are the player's own box-score totals (which by definition accrue
only while on the floor). Denominators accumulate the stint-level team and
opponent totals (each stint carries fga/efgm/fta/to/oreb/dreb per side) over
exactly the stints the player was in. Both sides are restricted to the games
with reconstructed lineups, so numerator and denominator cover the same floor
time.

    rate  numerator                          on-floor denominator
    efg   FGM + 0.5*3PM                      own FGA
    usg   own plays (FGA + 0.44*FTA + TOV)   team plays while on floor
    ast   assists                            teammate FGM while on floor (est.)
    tov   turnovers                          own plays
    orb   offensive rebounds                 team ORB chances (team ORB + opp DRB)
    drb   defensive rebounds                 opp ORB chances (team DRB + opp ORB)
    ftr   FTA (x100)                         own FGA
    stl   steals                             opponent possessions while on floor
    blk   blocks                             opponent 2PA while on floor (est.)

Two denominators are estimated, because stints carry eFG-weighted makes and
total FGA rather than make/attempt splits:
  * teammate FGM  = on-floor team eFG-makes x (team season FGM / eFG-makes),
                    minus the player's own FGM
  * opponent 2PA  = on-floor opponent FGA x the league share of FGA that are twos

Stabilization: every rate is shrunk toward the league rate by empirical Bayes,
(num + k*lg) / (den + k), with per-stat prior strength k set by the method of
moments on players above the minutes floor (between-player variance minus
binomial noise), clipped to [25, 5000] opportunities. Percentiles are computed
on the shrunk rates among players with >= MIN_MINUTES covered box minutes and
oriented so 100 is always good (TOV% is flipped; usage is a style stat and
keeps its raw orientation).

    cd src && python3 -m hoops.rates --league wbb --season 2027
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_MINUTES = 100       # percentile pool: covered box minutes at or above this
K_CLIP = (25.0, 5000.0)  # prior strength bounds, in denominator units
FT_W = 0.44             # free-throw possession weight (matches the pipeline)

# key, label, description, unit, higher-is-better (1 good, -1 bad, 0 style)
DEF = [
    {"key": "efg", "label": "Shooting (eFG%)", "unit": "%", "hib": 1,
     "desc": "Effective FG%: (FGM + 0.5×3PM) per FGA."},
    {"key": "usg", "label": "Usage", "unit": "%", "hib": 0,
     "desc": "Share of team plays (FGA + 0.44×FTA + TOV) used while on the floor."},
    {"key": "ast", "label": "Playmaking (AST%)", "unit": "%", "hib": 1,
     "desc": "Assists per teammate field goal made while on the floor."},
    {"key": "tov", "label": "Ball security (TOV%)", "unit": "%", "hib": -1,
     "desc": "Turnovers per individual play (FGA + 0.44×FTA + TOV). Lower is better."},
    {"key": "orb", "label": "Off. rebounding (ORB%)", "unit": "%", "hib": 1,
     "desc": "Offensive rebounds per team missed shot while on the floor."},
    {"key": "drb", "label": "Def. rebounding (DRB%)", "unit": "%", "hib": 1,
     "desc": "Defensive rebounds per opponent missed shot while on the floor."},
    {"key": "ftr", "label": "Drawing fouls (FT rate)", "unit": " per 100 FGA", "hib": 1,
     "desc": "Free-throw attempts per 100 field-goal attempts."},
    {"key": "stl", "label": "Steals (STL%)", "unit": "%", "hib": 1,
     "desc": "Steals per opponent possession while on the floor."},
    {"key": "blk", "label": "Blocks (BLK%)", "unit": "%", "hib": 1,
     "desc": "Blocks per opponent two-point attempt while on the floor (2PA estimated from the league's shot mix)."},
]
KEYS = [d["key"] for d in DEF]
RATE_COLS = [f"r_{k}" for k in KEYS]
PCT_COLS = [f"p_{k}" for k in KEYS]
EXPORT_COLS = RATE_COLS + PCT_COLS

ONF = {"tm_fga": "fga", "tm_efgm": "efgm", "tm_fta": "fta", "tm_to": "to",
       "tm_oreb": "oreb", "tm_dreb": "dreb"}
OPP = {"opp_poss": "poss", "opp_fga": "fga", "opp_oreb": "oreb", "opp_dreb": "dreb"}
BOX = {"fga": "field_goals_attempted", "fgm": "field_goals_made",
       "tpm": "three_point_field_goals_made", "fta": "free_throws_attempted",
       "ast": "assists", "tov": "turnovers", "orb": "offensive_rebounds",
       "drb": "defensive_rebounds", "stl": "steals", "blk": "blocks",
       "minutes": "minutes"}


def onfloor_totals(stints: pd.DataFrame) -> pd.DataFrame:
    """Per player: the team/opponent stint totals summed over their stints."""
    frames = []
    for side, opp in (("home", "away"), ("away", "home")):
        f = pd.DataFrame({"athlete_id": stints[f"{side}_lineup"]}
                         | {k: stints[f"{side}_{v}"] for k, v in ONF.items()}
                         | {k: stints[f"{opp}_{v}"] for k, v in OPP.items()}
                         | {"onsec": stints["seconds"]})
        frames.append(f.explode("athlete_id"))
    f = pd.concat(frames)
    f["athlete_id"] = f["athlete_id"].astype(int)
    return f.groupby("athlete_id").sum()


def box_totals(pbox: pd.DataFrame) -> pd.DataFrame:
    """Season sums of the box counts (plus modal team) for players who played."""
    pb = pbox[~pbox["did_not_play"].fillna(False) & (pbox["minutes"].fillna(0) > 0)]
    t = pb.groupby("athlete_id")[list(BOX.values())].sum(min_count=1).fillna(0.0)
    t = t.rename(columns={v: k for k, v in BOX.items()})
    t["team_id"] = pb.groupby("athlete_id")["team_id"].agg(lambda x: x.mode().iloc[0]).astype(int)
    return t


def team_fgm_per_efgm(tbox: pd.DataFrame) -> tuple[pd.Series, float]:
    """FGM / (FGM + 0.5*3PM) per team, and the league value as a fallback."""
    g = tbox.groupby("team_id")[["field_goals_made", "three_point_field_goals_made"]].sum()
    g.index = g.index.astype(int)
    efgm = g["field_goals_made"] + 0.5 * g["three_point_field_goals_made"]
    lg = float(g["field_goals_made"].sum() / max(efgm.sum(), 1.0))
    return (g["field_goals_made"] / efgm.replace(0, np.nan)).fillna(lg), lg


def league_two_share(tbox: pd.DataFrame) -> float:
    """Share of all FGA that are two-pointers."""
    fga = float(tbox["field_goals_attempted"].sum())
    tpa = float(tbox["three_point_field_goals_attempted"].sum())
    return (fga - tpa) / fga if fga > 0 else 0.65


def shrink(num: pd.Series, den: pd.Series, q: pd.Series) -> tuple[pd.Series, float, float]:
    """Empirical-Bayes rate: (num + k*lg)/(den + k). Prior strength k by the
    method of moments over the qualified players q; NaN where den <= 0."""
    den = den.clip(lower=0.0)
    ok = den > 0
    raw = (num / den.where(ok)).clip(0.0, 1.5)
    ref = raw[q & ok]
    dref = den[q & ok]
    lg = float(num[q & ok].sum() / max(dref.sum(), 1.0))
    noise = float((lg * (1 - lg) / dref.clip(lower=1.0)).mean()) if len(dref) else 0.0
    var_true = max(float(ref.var()) - noise, 1e-6) if len(ref) > 2 else 1e-3
    k = float(np.clip(lg * (1 - lg) / var_true, *K_CLIP))
    out = ((num + k * lg) / (den + k)).where(ok)
    return out, lg, k


def compute(pbox: pd.DataFrame, stints: pd.DataFrame, tbox: pd.DataFrame
            ) -> tuple[pd.DataFrame, dict]:
    """Per-player rates and percentiles. Returns (frame indexed by athlete_id
    with r_*/p_* in percent plus raw_*/den_* diagnostics, meta descriptor)."""
    games = set(stints["game_id"].unique())
    pb = pbox[pbox["game_id"].isin(games)]
    tb = tbox[tbox["game_id"].isin(games)]
    t = box_totals(pb).join(onfloor_totals(stints), how="left")
    for c in list(ONF) + list(OPP) + ["onsec"]:
        t[c] = t[c].fillna(0.0)
    ratio, lg_ratio = team_fgm_per_efgm(tb)
    two = league_two_share(tb)

    plays = t["fga"] + FT_W * t["fta"] + t["tov"]
    tm_fgm = t["team_id"].map(ratio).fillna(lg_ratio) * t["tm_efgm"]
    nd = {
        "efg": (t["fgm"] + 0.5 * t["tpm"], t["fga"]),
        "usg": (plays, t["tm_fga"] + FT_W * t["tm_fta"] + t["tm_to"]),
        "ast": (t["ast"], tm_fgm - t["fgm"]),
        "tov": (t["tov"], plays),
        "orb": (t["orb"], t["tm_oreb"] + t["opp_dreb"]),
        "drb": (t["drb"], t["tm_dreb"] + t["opp_oreb"]),
        "ftr": (t["fta"], t["fga"]),
        "stl": (t["stl"], t["opp_poss"]),
        "blk": (t["blk"], t["opp_fga"] * two),
    }
    q = t["minutes"] >= MIN_MINUTES
    out = pd.DataFrame(index=t.index)
    out["min_cov"] = t["minutes"]
    info_list = []
    for d in DEF:
        k = d["key"]
        num, den = nd[k]
        sh, lg, prior = shrink(num, den, q)
        out[f"raw_{k}"] = 100 * num / den.clip(lower=0.0).replace(0, np.nan)
        out[f"den_{k}"] = den
        out[f"r_{k}"] = 100 * sh
        pool = sh.where(q & sh.notna())
        pct = 100 * pool.rank(pct=True, method="average")
        if d["hib"] == -1:
            pct = 100 - pct
        out[f"p_{k}"] = pct.round(0)
        info_list.append(dict(d, lg=round(100 * lg, 1), k=round(prior)))
    info = {"min": MIN_MINUTES, "list": info_list}
    return out, info


def run(league: str, season: int) -> pd.DataFrame | None:
    import importlib
    io = importlib.import_module(f"{league}rapm.io")
    cfg = importlib.import_module(f"{league}rapm.config")
    paths = cfg.SeasonPaths(season)
    stints = pd.read_parquet(paths.stints)
    if not all(c in stints.columns for c in ("home_fga", "home_efgm", "home_oreb")):
        print(f"[rates] {league} {season}: stints predate the box components; rerun run.py without --reuse-stints")
        return None
    pbox = io.load_player_box(paths)
    tbox = io.load_team_box(paths)
    out, info = compute(pbox, stints, tbox)
    out.reset_index().to_parquet(cfg.PROCESSED_DIR / f"rates_{season}.parquet")
    q = out["min_cov"] >= MIN_MINUTES
    print(f"[rates] wrote rates_{season}.parquet ({len(out)} players, {int(q.sum())} above {MIN_MINUTES} min)")
    print(f"{'rate':6} {'lg':>6} {'k':>6} {'median':>7} {'p90':>7}")
    for d in info["list"]:
        v = out.loc[q, f"r_{d['key']}"]
        print(f"{d['key']:6} {d['lg']:6.1f} {d['k']:6.0f} {v.median():7.1f} {v.quantile(0.9):7.1f}")
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", required=True)
    ap.add_argument("--season", type=int, required=True)
    a = ap.parse_args()
    run(a.league, a.season)
