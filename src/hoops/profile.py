"""Player and team profiles built on top of the ratings, for the site export.

Pulls together, for one league-season:
  wins added          value.py        rating x playing time on a wins scale
  skill ratings       skills.py       four-factor RAPM (read from skills_<season>.parquet)
  shot quality/making shots.py        from ESPN shot locations (optional extract)
  bio                 rosters extract height and class year (optional)
  archetype           archetypes.py   nearest saved style centroid
  prospect score      here            heuristic blend of impact, production, size and youth
  scouting report     here            per-team four factors, style and key players in words
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import archetypes as A
from . import boxprior as BP
from . import project as P
from . import rates as RT
from . import shots as SH
from . import skills as SK
from . import value as V

SKILL_COLS = ["o_efg", "o_tov", "o_orb", "o_ftr", "d_efg", "d_tov", "d_reb", "d_ftr"]
YOUTH = {"Fr": 1.0, "So": 0.5, "Jr": 0.0, "Sr": -0.4}
PROSPECT_MIN = 100  # rated minutes before a prospect score is shown


def _z(s: pd.Series, mask: pd.Series) -> pd.Series:
    ref = s[mask & s.notna()]
    if len(ref) < 20 or ref.std() == 0:
        return pd.Series(0.0, index=s.index)
    return ((s - ref.mean()) / ref.std()).clip(-3.5, 3.5)


def four_factors(tbox: pd.DataFrame, d1: set[int]) -> pd.DataFrame:
    """Season four factors for and against every D1 team (percent units)."""
    tb = tbox.copy()
    tb["to"] = tb["total_turnovers"] if "total_turnovers" in tb else tb["turnovers"]
    keep = ["game_id", "team_id", "field_goals_made", "field_goals_attempted", "three_point_field_goals_made",
            "three_point_field_goals_attempted", "free_throws_attempted", "offensive_rebounds",
            "defensive_rebounds", "to"]
    tb = tb[keep].apply(pd.to_numeric, errors="coerce")
    opp = tb.rename(columns={c: "opp_" + c for c in keep if c not in ("game_id",)})
    m = tb.merge(opp, on="game_id")
    m = m[m["team_id"] != m["opp_team_id"]]
    m = m[m["team_id"].isin(d1)]
    g = m.groupby("team_id").sum(numeric_only=True)

    def side(p: str, q: str) -> dict:
        fga = g[p + "field_goals_attempted"]
        poss = fga - g[p + "offensive_rebounds"] + g[p + "to"] + 0.44 * g[p + "free_throws_attempted"]
        return {
            "efg": 100 * (g[p + "field_goals_made"] + 0.5 * g[p + "three_point_field_goals_made"]) / fga,
            "tov": 100 * g[p + "to"] / poss,
            "orb": 100 * g[p + "offensive_rebounds"] / (g[p + "offensive_rebounds"] + g[q + "defensive_rebounds"]),
            "ftr": 100 * g[p + "free_throws_attempted"] / fga,
            "tpr": 100 * g[p + "three_point_field_goals_attempted"] / fga,
        }
    o, d = side("", "opp_"), side("opp_", "")
    out = pd.DataFrame({f"o_{k}": v for k, v in o.items()} | {f"d_{k}": v for k, v in d.items()})
    return out.replace([np.inf, -np.inf], np.nan)


# (column, higher is better?, phrase when good, phrase when bad, unit)
FACTOR_TEXT = [
    ("o_efg", True, "Shoots efficiently", "Struggles to shoot", "eFG%"),
    ("o_tov", False, "Takes care of the ball", "Turns it over a lot", "turnover rate"),
    ("o_orb", True, "Crashes the offensive glass", "Gets few second chances", "offensive rebound rate"),
    ("o_ftr", True, "Gets to the free-throw line", "Rarely gets to the line", "free-throw attempts per 100 shots"),
    ("d_efg", False, "Holds opponents to poor shooting", "Gives up efficient shooting", "opponent eFG%"),
    ("d_tov", True, "Forces turnovers", "Rarely forces turnovers", "opponent turnover rate"),
    ("d_orb", False, "Cleans the defensive glass", "Gives up offensive rebounds", "opponent offensive rebound rate"),
    ("d_ftr", False, "Defends without fouling", "Fouls a lot", "opponent free-throw attempts per 100 shots"),
]


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def build(league, season, cfg, io, pbox, tbox, sched, ratings, proj_ratings, sd, pace, lg_pace,
          stints=None):
    """ratings: ridge frame indexed by athlete_id. proj_ratings: the projection model's
    frame (prior if it exists). sd: game-margin spread, for points per win."""
    paths = cfg.SeasonPaths(season)
    raw = paths.pbp.parent
    d1 = io.d1_team_ids(paths)
    ex = pd.DataFrame(index=ratings.index)
    info: dict = {}

    # ---- wins added
    ppw = V.points_per_win(sd)
    repl = V.replacement_level(ratings)
    ex["wa"] = V.wins_added(ratings, pace, lg_pace, ppw, repl)
    info["ppw"], info["repl"] = round(ppw, 1), round(repl, 2)

    # ---- skills
    sk_path = cfg.PROCESSED_DIR / f"skills_{season}.parquet"
    info["skills"] = sk_path.exists()
    if info["skills"]:
        sk = pd.read_parquet(sk_path).set_index("athlete_id")
        for c in SKILL_COLS:
            ex[c] = sk[c].reindex(ex.index)

    # ---- on-floor rates (observed, non-RAPM skills; see rates.py)
    try:
        if stints is None:
            stints = pd.read_parquet(paths.stints)
        if all(c in stints.columns for c in ("home_fga", "home_efgm", "home_oreb")):
            rt, rinfo = RT.compute(pbox, stints, tbox)
            for c in RT.EXPORT_COLS:
                ex[c] = rt[c].reindex(ex.index)
            info["rates"] = rinfo
    except Exception as e:  # noqa: BLE001
        print(f"[profile] rates skipped: {e}")

    # ---- shots
    shots = chart = None
    team_shots = (None, None)
    sp = raw / f"shots_{season}.parquet"
    info["shots"] = False
    if sp.exists():
        try:
            shots = SH.load(sp)
            shots = SH.add_expected(shots, SH.fit_expected(shots))
            ss = SH.summarize(shots, "athlete_id")
            ex["sfga"] = ss["fga"].reindex(ex.index)
            ex["sq"] = ss["xefg"].reindex(ex.index)
            ex["sm"] = ss["make"].reindex(ex.index)
            ex["rim"] = (ss["rim_share"] + ss["paint_share"]).reindex(ex.index)
            ex["mid"] = ss["mid_share"].reindex(ex.index)
            ex["thr"] = ss["three_share"].reindex(ex.index)
            chart = SH.chart_bins(shots)
            team_shots = SH.team_profiles(shots)
            info["shots"] = True
            info["lg_xefg"] = round(float((shots["xp"] * shots["val"]).mean() * 100), 1)
        except Exception as e:  # noqa: BLE001
            print(f"[profile] shots skipped: {e}")
            shots = None

    # ---- bio
    ros = A.load_rosters(raw / f"rosters_{season}.parquet")
    ex["ht"] = ros.set_index("athlete_id")["ht_in"].reindex(ex.index) if ros is not None else np.nan
    ex["cls"] = ros.set_index("athlete_id")["cls"].reindex(ex.index).fillna("") if ros is not None else ""
    info["bio"] = ros is not None

    # ---- archetypes
    model = A.load(league)
    ex["arch"] = -1
    if model:
        ssum = SH.summarize(shots, "athlete_id") if shots is not None else None
        f = A.features(pbox, ssum, ros)
        ex["arch"] = A.assign(f, model).reindex(ex.index).fillna(-1).astype(int)
        info["archetypes"] = [{"name": n, "blurb": b} for n, b in zip(model["names"], model["blurbs"])]

    # ---- prospect score (heuristic; see METHODOLOGY section 21)
    mins = ratings["minutes"].fillna(0)
    q = mins >= PROSPECT_MIN
    imp = proj_ratings["rapm"].reindex(ex.index)
    rel = mins / (mins + 300.0)
    lines = BP.box_lines(pbox)
    prev_r = cfg.SeasonPaths(season - 1).ratings
    prev_b = cfg.SeasonPaths(season - 1).player_box
    try:
        if prev_r.exists() and prev_b.exists():
            bm = BP.BoxModel().fit(BP.box_lines(io.load_player_box(cfg.SeasonPaths(season - 1))), pd.read_parquet(prev_r))
        else:
            bm = BP.BoxModel().fit(lines, ratings.reset_index())
        bp = bm.predict(lines)
        ex["boxr"] = (bp["orapm"] + bp["drapm"]).reindex(ex.index)
    except Exception as e:  # noqa: BLE001
        print(f"[profile] box estimate skipped: {e}")
        ex["boxr"] = np.nan
    pos = ratings["position"].fillna("").astype(str).str[-1:].replace({"": "G"})
    size = pd.Series(0.0, index=ex.index)
    for grp in pos.unique():
        m = pos == grp
        size[m] = _z(ex["ht"][m], q[m]).fillna(0.0)
    youth = ex["cls"].map(YOUTH).fillna(0.0)
    raw_score = (0.45 * _z(imp, q).fillna(0) * rel + 0.35 * _z(ex["boxr"], q).fillna(0) * (mins / (mins + 100.0))
                 + 0.20 * size.clip(-2, 2) + 0.50 * youth)
    ex["pro"] = (100 * raw_score.where(q).rank(pct=True)).where(q)      # percentile among qualified players
    ex["prk"] = raw_score.where(q).rank(ascending=False, method="first")

    return ex, info, chart, team_shots, d1


def scouting_reports(teams: list[dict], ff: pd.DataFrame, team_shots, players: pd.DataFrame, arch_names: list[str],
                     lg_pace: float) -> dict[int, dict]:
    """players: frame with team_id, name, ppg, mpg, rapm, wa, arch, sm, sfga, cls, ht, min + skill cols."""
    n = len(ff)
    ranks = {}
    for col, hi, *_ in FACTOR_TEXT:
        ranks[col] = ff[col].rank(ascending=not hi, method="min")
    off_s, def_s = team_shots
    pace_rank = pd.Series({t["id"]: t["pace"] for t in teams}).rank(ascending=False, method="min")
    tpr_rank = ff["o_tpr"].rank(ascending=False, method="min")
    out = {}
    for t in teams:
        tid = t["id"]
        if tid not in ff.index:
            continue
        table, good, bad = {}, [], []
        for col, hi, gtxt, btxt, unit in FACTOR_TEXT:
            v, rk = ff.at[tid, col], ranks[col].get(tid)
            if pd.isna(v) or pd.isna(rk):
                continue
            rk = int(rk)
            table[col] = [round(float(v), 1), rk]
            line = f"{v:.1f} {unit}, {_ordinal(rk)} of {n}"
            if rk <= max(3, round(0.15 * n)):
                good.append((rk, f"{gtxt}: {line}"))
            elif rk > n - max(3, round(0.15 * n)):
                bad.append((-rk, f"{btxt}: {line}"))
        style = []
        pr = int(pace_rank.get(tid, n / 2))
        if pr <= 0.2 * n:
            style.append(f"Plays fast: {t['pace']:.1f} possessions a game, {_ordinal(pr)} of {n}")
        elif pr > 0.8 * n:
            style.append(f"Plays slow: {t['pace']:.1f} possessions a game, {_ordinal(pr)} of {n}")
        tr = int(tpr_rank.get(tid, n / 2)); tp = ff.at[tid, "o_tpr"]
        if tr <= 0.2 * n:
            style.append(f"Three-point heavy: {tp:.0f}% of shots are threes, {_ordinal(tr)} of {n}")
        elif tr > 0.8 * n:
            style.append(f"Rarely shoots threes: {tp:.0f}% of shots, {_ordinal(tr)} of {n}")
        if off_s is not None and tid in off_s.index:
            o = off_s.loc[tid]
            style.append(f"Shot mix: {o['rim_share'] + o['paint_share']:.0f}% inside 10 feet, {o['mid_share']:.0f}% midrange, "
                         f"{o['three_share']:.0f}% threes; shot quality {o['xefg']:.1f} expected eFG%, shot-making {o['make']:+.1f}")
        if def_s is not None and tid in def_s.index:
            d = def_s.loc[tid]
            style.append(f"Opponents' shots: {d['rim_share'] + d['paint_share']:.0f}% inside 10 feet, {d['three_share']:.0f}% threes; "
                         f"they shoot {d['make'] + 0.0:+.1f} eFG points versus expected".replace("-0.0", "+0.0"))

        ro = players[players["team_id"] == tid]
        ro = ro[ro["min"].fillna(0) > 0]
        people = []
        for _, p in ro.sort_values("wa", ascending=False).head(3).iterrows():
            a = arch_names[int(p["arch"])] if 0 <= int(p["arch"]) < len(arch_names) else ""
            bits = [f"{p['ppg']:.1f} ppg" if pd.notna(p["ppg"]) else "", f"RAPM {p['rapm']:+.1f}", f"{p['wa']:.1f} wins added"]
            people.append(f"{p['name']}{' (' + a + ')' if a else ''}: " + ", ".join(b for b in bits if b))
        notes = []
        sh = ro[ro["sfga"].fillna(0) >= 40] if "sfga" in ro else ro.iloc[0:0]
        if len(sh):
            b = sh.sort_values("sm", ascending=False).iloc[0]
            if b["sm"] > 2:
                notes.append(f"Best shot-maker: {b['name']}, {b['sm']:+.1f} eFG points above expected on {int(b['sfga'])} shots")
        for col, txt in (("d_efg", "Top shot defender"), ("d_reb", "Top defensive rebounder"),
                         ("d_tov", "Top turnover-forcer"), ("o_orb", "Top offensive rebounder")):
            if col in ro and ro[col].notna().any():
                b = ro.sort_values(col, ascending=False).iloc[0]
                if b[col] > 1.0:
                    notes.append(f"{txt} by on-court impact: {b['name']} ({b[col]:+.1f})")
        rot = ro[ro["mpg"].fillna(0) >= 10]
        depth = []
        if len(rot):
            depth.append(f"{len(rot)} players average 10+ minutes")
            w = rot["mpg"]
            cl = rot["cls"].map({"Fr": 1, "So": 2, "Jr": 3, "Sr": 4})
            if cl.notna().sum() >= 4:
                e = float(np.average(cl.dropna(), weights=w[cl.notna()]))
                depth.append(f"experience {e:.1f} on a 1 (all freshmen) to 4 (all seniors) scale")
            if rot["ht"].notna().sum() >= 4:
                h = float(np.average(rot["ht"].dropna(), weights=w[rot["ht"].notna()]))
                depth.append(f"average height {int(h // 12)}'{h % 12:.0f}\"")
        out[tid] = {"ff": table, "good": [x for _, x in sorted(good)][:4], "bad": [x for _, x in sorted(bad)][:4],
                    "style": style, "people": people, "notes": notes[:4], "depth": ", ".join(depth)}
    return out
