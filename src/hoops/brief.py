"""Daily Brief: a nightly recap payload for the most recent completed game day.

Two sections, both for the latest local date (the schedule's `game_date`, US
Eastern — the dataset's canonical local game day) that has any finals:

  performances  every player box line from that night's finals, scored by the
                full Hollinger game score, top rows by gmsc
  surprises     D1-vs-D1 finals decided by < 20 points, ranked by
                |actual margin - model margin|, with
                the pre-game model margin computed exactly like marketeval's
                retrospective margins (players who dressed, at season-average
                minutes), the closing line where the ESPN pbp carried one, and
                an upset flag (model favorite lost)

If the season has no finals at all, a valid payload with empty arrays is
written. Writes site/data/<l>/<season>/brief.js (key "<l>/<season>/brief").

    cd src && python -m hoops.brief --league wbb --season 2027
"""
from __future__ import annotations

import argparse
import importlib
from datetime import datetime, timezone

import pandas as pd

from . import marketeval as ME
from . import sim as S

N_PERFORMANCES = 15
N_SURPRISES = 10
GMSC_FORMULA = ("PTS + 0.4*FGM - 0.7*FGA - 0.4*(FTA-FTM) + 0.7*ORB + 0.3*DRB"
                " + STL + 0.7*AST + 0.7*BLK - 0.4*PF - TOV")


# ---------------------------------------------------------------- game score

def game_score(pts, fgm, fga, ftm, fta, orb, drb, stl, ast, blk, pf, tov) -> float:
    """Hollinger game score, full formula (all components exist in the box data)."""
    return (pts + 0.4 * fgm - 0.7 * fga - 0.4 * (fta - ftm) + 0.7 * orb
            + 0.3 * drb + stl + 0.7 * ast + 0.7 * blk - 0.4 * pf - tov)


# ---------------------------------------------------------------- the night

def latest_final_day(sched: pd.DataFrame) -> str | None:
    """Most recent local game date (schedule `game_date`) with a completed game."""
    fin = sched[sched["status_type_name"] == "STATUS_FINAL"]
    if not len(fin):
        return None
    days = fin["game_date"].astype(str).str[:10]
    days = days[days.str.len() == 10]
    return str(days.max()) if len(days) else None


def night_finals(sched: pd.DataFrame, day: str) -> pd.DataFrame:
    fin = sched[sched["status_type_name"] == "STATUS_FINAL"]
    return fin[fin["game_date"].astype(str).str[:10] == day]


# ---------------------------------------------------------------- performances

def performances(pbox: pd.DataFrame, gids: set[int],
                 top: int = N_PERFORMANCES) -> list[dict]:
    """Top player box lines (by Hollinger game score) among the given finals."""
    rows = pbox[pbox["game_id"].isin(gids)]
    rows = rows[~rows["did_not_play"].fillna(False) & (rows["minutes"].fillna(0) > 0)]
    out = []
    for r in rows.itertuples(index=False):
        stat = [r.points, r.field_goals_made, r.field_goals_attempted,
                r.free_throws_made, r.free_throws_attempted,
                r.offensive_rebounds, r.defensive_rebounds, r.steals,
                r.assists, r.blocks, r.fouls, r.turnovers]
        if any(pd.isna(x) for x in stat):
            continue
        pts, fgm, fga, ftm, fta, orb, drb, stl, ast, blk, pf, tov = (float(x) for x in stat)
        reb = float(r.rebounds) if pd.notna(r.rebounds) else orb + drb
        out.append({
            "id": int(r.athlete_id),
            "name": str(r.athlete_display_name) if pd.notna(r.athlete_display_name) else "",
            "team_id": int(r.team_id),
            "opp_id": int(r.opponent_team_id) if pd.notna(r.opponent_team_id) else None,
            "gid": str(int(r.game_id)),
            "pts": int(pts), "reb": int(reb), "ast": int(ast),
            "stl": int(stl), "blk": int(blk),
            "fgm": int(fgm), "fga": int(fga), "ftm": int(ftm), "fta": int(fta),
            "tov": int(tov), "min": int(round(float(r.minutes))),
            "gmsc": round(game_score(pts, fgm, fga, ftm, fta, orb, drb,
                                     stl, ast, blk, pf, tov), 1),
        })
    out.sort(key=lambda x: (-x["gmsc"], -x["pts"], x["id"]))
    return out[:top]


# ---------------------------------------------------------------- surprises

def surprise_row(gid: int, home: int, away: int, hs: int, as_: int,
                 proj: float, line: float | None) -> dict:
    """One surprises row: shock = |actual - proj|, upset = model favorite lost."""
    actual = hs - as_
    upset = bool(proj * actual < 0)  # the model's pick (sign of proj) lost
    return {"gid": str(gid), "home": home, "away": away, "hs": hs, "as": as_,
            "proj": round(float(proj), 1),
            "line": round(float(line), 1) if line is not None and pd.notna(line) else None,
            "actual": int(actual),
            "shock": round(abs(actual - float(proj)), 1),
            "upset": upset}


def surprises(mi: dict, fin: pd.DataFrame, pbox: pd.DataFrame,
              line: pd.Series | None, top: int = N_SURPRISES) -> list[dict]:
    """That night's D1-vs-D1 finals ranked by result-vs-model shock.

    Model margins use marketeval's retrospective convention: the players who
    actually dressed that game, at season-average minutes filling 200. Games
    whose box data is missing fall back to roster-mode strengths.
    """
    d1 = mi["d1"]
    gids = {int(g) for g in fin["game_id"].dropna()}
    ds = ME.dressed_strengths(mi, pbox[pbox["game_id"].isin(gids)])
    out = []
    for r in fin.itertuples(index=False):
        try:
            g, h, a = int(r.game_id), int(r.home_id), int(r.away_id)
            hs, as_ = int(float(r.home_score)), int(float(r.away_score))
        except (TypeError, ValueError):
            continue
        if h not in d1 or a not in d1:
            continue
        neutral = bool(r.neutral_site) if pd.notna(r.neutral_site) else False
        oh, dh = ds.get((g, h), (None, None))
        oa, da = ds.get((g, a), (None, None))
        proj, _ = S.game_projection(mi, h, a, neutral, oh=oh, dh=dh, oa=oa, da=da)
        lv = float(line.get(g)) if line is not None and g in line.index else None
        # competitive games only: a 30-point blowout nobody expected to be close
        # isn't a "surprise" worth surfacing — keep finals decided by < 20
        if abs(hs - as_) >= 20:
            continue
        out.append(surprise_row(g, h, a, hs, as_, proj, lv))
    out.sort(key=lambda x: (-x["shock"], x["gid"]))
    return out[:top]


# ---------------------------------------------------------------- export

def run(league: str, season: int, cfg, io, pbox, tbox, sched,
        mi: dict | None = None) -> dict:
    day = latest_final_day(sched)
    meta = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "day": day, "model": None, "n_final": 0,
            "gmsc": GMSC_FORMULA,
            "minutes": "players who dressed, at season-average minutes",
            "line_source": "ESPN pbp listed line (closing)"}
    payload = {"meta": meta, "performances": [], "surprises": []}
    if day is None:  # no finals at all: valid payload, empty arrays
        return payload
    fin = night_finals(sched, day)
    meta["n_final"] = int(len(fin))
    gids = {int(g) for g in fin["game_id"].dropna()}
    payload["performances"] = performances(pbox, gids)
    mi = mi or S.model_inputs(league, season, cfg, io, pbox, tbox)
    meta["model"] = mi["model"]
    try:
        from .vegas import lines
        line = lines(cfg.SeasonPaths(season).pbp)
    except Exception as e:  # noqa: BLE001
        print(f"[brief] no lines from pbp: {type(e).__name__}")
        line = None
    payload["surprises"] = surprises(mi, fin, pbox, line)
    return payload


def export_brief(league, season, cfg, io, pbox, tbox, sched, outdir,
                 mi: dict | None = None) -> None:
    """Build-time hook: write site/data/<l>/<season>/brief.js."""
    from .site import _write
    payload = run(league, season, cfg, io, pbox, tbox, sched, mi)
    _write(outdir / "brief.js", f"{S.LEAGUES[league]}/{season}/brief", payload)
    print(f"[site] {league} brief: {payload['meta']['day']} — "
          f"{payload['meta']['n_final']} finals, "
          f"{len(payload['performances'])} performances, "
          f"{len(payload['surprises'])} surprises")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", choices=["wbb", "mbb"], required=True)
    ap.add_argument("--season", type=int, required=True)
    a = ap.parse_args()
    cfg = importlib.import_module(f"{a.league}rapm.config")
    io = importlib.import_module(f"{a.league}rapm.io")
    paths = cfg.SeasonPaths(a.season)
    pbox, tbox = io.load_player_box(paths), io.load_team_box(paths)
    sched = pd.read_parquet(paths.pbp.parent / f"schedule_{a.season}.parquet")
    from .site import DATA, LEAGUES as L
    export_brief(a.league, a.season, cfg, io, pbox, tbox, sched,
                 DATA / L[a.league] / str(a.season))


if __name__ == "__main__":
    main()
