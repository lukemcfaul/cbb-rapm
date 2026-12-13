"""Forward pick ledger: what the model would have bet, recorded before tip.

Why this exists: the season-to-date scorecard in hoops.marketeval is honest about
being RETROSPECTIVE - the nightly ratings are refit on the very games it grades,
which inflates the ATS record badly (measured on this project: 50.3% at edge 0
becomes 64.8% at edge 4 once the graded games are back in the fit). The only way
to know whether the model beats a closing number is to write the pick down first.

So this module keeps an append-only ledger per league:

  record_picks(league, season)  every game on TODAY's Eastern slate that is still
      scheduled, hasn't tipped, is D1-vs-D1, has a posted line (hoops.odds, ESPN)
      and sits inside +-MAX_ABS_SPREAD gets one row: the line we saw, the margin
      this morning's ratings projected, the gap between them, and the side that
      gap points at. Keyed by game_id, so a second run the same day adds nothing.

  grade(league)  pending rows whose game is final get a result against the line
      that was recorded (never a later one) and units at flat 1u, -110.

Rows are only ever appended, or flipped once from pending to graded. Nothing
else is rewritten, and the file is committed back to the repo by the nightly
workflow, so the history cannot be quietly refit.

    cd src && python -m hoops.tracker --league mbb      # grade, then record
"""
from __future__ import annotations

import argparse
import importlib
import json
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from . import sim as S

ET = ZoneInfo("America/New_York")
# Spreads wider than this are excluded everywhere a pick is recommended: the
# model's blowout tail is its weakest region and the market's juice there is the
# worst. hoops.marketeval imports this for the edge board.
MAX_ABS_SPREAD = 12.0
# a pick exists only when the model disagrees with the line by MORE than this
# (added 2026-12-12, same day the ledger started; no graded row predates it)
MIN_EDGE = 3.5
# 1 unit risked at -110 returns 100/110 on a win, loses the unit, refunds a push.
WIN_UNITS = 0.91
# Cumulative disagreement thresholds, as everywhere else in the project
# (vegas.EDGES / marketeval.EDGES): "the model was at least N points off the line".
EDGE_BUCKETS = (0, 4, 6, 8)
# The ledger starts here; earlier games are deliberately NOT retro-filled.
START_DATE = "2026-12-13"
LEDGER_NAME = "picks_ledger.json"


# ---------------------------------------------------------------- ledger file

def ledger_path(league: str) -> Path:
    cfg = importlib.import_module(f"{league}rapm.config")
    return cfg.PROCESSED_DIR / LEDGER_NAME


def load_ledger(path: Path, league: str) -> dict:
    """The ledger as stored, or an empty one. Never raises on a missing file."""
    if path.exists():
        try:
            led = json.loads(path.read_text())
            if isinstance(led, dict) and isinstance(led.get("entries"), list):
                return led
        except (json.JSONDecodeError, OSError) as e:
            raise RuntimeError(f"{path} is unreadable ({e}); refusing to overwrite it") from e
    return {"league": league, "start": START_DATE, "price": -110, "entries": []}


def save_ledger(path: Path, led: dict) -> None:
    led["updated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    path.parent.mkdir(parents=True, exist_ok=True)
    # one entry per line-ish: indent keeps the nightly commit diff readable
    path.write_text(json.dumps(led, indent=1, sort_keys=False) + "\n")


def by_game(led: dict) -> dict[str, dict]:
    return {str(e["game_id"]): e for e in led["entries"]}


# ---------------------------------------------------------------- pure core

def side_label(name: str, spread: float) -> str:
    """"Duke -4.5" / "Duke +4.5" / "Duke pk" - the side's own point spread."""
    if spread == 0:
        return f"{name} pk"
    return f"{name} {'+' if spread > 0 else '-'}{abs(spread):.1f}"


def candidates(league: str, season: int, sched: pd.DataFrame, odds: dict, d1: set[int],
               project, now: datetime, day: str | None = None,
               max_abs_spread: float = MAX_ABS_SPREAD,
               min_edge: float = MIN_EDGE) -> list[dict]:
    """Pending pick rows for today's not-yet-tipped lined games.

    `project(home, away, neutral) -> (model home margin, total)`; `odds` is
    hoops.odds.upcoming()'s {game_id: {"spread": home margin implied, ...}}.
    Games are kept only when: Eastern tip day == `day` (default: today in ET),
    status still scheduled, tip strictly in the future, both teams D1, a spread
    is posted, |spread| <= max_abs_spread, and |model - line| > min_edge.
    """
    day = day or now.astimezone(ET).strftime("%Y-%m-%d")
    out = []
    for r in sched.itertuples(index=False):
        try:
            gid, h, a = int(r.game_id), int(r.home_id), int(r.away_id)
        except (TypeError, ValueError):
            continue
        o = odds.get(str(gid)) or odds.get(gid)
        if not o or o.get("spread") is None:
            continue
        if r.status_type_name != "STATUS_SCHEDULED" or h not in d1 or a not in d1:
            continue
        tip = pd.to_datetime(r.date, utc=True, errors="coerce")
        if pd.isna(tip) or tip.tz_convert(ET).strftime("%Y-%m-%d") != day:
            continue
        if tip.to_pydatetime() <= now:      # never record a pick after tip-off
            continue
        spread = float(o["spread"])         # + = home favored, home-margin scale
        if abs(spread) > max_abs_spread:
            continue
        neutral = bool(r.neutral_site) if pd.notna(r.neutral_site) else False
        margin, _ = project(h, a, neutral)
        edge = round(margin - spread, 2)
        if abs(edge) <= min_edge:           # only record real disagreements
            continue
        home_side = edge > 0
        tid = h if home_side else a
        nm = _s(getattr(r, "home_display_name" if home_side else "away_display_name", "")) or str(tid)
        out.append({
            "date": day,
            "game_id": gid,
            "league": league,
            "season": int(season),
            "teams": {"home": {"id": h, "name": _s(getattr(r, "home_display_name", ""))},
                      "away": {"id": a, "name": _s(getattr(r, "away_display_name", ""))}},
            "neutral": neutral,
            "tip": str(r.date),
            "line_home": round(spread, 2),
            "model_margin_home": round(float(margin), 2),
            "edge": edge,
            "side": "home" if home_side else "away",
            "side_id": tid,
            "side_label": side_label(nm, round(-spread if home_side else spread, 1)),
            "book": _s(o.get("book")),
            "status": "pending",
            "result": None,
            "units": None,
            "final_home": None,
            "final_away": None,
            "recorded": now.astimezone(timezone.utc).isoformat(timespec="seconds"),
        })
    out.sort(key=lambda e: (e["tip"], e["game_id"]))
    return out


def _s(x) -> str:
    return x if isinstance(x, str) else ""


def append(led: dict, picks: list[dict]) -> list[dict]:
    """Add rows whose game_id isn't in the ledger yet. Returns the rows added."""
    have = set(by_game(led))
    added = []
    for p in picks:
        if str(p["game_id"]) in have:
            continue
        have.add(str(p["game_id"]))
        led["entries"].append(p)
        added.append(p)
    return added


def result_for(side: str, line_home: float, home_score: float, away_score: float) -> tuple[str, float]:
    """Graded against the line as recorded: cover = final home margin - line."""
    cover = (float(home_score) - float(away_score)) - float(line_home)
    if cover == 0:
        return "push", 0.0
    won = cover > 0 if side == "home" else cover < 0
    return ("win", WIN_UNITS) if won else ("loss", -1.0)


def finals_from_schedule(sched: pd.DataFrame) -> dict[int, dict]:
    """{game_id: {"status": "final", "home": pts, "away": pts}} (+ canceled games)."""
    out: dict[int, dict] = {}
    for r in sched.itertuples(index=False):
        try:
            gid = int(r.game_id)
        except (TypeError, ValueError):
            continue
        if r.status_type_name == "STATUS_FINAL":
            if pd.isna(r.home_score) or pd.isna(r.away_score):
                continue        # "final" with no score yet: leave the pick pending
            try:
                out[gid] = {"status": "final", "home": float(r.home_score),
                            "away": float(r.away_score)}
            except (TypeError, ValueError):
                continue
        elif r.status_type_name == "STATUS_CANCELED":
            out[gid] = {"status": "canceled"}
    return out


def grade_entries(led: dict, finals: dict[int, dict], now: datetime | None = None) -> list[dict]:
    """Settle pending rows from final scores. Graded rows are never touched."""
    now = now or datetime.now(timezone.utc)
    stamp = now.astimezone(timezone.utc).isoformat(timespec="seconds")
    done = []
    for e in led["entries"]:
        if e.get("status") != "pending":
            continue
        f = finals.get(int(e["game_id"]))
        if not f:
            continue
        if f["status"] == "canceled":       # no game, no bet
            e.update(status="graded", result="void", units=0.0, graded=stamp)
            done.append(e)
            continue
        res, u = result_for(e["side"], e["line_home"], f["home"], f["away"])
        e.update(status="graded", result=res, units=u, graded=stamp,
                 final_home=int(f["home"]), final_away=int(f["away"]))
        done.append(e)
    return done


# ---------------------------------------------------------------- summaries

def _blank() -> dict:
    return {"w": 0, "l": 0, "p": 0, "void": 0, "units": 0.0}


def _add(rec: dict, e: dict) -> None:
    rec[{"win": "w", "loss": "l", "push": "p"}.get(e["result"], "void")] += 1
    rec["units"] += float(e.get("units") or 0.0)


def _close(rec: dict) -> dict:
    dec = rec["w"] + rec["l"]
    n = dec + rec["p"] + rec["void"]
    return {**rec, "units": round(rec["units"], 2), "n": n,
            "win_pct": round(rec["w"] / dec, 4) if dec else None,
            "roi": round(rec["units"] / n, 4) if n else None}


def graded(led: dict) -> list[dict]:
    return [e for e in led["entries"] if e.get("status") == "graded" and e.get("result")]


def summary(led: dict) -> dict:
    """Cumulative record/units overall, by edge bucket, by month, plus the curve."""
    g = sorted(graded(led), key=lambda e: (e["date"], e["game_id"]))
    overall, months, buckets = _blank(), {}, {e: _blank() for e in EDGE_BUCKETS}
    # one curve point per day (cumulative units after that day's last pick settles)
    by_day: dict[str, list] = {}
    cum = 0.0
    for e in g:
        _add(overall, e)
        _add(months.setdefault(e["date"][:7], _blank()), e)
        for b in EDGE_BUCKETS:
            if abs(float(e["edge"])) >= max(b, 0.01):
                _add(buckets[b], e)
        cum += float(e.get("units") or 0.0)
        d = by_day.setdefault(e["date"], [e["date"], 0.0, 0])
        d[1], d[2] = round(cum, 2), d[2] + 1
    return {
        "record": _close(overall),
        "pending": sum(1 for e in led["entries"] if e.get("status") == "pending"),
        "by_edge": [{"edge": b, **_close(buckets[b])} for b in EDGE_BUCKETS],
        "by_month": [{"month": m, **_close(months[m])} for m in sorted(months)],
        "curve": [by_day[d] for d in sorted(by_day)],   # [date, cumulative units, picks that day]
    }


# ---------------------------------------------------------------- shells

def _season_inputs(league: str, season: int):
    """(cfg, io, sched, model inputs) for one league-season - the same ratings
    hoops.sim and hoops.marketeval project with (roster mode)."""
    cfg = importlib.import_module(f"{league}rapm.config")
    io = importlib.import_module(f"{league}rapm.io")
    paths = cfg.SeasonPaths(season)
    sched = pd.read_parquet(paths.pbp.parent / f"schedule_{season}.parquet")
    mi = S.model_inputs(league, season, cfg, io, io.load_player_box(paths), io.load_team_box(paths))
    return cfg, io, sched, mi


def record_picks(league: str, season: int, *, sched: pd.DataFrame | None = None,
                 odds: dict | None = None, mi: dict | None = None,
                 now: datetime | None = None, day: str | None = None,
                 path: Path | None = None) -> list[dict]:
    """Append today's picks to the ledger; returns the rows added (possibly none)."""
    now = now or datetime.now(timezone.utc)
    path = path or ledger_path(league)
    if sched is None or mi is None:
        _, _, sched, mi = _season_inputs(league, season)
    if odds is None:
        from . import odds as hodds
        try:
            odds = hodds.upcoming(league, sched, now)
        except Exception as e:  # noqa: BLE001  - no lines, no picks; never a hard fail
            print(f"[tracker] {league} odds unavailable ({type(e).__name__}); recorded nothing")
            return []
    picks = candidates(league, season, sched, odds, mi["d1"],
                       lambda h, a, n: S.game_projection(mi, h, a, n), now, day)
    led = load_ledger(path, league)
    added = append(led, picks)
    if added or not path.exists():   # first run writes the empty ledger, so the
        save_ledger(path, led)       # file exists for the site export and the commit step
    print(f"[tracker] {league} {day or now.astimezone(ET).strftime('%Y-%m-%d')}: "
          f"{len(picks)} qualifying games, {len(added)} new picks recorded "
          f"({len(led['entries'])} in the ledger)")
    return added


def grade(league: str, *, finals: dict[int, dict] | None = None,
          now: datetime | None = None, path: Path | None = None) -> list[dict]:
    """Settle every pending row that now has a final score. Returns rows graded."""
    path = path or ledger_path(league)
    led = load_ledger(path, league)
    pending = [e for e in led["entries"] if e.get("status") == "pending"]
    if not pending:
        print(f"[tracker] {league}: nothing pending to grade")
        return []
    if finals is None:
        cfg = importlib.import_module(f"{league}rapm.config")
        finals = {}
        for season in sorted({int(e.get("season") or 0) for e in pending} - {0}):
            p = cfg.SeasonPaths(season).pbp.parent / f"schedule_{season}.parquet"
            if p.exists():
                finals.update(finals_from_schedule(pd.read_parquet(
                    p, columns=["game_id", "status_type_name", "home_score", "away_score"])))
    done = grade_entries(led, finals, now)
    if done:
        save_ledger(path, led)
    rec = summary(led)["record"]
    print(f"[tracker] {league}: graded {len(done)} of {len(pending)} pending "
          f"(record {rec['w']}-{rec['l']}-{rec['p']}, {rec['units']:+.2f}u)")
    return done


# ---------------------------------------------------------------- export

def payload(league: str, path: Path | None = None) -> dict:
    led = load_ledger(path or ledger_path(league), league)
    entries = sorted(led["entries"], key=lambda e: (e["date"], e.get("tip") or "", e["game_id"]),
                     reverse=True)
    s = summary(led)
    dates = sorted({e["date"] for e in led["entries"]})
    return {
        "meta": {
            "league": S.LEAGUES[league], "start": dates[0] if dates else led.get("start", START_DATE),
            "cap": MAX_ABS_SPREAD, "price": -110, "win_units": WIN_UNITS,
            "break_even": round(1 / (1 + WIN_UNITS), 4),
            "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "forward": True, "n": len(led["entries"]),
            "note": ("picks recorded each morning before tip from that day's ratings; "
                     f"spreads capped at +-{MAX_ABS_SPREAD:.0f}; graded at -110 flat"),
        },
        "entries": entries,
        **s,
    }


def export_tracker(league: str, outdir: Path) -> None:
    """Build-time hook: write site/data/<w|m>/tracker.js (league level, like hca.js)."""
    from .site import _write
    p = payload(league)
    _write(outdir / "tracker.js", f"{S.LEAGUES[league]}/tracker", p)
    r = p["record"]
    print(f"[site] {league} pick tracker: {p['meta']['n']} picks, {r['w']}-{r['l']}-{r['p']} "
          f"graded, {r['units']:+.2f}u, {p['pending']} pending")


def main() -> None:
    ap = argparse.ArgumentParser(description="Record today's picks and grade yesterday's.")
    ap.add_argument("--league", choices=["wbb", "mbb"], required=True)
    ap.add_argument("--season", type=int, default=None, help="default: the current season")
    ap.add_argument("--day", default=None, help="Eastern slate day to record (default: today)")
    ap.add_argument("--grade-only", action="store_true")
    ap.add_argument("--record-only", action="store_true")
    a = ap.parse_args()
    today = datetime.now(ET)
    season = a.season or today.year + (1 if today.month >= 8 else 0)
    if not a.record_only:
        grade(a.league)
    if not a.grade_only:
        record_picks(a.league, season, day=a.day)


if __name__ == "__main__":
    main()
