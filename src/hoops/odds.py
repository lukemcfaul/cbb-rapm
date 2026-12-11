"""Betting lines for upcoming games, from ESPN's public odds endpoint.

For every scheduled game in the next few days, ask ESPN for the listed line (its
betting partner's spread and total). Lines usually post about a day before tip-off,
so most games further out have none yet. Returns
{game_id: {"spread": home margin the line implies (+ = home favored), "total": over/under,
           "open": opening spread on the same scale, "book": provider}}.

Runs at site-build time. If ESPN can't be reached (or its format changes) the build
carries on without lines.
"""
from __future__ import annotations

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pandas as pd

SPORT = {"wbb": "womens-college-basketball", "mbb": "mens-college-basketball"}
URL = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/{sport}/events/{id}/competitions/{id}/odds"
DAYS_AHEAD = 4


def _get(url: str, timeout: float = 15.0):
    req = urllib.request.Request(url, headers={"User-Agent": "cbb-rapm/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
        return json.loads(r.read().decode())


def _num(x):
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip().upper()
    if s in ("EVEN", "PK", "PICK"):
        return 0.0
    try:
        return float(s)
    except ValueError:
        return None


def parse(item: dict) -> dict | None:
    """ESPN quotes the home team's point spread (negative = home favored); flip it to a margin."""
    home = item.get("homeTeamOdds") or {}
    cur = _num(item.get("spread"))
    if cur is None:
        for k in ("current", "close", "open"):
            cur = _num(((home.get(k) or {}).get("pointSpread") or {}).get("american"))
            if cur is not None:
                break
    if cur is None:
        return None
    opn = _num(((home.get("open") or {}).get("pointSpread") or {}).get("american"))
    return {"spread": -cur, "total": _num(item.get("overUnder")),
            "open": -opn if opn is not None else None,
            "book": (item.get("provider") or {}).get("name", "")}


def upcoming(league: str, sched: pd.DataFrame, now: datetime | None = None) -> dict[str, dict]:
    now = now or datetime.now(timezone.utc)
    t = pd.to_datetime(sched["date"], utc=True, errors="coerce")
    m = (sched["status_type_name"] == "STATUS_SCHEDULED") & (t >= now - timedelta(hours=6)) \
        & (t <= now + timedelta(days=DAYS_AHEAD))
    ids = [int(g) for g in sched.loc[m, "game_id"]]
    if not ids:
        return {}
    sport = SPORT[league]
    _get(URL.format(sport=sport, id=ids[0]), timeout=10)  # probe: raises if ESPN is unreachable

    def one(gid):
        try:
            items = _get(URL.format(sport=sport, id=gid)).get("items") or []
            return gid, parse(items[0]) if items else None
        except Exception:  # noqa: BLE001
            return gid, None
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, ids))
    return {str(g): o for g, o in res if o}
