"""The Odds API (the-odds-api.com): multi-book CBB lines, men's and women's.

A keyed JSON API — sign up free at https://the-odds-api.com (500 credits/mo on
the free tier). Set the key in the environment; nothing here fetches without it:

    export THEODDS_API_KEY=...

Sport keys: basketball_ncaab (men), basketball_wncaab (women).
Cost accounting: one /odds call costs (#markets x #regions) credits —
spreads+totals in one US region = 2 credits per call, so the free tier
supports ~8 pulls/day. /sports is free. Remaining quota is echoed in the
x-requests-remaining response header (printed after each call).

Why bother when hoops.odds already reads ESPN's line? ESPN exposes a single
book's current/open number. This returns EVERY major US book's spread+total
per game, enabling consensus/best-line and real closing-line-value analysis
for the model-vs-market pages.

Functions return a DataFrame; the quota headers from the most recent live call
are available from `last_quota()` (empty when the response came from cache).
Responses are cached under data/raw/theodds/ keyed by date, so repeated
same-day runs spend no credits.

    cd src && THEODDS_API_KEY=... python3 -m hoops.scrape.theodds --league mbb smoke
"""
from __future__ import annotations

import argparse
import os
from datetime import datetime, timezone

import pandas as pd

from .base import Client

HOST = "https://api.the-odds-api.com"
SPORT = {"mbb": "basketball_ncaab", "wbb": "basketball_wncaab"}


class MissingKey(Exception):
    """THEODDS_API_KEY is not set; no live request was made."""


def _key() -> str:
    k = os.environ.get("THEODDS_API_KEY", "").strip()
    if not k:
        raise MissingKey("set THEODDS_API_KEY (free key: https://the-odds-api.com)")
    return k


_QUOTA: dict[str, str] = {}  # last live response's x-requests-* headers


def last_quota() -> dict[str, str]:
    """Quota headers from the most recent *live* call ({} if served from cache).

    Keys: requests_remaining, requests_used, requests_last (credits this call).
    """
    return dict(_QUOTA)


def _capture(resp, *_a, **_kw):
    """requests response hook: stash the API's credit accounting headers."""
    got = {k.lower()[len("x-requests-"):].replace("-", "_"): v
           for k, v in resp.headers.items() if k.lower().startswith("x-requests-")}
    if got:
        _QUOTA.clear()
        _QUOTA.update(got)
    return resp


def _client() -> Client:
    # keyed API, no robots gating needed (and /robots.txt isn't served)
    c = Client("theodds", check_robots=False)
    c.session.hooks["response"].append(_capture)
    return c


def sports(refresh: bool = False) -> pd.DataFrame:
    """List available sports (free call) — sanity check that the key works."""
    c = _client()
    data = c.get_json(f"{HOST}/v4/sports", {"apiKey": _key()},
                      cache_key="sports", refresh=refresh)
    return pd.DataFrame(data)


def odds(league: str, markets: str = "spreads,totals", regions: str = "us",
         refresh: bool = False) -> pd.DataFrame:
    """Current lines for every upcoming game, one row per (game, book, market, side).

    Columns: game_id, commence_time, home_team, away_team, book, market
    (spreads/totals), side, point, price. Costs #markets x #regions credits.
    Cached per UTC date: the first call each day is live, the rest are free.
    """
    c = _client()
    day = datetime.now(timezone.utc).strftime("%Y%m%d")
    data = c.get_json(
        f"{HOST}/v4/sports/{SPORT[league]}/odds",
        {"apiKey": _key(), "regions": regions, "markets": markets, "oddsFormat": "american"},
        cache_key=f"{league}_odds_{day}_{markets.replace(',', '-')}", refresh=refresh)
    rows = []
    for g in data:
        for bk in g.get("bookmakers", []):
            for mk in bk.get("markets", []):
                for o in mk.get("outcomes", []):
                    rows.append({
                        "game_id": g["id"], "commence_time": g["commence_time"],
                        "home_team": g["home_team"], "away_team": g["away_team"],
                        "book": bk["key"], "market": mk["key"],
                        "side": o.get("name"), "point": o.get("point"),
                        "price": o.get("price"),
                    })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--league", choices=list(SPORT), default="mbb")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--markets", default="spreads,totals",
                    help="comma list: h2h,spreads,totals (1 credit each)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("smoke", help="list sports (free) + one odds pull (1 credit/market)")
    a = ap.parse_args()

    try:
        s = sports(refresh=a.refresh)
    except MissingKey as e:
        print(f"[skip] {e}")
        return
    cbb = s[s["key"].isin(SPORT.values())]
    print(f"sports: {len(s)} total; CBB entries:\n{cbb[['key', 'title', 'active']]}")
    df = odds(a.league, markets=a.markets, refresh=a.refresh)
    print(f"odds {a.league}: {len(df)} rows, "
          f"{df['game_id'].nunique() if len(df) else 0} games, "
          f"{df['book'].nunique() if len(df) else 0} books")
    print(f"quota: {last_quota() or 'n/a (served from cache)'}")


if __name__ == "__main__":
    main()
