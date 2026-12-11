"""NCAA official stats (stats.ncaa.org) — access probe + endpoints map.

stats.ncaa.org is the official source for both leagues (team/player season
stats, rankings, box scores, records back decades, and the official NET-feed
inputs). It is also notoriously hostile to clients that aren't browsers: it
sits behind Akamai, and as of 2026-12-10 even /robots.txt returns 403
"Access Denied" to a non-browser User-Agent.

Policy for this project: we identify ourselves honestly (FloorTime UA with a
contact address) and send browser-ish Accept headers, but we do NOT spoof a
Chrome User-Agent to sneak past the edge. `probe()` reports whether the
site currently serves us; the data functions only work if it does.

Useful endpoints once (if) access works — all HTML, parsed with pandas:
- /rankings/national_ranking?academic_year=<Y>&division=1.0&sport_code=<WBB|MBB>
  &stat_seq=<stat id>&ranking_period=<p>  -> national stat leaderboards
- /teams/<ncaa team id>                   -> team season page (schedule, roster)
- /season_divisions/<id>/livestream_scoreboards -> daily scoreboard
NCAA team/player IDs differ from ESPN's; integrating would need a crosswalk.

    cd src && python3 -m hoops.scrape.ncaa probe
"""
from __future__ import annotations

import argparse
import io

import pandas as pd

from .base import Client

HOST = "https://stats.ncaa.org"
SPORT_CODE = {"wbb": "WBB", "mbb": "MBB"}
# headers an honest, non-spoofing client can still send
HEADERS = {
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


def probe() -> bool:
    """One request to the homepage; True if the site serves us (HTTP 200)."""
    c = Client("ncaa")
    try:
        body = c.get(HOST + "/", cache_key="probe_home", ext="html",
                     headers=HEADERS, refresh=True)
        print(f"stats.ncaa.org: OK ({len(body)} bytes) — data functions should work")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"stats.ncaa.org: BLOCKED for our User-Agent ({e}).\n"
              "Documented in docs/DATA-SOURCES.md; do not spoof a browser UA.")
        return False


def national_ranking(league: str, academic_year: int, stat_seq: int,
                     ranking_period: int | None = None,
                     refresh: bool = False) -> pd.DataFrame:
    """A national stat leaderboard (e.g. scoring offense) as a DataFrame.

    Only works when probe() succeeds. academic_year uses the season-ending
    year (2027 == 2026-27), matching the repo convention. stat_seq ids are
    listed in the page's stat dropdown (e.g. 145 = scoring offense).
    """
    c = Client("ncaa")
    params = {"academic_year": academic_year, "division": "1.0",
              "sport_code": SPORT_CODE[league], "stat_seq": stat_seq}
    if ranking_period is not None:
        params["ranking_period"] = ranking_period
    html = c.get_text(f"{HOST}/rankings/national_ranking", params, headers=HEADERS,
                      cache_key=f"{league}_rank_{academic_year}_{stat_seq}",
                      refresh=refresh)
    tables = pd.read_html(io.StringIO(html))
    if not tables:
        raise ValueError("no table found in response")
    return max(tables, key=len)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("probe", help="check whether stats.ncaa.org serves our UA")
    ap.parse_args()
    probe()


if __name__ == "__main__":
    main()
