"""Her Hoop Stats (herhoopstats.com) — scraping DISALLOWED; do not fetch.

Checked 2026-12-10: https://herhoopstats.com/robots.txt opens with

    User-agent: *
    Disallow: /

and then allowlists only named search-engine crawlers (Googlebot, Bingbot,
Claude-SearchBot, ...). A project scraper falls under `*`, so every path is
off-limits. Her Hoop Stats is also a subscription product whose terms restrict
automated access; the right way in is their paid Her Hoop Stats Stats API /
data licensing (contact via herhoopstats.com) — not scraping.

This module exists so nobody re-litigates the question: `check()` re-reads
robots.txt through the polite client and reports the status, and any attempt
to fetch content raises RobotsDisallowed in base.Client anyway.

    cd src && python3 -m hoops.scrape.herhoopstats check
"""
from __future__ import annotations

import argparse

from .base import Client

HOST = "herhoopstats.com"


def check() -> bool:
    """Return True if robots.txt still disallows us (expected). One request,
    cached a week."""
    c = Client("herhoopstats")
    robots = c._robots_for(HOST)  # noqa: SLF001 - status probe only
    allowed = robots.allowed("/stats/")
    print(f"{HOST}: generic crawlers {'ALLOWED (!) - recheck terms' if allowed else 'disallowed'}"
          " for /stats/")
    return not allowed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="confirm robots.txt still disallows scraping")
    ap.parse_args()
    check()


if __name__ == "__main__":
    main()
