"""Polite scraping/ingestion layer for external data sources.

One module per source, common plumbing in `base.py` (session, per-host rate
limiter, robots.txt check, response cache under data/raw/<source>/).

    cd src && python3 -m hoops.scrape.espn   --help
    cd src && python3 -m hoops.scrape.torvik --help
    cd src && python3 -m hoops.scrape.ncaa   --help
    cd src && python3 -m hoops.scrape.theodds --help

See docs/DATA-SOURCES.md for per-source status and recommendations. Nothing in
this package is wired into the site build; it is the access layer only.
"""
