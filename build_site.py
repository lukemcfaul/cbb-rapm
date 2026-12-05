#!/usr/bin/env python3
"""Rebuild the site's data files for every league and season that has been run.

Usage: python build_site.py [--season 2027 ...] [--skip-lineups]
Then open site/index.html (or serve it: python -m http.server -d site).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from hoops.site import build_all  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-lineups", action="store_true",
                    help="keep existing lineup files (the slowest export)")
    ap.add_argument("--season", type=int, action="append",
                    help="only re-export these seasons (default: all)")
    a = ap.parse_args()
    build_all(skip_lineups=a.skip_lineups, only=a.season)
