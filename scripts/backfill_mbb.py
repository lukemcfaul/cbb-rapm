"""Bulk backfill of ESPN raw parquet for a range of seasons (default mbb 2010-2027).

Thin, resume-safe loop around `hoops.fetch`: it reuses that module's URL layout and
downloader, skips files that already exist, and keeps going when an upload is missing
upstream (older seasons have no rosters, for instance).

    cd src && python3 -m scripts.backfill_mbb            # not importable from src/
    python3 scripts/backfill_mbb.py --league mbb --start 2010 --end 2027

Writes data/<league>/raw/<kind>_<season>.parquet plus the derived teams_<season>.parquet,
and prints a one-line-per-file log followed by a summary of what was missing upstream.
"""
from __future__ import annotations

import argparse
import sys
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hoops import fetch as F  # noqa: E402

KINDS = ["schedule", "team_box", "player_box", "pbp", "shots", "rosters"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", choices=list(F.GENDER), default="mbb")
    ap.add_argument("--start", type=int, default=2010)
    ap.add_argument("--end", type=int, default=2027)
    ap.add_argument("--kinds", nargs="*", default=KINDS)
    ap.add_argument("--refresh", action="store_true", help="re-download even if present")
    ap.add_argument("--no-teams", action="store_true", help="skip derived teams_<season>")
    a = ap.parse_args()

    d = F.raw_dir(a.league)
    d.mkdir(parents=True, exist_ok=True)
    missing: list[tuple[int, str, str, str]] = []

    for season in range(a.start, a.end + 1):
        for kind in a.kinds:
            dest = d / f"{kind}_{season}.parquet"
            if dest.exists() and dest.stat().st_size > 0 and not a.refresh:
                print(f"[skip] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
                continue
            url = F.url_for(a.league, kind, season)
            try:
                F.download(url, dest)
                print(f"[get]  {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
            except urllib.error.HTTPError as e:
                print(f"[miss] {dest.name} HTTP {e.code} {url}")
                missing.append((season, kind, f"HTTP {e.code}", url))
            except Exception as e:  # noqa: BLE001
                print(f"[fail] {dest.name} {type(e).__name__}: {e} {url}")
                missing.append((season, kind, f"{type(e).__name__}: {e}", url))

        if a.no_teams:
            continue
        teams = d / f"teams_{season}.parquet"
        if teams.exists() and not a.refresh:
            print(f"[skip] {teams.name}")
            continue
        try:
            t = F.build_teams(a.league, season)
            t.to_parquet(teams)
            print(f"[ok]   {teams.name}: {len(t)} D1 teams")
        except Exception as e:  # noqa: BLE001
            print(f"[fail] {teams.name} {type(e).__name__}: {e}")
            missing.append((season, "teams", f"{type(e).__name__}: {e}", "(derived)"))

    print("\n== missing / failed ==" if missing else "\n== nothing missing ==")
    for season, kind, why, url in missing:
        print(f"{season} {kind}: {why} {url}")


if __name__ == "__main__":
    main()
