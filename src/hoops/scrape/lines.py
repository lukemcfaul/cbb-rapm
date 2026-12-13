"""Betting lines for college basketball — two independent tracks.

**Track A — The Odds API (live).** Thin tidying layer over `hoops.scrape.theodds`:
one row per (game, book, market, side) for every upcoming NCAAB game, written to
``data/mbb/raw/lines/theodds_current.parquet``. Costs 1 credit per market per
region on a 500/month free key, so run it at most a few times a day.

**Track B — Sportsbookreviewsonline closing lines (historical).** SBRO published
one Excel workbook per season ("ncaa basketball 2021-22.xlsx") with open/close
spread, total, moneyline and 2nd-half line for every game they priced. The live
site is **dead** (sportsbookreviewsonline.com now 404s behind Cloudflare), so the
workbooks are pulled from the Wayback Machine, discovered through the CDX API:

    https://web.archive.org/cdx/search/cdx
        ?url=sportsbookreviewsonline.com/scoresoddsarchives/ncaabasketball/*

Coverage runs 2007-08 through 2021-22 (seasons 2008-2022); the archive was never
updated after that, so 2022 is the last closing-line season available here.

Workbook format (identical in all 15 seasons) — columns
``Date Rot VH Team 1st 2nd Final Open Close ML 2H``, two rows per game:

- Rows come in consecutive pairs, **road team first, home team second**. ``VH``
  is ``V``/``H`` normally and ``N``/``N`` for neutral-site games; it is blank in
  a handful of 2013 rows, so pairing is done positionally, never off ``VH``.
- ``Date`` is ``MMDD`` with no year and no zero padding (``1109`` = Nov 9,
  ``407`` = Apr 7). Month >= 8 belongs to the first calendar year of the season.
  A few typo'd dates (2012 has a lone ``7``) are repaired from the paired row.
- ``Open``/``Close``/``2H`` are **positional**: one row of the pair carries the
  *spread* and the other carries the *total*, with no marker for which is which.
  The favorite's row holds the spread (as a positive number). We take the
  smaller of the two values as the spread and the larger as the total, falling
  back to a magnitude threshold when only one of the pair has a number.
- ``pk``/``PK`` (sometimes ``pk-111``) means pick'em -> spread 0. ``NL`` means no
  line -> null. Stray junk (``-``, ``.5+03``) also becomes null.
- Postponed/cancelled games appear with empty scores and lines; rows with
  neither a score nor a line are dropped.
- Team names are squashed, no spaces: ``OhioState``, ``St.Peter's``,
  ``VaCommonwealth``, ``UCSanDiego``. They match neither ESPN nor Torvik and
  need the Wave-3 crosswalk before joining.

Output per season: ``data/mbb/raw/lines/sbro_<season>.parquet``, one row per
game, spread signed **home-relative** (negative = home favored).

    cd src && python3 -m hoops.scrape.lines sbro --seasons 2010-2022
    cd src && python3 -m hoops.scrape.lines theodds --markets h2h,spreads,totals
"""
from __future__ import annotations

import argparse
import re
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from .base import ROOT, Client
from . import theodds

OUT = ROOT / "data" / "mbb" / "raw" / "lines"
CDX = "https://web.archive.org/cdx/search/cdx"
SBRO_DIR = "sportsbookreviewsonline.com/scoresoddsarchives/ncaabasketball/"
FIRST_SEASON, LAST_SEASON = 2008, 2022  # inclusive; archive ends at 2021-22

# A number below SPREAD_MAX is a spread, at or above it a total. Full-game
# totals live around 95-210 and spreads 0-50, so 60 is a wide, safe gap.
# TOTAL_MIN then rejects the handful of corrupt cells that split into an
# impossible pair (2014 Howard closes "133 / 134.5"; a suspended 2020 UMass
# game closes "68 / -64") rather than letting them through as real lines.
FULL = {"cutoff": 60.0, "spread_max": 60.0, "total_min": 90.0, "total_max": 250.0}
# The 2H cap also catches the handful of rows where SBRO pasted the *full-game*
# total into the 2H column (2008-11-30 Siena/Oklahoma State closes 2H "156.5").
HALF = {"cutoff": 30.0, "spread_max": 30.0, "total_min": 40.0, "total_max": 120.0}


# ------------------------------------------------------------------ helpers

def _num(v, *, allow_pick: bool = True) -> float | None:
    """SBRO cell -> float. 'pk'/'PK'/'pk-111' -> 0.0; 'NL'/junk/blank -> None."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if not s or s.upper() == "NL":
        return None
    if allow_pick and s.lower().startswith("pk"):
        return 0.0  # 'pk-111' = pick'em laying -111 juice; the line is 0
    m = re.match(r"^-?\d+(\.\d+)?$", s)
    return float(m.group(0)) if m else None


def _split_pair(road, home, bounds: dict) -> tuple[float | None, float | None, str | None]:
    """One row of a pair holds the spread, the other the total -> which is which.

    Returns (spread_magnitude, total, favorite) where favorite is 'road', 'home'
    or None. The favorite is whichever row carries the spread. Either component
    is dropped if it falls outside the plausible range for the market.
    """
    r, h = _num(road), _num(home)
    mag = total = fav = None
    if r is not None and h is not None:
        # Both priced: the smaller number is the spread, the larger the total.
        lo, hi, fav = (r, h, "road") if r <= h else (h, r, "home")
        mag, total = abs(lo), hi
    else:
        for val, side in ((r, "road"), (h, "home")):
            if val is None:
                continue
            if abs(val) < bounds["cutoff"]:
                mag, fav = abs(val), side        # a lone spread
            else:
                total = val                      # a lone total
            break
    if mag is not None and mag > bounds["spread_max"]:
        mag = fav = None
    if total is not None and not bounds["total_min"] <= total <= bounds["total_max"]:
        total = None
    return mag, total, fav


def _signed(mag: float | None, fav: str | None) -> float | None:
    """Spread magnitude + favorite -> home-relative spread (neg = home favored)."""
    if mag is None or fav is None:
        return None
    return -mag if fav == "home" else mag


def _date(mmdd, season: int) -> pd.Timestamp | None:
    """'1109'/407 + season 2022 -> Timestamp. Month >= 8 => prior calendar year."""
    try:
        n = int(float(mmdd))
    except (TypeError, ValueError):
        return None
    month, day = n // 100, n % 100
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return None
    try:
        return pd.Timestamp(year=season - 1 if month >= 8 else season,
                            month=month, day=day)
    except ValueError:
        return None


def _retrying_get(c: Client, url: str, params=None, **kw) -> bytes:
    """Client.get plus backoff — the Wayback Machine 429s readily on bulk pulls."""
    for attempt in range(6):
        try:
            return c.get(url, params, **kw)
        except requests.HTTPError as e:
            code = e.response.status_code if e.response is not None else 0
            if code in (429, 503) and attempt < 5:
                wait = 20 * (attempt + 1)
                print(f"[wayback] HTTP {code}; retrying in {wait}s")
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("unreachable")


# ------------------------------------------------------- Track B: SBRO/Wayback

def sbro_index(refresh: bool = False) -> dict[int, tuple[str, str]]:
    """season -> (wayback_timestamp, original_url) for every archived workbook.

    One CDX call; the newest HTTP-200 snapshot of each "ncaa basketball
    YYYY-YY.xlsx" wins (older snapshots of in-progress seasons are truncated).
    """
    c = Client("sbro", min_interval=8.0, browser=True)
    rows = c.get_json(CDX, {"url": SBRO_DIR + "*", "output": "json", "limit": "3000"},
                      cache_key="cdx_ncaab_all", refresh=refresh)
    best: dict[int, tuple[str, str]] = {}
    for ts, original, status in ((r[1], r[2], r[4]) for r in rows[1:]):
        name = urllib.parse.unquote(original).rsplit("/", 1)[-1]
        m = re.fullmatch(r"ncaa basketball (\d{4})-(\d{2})\.xlsx", name)
        if not m or status != "200":
            continue
        season = int(m.group(1)) + 1
        if season not in best or ts > best[season][0]:
            best[season] = (ts, original)
    return dict(sorted(best.items()))


def sbro_workbook(season: int, index: dict | None = None, refresh: bool = False) -> Path:
    """Download (once) season's workbook from Wayback; return the cached path."""
    index = index if index is not None else sbro_index()
    if season not in index:
        raise KeyError(f"no archived SBRO workbook for season {season} "
                       f"(have {min(index)}-{max(index)})")
    ts, original = index[season]
    c = Client("sbro", min_interval=8.0, browser=True)
    # "id_" asks Wayback for the untouched original bytes, no rewriting banner.
    _retrying_get(c, f"https://web.archive.org/web/{ts}id_/{original}",
                  cache_key=f"ncaab_{season}", ext="xlsx", refresh=refresh)
    return c.dir / f"ncaab_{season}.xlsx"


def parse_sbro(path: Path, season: int) -> pd.DataFrame:
    """Two positional rows per game -> one tidy row per game. See module docstring."""
    raw = pd.ExcelFile(path).parse(0, dtype=object)
    raw = raw.dropna(how="all")
    rec = raw.to_dict("records")
    games = []
    for i in range(0, len(rec) - 1, 2):
        a, b = rec[i], rec[i + 1]
        vh = {str(a.get("VH")).strip().upper(), str(b.get("VH")).strip().upper()}
        # Road row first, home row second — except for the rare pair that the
        # workbook stored the other way round (VH says H then V).
        if str(a.get("VH")).strip().upper() == "H" and \
           str(b.get("VH")).strip().upper() == "V":
            a, b = b, a
        date = _date(a.get("Date"), season) or _date(b.get("Date"), season)
        s_open, t_open, fav_open = _split_pair(a.get("Open"), b.get("Open"), FULL)
        s_cls, t_cls, fav_cls = _split_pair(a.get("Close"), b.get("Close"), FULL)
        s_h2, t_h2, fav_h2 = _split_pair(a.get("2H"), b.get("2H"), HALF)
        g = {
            "season": season,
            "date": date,
            "neutral": vh == {"N"},
            "road_team": str(a.get("Team")).strip(),
            "home_team": str(b.get("Team")).strip(),
            "road_score": _num(a.get("Final"), allow_pick=False),
            "home_score": _num(b.get("Final"), allow_pick=False),
            "road_h1": _num(a.get("1st"), allow_pick=False),
            "home_h1": _num(b.get("1st"), allow_pick=False),
            "road_h2": _num(a.get("2nd"), allow_pick=False),
            "home_h2": _num(b.get("2nd"), allow_pick=False),
            "spread_close": _signed(s_cls, fav_cls),
            "total_close": t_cls,
            "spread_open": _signed(s_open, fav_open),
            "total_open": t_open,
            "spread_2h": _signed(s_h2, fav_h2),
            "total_2h": t_h2,
            "ml_road": _num(a.get("ML"), allow_pick=False),
            "ml_home": _num(b.get("ML"), allow_pick=False),
            "rot": str(a.get("Rot")).strip(),
        }
        if g["date"] is None or g["road_team"] in ("", "nan"):
            continue
        # postponed / cancelled: no score and no line at all
        if all(g[k] is None for k in ("road_score", "home_score", "spread_close",
                                      "total_close", "spread_open", "total_open")):
            continue
        games.append(g)
    df = pd.DataFrame(games)
    order = ["season", "date", "road_team", "home_team", "road_score", "home_score",
             "spread_close", "total_close", "ml_home", "ml_road",
             "spread_open", "total_open", "spread_2h", "total_2h",
             "road_h1", "home_h1", "road_h2", "home_h2", "neutral", "rot"]
    return df[order]


def sbro_season(season: int, index: dict | None = None, refresh: bool = False,
                write: bool = True) -> pd.DataFrame:
    """Fetch + parse one season; writes data/mbb/raw/lines/sbro_<season>.parquet."""
    df = parse_sbro(sbro_workbook(season, index, refresh=refresh), season)
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
        df.to_parquet(OUT / f"sbro_{season}.parquet", index=False)
    return df


def sbro_qa(df: pd.DataFrame) -> dict:
    """Coverage + a moneyline cross-check on the spread/total disambiguation."""
    n = len(df)
    ml = df.dropna(subset=["spread_close", "ml_home", "ml_road"])
    ml = ml[(ml["spread_close"] != 0) & (ml["ml_home"] != ml["ml_road"])]
    agree = ((ml["spread_close"] < 0) == (ml["ml_home"] < ml["ml_road"])).mean()
    return {
        "games": n,
        "spread_close": round(df["spread_close"].notna().mean(), 3),
        "total_close": round(df["total_close"].notna().mean(), 3),
        "ml": round(df["ml_home"].notna().mean(), 3),
        "2h": round(df["spread_2h"].notna().mean(), 3),
        "fav_agrees_with_ml": round(float(agree), 4) if len(ml) else None,
        "dates": f"{df['date'].min():%Y-%m-%d}..{df['date'].max():%Y-%m-%d}" if n else "-",
    }


# ----------------------------------------------------- Track A: The Odds API

def theodds_current(league: str = "mbb", markets: str = "h2h,spreads,totals",
                    refresh: bool = False, write: bool = True) -> pd.DataFrame:
    """Current multi-book lines, tidied and written to theodds_current.parquet."""
    df = theodds.odds(league, markets=markets, refresh=refresh)
    if df.empty:
        return df
    out = pd.DataFrame({
        "game": df["away_team"] + " @ " + df["home_team"],
        "commence_time": pd.to_datetime(df["commence_time"], utc=True),
        "book": df["book"],
        "market": df["market"],
        "side": df["side"],
        "price": pd.to_numeric(df["price"], errors="coerce"),
        "point": pd.to_numeric(df["point"], errors="coerce"),
        "fetched_at": pd.Timestamp.now(tz=timezone.utc),
        # kept for joining: the API's own id and the raw team strings, which are
        # full school names ("Saint Mary's Gaels") and also need the crosswalk.
        "game_id": df["game_id"],
        "home_team": df["home_team"],
        "away_team": df["away_team"],
    })
    if write and league == "mbb":
        OUT.mkdir(parents=True, exist_ok=True)
        out.to_parquet(OUT / "theodds_current.parquet", index=False)
    return out


# ----------------------------------------------------------------------- CLI

def _seasons(spec: str) -> list[int]:
    if "-" in spec:
        a, b = spec.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(s) for s in spec.split(",")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refresh", action="store_true", help="bypass the HTTP cache")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("theodds", help="live multi-book lines (costs API credits)")
    a.add_argument("--league", choices=list(theodds.SPORT), default="mbb")
    a.add_argument("--markets", default="h2h,spreads,totals")

    b = sub.add_parser("sbro", help="historical closing lines from the Wayback archive")
    b.add_argument("--seasons", default=f"{FIRST_SEASON}-{LAST_SEASON}",
                   help="e.g. 2010-2022 or 2019,2020")

    sub.add_parser("index", help="list the archived SBRO workbooks (1 CDX call)")

    args = ap.parse_args()

    if args.cmd == "index":
        for season, (ts, url) in sbro_index(refresh=args.refresh).items():
            print(f"{season}  {ts}  {urllib.parse.unquote(url)}")
        return

    if args.cmd == "theodds":
        try:
            df = theodds_current(args.league, args.markets, refresh=args.refresh)
        except theodds.MissingKey as e:
            print(f"[skip] {e}")
            return
        print(f"theodds {args.league}: {len(df)} rows, "
              f"{df['game_id'].nunique() if len(df) else 0} games, "
              f"{df['book'].nunique() if len(df) else 0} books, "
              f"markets={sorted(df['market'].unique()) if len(df) else []}")
        print(f"quota: {theodds.last_quota() or 'n/a (served from cache)'}")
        if len(df) and args.league == "mbb":
            print(f"wrote {OUT / 'theodds_current.parquet'}")
        return

    index = sbro_index(refresh=args.refresh)
    print(f"archive: {len(index)} workbooks, seasons {min(index)}-{max(index)}")
    for season in _seasons(args.seasons):
        if season not in index:
            print(f"{season}: not archived (coverage ends at {max(index)})")
            continue
        df = sbro_season(season, index, refresh=args.refresh)
        print(f"{season}: {sbro_qa(df)}")


if __name__ == "__main__":
    main()
