"""Bart Torvik T-Rank (barttorvik.com): team ratings for men AND women.

STATUS 2026-12-10: BLOCKED. barttorvik.com now fronts every request with a
JavaScript browser-verification challenge (pure-JS SHA-256 proof-of-work that
sets a cookie); non-browser clients get the challenge page on `/` and 405 on
`trank.php?json=1`. That is a deliberate anti-bot control and this project
does not circumvent it — no headless browser, no challenge solver. If Torvik
data is wanted, email the site owner for permission/a feed (he has historically
been friendly to credited analytics use), then revisit.

What the functions below WOULD return if access were granted (kept so the
mapping work isn't lost): barttorvik serves its tables as JSON via `?json=1`;
the men's site lives at `/` and a full women's mirror at `/ncaaw/` — rare and
valuable for a WBB project.

robots.txt (checked automatically by base.Client):
- static `/*.json` dumps (e.g. 2026_team_results.json, super_sked) and the
  db/results/time-machine pages are DISALLOWED — this module never touches them.
- `trank.php?json=1` (the data behind the homepage table) and
  `getadvstats.php?json=1` (player season stats) are robots-allowed, but the
  JS gate above still rejects non-browsers.
- Crawl-delay is 10 s; the client enforces it.

What you get (functions return DataFrames):
- trank(): one row per team — adjusted offensive/defensive efficiency (AdjOE,
  AdjDE), Barthag (power rating), tempo, four factors, W/L, WAB, conference.
  Great as a cross-check / blend input for our own ratings, men's AND women's.
- player_stats(): season per-player advanced stats (usage, ORtg, shooting
  splits, bpm-style metrics). Large (~2-6 MB per season-league).

Season convention matches the repo: 2027 == the 2026-27 season.

    cd src && python3 -m hoops.scrape.torvik --league mbb smoke
"""
from __future__ import annotations

import argparse

import pandas as pd

from .base import Client

BASE = {"mbb": "https://barttorvik.com", "wbb": "https://barttorvik.com/ncaaw"}

# trank.php?json=1 returns an array of arrays; this is the column order the
# site's table JS has used historically. UNVERIFIED live (access is blocked,
# see docstring) — re-check against a real response before relying on names
# past the first handful. Extra trailing fields are kept as col_<i>.
TRANK_COLS = [
    "rank", "team", "conf", "record", "adj_oe", "adj_de", "barthag",
    "proj_wins", "proj_losses", "proj_conf_wins", "proj_conf_losses",
    "conf_record", "sos", "ncsos", "conf_sos", "proj_sos", "proj_ncsos",
    "proj_conf_sos", "elite_sos", "elite_ncsos", "opp_oe", "opp_de",
    "opp_proj_oe", "opp_proj_de", "conf_adj_oe", "conf_adj_de", "qual_oe",
    "qual_de", "qual_barthag", "qual_games", "fun", "conf_pf", "conf_pa",
    "conf_poss", "conf_oe", "conf_de", "conf_sos_remain", "conf_win_pct",
    "wab", "wab_rank", "fun_rank", "adj_tempo",
]


def trank(league: str, season: int, refresh: bool = False) -> pd.DataFrame:
    """T-Rank team table for one season. One request, 10 s crawl-delay.

    Returns a DataFrame with named columns where the layout is known
    (rank/team/conf/record/adj_oe/adj_de/barthag/wab/adj_tempo ...) and
    col_<i> for anything past the known layout.
    """
    c = Client("torvik", min_interval=10)
    data = c.get_json(f"{BASE[league]}/trank.php", {"json": 1, "year": season},
                      cache_key=f"{league}_trank_{season}", refresh=refresh)
    if not data:
        return pd.DataFrame()
    width = max(len(r) for r in data)
    cols = TRANK_COLS[:width] + [f"col_{i}" for i in range(len(TRANK_COLS), width)]
    df = pd.DataFrame([r[:width] + [None] * (width - len(r)) for r in data], columns=cols)
    for col in df.columns:
        if col not in ("team", "conf", "record", "conf_record"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["season"] = season
    return df


def player_stats(league: str, season: int, refresh: bool = False) -> pd.DataFrame:
    """Per-player advanced season stats (getadvstats.php). One request, large.

    Returns raw columns as served (array-of-arrays; column meanings are
    documented on barttorvik.com's player pages). Kept un-renamed until we
    decide to integrate — see docs/DATA-SOURCES.md.
    """
    c = Client("torvik", min_interval=10)
    data = c.get_json(f"{BASE[league]}/getadvstats.php", {"json": 1, "year": season},
                      cache_key=f"{league}_players_{season}", refresh=refresh)
    return pd.DataFrame(data)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--league", choices=list(BASE), default="mbb")
    ap.add_argument("--season", type=int, default=2026)
    ap.add_argument("--refresh", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("smoke", help="pull the season's T-Rank table")
    sub.add_parser("players", help="pull the season's player stats (large)")
    a = ap.parse_args()

    if a.cmd == "smoke":
        try:
            df = trank(a.league, a.season, refresh=a.refresh)
        except Exception as e:  # noqa: BLE001
            print(f"[blocked] {e}\nbarttorvik.com gates non-browser clients behind a JS "
                  "challenge (see module docstring); not circumventing it.")
            return
        print(f"trank {a.league} {a.season}: {len(df)} teams")
        print(df[["rank", "team", "conf", "record", "adj_oe", "adj_de", "barthag"]].head(5))
    elif a.cmd == "players":
        df = player_stats(a.league, a.season, refresh=a.refresh)
        print(f"players {a.league} {a.season}: {df.shape}")


if __name__ == "__main__":
    main()
