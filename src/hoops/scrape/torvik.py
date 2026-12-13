"""Bart Torvik T-Rank (barttorvik.com): men's team ratings, four factors,
schedule/results and rosters, 2008-present.

ACCESS NOTE (verified 2026-12-11). barttorvik.com splits into two tiers:

* **Static flat files** (``/{year}_team_results.csv``, ``/{year}_fffinal.csv``,
  ``/{year}_super_sked.json``, ``/{year}_rosters.json``) serve straight 200s to
  a normal browser User-Agent. These are what this module harvests.
* **PHP endpoints** (``getadvstats.php``, ``getgamestats.php``, ``trank.php``)
  sit behind an **AWS WAF CAPTCHA**: HTTP 405 with a ``Human Verification``
  page carrying ``window.gokuProps`` and ``*.token.awswaf.com/challenge.js``.
  That is a deliberate anti-bot control and we do not solve it. The gate is
  **year-scoped**, though: a request carrying no ``year`` (or ``year`` = the
  current season) is served, every historical ``year`` is challenged. So the
  per-player advanced stats and per-team-game log are harvestable for the live
  season only, and `harvest` records the rest as blocked.

A missing path is *not* a 404: unknown URLs answer 200 with a 5 240-byte
``Verifying Browser...`` JS page. :func:`_data` detects that (plus the WAF
page) and treats it as "no such file", deleting the poisoned cache entry.

Requests go through :class:`hoops.scrape.base.Client` in ``browser=True`` mode
(Chrome UA, robots check skipped for personal use, 1.5 s/host throttle, disk
cache under ``data/raw/torvik/``). Re-runs are free: cached bodies are reused
unless ``--refresh``.

Datasets written to ``data/mbb/raw/torvik/<name>_<season>.parquet``:

===============  ==================================  ==================  =========
name             source                              grain               seasons
===============  ==================================  ==================  =========
team_results     ``{year}_team_results.csv``         one row per team     2008-
four_factors     ``{year}_fffinal.csv``              one row per team     2008-
schedule         ``{year}_super_sked.json``          one row per game     2008-
rosters          ``{year}_rosters.json``             one row per player   2008-
player_stats     ``getadvstats.php?year=&csv=1``     one row per player   current
game_stats       ``getgamestats.php?year=&csv=1``    one row per team-gm  current
===============  ==================================  ==================  =========

Season convention matches the repo: 2027 == the 2026-27 season.

    cd src && python3 -m hoops.scrape.torvik --start 2008 --end 2027
    cd src && python3 -m hoops.scrape.torvik --probe --season 2027
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re

import pandas as pd
import requests

from .base import ROOT, Client

BASE = "https://barttorvik.com"
OUT = ROOT / "data" / "mbb" / "raw" / "torvik"

# Browser-ish request headers; the static files need only the UA (supplied by
# Client(browser=True)) but a Referer/Accept pair costs nothing and is what a
# real tab sends.
HEADERS = {
    "Referer": f"{BASE}/",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

# Markers that mean "this body is markup, not data" -> the path does not exist
# (``Verifying Browser...``) or is WAF-gated (``Human Verification``).
_HTML_MARKERS = ("<!doctype", "<html", "<?xml", "<head", "<body")


class TorvikMissing(Exception):
    """The path answered with markup (JS gate / unknown file), not a data file."""


# --------------------------------------------------------------- fetch helper

def _client() -> Client:
    return Client("torvik", browser=True)


def _data(c: Client, path: str, *, refresh: bool = False) -> bytes:
    """Fetch ``BASE/path``, insisting the body is a data file.

    Raises :class:`TorvikMissing` when barttorvik answers with its JS
    browser-verification page (how it reports an unknown path) or the AWS WAF
    CAPTCHA page. The cached body is removed in that case so a later run with
    real access does not read the gate page out of the cache.
    """
    ext = "json" if ".json" in path else "csv" if ".csv" in path else "txt"
    key = re.sub(r"[/?&=]+", "_", path).replace(f".{ext}", "")
    body = c.get(f"{BASE}/{path}", cache_key=key, ext=ext, refresh=refresh,
                 headers=HEADERS)
    if body.lstrip(b"\xef\xbb\xbf").lstrip()[:200].lower().startswith(
            tuple(m.encode() for m in _HTML_MARKERS)):
        (c.dir / f"{key}.{ext}").unlink(missing_ok=True)
        snippet = b" ".join(body.split())[:90].decode("utf-8", "replace")
        raise TorvikMissing(f"{path}: HTML gate/missing file ({snippet!r})")
    return body


# -------------------------------------------------------- header-CSV datasets

def _clean_col(name: str) -> str:
    """Snake-case a Torvik CSV header cell ('eFG% Def' -> 'efg_percent_def')."""
    s = str(name).strip().replace("%", " percent ")
    s = re.sub(r"[^0-9A-Za-z]+", "_", s)
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", s).lower()
    s = re.sub(r"_+", "_", s).strip("_") or "col"
    return "x" + s if s[0].isdigit() else s


def _clean_cols(names: list[str]) -> list[str]:
    """Clean a header row, de-duplicating repeats with _2/_3 suffixes.

    Torvik repeats 'Rk' after every four-factors column and 'rank' twice in
    team_results, so de-duplication is mandatory, not defensive.
    """
    out: list[str] = []
    seen: dict[str, int] = {}
    for n in names:
        col = _clean_col(n)
        seen[col] = seen.get(col, 0) + 1
        out.append(col if seen[col] == 1 else f"{col}_{seen[col]}")
    return out


def _header_csv(body: bytes, season: int, extra: list[str] | None = None) -> pd.DataFrame:
    """Parse a self-describing Torvik CSV (team_results / fffinal).

    Torvik's header is not always as wide as its rows:

    * ``team_results.csv`` for 2008-2021 ships a quoted cell
      ``"Fun Rk, adjt"`` that glues two names into one, so a naive read
      silently drops adjusted tempo. Comma-splitting the header is tried
      whenever its width falls short of the data's.
    * ``fffinal.csv`` carries four unnamed trailing cells in every season;
      `extra` supplies their names.

    Anything still unnamed becomes ``field_<i>`` rather than being truncated
    away.
    """
    rows = [r for r in csv.reader(io.StringIO(body.decode("utf-8", "replace"))) if r]
    if len(rows) < 2:
        return pd.DataFrame()
    header, rows = rows[0], rows[1:]
    width = max(len(r) for r in rows)
    if width > len(header):
        split = [p.strip() for cell in header for p in cell.split(",")]
        if len(split) == width:
            header = split
    cols = _clean_cols(header)[:width]
    cols += (extra or [])[:width - len(cols)]
    cols += [f"field_{i}" for i in range(len(cols), width)]
    data = [r[:width] + [None] * (width - len(r)) for r in rows]
    df = pd.DataFrame(data, columns=cols)
    df = df.replace({"": None})
    for col in df.columns:
        num = pd.to_numeric(df[col], errors="coerce")
        # keep text columns as text: a column is numeric only if (nearly) every
        # non-null cell parsed
        filled = df[col].notna().sum()
        if filled and num.notna().sum() >= filled:
            df[col] = num
    df["season"] = season
    return df


def team_results(season: int, *, refresh: bool = False) -> pd.DataFrame:
    """T-Rank team ratings: adjoe/adjde/barthag, projections, SOS, WAB, tempo."""
    return _header_csv(_data(_client(), f"{season}_team_results.csv", refresh=refresh),
                       season)


#: ``fffinal.csv`` rows carry four cells past the end of its header in every
#: season (2008-2027). Identified by regressing them on ESPN team-box sums for
#: 2024: blocks / opponent 2PA correlates r=0.994 with the first and opponent
#: blocks / own 2PA r=0.988 with the third; the even fields are their ranks
#: (the first ranks high-is-good, the third low-is-good, matching that read).
FFFINAL_EXTRA_COLS = ["blk_percent_def", "blk_percent_def_rk",
                      "blk_percent_allowed", "blk_percent_allowed_rk"]


def four_factors(season: int, *, refresh: bool = False) -> pd.DataFrame:
    """Offense/defense four factors + shooting splits, with Torvik's ranks."""
    return _header_csv(_data(_client(), f"{season}_fffinal.csv", refresh=refresh),
                       season, FFFINAL_EXTRA_COLS)


# ------------------------------------------------------------------- schedule

#: The 55 positional fields of ``{year}_super_sked.json`` (one game per row).
#: Field order per sportsdataverse-py ``_crosswalk_basketball_sources``
#: ``SUPER_SKED_FIELDS`` / hoopR's ``bart_game_schedule``.
SUPER_SKED_COLS = [
    "muid", "date", "conmatch", "matchup", "prediction", "ttq", "conf", "venue",
    "team1", "t1oe", "t1de", "t1py", "t1wp", "t1propt",
    "team2", "t2oe", "t2de", "t2py", "t2wp", "t2propt",
    "tpro", "t1qual", "t2qual", "gp", "result", "tempo", "possessions", "t1pts",
    "t2pts", "winner", "loser", "t1adjt", "t2adjt", "t1adjo", "t1adjd", "t2adjo",
    "t2adjd", "gamevalue", "mismatch", "blowout", "t1elite", "t2elite", "ord_date",
    "t1ppp", "t2ppp", "gameppp", "t1rk", "t2rk", "t1gs", "t2gs", "gamestats",
    "overtimes", "t1fun", "t2fun", "results",
]

_SKED_TEXT = {"muid", "date", "conmatch", "matchup", "prediction", "conf", "venue",
              "team1", "team2", "result", "winner", "loser", "gamestats", "results"}


def schedule(season: int, *, refresh: bool = False) -> pd.DataFrame:
    """Full season schedule/results with pregame win prob and game quality.

    One row per game, 55 positional fields (:data:`SUPER_SKED_COLS`) plus
    ``game_date`` (``date`` parsed from ``%m/%d/%y``) and ``season``. Nested
    sub-arrays are flattened to ``;``-joined strings, matching the R readers.
    """
    rows = json.loads(_data(_client(), f"{season}_super_sked.json", refresh=refresh))
    rows = [r for r in rows if isinstance(r, list)]
    if not rows:
        return pd.DataFrame(columns=SUPER_SKED_COLS + ["game_date", "season"])
    width = max(len(r) for r in rows)
    cols = SUPER_SKED_COLS[:width] + [
        f"field_{i}" for i in range(len(SUPER_SKED_COLS), width)]

    def flat(v):
        if isinstance(v, list):
            return ";".join("" if x is None else str(x) for x in v) or None
        return v

    data = [[flat(r[i]) if i < len(r) else None for i in range(width)] for r in rows]
    df = pd.DataFrame(data, columns=cols)
    for col in df.columns:
        if col in _SKED_TEXT:
            df[col] = df[col].astype("string")
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["game_date"] = pd.to_datetime(df["date"], format="%m/%d/%y",
                                     errors="coerce").dt.date
    df["season"] = season
    return df


# -------------------------------------------------------------------- rosters

#: ``{year}_rosters.json`` maps player_id -> these 8 positional fields.
ROSTER_COLS = ["number", "player_name", "team", "pos", "height", "weight",
               "class", "hometown"]


def rosters(season: int, *, refresh: bool = False) -> pd.DataFrame:
    """Per-player roster rows (id, jersey, team, listed pos/height/wt, hometown).

    ``number``/``height``/``weight`` stay text: '00' is not '0' and heights
    come as '6-3'.
    """
    obj = json.loads(_data(_client(), f"{season}_rosters.json", refresh=refresh))
    rows = [[pid] + [v[i] if i < len(v) else None for i in range(len(ROSTER_COLS))]
            for pid, v in obj.items() if isinstance(v, list)]
    df = pd.DataFrame(rows, columns=["player_id"] + ROSTER_COLS)
    df["player_id"] = pd.to_numeric(df["player_id"], errors="coerce").astype("Int64")
    for col in ROSTER_COLS:
        df[col] = df[col].astype("string")
    df["season"] = season
    return df


# --------------------------------------------------- player and game stats
# These two live on ``.php`` endpoints behind an AWS WAF CAPTCHA that is only
# intermittently open (see docs/reports/torvik.md). A blocked season raises
# HTTPError 405 and `harvest` records it rather than failing the run; retry
# later. Column order per sportsdataverse-py ``mbb/torvik_parsers.py``, extended
# here for the fields Torvik has added since.

#: The first 67 positional fields of ``getadvstats.php?year=&csv=1``.
PLAYER_STATS_COLS = [
    "player_name", "team", "conf", "games", "min_pct", "o_rtg", "usage", "e_fg",
    "ts_pct", "orb_pct", "drb_pct", "ast_pct", "to_pct", "ftm", "fta", "ft_pct",
    "two_pm", "two_pa", "two_p_pct", "three_pm", "three_pa", "three_p_pct",
    "blk_pct", "stl_pct", "ftr", "class", "height", "number", "porpag", "adj_oe",
    "pfr", "year", "player_id", "hometown", "rec_rank", "ast_to", "rim_made",
    "rim_attempts", "mid_made", "mid_attempts", "rim_pct", "mid_pct", "dunks_made",
    "dunks_attempts", "dunks_pct", "pick", "drtg", "adrtg", "dporpag", "stops",
    "bpm", "obpm", "dbpm", "gbpm", "minutes", "ogbpm", "dgbpm", "oreb", "dreb",
    "treb", "ast", "stl", "blk", "pts", "role", "threat", "recruit_date",
]

#: Fields 68-78, which Torvik serves but no published schema names. Identified
#: arithmetically against the documented columns over the 5,091 players in
#: 2027:
#:
#: * the five ``ast_*_pct`` are the share of each shot type's *makes* that came
#:   off an assist, and the four ``ast_*_made`` the assisted makes themselves --
#:   ``ast_rim_pct == 100 * ast_rim_made / rim_made`` and ``ast_two_pct ==
#:   100 * (ast_rim_made + ast_mid_made) / (rim_made + mid_made)`` hold for
#:   100% of rows.
#: * ``fouls_drawn`` is a season total correlating r=0.92 with ``fta`` at a
#:   median ``fta / fouls_drawn`` of 1.18 (two FTs per shooting foul, one per
#:   and-one, none per non-shooting foul), and >= fta/2 for 99.6% of rows,
#:   while correlating only r=0.15 with ``pfr`` (fouls *committed*) -- so it is
#:   fouls drawn, not committed. ``fouls_drawn_per40`` is it over
#:   ``minutes * games / 40``.
PLAYER_STATS_EXTRA_COLS = [
    "ast_dunk_pct", "ast_rim_pct", "ast_mid_pct", "ast_two_pct", "ast_three_pct",
    "ast_dunks_made", "ast_rim_made", "ast_mid_made", "ast_three_made",
    "fouls_drawn_per40", "fouls_drawn",
]

PLAYER_STATS_STR = {"player_name", "team", "conf", "class", "height", "number",
                    "hometown", "role", "recruit_date"}
PLAYER_STATS_INT = {"games", "year", "player_id"}

#: The 31 positional fields of ``getgamestats.php?year=&csv=1`` (team-game).
GAME_STATS_COLS = [
    "date", "type", "team", "conf", "opp", "venue", "result", "adj_oe", "adj_de",
    "oe", "off_efg", "off_to", "off_or", "off_ftr", "de", "def_efg", "def_to",
    "def_or", "def_ftr", "game_score", "opp_conf", "quad", "year", "tempo",
    "muid", "coach", "opp_coach", "margin", "win_prob", "game_stats", "overtimes",
]

GAME_STATS_STR = {"date", "team", "conf", "opp", "venue", "result", "opp_conf",
                  "muid", "coach", "opp_coach", "game_stats"}
GAME_STATS_INT = {"type", "quad", "year", "overtimes"}


def _positional_csv(body: bytes, cols: list[str], season: int, *,
                    text: set[str], ints: set[str]) -> pd.DataFrame:
    """Parse a headerless Torvik CSV whose fields are positional.

    Rows wider than `cols` keep their surplus as ``field_<i>`` rather than
    being truncated -- Torvik appends fields without announcing them.
    """
    rows = [r for r in csv.reader(io.StringIO(body.decode("utf-8", "replace"))) if r]
    if not rows:
        return pd.DataFrame()
    width = max(len(r) for r in rows)
    names = cols[:width] + [f"field_{i}" for i in range(len(cols), width)]
    data = [r[:width] + [None] * (width - len(r)) for r in rows]
    df = pd.DataFrame(data, columns=names).replace({"": None})
    for col in df.columns:
        if col in text:
            df[col] = df[col].astype("string")
        elif col in ints:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["season"] = season
    return df


def player_stats(season: int, *, refresh: bool = False) -> pd.DataFrame:
    """Per-player advanced season stats (usage, ORtg, BPM, shot zones, role)."""
    body = _data(_client(), f"getadvstats.php?year={season}&csv=1", refresh=refresh)
    return _positional_csv(body, PLAYER_STATS_COLS + PLAYER_STATS_EXTRA_COLS,
                           season, text=PLAYER_STATS_STR, ints=PLAYER_STATS_INT)


def game_stats(season: int, *, refresh: bool = False) -> pd.DataFrame:
    """Per-team-game efficiency and four-factors log, with coaches and quadrant.

    ``muid`` joins straight to :func:`schedule`'s ``muid``; ``game_stats`` is
    the JSON-encoded per-game box score exactly as Torvik ships it.
    """
    body = _data(_client(), f"getgamestats.php?year={season}&csv=1", refresh=refresh)
    df = _positional_csv(body, GAME_STATS_COLS, season,
                         text=GAME_STATS_STR, ints=GAME_STATS_INT)
    if not df.empty:
        df["game_date"] = pd.to_datetime(df["date"], format="%m/%d/%y",
                                         errors="coerce").dt.date
    return df


DATASETS = {
    "team_results": team_results,
    "four_factors": four_factors,
    "schedule": schedule,
    "rosters": rosters,
    "player_stats": player_stats,
    "game_stats": game_stats,
}

PHP_PATHS = {
    "player_stats": "getadvstats.php?year={year}&csv=1",
    "game_stats": "getgamestats.php?year={year}&csv=1",
}


# ------------------------------------------------------------------- harvest

def harvest(start: int, end: int, *, names: list[str] | None = None,
            refresh: bool = False) -> pd.DataFrame:
    """Write every available dataset-season to parquet; return a coverage log."""
    OUT.mkdir(parents=True, exist_ok=True)
    log = []
    for season in range(start, end + 1):
        for name in (names or list(DATASETS)):
            path = OUT / f"{name}_{season}.parquet"
            if path.exists() and not refresh:
                rows = len(pd.read_parquet(path, columns=["season"]))
                log.append({"dataset": name, "season": season, "rows": rows,
                            "status": "cached"})
                print(f"  {name:13} {season}  {rows:>7} rows (on disk)")
                continue
            try:
                df = DATASETS[name](season, refresh=refresh)
            except TorvikMissing as e:
                log.append({"dataset": name, "season": season, "rows": 0,
                            "status": "missing"})
                print(f"  {name:13} {season}  -- missing ({e})")
                continue
            except requests.HTTPError as e:
                code = e.response.status_code if e.response is not None else "?"
                log.append({"dataset": name, "season": season, "rows": 0,
                            "status": f"http {code}"})
                hint = " (AWS WAF CAPTCHA: historical year)" if code == 405 else ""
                print(f"  {name:13} {season}  -- HTTP {code}{hint}")
                continue
            if df.empty:
                log.append({"dataset": name, "season": season, "rows": 0,
                            "status": "empty"})
                print(f"  {name:13} {season}  -- empty body")
                continue
            df.to_parquet(path, index=False)
            log.append({"dataset": name, "season": season, "rows": len(df),
                        "status": "ok"})
            print(f"  {name:13} {season}  {len(df):>7} rows -> {path.name}")
    return pd.DataFrame(log)


def probe(season: int) -> pd.DataFrame:
    """Hit every endpoint once (static + blocked) and report status/bytes."""
    c = _client()
    out = []
    paths = [f"{season}_team_results.csv", f"{season}_team_results.json",
             f"{season}_fffinal.csv", f"{season}_fffinal.json",
             f"{season}_super_sked.json", f"{season}_super_sked.csv",
             f"{season}_rosters.json"]
    paths += [p.format(year=season) for p in PHP_PATHS.values()]
    paths.append(f"trank.php?year={season}&json=1")
    for p in paths:
        try:
            body = _data(c, p, refresh=True)
            out.append({"path": p, "status": 200, "bytes": len(body),
                        "verdict": "ok"})
        except TorvikMissing as e:
            out.append({"path": p, "status": 200, "bytes": 0,
                        "verdict": f"gate/missing: {e}"[:110]})
        except requests.HTTPError as e:
            r = e.response
            gate = "awswaf" if r is not None and b"gokuProps" in r.content else "?"
            out.append({"path": p, "status": r.status_code if r is not None else 0,
                        "bytes": len(r.content) if r is not None else 0,
                        "verdict": f"blocked ({gate})"})
    df = pd.DataFrame(out)
    print(df.to_string(index=False))
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", type=int, default=2010)
    ap.add_argument("--end", type=int, default=2027)
    ap.add_argument("--season", type=int, help="shorthand for --start X --end X")
    ap.add_argument("--dataset", action="append", choices=list(DATASETS),
                    help="limit to these datasets (repeatable)")
    ap.add_argument("--refresh", action="store_true", help="ignore the HTTP cache")
    ap.add_argument("--probe", action="store_true",
                    help="status-check every endpoint for one season and exit")
    a = ap.parse_args()

    if a.season:
        a.start = a.end = a.season
    if a.probe:
        probe(a.end)
        return
    log = harvest(a.start, a.end, names=a.dataset, refresh=a.refresh)
    if log.empty:
        return
    print()
    piv = log.pivot_table(index="season", columns="dataset", values="rows",
                          aggfunc="sum", fill_value=0)
    print(piv.to_string())
    print(f"\n{int(log['rows'].sum()):,} rows across {len(log)} dataset-seasons "
          f"-> {OUT}")


if __name__ == "__main__":
    main()
