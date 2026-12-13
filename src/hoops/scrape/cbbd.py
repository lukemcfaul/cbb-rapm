"""CollegeBasketballData.com (api.collegebasketballdata.com) harvester.

A keyed JSON API. The free tier allows **1,000 calls per month, shared with
the CFB API** — so every live fetch is a scarce resource and this module
treats the call count as the primary constraint:

- `/info` is free (the API documents it as consuming no calls) and reports
  `remainingCalls`; we print it before and after every run.
- every response is cached under data/raw/cbbd/ by `hoops.scrape.base.Client`,
  so re-runs are idempotent and spend **zero** calls.
- `Budget` hard-stops the run at `--max-calls` live fetches (default 120),
  raising `BudgetExhausted`, which the CLI catches and reports.

Auth is `Authorization: Bearer $CBBD_API_KEY` (loaded from the repo .env by
base.py). The key never reaches the cache manifest: it travels in a header,
not the query string.

Outputs land in data/mbb/raw/cbbd/ as parquet. Season convention matches the
rest of the repo: season N = the (N-1)-N season.

    cd src && python3 -m hoops.scrape.cbbd info          # free, shows balance
    cd src && python3 -m hoops.scrape.cbbd all --max-calls 250
    cd src && python3 -m hoops.scrape.cbbd lines --start 2013 --end 2027
    cd src && python3 -m hoops.scrape.cbbd subs --season 2024 --max-calls 420

Per-call cost model (what one live fetch buys), measured on this key:

    /info                           0 calls — tier + remaining balance
    /lines                          3 calls per season: a men's season is
                                    ~6,300 games and the response caps at
                                    3,000, so it is fetched in three date
                                    windows (with a halving fallback)
    /recruiting/portal?year=        1 call per season (data starts 2021)
    /recruiting/players?year=       1 call per class year
    /recruiting/teams?year=         1 call per class year
    /draft/picks                    1 call for ALL years (2001-present)
    /ratings/{adjusted,srs,elo}     1 call EACH for all seasons — `season`
                                    is optional and omitting it returns the
                                    full history (srs/elo back to 1950)
    /rankings?season=               1 call per season (all weeks + polls)
    /teams, /conferences, /venues   1 call each
    /lineups/team?season&team       1 call per TEAM-season  <- 365 per season
    /substitutions/team?season&team 1 call per TEAM-season  <- 365 per season
    /lineups/game/{id}              1 call per game (both teams)
    /substitutions/game/{id}        1 call per game (both teams)

So anything keyed by season is nearly free and anything keyed by team or game
is not: a complete lineup/substitution season costs ~365 calls. `feasibility`
samples those endpoints and never bulk-pulls them; `subs` is the one step that
does bulk-pull (~366 calls = 1 directory + 1 per team), which is why it is
excluded from `all` and why `--min-pool` exists.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from .base import ROOT, Client

HOST = "https://api.collegebasketballdata.com"
OUT = ROOT / "data" / "mbb" / "raw" / "cbbd"

# /lines and /games truncate at 3,000 games per response.
GAME_CAP = 3000

LINE_SEASONS = range(2013, 2028)      # betting lines
PORTAL_SEASONS = range(2021, 2028)    # transfer portal (empty before 2021)
RECRUIT_YEARS = range(2010, 2028)     # recruiting classes
RATING_SEASONS = range(1950, 2028)   # srs/elo reach back to 1950
RANKING_SEASONS = range(2010, 2028)


class MissingKey(Exception):
    """CBBD_API_KEY is not set; no live request was made."""


class BudgetExhausted(Exception):
    """The run hit its --max-calls ceiling; remaining work was skipped."""


def _key() -> str:
    k = os.environ.get("CBBD_API_KEY", "").strip()
    if not k:
        raise MissingKey("set CBBD_API_KEY (free key: collegebasketballdata.com/key)")
    return k


class Api:
    """Budget-enforcing wrapper around `Client` for the CBBD API.

    `spent` counts live fetches only; cache hits are free and do not count.
    Every call is tagged with a category so the run can report where the
    month's allowance went.
    """

    def __init__(self, max_calls: int = 120, refresh: bool = False):
        self.client = Client("cbbd", check_robots=False, min_interval=1.5)
        self.headers = {"Authorization": f"Bearer {_key()}"}
        self.max_calls = max_calls
        self.refresh = refresh
        self.spent = 0
        self.cached = 0
        self.by_category: dict[str, int] = {}

    # -- plumbing -------------------------------------------------------
    def _is_cached(self, url: str, params: dict | None, cache_key: str) -> bool:
        return self.client._cache_path(url, params, cache_key, "json").exists()

    def get(self, path: str, params: dict | None = None, *, cache_key: str,
            category: str = "misc"):
        """GET `path`; raises BudgetExhausted rather than exceeding the ceiling."""
        url = HOST + path
        live = self.refresh or not self._is_cached(url, params, cache_key)
        if live:
            if self.spent >= self.max_calls:
                raise BudgetExhausted(
                    f"stopping at {self.spent}/{self.max_calls} calls "
                    f"(next would be {category}:{cache_key})")
            self.spent += 1
            self.by_category[category] = self.by_category.get(category, 0) + 1
            print(f"  [{self.spent:>3}/{self.max_calls}] {category}: {path} {params or ''}")
        elif not live:
            self.cached += 1
        return self.client.get_json(url, params, cache_key=cache_key,
                                    headers=self.headers, refresh=self.refresh)

    # -- free endpoints -------------------------------------------------
    def info(self, refresh: bool = True) -> dict:
        """Tier + remaining monthly allowance. Documented as costing no calls."""
        url = f"{HOST}/info"
        return self.client.get_json(url, cache_key="info", headers=self.headers,
                                    refresh=refresh)


# ------------------------------------------------------------------ output

def _write(df: pd.DataFrame, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.parquet"
    # object columns holding dicts/lists break parquet; JSON-encode them.
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == object and df[col].map(
                lambda v: isinstance(v, (dict, list))).any():
            df[col] = df[col].map(lambda v: json.dumps(v) if isinstance(
                v, (dict, list)) else v)
    df.to_parquet(path, index=False)
    print(f"  -> {path.relative_to(ROOT)}  ({len(df):,} rows x {len(df.columns)} cols)")
    return path


def _flat(records: list) -> pd.DataFrame:
    return pd.json_normalize(records, sep="_") if records else pd.DataFrame()


# ------------------------------------------------------------------- lines

# A men's D1 season runs ~6,300 games, over the 3,000-game response cap, so
# /lines is always fetched in three pre-split date windows. The boundaries are
# chosen from the observed 2024 distribution (~2.3k / ~1.8k / ~2.2k games) to
# leave headroom under the cap; `_lines_range` still recurses if one overflows.
SEASON_WINDOWS = (("{p}-10-01", "{p}-12-20"),
                  ("{p}-12-21", "{s}-02-01"),
                  ("{s}-02-02", "{s}-06-30"))


def _season_windows(season: int) -> list[tuple[str, str]]:
    """ISO windows tiling season N (Oct of N-1 through Jun of N)."""
    fmt = {"p": season - 1, "s": season}
    return [(lo.format(**fmt) + "T00:00:00.000Z", hi.format(**fmt) + "T23:59:59.000Z")
            for lo, hi in SEASON_WINDOWS]


def _lines_range(api: Api, season: int, lo: str, hi: str, depth: int = 0) -> list:
    """Fetch /lines for a window, splitting in half if the 3,000-game cap hits."""
    tag = f"{lo[:10]}_{hi[:10]}"
    params = {"season": season, "startDateRange": lo, "endDateRange": hi}
    data = api.get("/lines", params, cache_key=f"lines_{season}_{tag}",
                   category="lines")
    if len(data) < GAME_CAP or depth >= 4:
        return data
    mid = (pd.Timestamp(lo) + (pd.Timestamp(hi) - pd.Timestamp(lo)) / 2)
    mid_s = mid.strftime("%Y-%m-%dT%H:%M:%S.000Z")
    nxt = (mid + pd.Timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    print(f"    cap hit ({len(data)} games) — splitting at {mid_s[:10]}")
    return _lines_range(api, season, lo, mid_s, depth + 1) + \
        _lines_range(api, season, nxt, hi, depth + 1)


def lines(api: Api, seasons=LINE_SEASONS) -> dict[int, int]:
    """One row per (game, provider): spread, over/under, moneylines, result."""
    counts = {}
    for season in seasons:
        games = [g for lo, hi in _season_windows(season)
                 for g in _lines_range(api, season, lo, hi)]
        rows = []
        for g in games:
            base = {k: v for k, v in g.items() if k != "lines"}
            for ln in g.get("lines") or []:
                rows.append({**base, **ln})
            if not g.get("lines"):
                rows.append(base)
        df = _flat(rows)
        if len(df):
            df = df.drop_duplicates(subset=[c for c in ("gameId", "provider")
                                            if c in df.columns])
            _write(df, f"lines_{season}")
        counts[season] = len(df)
        print(f"  lines {season}: {len(games):,} games, {len(df):,} line rows")
    return counts


# ------------------------------------------------------------------ portal

def portal(api: Api, seasons=PORTAL_SEASONS) -> dict[int, int]:
    """Transfer-portal entries per season (origin/destination/eligibility)."""
    counts = {}
    for year in seasons:
        data = api.get("/recruiting/portal", {"year": year},
                       cache_key=f"portal_{year}", category="portal")
        df = _flat(data)
        if len(df):
            _write(df, f"portal_{year}")
        counts[year] = len(df)
        print(f"  portal {year}: {len(df):,} transfers")
    return counts


# --------------------------------------------------------------- recruiting

def recruiting(api: Api, years=RECRUIT_YEARS) -> dict[str, dict[int, int]]:
    """High-school recruiting: per-player ratings and per-team class rankings."""
    out = {"players": {}, "teams": {}}
    for year in years:
        data = api.get("/recruiting/players", {"year": year},
                       cache_key=f"recruiting_players_{year}", category="recruiting")
        df = _flat(data)
        if len(df):
            _write(df, f"recruiting_players_{year}")
        out["players"][year] = len(df)
        print(f"  recruits {year}: {len(df):,} players")
    for year in years:
        data = api.get("/recruiting/teams", {"year": year},
                       cache_key=f"recruiting_teams_{year}", category="recruiting")
        df = _flat(data)
        if len(df):
            _write(df, f"recruiting_teams_{year}")
        out["teams"][year] = len(df)
        print(f"  class ranks {year}: {len(df):,} teams")
    return out


# -------------------------------------------------------------------- draft

def draft(api: Api) -> dict[str, int]:
    """NBA draft picks (all years in one call), plus position/team lookups."""
    picks = api.get("/draft/picks", cache_key="draft_picks", category="draft")
    df = _flat(picks)
    if len(df):
        _write(df, "draft")
    pos = _flat(api.get("/draft/positions", cache_key="draft_positions",
                        category="draft"))
    if len(pos):
        _write(pos, "draft_positions")
    teams = _flat(api.get("/draft/teams", cache_key="draft_teams", category="draft"))
    if len(teams):
        _write(teams, "draft_teams")
    yrs = sorted(df["year"].unique()) if "year" in df else []
    print(f"  draft: {len(df):,} picks, years {yrs[:1]}..{yrs[-1:]}")
    return {"picks": len(df), "positions": len(pos), "teams": len(teams)}


# ------------------------------------------------------------------ ratings

RATING_KINDS = ("adjusted", "srs", "elo")


def ratings(api: Api, seasons=RATING_SEASONS, kinds=RATING_KINDS) -> dict[int, int]:
    """CBBD's own team ratings: adjusted efficiency, SRS, and Elo.

    `season` is optional on all three /ratings endpoints and omitting it
    returns **every** season — so this costs 3 calls total, not 3 per season.
    The combined frame is then split into ratings_<season>.parquet.
    """
    frames = {}
    for kind in kinds:
        data = api.get(f"/ratings/{kind}", cache_key=f"ratings_{kind}_all",
                       category="ratings")
        df = _flat(data)
        if not len(df):
            continue
        keep = ["season", "teamId", "team", "conference"]
        other = [c for c in df.columns if c not in keep]
        frames[kind] = df.rename(columns={c: f"{kind}_{c}" for c in other})
        print(f"  ratings/{kind}: {len(df):,} team-seasons, "
              f"{df['season'].min()}-{df['season'].max()}")

    merged = None
    for df in frames.values():
        merged = df if merged is None else merged.merge(
            df, on=["season", "teamId"], how="outer", suffixes=("", "_dup"))
    counts = {}
    if merged is None:
        return counts
    merged = merged[[c for c in merged.columns if not c.endswith("_dup")]]
    for season, grp in merged.groupby("season"):
        if seasons and int(season) not in seasons:
            continue
        _write(grp.reset_index(drop=True), f"ratings_{int(season)}")
        counts[int(season)] = len(grp)
    return counts


# ----------------------------------------------------------------- rankings

def rankings(api: Api, seasons=RANKING_SEASONS) -> dict[int, int]:
    """Poll standings (AP / Coaches) for every week of a season."""
    counts = {}
    for season in seasons:
        data = api.get("/rankings", {"season": season},
                       cache_key=f"rankings_{season}", category="rankings")
        rows = []
        for wk in data:
            base = {k: v for k, v in wk.items() if not isinstance(v, list)}
            for poll in wk.get("polls", []) or []:
                pbase = {**base, "pollType": poll.get("pollType")}
                for r in poll.get("ranks", []) or []:
                    rows.append({**pbase, **r})
        df = _flat(rows) if rows else _flat(data)
        if len(df):
            _write(df, f"rankings_{season}")
        counts[season] = len(df)
        print(f"  rankings {season}: {len(df):,} rows")
    return counts


# ---------------------------------------------------------------- reference

def reference(api: Api, season: int = 2026) -> dict[str, int]:
    """Teams, conferences, venues, line providers — stable lookup tables."""
    out = {}
    for name, path, params in (
        ("teams", "/teams", None),
        ("conferences", "/conferences", None),
        ("venues", "/venues", None),
        ("line_providers", "/lines/providers", None),
    ):
        df = _flat(api.get(path, params, cache_key=name, category="reference"))
        if len(df):
            _write(df, name)
        out[name] = len(df)
    # /teams/directory wraps its teams in a season envelope; unwrap it.
    d = api.get("/teams/directory", {"season": season}, cache_key="teams_directory",
                category="reference")
    df = _flat(d.get("teams", []))
    if len(df):
        df["season"] = d.get("season", season)
        _write(df, "teams_directory")
    out["teams_directory"] = len(df)
    return out


# -------------------------------------------- lineup / substitution probing

# (season, team) pairs that bracket the start of lineup/sub coverage. Duke
# walks back year by year to find the cutoff; Purdue double-checks the first
# empty season; Vermont confirms a one-bid league is covered as well as a
# blue blood, and that the in-progress season is being populated live.
PROBE_PAIRS = ((2027, "Vermont"), (2026, "Duke"), (2025, "Duke"),
               (2024, "Duke"), (2024, "Vermont"), (2023, "Duke"),
               (2023, "Purdue"), (2022, "Duke"), (2020, "Duke"),
               (2019, "Duke"), (2016, "Duke"), (2013, "Duke"))


def feasibility(api: Api, pairs=PROBE_PAIRS, game_season: int = 2024,
                game_team: str = "Duke", n_games: int = 3) -> dict:
    """Probe how far back /lineups and /substitutions go and what they contain.

    Deliberately small: a handful of team-seasons to bracket the earliest
    season with data, then a few single-game pulls to see the per-game shape.
    Never bulk-pull these — they cost one call per team-season.
    """
    report = {"lineups_team": {}, "subs_team": {}, "games": {}}
    lineup_rows, sub_rows = [], []

    for season, team in pairs:
        try:
            data = api.get("/lineups/team", {"season": season, "team": team},
                           cache_key=f"lineups_team_{team}_{season}",
                           category="feasibility")
        except BudgetExhausted:
            raise
        except Exception as e:  # 400/404 on seasons the API does not cover
            report["lineups_team"][f"{team}_{season}"] = f"error: {type(e).__name__}"
            print(f"  lineups {team} {season}: {e}")
            continue
        df = _flat(data)
        report["lineups_team"][f"{team}_{season}"] = len(df)
        if len(df):
            df["probe_season"], df["probe_team"] = season, team
            lineup_rows.append(df)
        secs = df["totalSeconds"].sum() if "totalSeconds" in df else 0
        # unit-minutes / 40 is the implied number of games covered: compare it
        # with the team's actual game count to judge completeness.
        print(f"  lineups {team} {season}: {len(df):,} lineups, "
              f"{secs / 60:,.0f} unit-minutes (~{secs / 2400:.1f} games)")

    for season, team in pairs:
        if not report["lineups_team"].get(f"{team}_{season}"):
            continue  # no lineup data there; skip the paired substitution probe
        try:
            data = api.get("/substitutions/team", {"season": season, "team": team},
                           cache_key=f"subs_team_{team}_{season}",
                           category="feasibility")
        except BudgetExhausted:
            raise
        except Exception as e:
            report["subs_team"][f"{team}_{season}"] = f"error: {type(e).__name__}"
            continue
        df = _flat(data)
        report["subs_team"][f"{team}_{season}"] = len(df)
        if len(df):
            df["probe_season"], df["probe_team"] = season, team
            sub_rows.append(df)
        ngames = df["gameId"].nunique() if "gameId" in df else 0
        print(f"  subs {team} {season}: {len(df):,} substitution events "
              f"over {ngames} games")

    # per-game shape: how many calls would a game-level pull cost, and is the
    # per-game payload rich enough to build stint-level design rows?
    games = api.get("/games", {"season": game_season, "team": game_team},
                    cache_key=f"games_{game_team}_{game_season}",
                    category="feasibility")
    gids = [g["id"] for g in games][:n_games]
    for gid in gids:
        for kind, path in (("lineups", f"/lineups/game/{gid}"),
                           ("subs", f"/substitutions/game/{gid}")):
            try:
                data = api.get(path, cache_key=f"{kind}_game_{gid}",
                               category="feasibility")
            except BudgetExhausted:
                raise
            except Exception as e:
                report["games"][f"{kind}_{gid}"] = f"error: {type(e).__name__}"
                continue
            df = _flat(data)
            report["games"][f"{kind}_{gid}"] = len(df)
            if len(df):
                df["probe_game_id"] = gid
                (lineup_rows if kind == "lineups" else sub_rows).append(df)
            print(f"  {kind} game {gid}: {len(df):,} rows")

    if lineup_rows:
        _write(pd.concat(lineup_rows, ignore_index=True), "lineups_sample")
    if sub_rows:
        _write(pd.concat(sub_rows, ignore_index=True), "subs_sample")
    return report


# ------------------------------------------------- substitutions (full pull)

# Period lengths in seconds: two 20-minute halves, then 5-minute overtimes.
HALF, OT = 1200, 300


def _slug(s: str) -> str:
    """Filesystem-safe cache-key fragment ('Texas A&M' -> 'Texas_A_M')."""
    return "".join(c if (c.isalnum() or c in "-") else "_" for c in s).strip("_")


def _period_offset(period: int) -> int:
    """Seconds elapsed at the START of `period` (1-indexed; 3+ are overtimes)."""
    return HALF * min(period - 1, 2) + OT * max(period - 3, 0)


def _period_len(period: int) -> int:
    return HALF if period <= 2 else OT


def _elapsed(period, secs_remaining) -> float:
    """Game-clock seconds since tip-off."""
    if pd.isna(period) or pd.isna(secs_remaining):
        return float("nan")
    p = int(period)
    return _period_offset(p) + (_period_len(p) - float(secs_remaining))


def d1_teams(api: Api, season: int) -> list[str]:
    """D1 school names for `season` from /teams/directory (1 call, then cached).

    Season-specific on purpose: the D1 membership of 2023-24 is not the same
    set as 2025-26, and asking for a team that did not exist yet wastes a call.
    """
    data = api.get("/teams/directory", {"season": season},
                   cache_key=f"teams_directory_{season}", category="reference")
    teams = data.get("teams", []) or []
    df = _flat(teams)
    if len(df):
        df["season"] = data.get("season", season)
        _write(df, f"teams_directory_{season}")
    return sorted({t["school"] for t in teams if t.get("school")})


SUB_KEY = ["gameId", "teamId", "athleteId", "subIn_period", "subIn_secondsRemaining"]


def subs(api: Api, season: int, teams: list[str] | None = None) -> dict:
    """Pull /substitutions/team for every D1 team in `season` — 1 call/team.

    One row per on-court interval: a player entering and leaving, with the
    team/opponent score at both ends. Idempotent (cache hits are free) and
    resumable: a BudgetExhausted stop still writes everything fetched so far,
    and the next run picks up where it left off.
    """
    teams = teams if teams is not None else d1_teams(api, season)
    print(f"  {len(teams)} D1 teams in season {season}")
    rows: list[dict] = []
    empty: list[str] = []
    failed: dict[str, str] = {}
    done = 0
    stopped = None
    for i, team in enumerate(teams, 1):
        try:
            data = api.get("/substitutions/team", {"season": season, "team": team},
                           cache_key=f"subs_team_{_slug(team)}_{season}",
                           category="subs")
        except BudgetExhausted as e:
            stopped = f"{team} ({i}/{len(teams)}): {e}"
            print(f"  [budget] {stopped}")
            break
        except Exception as e:  # 4xx/5xx on one team must not kill the pull
            failed[team] = f"{type(e).__name__}: {e}"
            print(f"  [warn] {team}: {type(e).__name__}: {e}")
            continue
        done += 1
        if not data:
            empty.append(team)
        rows.extend(data)
        if i % 25 == 0 or i == len(teams):
            print(f"  .. {i}/{len(teams)} teams, {len(rows):,} intervals")

    df = _flat(rows)
    if len(df):
        df = df.drop_duplicates(subset=[c for c in SUB_KEY if c in df.columns])
        df["season"] = season
        # Derived stint geometry: elapsed clock, duration, and plus/minus.
        df["subIn_elapsed"] = [_elapsed(p, s) for p, s in
                               zip(df["subIn_period"], df["subIn_secondsRemaining"])]
        df["subOut_elapsed"] = [_elapsed(p, s) for p, s in
                                zip(df["subOut_period"], df["subOut_secondsRemaining"])]
        df["seconds_played"] = df["subOut_elapsed"] - df["subIn_elapsed"]
        df["team_points"] = df["subOut_teamPoints"] - df["subIn_teamPoints"]
        df["opponent_points"] = df["subOut_opponentPoints"] - df["subIn_opponentPoints"]
        df["plus_minus"] = df["team_points"] - df["opponent_points"]
        df = df.sort_values(["gameId", "teamId", "subIn_elapsed", "athleteId"])
        _write(df.reset_index(drop=True), f"substitutions_{season}")

    report = {
        "season": season, "teams_requested": len(teams), "teams_fetched": done,
        "teams_empty": len(empty), "teams_failed": failed, "rows": len(df),
        "games": int(df["gameId"].nunique()) if len(df) else 0,
        "stopped": stopped,
    }
    print(f"  subs {season}: {len(df):,} intervals, {report['games']:,} games, "
          f"{done}/{len(teams)} teams fetched ({len(empty)} empty, "
          f"{len(failed)} failed)")
    if empty:
        print(f"  empty teams: {', '.join(empty[:20])}"
              + (" ..." if len(empty) > 20 else ""))
    if stopped:
        raise BudgetExhausted(stopped)
    return report


# ---------------------------------------------------------------------- CLI

STEPS = {
    "reference": lambda api, a: reference(api),
    "lines": lambda api, a: lines(api, range(a.start, a.end + 1)),
    "portal": lambda api, a: portal(api, range(a.start, a.end + 1)),
    "recruiting": lambda api, a: recruiting(api, range(a.start, a.end + 1)),
    "draft": lambda api, a: draft(api),
    "ratings": lambda api, a: ratings(api, range(a.start, a.end + 1)),
    "rankings": lambda api, a: rankings(api, range(a.start, a.end + 1)),
    "feasibility": lambda api, a: feasibility(api),
    "subs": lambda api, a: subs(api, a.season),
}
# Mission order: cheapest/highest-value first, so a budget stop loses the least.
ALL_ORDER = ["lines", "portal", "recruiting", "draft", "ratings",
             "feasibility", "reference", "rankings"]
DEFAULT_RANGE = {
    "lines": (2013, 2027), "portal": (2021, 2027), "recruiting": (2010, 2027),
    "ratings": (1950, 2027), "rankings": (2010, 2027),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["info", "all", *STEPS])
    ap.add_argument("--max-calls", type=int, default=120,
                    help="hard ceiling on live API calls this run (default 120)")
    ap.add_argument("--start", type=int, help="first season/year (step default)")
    ap.add_argument("--end", type=int, help="last season/year (step default)")
    ap.add_argument("--season", type=int, default=2024,
                    help="single season for per-team steps (subs); default 2024")
    ap.add_argument("--min-pool", type=int, default=0,
                    help="abort before fetching if the month's remaining calls "
                         "minus --max-calls would fall below this floor")
    ap.add_argument("--refresh", action="store_true",
                    help="ignore the cache and re-fetch (spends calls!)")
    a = ap.parse_args()

    try:
        api = Api(max_calls=a.max_calls, refresh=a.refresh)
    except MissingKey as e:
        print(f"[skip] {e}")
        return

    before = api.info()
    print(f"[info] tier={before.get('tierName')} "
          f"used={before.get('usedCalls')}/{before.get('monthlyLimit')} "
          f"remaining={before.get('remainingCalls')} reset={before.get('resetAt')}")
    if a.cmd == "info":
        return

    # Pre-flight pool floor: refuse to start a run that could eat into a
    # reserve the month still needs for everything else.
    left = before.get("remainingCalls")
    if a.min_pool and isinstance(left, int) and left - a.max_calls < a.min_pool:
        print(f"[abort] {left} calls remain; spending up to {a.max_calls} would "
              f"leave {left - a.max_calls} < floor {a.min_pool}. Nothing fetched.")
        return

    steps = ALL_ORDER if a.cmd == "all" else [a.cmd]
    stopped = None
    for step in steps:
        lo, hi = DEFAULT_RANGE.get(step, (0, 0))
        a.start, a.end = (a.start or lo), (a.end or hi)
        print(f"\n== {step} ==")
        try:
            STEPS[step](api, a)
        except BudgetExhausted as e:
            stopped = f"{step}: {e}"
            print(f"[budget] {e}")
            break
        if a.cmd == "all":  # reset so each step uses its own default range
            a.start = a.end = None

    after = api.info()
    print(f"\n[spent] {api.spent} live calls ({api.cached} cache hits) by category: "
          f"{api.by_category}")
    print(f"[info] remaining={after.get('remainingCalls')}/"
          f"{after.get('monthlyLimit')} (was {before.get('remainingCalls')})")
    if stopped:
        print(f"[budget] run stopped early at {stopped}")


if __name__ == "__main__":
    main()
