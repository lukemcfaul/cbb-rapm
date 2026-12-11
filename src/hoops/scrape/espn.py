"""ESPN public JSON APIs: rosters, polls, standings, injuries — both leagues.

The pipeline already gets pbp/box/schedules from the sportsdataverse nightly
parquet releases (hoops.fetch) and betting lines from the odds endpoint
(hoops.odds). This module covers what those miss, straight from ESPN's public
JSON endpoints (no key needed):

- teams():     D1 team directory (id, name, abbreviation, logo, colors)
- roster():    one team's roster with height, weight, position, class year,
               hometown, jersey — the bio fields the prospect model wants
- rosters():   all-team roster pull (~1 request per team; rate-limited)
- rankings():  AP Top 25 + Coaches Poll, current week or any (season, week)
- standings(): conference standings for a season

Season convention matches the repo: 2027 == the 2026-27 season.
League keys: "wbb" and "mbb" (mapped to ESPN's slugs below).

CLI smoke test (a handful of live requests, cached under data/raw/espn/):

    cd src && python3 -m hoops.scrape.espn --league wbb smoke
"""
from __future__ import annotations

import argparse

import pandas as pd

from .base import Client

SPORT = {"wbb": "womens-college-basketball", "mbb": "mens-college-basketball"}
SITE = "https://site.api.espn.com/apis/site/v2/sports/basketball/{sport}"
SITE_V2 = "https://site.api.espn.com/apis/v2/sports/basketball/{sport}"
CORE = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/{sport}"
D1_GROUP = "50"


def _client() -> Client:
    return Client("espn")


# ------------------------------------------------------------------- teams

def teams(league: str, refresh: bool = False) -> pd.DataFrame:
    """D1 team directory: team_id, name, abbreviation, logo, colors.

    One request (ESPN serves all ~360 D1 teams on a single 500-limit page).
    """
    c = _client()
    url = SITE.format(sport=SPORT[league]) + "/teams"
    data = c.get_json(url, {"groups": D1_GROUP, "limit": 500},
                      cache_key=f"{league}_teams", refresh=refresh)
    rows = []
    for item in data["sports"][0]["leagues"][0]["teams"]:
        t = item["team"]
        rows.append({
            "team_id": int(t["id"]),
            "display_name": t.get("displayName"),
            "short_name": t.get("shortDisplayName"),
            "abbreviation": t.get("abbreviation"),
            "location": t.get("location"),
            "mascot": t.get("name"),
            "color": t.get("color"),
            "alt_color": t.get("alternateColor"),
            "logo": (t.get("logos") or [{}])[0].get("href"),
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ rosters

def roster(league: str, team_id: int, refresh: bool = False) -> pd.DataFrame:
    """One team's current roster with bio fields.

    Columns: athlete_id, name, jersey, position, height_in, display_height,
    weight_lb, class (FR/SO/JR/SR...), hometown, home_state_or_country,
    birthdate, team_id. One request per team.
    """
    c = _client()
    url = SITE.format(sport=SPORT[league]) + f"/teams/{team_id}/roster"
    data = c.get_json(url, cache_key=f"{league}_roster_{team_id}", refresh=refresh)
    rows = []
    for a in data.get("athletes", []):
        bp = a.get("birthPlace") or {}
        rows.append({
            "athlete_id": int(a["id"]),
            "name": a.get("displayName"),
            "jersey": a.get("jersey"),
            "position": (a.get("position") or {}).get("abbreviation"),
            "height_in": a.get("height"),          # inches
            "display_height": a.get("displayHeight"),
            "weight_lb": a.get("weight"),
            "class": (a.get("experience") or {}).get("abbreviation"),
            "hometown": bp.get("city"),
            "home_state_or_country": bp.get("state") or bp.get("country"),
            "birthdate": a.get("dateOfBirth"),
            "team_id": int(team_id),
        })
    return pd.DataFrame(rows)


def rosters(league: str, team_ids: list[int] | None = None,
            refresh: bool = False) -> pd.DataFrame:
    """Rosters for many teams (default: every D1 team).

    Budget note: one request per uncached team — a full league is ~360
    requests, ~9 minutes at the 1.5 s/req limit. Cached teams cost nothing.
    """
    ids = team_ids if team_ids is not None else teams(league)["team_id"].tolist()
    frames = []
    for tid in ids:
        try:
            frames.append(roster(league, int(tid), refresh=refresh))
        except Exception as e:  # noqa: BLE001 - skip teams ESPN has no roster for
            print(f"[warn] roster {league}/{tid}: {e}")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ----------------------------------------------------------------- rankings

def rankings(league: str, season: int | None = None, week: int | None = None,
             refresh: bool = False) -> dict[str, pd.DataFrame]:
    """AP Top 25 and Coaches Poll, {poll name: DataFrame}.

    No args = the current week. Pass season (ending year) and week for
    history; ESPN keeps weekly polls back many seasons. One request.
    Columns: rank, team_id, team, record, points, first_place_votes, trend.
    """
    c = _client()
    params: dict = {}
    key = f"{league}_rankings_current"
    if season:
        # seasontypes=2 (regular season) — without it ESPN answers for the
        # postseason type, which has no weekly polls.
        params.update({"seasons": season, "seasontypes": 2})
        key = f"{league}_rankings_{season}_w{week or 'latest'}"
        if week:
            params["weeks"] = week
    data = c.get_json(SITE.format(sport=SPORT[league]) + "/rankings", params or None,
                      cache_key=key, refresh=refresh)
    out: dict[str, pd.DataFrame] = {}
    for poll in data.get("rankings", []):
        rows = []
        for r in poll.get("ranks", []):
            t = r.get("team") or {}
            rows.append({"rank": r.get("current"), "team_id": int(t.get("id", 0)) or None,
                         "team": t.get("nickname") or t.get("name"),
                         "record": r.get("recordSummary"),
                         "points": r.get("points"),
                         "first_place_votes": r.get("firstPlaceVotes"),
                         "trend": r.get("trend")})
        out[poll.get("name", poll.get("shortName", "poll"))] = pd.DataFrame(rows)
    return out


# ---------------------------------------------------------------- standings

def standings(league: str, season: int | None = None,
              refresh: bool = False) -> pd.DataFrame:
    """Conference standings: one row per team with overall + conference W/L.

    One request. Columns: conference, team_id, team, wins, losses, conf_wins,
    conf_losses, win_pct, streak.
    """
    c = _client()
    params = {"level": 3, "sort": "winpercent"}
    key = f"{league}_standings_current"
    if season:
        params["season"] = season
        key = f"{league}_standings_{season}"
    data = c.get_json(SITE_V2.format(sport=SPORT[league]) + "/standings", params,
                      cache_key=key, refresh=refresh)
    rows = []
    for conf in data.get("children", []):
        for e in (conf.get("standings") or {}).get("entries", []):
            t = e.get("team") or {}
            stats = {s.get("type") or s.get("name"): s for s in e.get("stats", [])}

            def val(*names):
                for n in names:
                    if n in stats and stats[n].get("value") is not None:
                        return stats[n]["value"]
                return None

            rows.append({
                "conference": conf.get("shortName") or conf.get("name"),
                "team_id": int(t.get("id", 0)) or None,
                "team": t.get("displayName"),
                "wins": val("wins"),
                "losses": val("losses"),
                "conf_wins": val("vsconf_wins", "vs. conf. wins"),
                "conf_losses": val("vsconf_losses", "vs. conf. losses"),
                "win_pct": val("winpercent"),
                "streak": val("streak"),
            })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- injuries

def injuries(league: str, team_id: int, refresh: bool = False) -> list[dict]:
    """Injury/availability notes for one team from the core API.

    ESPN populates this sparsely for college ball (many teams return an empty
    list); treat it as best-effort color, not a reliable availability feed.
    One request per team (plus one per listed injury item for details — the
    list endpoint returns $ref links, which we do NOT follow here; we return
    the refs so a caller can decide).
    """
    c = _client()
    url = CORE.format(sport=SPORT[league]) + f"/teams/{team_id}/injuries"
    data = c.get_json(url, cache_key=f"{league}_injuries_{team_id}", refresh=refresh)
    return data.get("items", [])


# ---------------------------------------------------------------------- CLI

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--league", choices=list(SPORT), default="wbb")
    ap.add_argument("--refresh", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("smoke", help="teams + one roster + rankings + standings")
    p = sub.add_parser("rosters", help="pull every D1 roster (one request/team)")
    p.add_argument("--teams", type=int, nargs="*", help="limit to these team ids")
    a = ap.parse_args()

    if a.cmd == "smoke":
        t = teams(a.league, refresh=a.refresh)
        print(f"teams: {len(t)} rows\n{t.head(3)}\n")
        r = roster(a.league, int(t.iloc[0]["team_id"]), refresh=a.refresh)
        print(f"roster({t.iloc[0]['display_name']}): {len(r)} rows\n{r.head(3)}\n")
        for name, df in rankings(a.league, refresh=a.refresh).items():
            print(f"rankings[{name}]: {len(df)} rows; top: {df.iloc[0]['team'] if len(df) else '-'}")
        s = standings(a.league, refresh=a.refresh)
        print(f"standings: {len(s)} rows, {s['conference'].nunique()} conferences")
    elif a.cmd == "rosters":
        df = rosters(a.league, a.teams or None, refresh=a.refresh)
        print(f"{len(df)} athletes, {df['team_id'].nunique()} teams")


if __name__ == "__main__":
    main()
