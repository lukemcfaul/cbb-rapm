"""ESPN public JSON APIs: metadata, polls, standings, and the current-season feed.

The pipeline already gets pbp/box/schedules from the sportsdataverse nightly
parquet releases (hoops.fetch) and betting lines from the odds endpoint
(hoops.odds). This module covers what those miss, straight from ESPN's public
JSON endpoints (no key needed):

Metadata
- teams():          D1 team directory (id, name, abbreviation, logo, colors);
                    optional venue + conference enrichment
- conferences():    conference/group directory (group ids, names, logos)
- conference_map(): team -> conference group id for a season (one request)
- team_meta():      core-API team record (venue, conference ref, guid, sdr id)
- roster():         one team's roster with height, weight, position, class year,
                    hometown, jersey — the bio fields the prospect model wants
- rosters():        all-team roster pull (~1 request per team; rate-limited)

History
- rankings():         AP Top 25 + Coaches Poll, current week or any (season, week)
- rankings_history(): every weekly poll for a span of seasons, long format
- ranking_weeks():    how many poll weeks a season has, per season type
- standings():        conference standings for a season (back to ~2003)

Current-season feed (the "gap since the last bulk release" machinery)
- calendar():   the season's whitelist of dates that have games
- scoreboard(): one date's D1 events with status, scores, venue, ranks
- events():     scoreboard crawl over a date range -> events.parquet
- summary():    one event's full summary JSON (pbp + box + odds), cached raw
- daily():      trailing-N-days scoreboard + summaries for completed games

Extras (verified, cheap: one request each)
- bpi():     BPI, SOR, strength of record, projected seed, tournament odds
- futures(): season futures markets (title, conference, awards)
- event_odds(): per-event odds from the core API (same endpoint hoops.odds uses)

Season convention matches the repo: 2027 == the 2026-27 season.
League keys: "wbb" and "mbb" (mapped to ESPN's slugs below).

CLI (all responses cached under data/raw/espn/, parquet under
data/<league>/raw/espn_api/):

    cd src && python3 -m hoops.scrape.espn --league mbb smoke
    cd src && python3 -m hoops.scrape.espn --league mbb meta
    cd src && python3 -m hoops.scrape.espn --league mbb rosters
    cd src && python3 -m hoops.scrape.espn --league mbb rankings --from 2002
    cd src && python3 -m hoops.scrape.espn --league mbb standings --from 2003
    cd src && python3 -m hoops.scrape.espn --league mbb events
    cd src && python3 -m hoops.scrape.espn --league mbb daily --days 7
    cd src && python3 -m hoops.scrape.espn --league mbb bpi
    cd src && python3 -m hoops.scrape.espn --league mbb probe
"""
from __future__ import annotations

import argparse
import warnings
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from .base import ROOT, Client

SPORT = {"wbb": "womens-college-basketball", "mbb": "mens-college-basketball"}
SITE = "https://site.api.espn.com/apis/site/v2/sports/basketball/{sport}"
SITE_V2 = "https://site.api.espn.com/apis/v2/sports/basketball/{sport}"
SITE_WEB = "https://site.web.api.espn.com/apis/fitt/v3/sports/basketball/{sport}"
CORE = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/{sport}"
D1_GROUP = "50"


def _client() -> Client:
    return Client("espn")


def out_dir(league: str) -> Path:
    """Parquet output directory for a league (created on demand)."""
    d = ROOT / "data" / league / "raw" / "espn_api"
    d.mkdir(parents=True, exist_ok=True)
    return d


def current_season(today: date | None = None) -> int:
    """Repo season label for a calendar date: July onward belongs to next year."""
    d = today or date.today()
    return d.year + 1 if d.month >= 7 else d.year


def _int(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def _concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """pd.concat without the all-NA-column FutureWarning.

    Scoreboard frames share a schema, but a date where every game is still
    scheduled has all-null score columns; pandas warns about the resulting dtype
    coercion. The behavior it warns about is the one we want.
    """
    frames = [f for f in frames if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return pd.concat(frames, ignore_index=True)


def _ref_id(ref: str | None) -> int | None:
    """Last path segment of a core-API $ref, as an int ('.../groups/2?lang=en' -> 2)."""
    if not ref:
        return None
    return _int(ref.split("?")[0].rstrip("/").rsplit("/", 1)[-1])


# ------------------------------------------------------------------- teams

def teams(league: str, refresh: bool = False, conferences_: bool = False,
          venues: bool = False, season: int | None = None) -> pd.DataFrame:
    """D1 team directory: team_id, name, abbreviation, logo, colors, slug.

    One request (ESPN serves all ~365 D1 teams on a single 500-limit page).
    Note: the `groups` filter is ignored by this endpoint — it always answers
    with the whole division, so conference membership has to come from the
    standings tree (conference_map) or the core API (team_meta).

    conferences_=True adds conference_id / conference / conference_abbrev via
    conference_map() (one extra request). venues=True adds venue_id, venue,
    venue_city, venue_state, venue_indoor and conference_id from the core API
    at a cost of one request per team (~365, cached; ~9 min cold).
    """
    c = _client()
    url = SITE.format(sport=SPORT[league]) + "/teams"
    data = c.get_json(url, {"groups": D1_GROUP, "limit": 500},
                      cache_key=f"{league}_teams", refresh=refresh)
    rows = []
    for item in data["sports"][0]["leagues"][0]["teams"]:
        t = item["team"]
        logos = {tuple(sorted(l.get("rel") or [])): l.get("href")
                 for l in (t.get("logos") or [])}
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
            "logo_dark": logos.get(("dark", "full")),
            "slug": t.get("slug"),
            "uid": t.get("uid"),
            "is_active": t.get("isActive"),
        })
    df = pd.DataFrame(rows)
    if conferences_ and not venues:
        df = df.merge(conference_map(league, season, refresh=refresh),
                      on="team_id", how="left")
    if venues:
        meta = pd.DataFrame([team_meta(league, int(t), season, refresh=refresh)
                             for t in df["team_id"]])
        if not meta.empty:
            df = df.merge(meta, on="team_id", how="left", suffixes=("", "_core"))
        cmap = conference_map(league, season, refresh=refresh)
        df = df.merge(cmap.drop(columns=["conference_id"]), on="team_id", how="left")
    return df


def team_meta(league: str, team_id: int, season: int | None = None,
              refresh: bool = False) -> dict:
    """Core-API team record: home venue, conference group id, guid, sdr id.

    One request per team. The site API's team endpoints carry no venue, so this
    is the only way to get arena/city per team without crawling the schedule.
    """
    c = _client()
    yr = season or current_season()
    url = CORE.format(sport=SPORT[league]) + f"/seasons/{yr}/teams/{team_id}"
    d = c.get_json(url, cache_key=f"{league}_team_{yr}_{team_id}", refresh=refresh)
    v = d.get("venue") or {}
    addr = v.get("address") or {}
    return {
        "team_id": int(team_id),
        "guid": d.get("guid"),
        "sdr_id": (d.get("alternateIds") or {}).get("sdr"),
        "conference_id": _ref_id((d.get("groups") or {}).get("$ref")),
        "venue_id": _int(v.get("id")),
        "venue": v.get("fullName"),
        "venue_city": addr.get("city"),
        "venue_state": addr.get("state"),
        "venue_indoor": v.get("indoor"),
    }


# ------------------------------------------------------------- conferences

def conferences(league: str, season: int | None = None,
                refresh: bool = False) -> pd.DataFrame:
    """Conference/group directory: group_id, name, short_name, logo, parent.

    Two requests: the scoreboard conference list (ids, names, logos) plus the
    standings tree, which supplies ESPN's group abbreviations and a team count.
    Row group_id=50 is Division I itself (parent_group_id is null).
    """
    c = _client()
    url = SITE.format(sport=SPORT[league]) + "/scoreboard/conferences"
    data = c.get_json(url, cache_key=f"{league}_conferences", refresh=refresh)
    rows = [{
        "group_id": _int(g.get("groupId")),
        "name": g.get("name"),
        "short_name": g.get("shortName"),
        "parent_group_id": _int(g.get("parentGroupId")),
        "logo": g.get("logo"),
        "uid": g.get("uid"),
    } for g in data.get("conferences", [])]
    df = pd.DataFrame(rows)
    try:
        tree = _standings_json(league, season, refresh=refresh)
        extra = [{
            "group_id": _int(ch.get("id")),
            "abbreviation": ch.get("abbreviation"),
            "team_count": len((ch.get("standings") or {}).get("entries", [])),
        } for ch in tree.get("children", [])]
        if extra:
            df = df.merge(pd.DataFrame(extra), on="group_id", how="left")
    except Exception as e:  # noqa: BLE001 - abbreviations are a nice-to-have
        print(f"[warn] conference abbreviations unavailable: {e}")
    return df.sort_values("group_id", ignore_index=True)


def conference_map(league: str, season: int | None = None,
                   refresh: bool = False) -> pd.DataFrame:
    """team_id -> conference_id / conference / conference_abbrev. One request.

    Read off the standings tree, whose children are the conference groups with
    their ESPN group ids — the cheapest team->conference mapping available
    (the teams endpoint ignores ?groups= and the core API costs a request/team).
    """
    data = _standings_json(league, season, refresh=refresh)
    rows = []
    for ch in data.get("children", []):
        for e in (ch.get("standings") or {}).get("entries", []):
            tid = _int((e.get("team") or {}).get("id"))
            if tid:
                rows.append({"team_id": tid, "conference_id": _int(ch.get("id")),
                             "conference": ch.get("name"),
                             "conference_abbrev": ch.get("abbreviation")})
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

def _rankings_json(league: str, season: int | None = None, week: int | None = None,
                   season_type: int = 2, refresh: bool = False) -> dict:
    """Raw /rankings response for the current week, or any (season, type, week)."""
    c = _client()
    params: dict = {}
    key = f"{league}_rankings_current"
    if season:
        # seasontypes=2 (regular season) — without it ESPN answers for the
        # postseason type, which has no weekly polls mid-season.
        params.update({"seasons": season, "seasontypes": season_type})
        suffix = "" if season_type == 2 else f"_t{season_type}"
        key = f"{league}_rankings_{season}{suffix}_w{week or 'latest'}"
        if week:
            params["weeks"] = week
    return c.get_json(SITE.format(sport=SPORT[league]) + "/rankings", params or None,
                      cache_key=key, refresh=refresh)


def _record(r: dict) -> str | None:
    return r.get("recordSummary") or (r.get("record") or {}).get("summary")


def rankings(league: str, season: int | None = None, week: int | None = None,
             refresh: bool = False, season_type: int = 2) -> dict[str, pd.DataFrame]:
    """AP Top 25 and Coaches Poll, {poll name: DataFrame}.

    No args = the current week. Pass season (ending year) and week for
    history; ESPN keeps weekly polls back many seasons. One request.
    Columns: rank, team_id, team, record, points, first_place_votes, trend.
    """
    data = _rankings_json(league, season, week, season_type, refresh)
    out: dict[str, pd.DataFrame] = {}
    for poll in data.get("rankings", []):
        rows = []
        for r in poll.get("ranks", []):
            t = r.get("team") or {}
            rows.append({"rank": r.get("current"), "team_id": int(t.get("id", 0)) or None,
                         "team": t.get("nickname") or t.get("name"),
                         "record": _record(r),
                         "points": r.get("points"),
                         "first_place_votes": r.get("firstPlaceVotes"),
                         "trend": r.get("trend")})
        out[poll.get("name", poll.get("shortName", "poll"))] = pd.DataFrame(rows)
    return out


def ranking_weeks(league: str, season: int, refresh: bool = False) -> dict[int, int]:
    """{season_type: number of poll weeks} for a season. One request.

    ESPN reports 18-20 weeks for the regular season (type 2) and 2 for the
    postseason (type 3, where the final polls live).
    """
    data = _rankings_json(league, season, 1, 2, refresh)
    return {int(w["type"]): int(w["weekCount"]) for w in data.get("weekCounts", [])
            if w.get("weekCount")}


def _poll_rows(league: str, season: int, season_type: int, week: int,
               refresh: bool = False) -> list[dict]:
    """Every poll published for one (season, type, week), long format."""
    data = _rankings_json(league, season, week, season_type, refresh)
    rows: list[dict] = []
    for poll in data.get("rankings", []):
        occ = poll.get("occurrence") or {}
        head = {
            "season": season,
            "season_type": season_type,
            "week": _int(occ.get("number")) or week,
            "week_display": occ.get("displayValue"),
            "is_final_week": bool(occ.get("last")),
            "poll_id": _int(poll.get("id")),
            "poll": poll.get("name"),
            "poll_type": poll.get("type"),
            "poll_date": poll.get("date") or (poll.get("lastUpdated")),
            "headline": poll.get("headline"),
        }
        for status, key in (("ranked", "ranks"), ("others", "others"),
                            ("dropped_out", "droppedOut")):
            for r in poll.get(key) or []:
                t = r.get("team") or {}
                rows.append({**head, "status": status,
                             "rank": _int(r.get("current")),
                             "previous": _int(r.get("previous")),
                             "team_id": _int(t.get("id")),
                             "team": t.get("nickname") or t.get("name"),
                             "team_abbrev": t.get("abbreviation"),
                             "record": _record(r),
                             "points": r.get("points"),
                             "first_place_votes": r.get("firstPlaceVotes"),
                             "trend": r.get("trend")})
    return rows


def rankings_history(league: str, seasons: list[int] | range,
                     season_types: tuple[int, ...] = (2, 3),
                     refresh: bool = False) -> pd.DataFrame:
    """Every weekly poll for a span of seasons, one row per team-poll-week.

    Budget: one request per (season, season type, week) — about 21 per season,
    ~550 for 2003-2027, all cached. Weeks with no poll come back empty, so the
    crawl is self-limiting; rows are deduped on
    (season, season_type, week, poll_id, team_id, status).
    """
    rows: list[dict] = []
    now = current_season()
    for yr in seasons:
        try:
            # the in-progress season reports only the weeks published so far, so
            # always re-ask for its week count (and re-pull its latest week).
            counts = ranking_weeks(league, yr, refresh=refresh or yr >= now)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] rankings {league}/{yr}: {e}")
            continue
        if not counts:
            print(f"[info] rankings {league}/{yr}: no poll weeks reported")
            continue
        got = 0
        for st in season_types:
            last_wk = counts.get(st, 0)
            for wk in range(1, last_wk + 1):
                try:
                    # the current season's latest week can still change
                    new = _poll_rows(league, yr, st, wk,
                                     refresh=refresh or (yr >= now and wk == last_wk))
                except Exception as e:  # noqa: BLE001
                    print(f"[warn] rankings {league}/{yr} t{st} w{wk}: {e}")
                    continue
                rows += new
                got += len(new)
        print(f"[rankings] {league} {yr}: {got} rows "
              f"(weeks {counts.get(2, 0)}x type2, {counts.get(3, 0)}x type3)")
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    return df.drop_duplicates(
        subset=["season", "season_type", "week", "poll_id", "team_id", "status"],
        ignore_index=True)


# ---------------------------------------------------------------- standings

def _standings_json(league: str, season: int | None = None,
                    refresh: bool = False) -> dict:
    """Raw standings tree (Division I -> conference groups -> team entries)."""
    c = _client()
    params = {"level": 3, "sort": "winpercent"}
    key = f"{league}_standings_current"
    if season:
        params["season"] = season
        key = f"{league}_standings_{season}"
    return c.get_json(SITE_V2.format(sport=SPORT[league]) + "/standings", params,
                      cache_key=key, refresh=refresh)


def standings(league: str, season: int | None = None,
              refresh: bool = False) -> pd.DataFrame:
    """Conference standings: one row per team with overall + conference W/L.

    One request. Columns: conference, conference_id, team_id, team, wins,
    losses, conf_wins, conf_losses, win_pct, streak, points for/against,
    point_diff, home/road records, games_behind, playoff_seed.
    Available back to ~2003 (2010 and earlier cover fewer teams).
    """
    data = _standings_json(league, season, refresh=refresh)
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

            def disp(*names):
                for n in names:
                    if n in stats and stats[n].get("displayValue") is not None:
                        return stats[n]["displayValue"]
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
                # added columns (existing callers keep the ones above)
                "season": season,
                "conference_id": _int(conf.get("id")),
                "conference_name": conf.get("name"),
                "games_behind": val("gamesbehind"),
                "playoff_seed": val("playoffseed"),
                "points_for": val("pointsfor"),
                "points_against": val("pointsagainst"),
                "point_diff": val("pointdifferential"),
                "overall_record": disp("total"),
                "home_record": disp("home"),
                "road_record": disp("road"),
                "streak_display": disp("streak"),
            })
    return pd.DataFrame(rows)


# ------------------------------------------------- current-season game feed

def calendar(league: str, day: str | date | None = None,
             refresh: bool = False) -> list[str]:
    """The season's whitelist of dates that have games, as YYYYMMDD strings.

    ESPN ships the calendar inside every scoreboard payload, so one request
    buys the whole season's game-day list (and lets a crawl skip off days).
    `day` picks which season's calendar you get; default today.
    """
    d = _scoreboard_json(league, day, refresh=refresh)
    cal = ((d.get("leagues") or [{}])[0]).get("calendar") or []
    return [str(x)[:10].replace("-", "") for x in cal if isinstance(x, str)]


def _date_key(day: str | date | datetime | None) -> str:
    if day is None:
        day = date.today()
    if isinstance(day, (date, datetime)):
        return day.strftime("%Y%m%d")
    return str(day).replace("-", "")[:8]


def _scoreboard_json(league: str, day: str | date | None = None,
                     refresh: bool = False) -> dict:
    c = _client()
    key = _date_key(day)
    return c.get_json(SITE.format(sport=SPORT[league]) + "/scoreboard",
                      {"dates": key, "groups": D1_GROUP, "limit": 500},
                      cache_key=f"{league}_scoreboard_{key}", refresh=refresh)


def _competitor(comp: dict, side: str) -> dict:
    for x in comp.get("competitors", []):
        if x.get("homeAway") == side:
            return x
    return {}


def scoreboard(league: str, day: str | date | None = None,
               refresh: bool = False) -> pd.DataFrame:
    """One date's D1 events: ids, status, scores, venue, ranks, records.

    One request per date (~56 events on a December Tuesday). Pass refresh=True
    for dates whose games may still be in progress.
    """
    data = _scoreboard_json(league, day, refresh=refresh)
    key = _date_key(day)
    rows = []
    for ev in data.get("events", []):
        comp = (ev.get("competitions") or [{}])[0]
        st = (comp.get("status") or ev.get("status") or {})
        stype = st.get("type") or {}
        ven = comp.get("venue") or {}
        addr = ven.get("address") or {}
        notes = comp.get("notes") or []
        row = {
            "event_id": _int(ev.get("id")),
            "date_key": key,
            "date": ev.get("date"),
            "season": _int((ev.get("season") or {}).get("year")),
            "season_type": _int((ev.get("season") or {}).get("type")),
            "name": ev.get("name"),
            "short_name": ev.get("shortName"),
            "status_state": stype.get("state"),
            "status_name": stype.get("name"),
            "completed": bool(stype.get("completed")),
            "status_detail": stype.get("shortDetail"),
            "period": _int(st.get("period")),
            "clock": st.get("displayClock"),
            "neutral_site": comp.get("neutralSite"),
            "conference_game": comp.get("conferenceCompetition"),
            "pbp_available": comp.get("playByPlayAvailable"),
            "attendance": _int(comp.get("attendance")),
            "tournament_id": _int(comp.get("tournamentId")),
            "note": (notes[0].get("headline") if notes else None),
            "broadcast": ", ".join(
                n for b in (comp.get("broadcasts") or []) for n in (b.get("names") or [])),
            "venue_id": _int(ven.get("id")),
            "venue": ven.get("fullName"),
            "venue_city": addr.get("city"),
            "venue_state": addr.get("state"),
        }
        pre = stype.get("state") == "pre"
        for side in ("home", "away"):
            x = _competitor(comp, side)
            t = x.get("team") or {}
            recs = {r.get("type"): r.get("summary") for r in (x.get("records") or [])}
            # ESPN writes 99 for "unranked" and 0-0 scores for unplayed games
            rank = _int((x.get("curatedRank") or {}).get("current"))
            row.update({
                f"{side}_team_id": _int(t.get("id")),
                f"{side}_team": t.get("displayName"),
                f"{side}_abbrev": t.get("abbreviation"),
                f"{side}_conference_id": _int(t.get("conferenceId")),
                f"{side}_score": None if pre else _int(x.get("score")),
                f"{side}_winner": x.get("winner"),
                f"{side}_rank": rank if rank and rank < 99 else None,
                f"{side}_record": recs.get("total"),
            })
        rows.append(row)
    return pd.DataFrame(rows)


def events(league: str, start: str | date | None = None,
           end: str | date | None = None, dates: list[str] | None = None,
           refresh: bool = False, refresh_from: str | date | None = None) -> pd.DataFrame:
    """Scoreboard crawl over a date range (default: season to date).

    Only dates on ESPN's calendar are requested, so a season costs ~130
    requests rather than 365. `refresh_from` re-fetches dates at or after that
    day even when cached (use it for the trailing few days, whose scores and
    statuses still change).
    """
    if dates is None:
        cal = calendar(league, refresh=refresh)
        lo = _date_key(start) if start else None
        hi = _date_key(end) if end else _date_key(date.today())
        dates = [d for d in cal if (lo is None or d >= lo) and d <= hi]
    rfrom = _date_key(refresh_from) if refresh_from else None
    frames = []
    for d in dates:
        try:
            frames.append(scoreboard(league, d,
                                     refresh=refresh or (rfrom is not None and d >= rfrom)))
        except Exception as e:  # noqa: BLE001 - one bad date shouldn't kill the crawl
            print(f"[warn] scoreboard {league}/{d}: {e}")
    df = _concat(frames)  # off days carry no columns
    if df.empty:
        return df
    return df.drop_duplicates(subset=["event_id"], keep="last", ignore_index=True)


def summary(league: str, event_id: int, refresh: bool = False) -> dict:
    """One event's full summary JSON: plays, boxscore, winprobability, odds.

    The response is the richest single-game payload ESPN serves publicly
    (548 plays / 547 win-probability points / DraftKings pickcenter line for a
    December 2026 game). Cached raw at
    data/raw/espn/<league>_summary_<event_id>.json — the bulk-parquet path owns
    history, this is for the games newer than the last nightly release.
    """
    c = _client()
    return c.get_json(SITE.format(sport=SPORT[league]) + "/summary",
                      {"event": int(event_id)},
                      cache_key=f"{league}_summary_{int(event_id)}", refresh=refresh)


def summaries(league: str, event_ids: list[int], refresh: bool = False) -> dict:
    """Cache summary JSON for many events. Returns {"ok": n, "failed": [ids]}."""
    ok, failed = 0, []
    for eid in event_ids:
        try:
            d = summary(league, int(eid), refresh=refresh)
            ok += 1 if d else 0
        except Exception as e:  # noqa: BLE001
            print(f"[warn] summary {league}/{eid}: {e}")
            failed.append(int(eid))
    return {"ok": ok, "failed": failed}


def summary_frames(league: str, event_id: int, refresh: bool = False) -> dict:
    """Light parse of a summary: {"plays": df, "lines": df, "info": dict}.

    Handy for spot-checking a cached summary without re-deriving the whole
    pbp pipeline (hoops.fetch owns that for the historical seasons).
    """
    d = summary(league, event_id, refresh=refresh)
    plays = pd.json_normalize(d.get("plays") or [], sep="_")
    lines = pd.DataFrame([{
        "provider": (p.get("provider") or {}).get("name"),
        "details": p.get("details"),
        "spread": p.get("spread"),
        "over_under": p.get("overUnder"),
        "home_ml": ((p.get("homeTeamOdds") or {}).get("moneyLine")),
        "away_ml": ((p.get("awayTeamOdds") or {}).get("moneyLine")),
    } for p in (d.get("pickcenter") or [])])
    hdr = (d.get("header") or {})
    return {"plays": plays, "lines": lines,
            "info": {"event_id": _int(hdr.get("id")),
                     "n_plays": len(d.get("plays") or []),
                     "n_winprob": len(d.get("winprobability") or []),
                     "has_box": bool((d.get("boxscore") or {}).get("players")),
                     "game_info": (d.get("gameInfo") or {}).get("venue", {}).get("fullName")}}


def daily(league: str, days: int = 7, summary_days: int | None = None,
          write: bool = True, refresh_summaries: bool = False) -> dict:
    """Trailing-N-days crawl: scoreboard for every game day, then summaries.

    What CI should run: re-fetch the last `days` days of scoreboard (statuses
    and scores change), merge them into events.parquet, then cache the summary
    JSON of every completed game in the last `summary_days` days (default the
    same window). Already-cached summaries cost nothing.

    Returns {"dates": [...], "events": n, "completed": n, "summaries": {...},
    "parquet": path}.
    """
    summary_days = days if summary_days is None else summary_days
    today = date.today()
    lo = today - timedelta(days=days - 1)
    cal = calendar(league, refresh=True)
    dates = [d for d in cal if _date_key(lo) <= d <= _date_key(today)]
    df = events(league, dates=dates, refresh=True)
    if df.empty:
        print(f"[daily] {league}: no events in the last {days} days")
        return {"dates": dates, "events": 0, "completed": 0,
                "summaries": {"ok": 0, "failed": []}, "parquet": None}
    done = df[df["completed"]]
    if summary_days > 0:
        slo = _date_key(today - timedelta(days=summary_days - 1))
        want = done[done["date_key"] >= slo]
        res = summaries(league, [int(x) for x in want["event_id"]],
                        refresh=refresh_summaries)
    else:
        res = {"ok": 0, "failed": []}
    path = None
    if write:
        path = _merge_parquet(out_dir(league) / "events.parquet", df, "event_id")
    print(f"[daily] {league}: {len(dates)} game days, {len(df)} events, "
          f"{len(done)} completed, {res['ok']} summaries cached")
    return {"dates": dates, "events": len(df), "completed": len(done),
            "summaries": res, "parquet": str(path) if path else None}


# -------------------------------------------------------- BPI / odds extras

def bpi(league: str, season: int | None = None, refresh: bool = False) -> pd.DataFrame:
    """ESPN's Basketball Power Index table for a season. One request, 365 rows.

    Endpoint: site.web.api.espn.com/apis/fitt/v3/.../powerindex?season=<yr>
    Columns are prefixed by ESPN's category: bpi_* (rating, rank, offense,
    defense, chance to win the conference, projected wins), resume_* (SOR rank,
    projected tournament seed, top-50 wins, past SOS) and tournament_*
    (chance of a title/final four/sweet sixteen, projected region).
    """
    c = _client()
    yr = season or current_season()
    data = c.get_json(SITE_WEB.format(sport=SPORT[league]) + "/powerindex",
                      {"season": yr, "limit": 400},
                      cache_key=f"{league}_bpi_{yr}", refresh=refresh)
    labels = {cat.get("name"): cat.get("names") or [] for cat in data.get("categories", [])}
    rows = []
    for item in data.get("teams", []):
        t = item.get("team") or {}
        row = {"season": yr, "team_id": _int(t.get("id")),
               "team": t.get("displayName"), "abbreviation": t.get("abbreviation"),
               "rank_display": t.get("rankDisplayValue")}
        for cat in item.get("categories", []):
            names = labels.get(cat.get("name")) or []
            for name, value in zip(names, cat.get("values") or []):
                row[f"{cat.get('name')}_{name}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def futures(league: str, season: int | None = None,
            refresh: bool = False) -> pd.DataFrame:
    """Season futures markets (title, conference, awards) from the core API.

    One request. Rows: future_id, market, provider, participant_type
    (team/athlete), participant_id, value (American odds as text). ESPN returns
    the participants as $refs, so only the ids come back — join to
    teams.parquet / rosters.parquet for names.
    """
    c = _client()
    yr = season or current_season()
    data = c.get_json(CORE.format(sport=SPORT[league]) + f"/seasons/{yr}/futures",
                      {"limit": 100}, cache_key=f"{league}_futures_{yr}", refresh=refresh)
    rows = []
    for item in data.get("items", []):
        for fut in item.get("futures") or []:
            prov = (fut.get("provider") or {}).get("name")
            for book in fut.get("books") or []:
                kind = "team" if "team" in book else ("athlete" if "athlete" in book else "?")
                rows.append({
                    "season": yr,
                    "future_id": _int(item.get("id")),
                    "market": item.get("name"),
                    "provider": prov,
                    "participant_type": kind,
                    "participant_id": _ref_id((book.get(kind) or {}).get("$ref")),
                    "value": book.get("value"),
                })
    return pd.DataFrame(rows)


def event_odds(league: str, event_id: int, refresh: bool = False) -> pd.DataFrame:
    """Per-event odds from the core API (the endpoint hoops.odds hits at build
    time). One request per event; returns one row per provider/market.
    """
    c = _client()
    eid = int(event_id)
    url = (CORE.format(sport=SPORT[league])
           + f"/events/{eid}/competitions/{eid}/odds")
    data = c.get_json(url, cache_key=f"{league}_odds_{eid}", refresh=refresh)
    rows = []
    for i in data.get("items", []):
        home, away = i.get("homeTeamOdds") or {}, i.get("awayTeamOdds") or {}
        rows.append({
            "event_id": eid,
            "provider": (i.get("provider") or {}).get("name"),
            "details": i.get("details"),
            "spread": i.get("spread"),
            "over_under": i.get("overUnder"),
            "home_ml": home.get("moneyLine"),
            "away_ml": away.get("moneyLine"),
            "home_favorite": home.get("favorite"),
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


# ------------------------------------------------------------- parquet I/O

def _write(league: str, name: str, df: pd.DataFrame) -> Path | None:
    """Write df to data/<league>/raw/espn_api/<name>.parquet (skip if empty)."""
    if df is None or df.empty:
        print(f"[write] {name}: empty, nothing written")
        return None
    path = out_dir(league) / f"{name}.parquet"
    df.to_parquet(path, index=False)
    print(f"[write] {path.relative_to(ROOT)}: {len(df)} rows x {len(df.columns)} cols")
    return path


def _merge_parquet(path: Path, df: pd.DataFrame, key: str | list[str]) -> Path:
    """Upsert df into an existing parquet on `key` (new rows win).

    Keeps a narrow refresh (one season, one week) from wiping the rest of the
    file — the cost of a full overwrite would be re-crawling every season.
    """
    keys = [key] if isinstance(key, str) else list(key)
    if path.exists():
        try:
            old = pd.read_parquet(path)
            df = _concat([old, df])
            df = df.drop_duplicates(subset=keys, keep="last", ignore_index=True)
        except Exception as e:  # noqa: BLE001 - a corrupt file shouldn't lose the pull
            print(f"[warn] merge {path.name}: {e}; overwriting")
    sort = ["date_key"] if "date_key" in df.columns else keys
    df = df.sort_values(sort, ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    print(f"[write] {path.relative_to(ROOT)}: {len(df)} rows (merged)")
    return path


def refresh_meta(league: str, venues: bool = True, season: int | None = None,
                 refresh: bool = False) -> dict[str, int]:
    """teams.parquet + conferences.parquet (+ venue/conference columns)."""
    t = teams(league, refresh=refresh, conferences_=True, venues=venues, season=season)
    cf = conferences(league, season, refresh=refresh)
    _write(league, "teams", t)
    _write(league, "conferences", cf)
    return {"teams": len(t), "conferences": len(cf)}


def refresh_rosters(league: str, team_ids: list[int] | None = None,
                    refresh: bool = False) -> int:
    """rosters.parquet for the current season (one request per team).

    Upserts on (season, team_id, athlete_id), so pulling a subset with
    --teams does not drop the rest of the league from the file.
    """
    df = rosters(league, team_ids, refresh=refresh)
    if not df.empty:
        df["season"] = current_season()
        names = teams(league)[["team_id", "display_name", "abbreviation"]]
        df = df.merge(names.rename(columns={"display_name": "team",
                                            "abbreviation": "team_abbrev"}),
                      on="team_id", how="left")
        _merge_parquet(out_dir(league) / "rosters.parquet", df,
                       ["season", "team_id", "athlete_id"])
    return len(df)


RANK_KEY = ["season", "season_type", "week", "poll_id", "team_id", "status"]


def refresh_rankings(league: str, first: int = 2002, last: int | None = None,
                     refresh: bool = False) -> int:
    """rankings.parquet: every weekly poll for [first, last] (default to now).

    Upserts, so `--from 2027` during the season updates this season's weeks and
    leaves 2002-2026 alone instead of rewriting the file with one season.
    """
    last = last or current_season()
    df = rankings_history(league, range(first, last + 1), refresh=refresh)
    if not df.empty:
        _merge_parquet(out_dir(league) / "rankings.parquet", df, RANK_KEY)
    return len(df)


def refresh_standings(league: str, first: int = 2003, last: int | None = None,
                      refresh: bool = False) -> dict[int, int]:
    """standings_<season>.parquet for each season in [first, last]."""
    last = last or current_season()
    counts: dict[int, int] = {}
    for yr in range(first, last + 1):
        try:
            df = standings(league, yr, refresh=refresh)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] standings {league}/{yr}: {e}")
            continue
        counts[yr] = len(df)
        _write(league, f"standings_{yr}", df)
    return counts


def refresh_events(league: str, start: str | None = None, end: str | None = None,
                   refresh_days: int = 3, refresh: bool = False) -> int:
    """events.parquet: season-to-date scoreboard crawl.

    The trailing `refresh_days` days are re-fetched even if cached, because
    scores and statuses on those dates are still moving.
    """
    rfrom = date.today() - timedelta(days=refresh_days) if refresh_days else None
    df = events(league, start=start, end=end, refresh=refresh, refresh_from=rfrom)
    if not df.empty:
        _merge_parquet(out_dir(league) / "events.parquet", df, "event_id")
    return len(df)


# ---------------------------------------------------------------- endpoint probe

def probe(league: str, refresh: bool = False) -> pd.DataFrame:
    """Hit one of every endpoint this module knows and report status/shape.

    Cheap documentation: ~10 requests, all cached. Used to fill the endpoint
    inventory in docs/reports/espn-api.md.
    """
    yr = current_season()
    sport = SPORT[league]
    checks = [  # (name, url pattern, probe fn)
        ("teams", f"{SITE.format(sport=sport)}/teams?groups=50&limit=500",
         lambda: f"{len(teams(league, refresh=refresh))} teams"),
        ("conferences", f"{SITE.format(sport=sport)}/scoreboard/conferences",
         lambda: f"{len(conferences(league, refresh=refresh))} groups"),
        ("groups", f"{SITE.format(sport=sport)}/groups?groups=50",
         lambda: "children truncated to 25 — use scoreboard/conferences instead"),
        ("team_meta", f"{CORE.format(sport=sport)}/seasons/{yr}/teams/<id>",
         lambda: str(team_meta(league, _probe_team(league), refresh=refresh)["venue"])),
        ("roster", f"{SITE.format(sport=sport)}/teams/<id>/roster",
         lambda: f"{len(roster(league, _probe_team(league), refresh=refresh))} athletes"),
        ("rankings", f"{SITE.format(sport=sport)}/rankings?seasons=<yr>&seasontypes=2&weeks=<w>",
         lambda: ", ".join(f"{k}={len(v)}" for k, v in
                           rankings(league, refresh=refresh).items())),
        ("rankings_core", f"{CORE.format(sport=sport)}/seasons/<yr>/types/2/weeks/<w>/rankings",
         lambda: f"week counts {ranking_weeks(league, yr, refresh=refresh)}"),
        ("standings", f"{SITE_V2.format(sport=sport)}/standings?level=3&season=<yr>",
         lambda: f"{len(standings(league, yr, refresh=refresh))} teams"),
        ("scoreboard", f"{SITE.format(sport=sport)}/scoreboard?dates=YYYYMMDD&groups=50",
         lambda: f"{len(scoreboard(league, _probe_date(league), refresh=refresh))} events"),
        ("summary", f"{SITE.format(sport=sport)}/summary?event=<id>",
         lambda: str(summary_frames(league, _probe_event(league), refresh=refresh)["info"])),
        ("event_odds", f"{CORE.format(sport=sport)}/events/<id>/competitions/<id>/odds",
         lambda: f"{len(event_odds(league, _probe_event(league), refresh=refresh))} providers"),
        ("bpi", f"{SITE_WEB.format(sport=sport)}/powerindex?season=<yr>",
         lambda: f"{len(bpi(league, yr, refresh=refresh))} teams"),
        ("futures", f"{CORE.format(sport=sport)}/seasons/<yr>/futures",
         lambda: f"{len(futures(league, yr, refresh=refresh))} rows"),
        ("injuries", f"{CORE.format(sport=sport)}/teams/<id>/injuries",
         lambda: f"{len(injuries(league, _probe_team(league), refresh=refresh))} items"),
    ]
    rows = []
    for name, url, fn in checks:
        try:
            rows.append({"endpoint": name, "url": url, "status": "ok", "note": fn()})
        except Exception as e:  # noqa: BLE001 - the point is to record failures
            rows.append({"endpoint": name, "url": url, "status": "FAIL",
                         "note": f"{type(e).__name__}: {e}"})
        print(f"  {rows[-1]['status']:4} {name:14} {rows[-1]['note'][:110]}")
    return pd.DataFrame(rows)


def _probe_team(league: str) -> int:
    return int(teams(league)["team_id"].iloc[0])


def _probe_date(league: str) -> str:
    """The most recent game day on the calendar (yesterday-ish)."""
    cal = [d for d in calendar(league) if d <= _date_key(date.today())]
    return cal[-1] if cal else _date_key(date.today())


def _probe_event(league: str) -> int:
    df = scoreboard(league, _probe_date(league))
    done = df[df["completed"]] if "completed" in df else df
    src = done if len(done) else df
    return int(src["event_id"].iloc[0])


# ---------------------------------------------------------------------- CLI

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--league", choices=list(SPORT), default="wbb")
    ap.add_argument("--refresh", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("smoke", help="teams + one roster + rankings + standings")
    p = sub.add_parser("rosters", help="pull every D1 roster (one request/team)")
    p.add_argument("--teams", type=int, nargs="*", help="limit to these team ids")
    p.add_argument("--parquet", action="store_true", help="write rosters.parquet")

    p = sub.add_parser("meta", help="teams.parquet + conferences.parquet")
    p.add_argument("--no-venues", dest="venues", action="store_false",
                   help="skip venue columns (saves one core-API request per team; "
                        "cached teams cost nothing, so the default is to include them)")
    p.add_argument("--season", type=int)

    p = sub.add_parser("rankings", help="poll history -> rankings.parquet")
    p.add_argument("--from", dest="first", type=int, default=2002,
                   help="first season (2002 is the earliest ESPN serves)")
    p.add_argument("--to", dest="last", type=int)

    p = sub.add_parser("standings", help="standings_<season>.parquet per season")
    p.add_argument("--from", dest="first", type=int, default=2003)
    p.add_argument("--to", dest="last", type=int)

    p = sub.add_parser("events", help="season-to-date scoreboard -> events.parquet")
    p.add_argument("--start", help="YYYYMMDD (default: season opener)")
    p.add_argument("--end", help="YYYYMMDD (default: today)")
    p.add_argument("--refresh-days", type=int, default=3,
                   help="re-fetch the trailing N days even if cached")

    p = sub.add_parser("daily", help="trailing-N-days scoreboard + summaries (CI mode)")
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--summary-days", type=int,
                   help="summary window (default: same as --days)")
    p.add_argument("--no-summaries", action="store_true",
                   help="scoreboard only, skip summary JSON")

    p = sub.add_parser("bpi", help="BPI / SOR / tournament odds -> bpi.parquet")
    p.add_argument("--season", type=int)
    p = sub.add_parser("futures", help="season futures markets -> futures.parquet")
    p.add_argument("--season", type=int)
    sub.add_parser("probe", help="hit every known endpoint and report status")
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
        cf = conferences(a.league, refresh=a.refresh)
        print(f"conferences: {len(cf)} groups")
        sb = scoreboard(a.league, _probe_date(a.league), refresh=a.refresh)
        print(f"scoreboard({_probe_date(a.league)}): {len(sb)} events, "
              f"{int(sb['completed'].sum()) if len(sb) else 0} final")
    elif a.cmd == "rosters":
        if a.parquet:
            refresh_rosters(a.league, a.teams or None, refresh=a.refresh)
        else:
            df = rosters(a.league, a.teams or None, refresh=a.refresh)
            print(f"{len(df)} athletes, {df['team_id'].nunique()} teams")
    elif a.cmd == "meta":
        refresh_meta(a.league, venues=a.venues, season=a.season, refresh=a.refresh)
    elif a.cmd == "rankings":
        refresh_rankings(a.league, a.first, a.last, refresh=a.refresh)
    elif a.cmd == "standings":
        counts = refresh_standings(a.league, a.first, a.last, refresh=a.refresh)
        print("rows by season:", counts)
    elif a.cmd == "events":
        n = refresh_events(a.league, a.start, a.end, a.refresh_days, refresh=a.refresh)
        print(f"{n} events crawled")
    elif a.cmd == "daily":
        daily(a.league, days=a.days,
              summary_days=0 if a.no_summaries else a.summary_days)
    elif a.cmd == "bpi":
        _write(a.league, "bpi", bpi(a.league, a.season, refresh=a.refresh))
    elif a.cmd == "futures":
        _write(a.league, "futures", futures(a.league, a.season, refresh=a.refresh))
    elif a.cmd == "probe":
        df = probe(a.league, refresh=a.refresh)
        _write(a.league, "endpoint_probe", df)


if __name__ == "__main__":
    main()
