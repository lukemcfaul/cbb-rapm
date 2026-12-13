# ESPN public JSON APIs — men's basketball metadata + current-season feed

Owner: espn-api (data agent). Module: `src/hoops/scrape/espn.py` (extended, not
replaced — every function the wbb side already called still works the same way).
All traffic goes through `Client("espn")` from `hoops.scrape.base`: robots.txt
honored, 1.5 s/host throttle, every response body cached under
`data/raw/espn/<key>.json` with a `_manifest.jsonl` trail. Parquet lands in
`data/mbb/raw/espn_api/`. Season N = the (N−1)–N season, so 2027 is the
in-progress 2026-27 season.

Run date: **2026-12-11**. No endpoint needed a browser User-Agent, an API key,
or a cookie — the default polite client was enough for every one of them.

**Headline:** 23 endpoint patterns probed — 20 return data, 1 is partial, 2 are
404 (§1 and §6.4). 14 of them are wired into the module. Rankings history goes
back to **2002** (AP + Coaches, every week, 51,004 rows), standings to **2003**.
The current-season feed is live: 41 game days, 2,164 events, 321 game summaries
cached. ESPN's BPI/SOR table arrives 365 teams × 36 columns for a single
request.

## 1. Endpoint inventory

Hosts, with `{sport}` = `mens-college-basketball` (or `womens-college-basketball`
— every function takes `league="mbb"|"wbb"`):

- `SITE` = `https://site.api.espn.com/apis/site/v2/sports/basketball/{sport}`
- `SITE_V2` = `https://site.api.espn.com/apis/v2/sports/basketball/{sport}`
- `SITE_WEB` = `https://site.web.api.espn.com/apis/fitt/v3/sports/basketball/{sport}`
- `CORE` = `https://sports.core.api.espn.com/v2/sports/basketball/leagues/{sport}`

| # | What | URL pattern | Status | Cost | Function |
|---|---|---|---|---|---|
| 1 | D1 team directory | `SITE/teams?groups=50&limit=500` | **ok** — 365 teams | 1 req | `teams()` |
| 2 | Conference directory | `SITE/scoreboard/conferences` | **ok** — 33 groups (D1 + 32 conferences) with ids, short names, logos | 1 req | `conferences()` |
| 3 | Team → conference | `SITE_V2/standings?level=3&season=<yr>` (children carry group ids) | **ok** — all 365 teams in one request | 1 req | `conference_map()` |
| 4 | Team record + venue | `CORE/seasons/<yr>/teams/<team_id>` | **ok** — venue inline (id, name, city, state, indoor), conference `$ref`, guid, `alternateIds.sdr` | 1 req/team | `team_meta()` |
| 5 | Roster | `SITE/teams/<team_id>/roster` | **ok** — 13–20 athletes/team with height, weight, position, class, hometown, jersey | 1 req/team | `roster()` / `rosters()` |
| 6 | Polls, current | `SITE/rankings` | **ok** — AP Top 25 + Coaches Poll | 1 req | `rankings()` |
| 7 | Polls, history | `SITE/rankings?seasons=<yr>&seasontypes=<2|3>&weeks=<w>` | **ok back to 2002** (see §3) — names inline, so no team-ref resolution | 1 req/week | `rankings_history()` |
| 8 | Polls, history (core) | `CORE/seasons/<yr>/types/<t>/weeks/<w>/rankings` → `.../rankings/<poll_id>` | **ok, same coverage** but teams come back as `$ref`s (one extra request each), so the site endpoint is preferred | 2+ req/week | — (probed only) |
| 9 | Standings | `SITE_V2/standings?level=3&sort=winpercent&season=<yr>` | **ok back to 2003** — 286–365 teams/season | 1 req/season | `standings()` |
| 10 | Scoreboard by date | `SITE/scoreboard?dates=YYYYMMDD&groups=50&limit=500` | **ok** — up to ~130 events/day with status, scores, venue, AP rank, records, broadcast, tournament note; also ships the season's game-day **calendar** | 1 req/date | `scoreboard()` / `events()` |
| 11 | Game summary | `SITE/summary?event=<id>` | **ok** — `plays` (~500/game), `winprobability`, `boxscore`, `pickcenter` (lines), `againstTheSpread`, `leaders`, `standings`, `gameInfo` | 1 req/game | `summary()` |
| 12 | Event odds | `CORE/events/<id>/competitions/<id>/odds` | **ok, availability varies** (see §6) | 1 req/game | `event_odds()` |
| 13 | BPI / SOR / bracket odds | `SITE_WEB/powerindex?season=<yr>&limit=400` | **ok** — 365 teams × 36 columns in **one request** | 1 req | `bpi()` |
| 14 | Season futures | `CORE/seasons/<yr>/futures?limit=100` | **ok** — 13 markets, 406 rows (DraftKings) | 1 req | `futures()` |
| 15 | Injuries | `CORE/teams/<team_id>/injuries` | **ok but empty** for college ball (0 items on the teams probed) | 1 req/team | `injuries()` |
| 16 | Groups tree | `SITE/groups?groups=50` | **partial — don't use**: returns only 25 of 32 conference children and no group ids | 1 req | — |
| 17 | Groups tree (core) | `CORE/groups` | **404** — the core API only exposes groups under a season: `CORE/seasons/<yr>/types/2/groups` (which returns `$ref`s to groups 50/51 only) | — | — |

Two gotchas worth writing down:

- **`?groups=` is ignored by `SITE/teams`.** `…/teams?groups=2&limit=500` returns
  all 365 D1 teams, not the 18 ACC teams. Conference membership therefore comes
  from the standings tree (`conference_map()`, 1 request) or the core API
  (`team_meta()`, 1 request/team) — never from the teams endpoint.
- **No venue on any site-API team endpoint.** `SITE/teams/<id>` has colors,
  links, record and `groups`, but no arena. Venue comes from
  `CORE/seasons/<yr>/teams/<id>` (one request per team, cached) — that is what
  `--venues` pays for. The scoreboard's `competitions[].venue` is the free
  alternative for home-court work once a team has played at home.

## 2. What landed

All files in `data/mbb/raw/espn_api/` (gitignored, everything re-fetchable):

| File | Rows | Cols | Size | What |
|---|---|---|---|---|
| `teams.parquet` | 365 | 23 | 78 KB | D1 teams + venue + conference |
| `conferences.parquet` | 33 | 8 | 7 KB | conference groups (D1 + 32) |
| `rosters.parquet` | 5,578 | 15 | 182 KB | 2027 rosters, 364 teams |
| `rankings.parquet` | 51,004 | 20 | 384 KB | every weekly poll, 2002–2027 |
| `standings_<2003..2027>.parquet` | 252–365 each | 21 | 27–32 KB | 25 files, one per season |
| `events.parquet` | 2,164 | 40 | 190 KB | 2027 season-to-date scoreboard |
| `bpi.parquet` | 365 | 36 | 68 KB | BPI / SOR / projections |
| `futures.parquet` | 406 | 7 | 7 KB | season futures markets |
| `endpoint_probe.parquet` | 14 | 4 | 4 KB | last `probe` run's status table |

Total ~1.9 MB of parquet across 33 files. The JSON cache behind it is
`data/raw/espn/` — 1,723 files / 556 MB, of which 322 files / 132 MB are game
summaries (~410 KB each); the rest is the metadata, poll and scoreboard calls.


### 2.1 `teams.parquet` — 365 × 23

The nine original columns (`team_id`, `display_name`, `short_name`,
`abbreviation`, `location`, `mascot`, `color`, `alt_color`, `logo`) plus
`logo_dark`, `slug`, `uid`, `is_active` from the site endpoint, `guid`,
`sdr_id`, `conference_id`, `venue_id`, `venue`, `venue_city`, `venue_state`,
`venue_indoor` from the core API, and `conference`, `conference_abbrev` from the
standings tree.

**Venue and conference are 365/365 non-null** — 365 distinct venues (no two D1
teams share a listed home arena this season), every team mapped to one of the 32
conference groups (Big Ten and ACC 18 each, SEC and Big 12 16 each, down to
America East 9).

### 2.2 `conferences.parquet` — 33 × 8

`group_id`, `name`, `short_name`, `parent_group_id`, `logo`, `uid`,
`abbreviation`, `team_count`. One row per group: 32 conferences (each with
`parent_group_id = 50`) plus Division I itself. `team_count` sums to exactly
365. `logo` is populated for 23 of 33 — ESPN has no conference mark on file for
CAA, Metro, MAC, NEC, Patriot, UAC, Horizon, Summit, American (or Division I
itself). `abbreviation` (ESPN's slug-ish form, `acc`, `big12`, `sec`) is present
for all 32 conferences.

### 2.3 `rosters.parquet` — 5,578 × 15

Season 2027, **364 of 365 teams** (Louisiana Ragin' Cajuns, team 309, returns
404 on `/roster` — ESPN simply has no roster document for them right now; the
crawl logs the warning and continues). 12–25 athletes per team, median 15.

| Field | Non-null |
|---|---|
| `position` | 5,578 / 5,578 |
| `jersey` | 5,576 |
| `height_in` + `display_height` | 5,574 |
| `hometown` | 5,571 |
| `class` (FR/SO/JR/SR) | 5,568 |
| `weight_lb` | 5,212 |
| `birthdate` | **48** — effectively absent for college players |

Class split: 1,640 SR / 1,396 FR / 1,281 JR / 1,251 SO. 1,052 athletes list a
country rather than a US state in `home_state_or_country` (international
players), which is exactly the field the prospect model wanted. Added columns
beyond the original roster shape: `season`, `team`, `team_abbrev` (merged from
`teams.parquet`).

## 3. Rankings history — what actually exists

### 3.1 Two endpoints, one answer

The core API exposes polls at
`CORE/seasons/<yr>/types/<t>/weeks/<w>/rankings` → a list of `$ref`s to
`.../rankings/<poll_id>`, and each poll's `ranks[].team` is itself a `$ref`
(one request per ranked team to get a name). The site endpoint
`SITE/rankings?seasons=<yr>&seasontypes=<t>&weeks=<w>` returns the *same* polls
with teams **inline** (id, nickname, abbreviation, logos) for one request, plus
a `weekCounts` block that says how many poll weeks the season has. So
`rankings_history()` uses the site endpoint and the core one is documented but
unused.

Poll ids seen: **1 = AP Top 25** (`type: "ap"`), **2 = Coaches Poll**
(`type: "usa"`), **4 = ESPN.com Power Rankings** (`type: "power"`, 16–36 teams,
present only in the older seasons).

### 3.2 Availability by season — probed, not assumed

Boundary probes with the core API (`.../seasons/<yr>/types/2/weeks/5/rankings`):

| Season probed | polls returned |
|---|---|
| 1990, 1995, 2000, 2001 | **0 — nothing before 2002** |
| 2002 | 2 (AP, Coaches) |
| 2003–2009 | 3 (AP, Coaches, ESPN Power) |
| 2010 | 2 (AP, Coaches) |
| 2011–2016 | 3 (AP, Coaches, ESPN Power) |
| 2017–2027 | 2 (AP, Coaches) |

So **weekly men's poll history starts at season 2002** (the 2001-02 season) and
is unbroken through the current week. Requests for weeks that were never
published (e.g. week 19 of the in-progress season) return an empty `rankings`
list rather than an error or a silent fallback to another week, which is what
makes the crawl self-limiting.

### 3.3 `rankings.parquet` — 51,004 rows × 20 columns, seasons 2002–2027

One row per team-per-poll-per-week, including the teams ESPN lists below the
cut: `status` is `ranked` (29,558 rows), `others` ("receiving votes", 17,775) or
`dropped_out` (3,671). Poll split: AP Top 25 23,019 rows, Coaches Poll 22,311,
ESPN.com Power Rankings 5,674. 268 distinct teams have ever appeared.

| Season | rows | poll weeks | polls | ranked rows | postseason-type rows |
|---|---|---|---|---|---|
| 2002 | 1,883 | 19 | 2 | 950 | 91 |
| 2003 | 2,129 | 19 | 3 | 1,222 | 95 |
| 2004 | 2,033 | 18 | 3 | 1,141 | 99 |
| 2005 | 1,789 | 17 | 3 | 1,060 | 0 |
| 2006 | 1,868 | 17 | 3 | 1,059 | 0 |
| 2007 | 2,042 | 19 | 3 | 1,150 | 45 |
| 2008 | 2,257 | 20 | 3 | 1,397 | 82 |
| 2009 | 2,247 | 19 | 3 | 1,473 | 79 |
| 2010 | 2,226 | 19 | 3 | 1,296 | 78 |
| 2011 | 2,163 | 18 | 3 | 1,429 | 46 |
| 2012 | 2,136 | 19 | 3 | 1,426 | 84 |
| 2013 | 2,371 | 20 | 3 | 1,631 | 71 |
| 2014 | 2,753 | 20 | 3 | 1,549 | 107 |
| 2015 | 2,943 | 19 | 3 | 1,496 | 116 |
| 2016 | 2,820 | 19 | 3 | 1,487 | 124 |
| 2017 | 1,616 | 19 | 2 | 953 | 78 |
| 2018 | 1,630 | 19 | 2 | 901 | 47 |
| 2019 | 1,688 | 20 | 2 | 980 | 0 |
| 2020 | 1,816 | 20 | 2 | 976 | 85 |
| 2021 | 1,524 | 17 | 2 | 825 | 0 |
| 2022 | 1,605 | 19 | 2 | 927 | 0 |
| 2023 | 1,721 | 19 | 2 | 951 | 0 |
| 2024 | 1,834 | 20 | 2 | 1,001 | 0 |
| 2025 | 1,801 | 20 | 2 | 1,000 | 0 |
| 2026 | 1,610 | 20 | 2 | 976 | 0 |
| **2027 (in progress)** | 499 | 6 | 2 | 302 | 0 |

Reading notes:

- **Every season 2002–2027 is present with 17–20 poll weeks** — week 1 is the
  preseason poll, and ~1,000 ranked rows/season ≈ 2 polls × ~20 weeks × 25
  teams. No season is missing and no season has a gap in the middle.
- The **postseason-type (`season_type=3`) column is the final poll**, which ESPN
  files under the postseason in some seasons and not others. 11 of 26 seasons
  have it; where it is 0 the last regular-season week is the final poll. Both
  types are in the same file, so filter on `season_type` if you only want
  regular-season weeks.
- **`poll_date` is only populated for 17,281 of 51,004 rows** (the newer
  seasons); use `(season, season_type, week)` as the time key, not the date.
- `points`, `record` and `previous` are populated for every row;
  `first_place_votes` for 45,330 (the Power Rankings carry no votes).
- ESPN's Power Rankings (poll 4) exist only for 2003–2016 and are 16–36 teams
  deep rather than 25 — they are an ESPN product, not a vote, so most analysis
  should filter `poll_type in ("ap", "usa")`.

Cost: ~550 requests for the full 2002–2027 crawl (21 per season), all cached;
the re-run cost in season is 1 request for the week count plus 1 per poll week
that has changed.

## 4. Standings history

`SITE_V2/standings?level=3&sort=winpercent&season=<yr>` answers for every season
tried from 2003 on (and is the same endpoint the module already used for the
current season). One request per season; one file per season at
`data/mbb/raw/espn_api/standings_<season>.parquet`, 21 columns each.

Teams (and conference groups) per season — this is the real "what exists"
signal, since ESPN's older trees omit the teams it had no standings data for:

| Season | teams | confs | | Season | teams | confs | | Season | teams | confs |
|---|---|---|---|---|---|---|---|---|---|---|
| 2003 | 252 | 26 | | 2012 | 296 | 29 | | 2021 | 302 | 27 |
| 2004 | 266 | 27 | | 2013 | 288 | 28 | | 2022 | 320 | 29 |
| 2005 | 270 | 27 | | 2014 | 315 | 30 | | 2023 | 363 | 33 |
| 2006 | 288 | 28 | | 2015 | 327 | 31 | | 2024 | 362 | 33 |
| 2007 | 276 | 27 | | 2016 | 327 | 30 | | 2025 | 364 | 31 |
| 2008 | 281 | 27 | | 2017 | 327 | 30 | | 2026 | 365 | 31 |
| 2009 | 287 | 27 | | 2018 | 339 | 31 | | 2027 | 365 | 32 |
| 2010 | 286 | 28 | | 2019 | 341 | 31 | | | | |
| 2011 | 286 | 28 | | 2020 | 341 | 31 | | | | |

Coverage is effectively complete from 2023 on (362–365 of ~365 D1 teams), ~90%
across 2014–2022 and ~70–80% across 2003–2013, where whole low-major
conferences are missing (26 groups in 2003 vs 32 today — part realignment, part
absent data). The 2021 dip (302 teams, 27 conferences) is the COVID season.

Columns kept: the nine the previous version returned (`conference`, `team_id`,
`team`, `wins`, `losses`, `conf_wins`, `conf_losses`, `win_pct`, `streak`) plus
`season`, `conference_id`, `conference_name`, `games_behind`, `playoff_seed`,
`points_for`, `points_against`, `point_diff`, `overall_record`, `home_record`,
`road_record`, `streak_display`. Existing callers are unaffected — only new
columns were appended.

## 5. Current-season feed (the "gap since the last bulk release" machinery)

### 5.1 The calendar trick

Every scoreboard response carries `leagues[0].calendar` — the whitelist of dates
that actually have games this season (plus `calendarStartDate` /
`calendarEndDate`, 2026-07-13 → 2027-04-07 for 2027). `calendar()` returns it,
and `events()` only requests dates on that list, so a season-to-date crawl costs
one request per **game day** (41 so far, ~130 for a full season) instead of one
per calendar day, and never wastes a request on an off day.

### 5.2 `events.parquet` — season 2027 to date

Crawled 2026-11-01 → 2026-12-11, 41 game days, **2,164 events × 40 columns**,
`groups=50` (D1) only. Median 54 events/day, max 182 (opening day).

| Status | events |
|---|---|
| `STATUS_FINAL` | 2,152 |
| `STATUS_IN_PROGRESS` | 7 (games tipping as the crawl ran) |
| `STATUS_POSTPONED` | 3 |
| `STATUS_CANCELED` | 2 |

Other coverage in the file: 2,150 events flagged `playByPlayAvailable`, 2,024
with a non-zero attendance, 428 distinct venues, 2,084 with a broadcast string,
354 with an event note (`Jimmy V Classic`, `Maui Invitational`, …), 92 with a
`tournamentId`, 298 neutral-site, 100 conference games (league play has barely
started), 365 distinct home teams and 664 distinct away teams. That gap matters:
**428 of the 2,164 events have a non-D1 side** (the guarantee games D1 teams buy
at home), so those opponents appear as `away_team_id` values that are not in
`teams.parquet` — filter on membership if you need D1-vs-D1 only.

Columns: `event_id`, `date_key`, `date`, `season`, `season_type`, `name`,
`short_name`, `status_state`, `status_name`, `completed`, `status_detail`,
`period`, `clock`, `neutral_site`, `conference_game`, `pbp_available`,
`attendance`, `tournament_id`, `note`, `broadcast`, `venue_id`, `venue`,
`venue_city`, `venue_state`, and per side (`home_`/`away_`) `team_id`, `team`,
`abbrev`, `conference_id`, `score`, `winner`, `rank`, `record`.

Two normalizations worth knowing: ESPN writes `99` for an unranked team's
`curatedRank` (stored as null here) and `0–0` scores for unplayed games (also
nulled, so a scheduled game's score is `NaN`, not `0`).

### 5.3 Summaries for the recent window

`summary?event=<id>` is the per-game payload the bulk parquet releases lag on.
For a December 2026 game it returned 504 plays, 503 win-probability points, a
full `boxscore` (team + player), `pickcenter` (DraftKings spread/total/moneylines),
`againstTheSpread`, `leaders`, `gameInfo` (venue, attendance, officials) and
`standings`. Raw JSON is cached verbatim at
`data/raw/espn/mbb_summary_<event_id>.json` — the parsing into pbp/box tables
stays with `hoops.fetch`; this agent's job is only to make sure the days since
the last nightly release are on disk.

`daily --days N` is the CI entry point: re-fetch the trailing N days of
scoreboard (statuses and scores still move), upsert `events.parquet` on
`event_id`, then cache the summary of every **completed** game in the window.

Verified run (`daily --days 7`, 2026-12-11):

```
[daily] mbb: 7 game days, 328 events, 321 completed, 321 summaries cached
[write] data/mbb/raw/espn_api/events.parquet: 2164 rows (merged)
```

7 scoreboard requests (re-fetched) + 321 summary requests ≈ 9 minutes cold,
132 MB of JSON. A second run the same day re-fetches only the 7 scoreboards. The
merge is an upsert on `event_id`, so the 2,164-row season file absorbed the 328
trailing-week rows without duplicating anything, and the in-progress games it
re-read moved from `STATUS_IN_PROGRESS` to `STATUS_FINAL` in place.

## 6. Probed extras

### 6.1 BPI — `SITE_WEB/powerindex?season=<yr>&limit=400` (one request)

The single best-value endpoint found in this wave: **365 teams × 36 columns for
one request**, no key, no browser UA. `bpi.parquet`. ESPN groups the stats into
three categories, which the parser prefixes onto the column names:

| Category | Columns | Populated 2026-12-11 |
|---|---|---|
| `bpi_` | `bpi`, `bpirank`, `bpisevendaychangerank`, `bpioffense`, `bpidefense`, `chancewinconfortie`, `sosremrank`, `wins`, `losses`, `projtotalwins`, `projtotallosses`, `confwins`, `conflosses`, `projconfwins`, `projconflosses` | 365/365 |
| `resume_` | `sorrank`, `top50bpiwins`, `top50bpilosses`, `sospastrank`, `sosoutofconfpastrank` | 365/365 |
| `resume_` | `projectedtournamentseed`, `projectedtournamentorder` | **0/365 — empty in December** |
| `tournament_` | `projectedtournamentseed`, `projectedtournamentseedactual`, `tournamentregion`, `chancencaachampion`, `chancechampgame`, `chancefinal4`, `chanceelite8`, `chancesweet16`, `chanceroundof32` | **0/365 — empty in December** |

So BPI ratings, offense/defense splits, projected total and conference wins,
chance to win the conference, SOR rank and remaining/past SOS are live now;
ESPN's bracket projections (seed, region, title odds) only switch on later in
the season. Worth re-probing in February before relying on them.

Top of the current table: Illinois (BPI 27.24, off 17.38, def 9.86, 95.7% to win
the Big Ten, 29.3 projected wins), Houston (23.51, SOR 1), Duke (23.26).

### 6.2 Game odds per event — `CORE/events/<id>/competitions/<id>/odds`

Same endpoint `hoops.odds` already uses at site-build time (untouched here).
Availability is **not** uniform — see the sample survey below. ESPN also ships
the line inside `summary?event=<id>` under `pickcenter` (with moneylines and
over/under odds), which is the better source when you are pulling the summary
anyway.

Sampled 11 events across statuses on 2026-12-09/11:

| Event status | with odds | sampled |
|---|---|---|
| completed (`post`) | 7 | 8 |
| in progress (`in`) | 3 | 3 |

Every hit returns the same two providers — `Draft Kings` and
`Draft Kings - Live Odds` — with `spread`, `overUnder`, both moneylines and a
`favorite` flag, and the line survives after the game is final (so it is
back-fillable). The one miss is instructive: `Bethesda Flames at Sacramento
State` — a **non-D1 opponent**, which no book priced. 428 of the 2,164 crawled
events have a non-D1 side, so expect ~20% of scoreboard events to have no odds
for that reason alone. (The earlier `probe` run also hit a 0-provider game,
`Brescia Bearcats at Evansville` — same cause.)

### 6.3 Season futures — `CORE/seasons/<yr>/futures?limit=100` (one request)

13 markets, 406 rows, provider DraftKings only. `futures.parquet`:

| Market | Participants |
|---|---|
| `NCAA(B) - Winner` | 103 teams |
| `NCAA(B) - To Make The Final 4` | 103 teams |
| `NCAA(M) - Wooden Award` | 73 athletes |
| 10 × `<conference> - Winner (reg. season)` | 10–18 teams each (ACC, SEC, Big 12, Big East, AAC, MWC, MVC, CUSA, WCC, Big West) |

Participants come back as `$ref` URLs, so the parquet carries
`participant_type` + `participant_id` (ESPN team / athlete id) and `value` as
American odds text (`+850`). Join to `teams.parquet` / `rosters.parquet` for
names. Only 10 of 32 conferences have a futures market, and there are no
player-prop or game-prop futures here.

### 6.4 Other endpoints probed (verified, deliberately not bulk-pulled)

| URL | Result | Verdict |
|---|---|---|
| `SITE/teams/<id>/schedule?season=<yr>` | ok — 32 events for Duke 2027 with competitors, venue, status, `week`, `seasonType`, plus the team's `recordSummary` and `standingSummary` ("1st in ACC") | A per-team alternative to the scoreboard crawl; 365 req/season vs ~130, so only worth it for a single team's full card |
| `CORE/seasons/<yr>/teams/<id>/coaches` | ok — `$ref`s only (1 coach), name needs `CORE/seasons/<yr>/coaches/<id>` | 2 req/team for a coach name; cheap enough if a coach dimension is ever wanted |
| `CORE/seasons/<yr>/athletes/<id>` | ok — name, height/weight (numeric + display), jersey, position, hand, `birthPlace`, headshot, `alternateIds.sdr`; **no class year** | Per-athlete bio; the roster endpoint already gives these for 1 req/team |
| `SITE_WEB.../common/v3/sports/basketball/{sport}/athletes/<id>` | ok — athlete overview with `displayExperience` (class), `statsSummary`, `status`, and the team object inline (venue + conference group) | The only place class year appears per athlete outside the roster endpoint |
| `SITE/news?limit=<n>` | ok — recaps/articles with headline, byline, links | Not useful for modeling |
| `CORE/seasons/<yr>/draft` | **404** | No draft resource under the college leagues |
| `CORE/groups` | **404** | Groups only exist under a season (and then only as `$ref`s to 50/51) |

### 6.5 Injuries — `CORE/teams/<id>/injuries`

Still returns `items: []` for every men's team probed (as the docstring already
warned for wbb). ESPN does not publish college basketball availability through
this endpoint; treat the pre-existing `injuries()` as dead weight for mbb.

## 7. Commands

Everything runs as a module from `src/` and is idempotent: a re-run re-reads the
JSON cache and issues zero requests unless you pass `--refresh` (or the command
deliberately re-fetches, as `daily` and the trailing days of `events` do).

```bash
cd src

# --- one-time / occasional metadata -------------------------------------
python3 -m hoops.scrape.espn --league mbb meta               # teams + conferences, with venues (~365 req, ~9 min cold)
python3 -m hoops.scrape.espn --league mbb meta --no-venues   # 2 req, but teams.parquet loses the venue columns
python3 -m hoops.scrape.espn --league mbb rosters --parquet  # rosters.parquet (~365 req, ~9 min cold)

# --- history (cold: ~575 req total; re-runs are free) -------------------
python3 -m hoops.scrape.espn --league mbb rankings --from 2002   # rankings.parquet
python3 -m hoops.scrape.espn --league mbb standings --from 2003  # standings_<season>.parquet

# --- current season ----------------------------------------------------
python3 -m hoops.scrape.espn --league mbb events                 # season to date -> events.parquet
python3 -m hoops.scrape.espn --league mbb daily --days 7          # CI mode: trailing 7 days + summaries
python3 -m hoops.scrape.espn --league mbb daily --days 2 --no-summaries  # scoreboard only, ~5 req

# --- extras / diagnostics ----------------------------------------------
python3 -m hoops.scrape.espn --league mbb bpi        # bpi.parquet (1 req)
python3 -m hoops.scrape.espn --league mbb futures    # futures.parquet (1 req)
python3 -m hoops.scrape.espn --league mbb probe      # endpoint_probe.parquet + console table
python3 -m hoops.scrape.espn --league mbb smoke      # teams/roster/polls/standings/conf/scoreboard
```

`rankings.parquet`, `rosters.parquet` and `events.parquet` are **upserted**, not
overwritten — a narrow refresh (`rankings --from 2027`, `rosters --teams 150`)
updates its own rows and leaves the rest of the file intact. `teams`,
`conferences`, `bpi`, `futures` and `standings_<season>` are full snapshots and
are rewritten whole, so `meta --no-venues` really does drop the venue columns
until the next full `meta`.

Refresh policy per artifact:

| Artifact | When to refresh | Command |
|---|---|---|
| `teams`, `conferences` | preseason, or when a team changes conference | `meta --refresh` |
| `rosters` | weekly in season (transfers, walk-ons) | `rosters --parquet --refresh` |
| `rankings` | Mondays (polls drop Monday); the in-progress season's week count and latest week are always re-fetched, older weeks come from cache | `rankings --from 2027` |
| `standings_2027` | daily | `standings --from 2027 --refresh` |
| `events` | daily; the trailing 3 days are re-fetched automatically | `events` |
| summaries (raw JSON) | daily, same window | `daily --days 7` |
| `bpi` | daily (ESPN recomputes nightly) | `bpi --refresh` |

For CI, `daily --days 7` is the one command to schedule: it re-fetches the
trailing week of scoreboards (so late finals and postponements land), upserts
`events.parquet` on `event_id`, and caches the summary JSON of every completed
game in that window. A second run the same day costs only the scoreboard
requests — summaries already on disk are skipped.

Wiring it into `.github/workflows/site.yml` (not done here — that file is
outside this agent's scope): the runner starts with an empty
`data/raw/espn/` cache, so cost is what you ask for. A trailing week is ~7
scoreboard requests plus ~350 summaries ≈ 9 minutes at the 1.5 s throttle,
which fits the existing 60-minute job but is wasteful every run. Two sane
options:

```yaml
# cheap: just the event feed (scores/status for the gap since the last release)
- run: cd src && python3 -m hoops.scrape.espn --league mbb daily --days 7 --no-summaries

# full: persist the JSON cache between runs so summaries are fetched once
- uses: actions/cache@v4
  with:
    path: data/raw/espn
    key: espn-cache-${{ github.run_id }}
    restore-keys: espn-cache-
- run: cd src && python3 -m hoops.scrape.espn --league mbb daily --days 7
```

## 8. Compatibility notes for other callers

`src/hoops/scrape/espn.py` was extended in place; nothing was renamed or removed.

- `teams()`, `roster()`, `rosters()`, `rankings()`, `standings()`, `injuries()`
  keep their original signatures and column names. New parameters are keyword
  arguments with defaults that reproduce the old behavior, except
  `teams(..., venues=True)` which adds columns — positional callers are
  unaffected, and `teams()` with no kwargs makes exactly one request as before.
- `standings()` and `teams()` gained columns only (appended at the end);
  `rankings()` now also reads `record.summary` when ESPN omits `recordSummary`,
  which fills in the older seasons where the field was previously null.
- The cache keys of the pre-existing calls are unchanged, so the wbb files
  already in `data/raw/espn/` are still hits (verified: `--league wbb smoke`
  runs clean and answers identically, plus the two new calls it now makes).
- Everything new is league-parameterized (`league="mbb"|"wbb"`); only the parquet
  pulls in this report were run for mbb. The same commands with `--league wbb`
  would populate `data/wbb/raw/espn_api/`.
- Not touched: `hoops.fetch`, `hoops.odds`, `hoops.scrape.base`, the other
  scrape modules, and `.github/workflows/site.yml`.
