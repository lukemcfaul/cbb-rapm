# Recruiting, transfer portal & NBA draft — access and coverage

Harvested 2026-12-11 · module `src/hoops/scrape/recruiting.py` · output `data/mbb/raw/recruiting/`

**Headline:** 247Sports is **hard-blocked** at the edge and cannot be scraped
live, but the **Wayback Machine carries every page we need for every class
year 2010–2027** — and for settled classes an archived capture *is* the final
ranking, so this is not a degraded fallback. The must-have composite **team**
rankings, composite **player** rankings, **transfer portal** entries and
**NBA draft** history are all captured.

**The bigger find:** **On3 is not blocked** — it serves plain `requests` and
ships its whole ranking as JSON. That gives **~300 players and ~230 teams per
class instead of 50 each**, covers **2010 (the one class 247 retired)**, and
for 82% of players hands over **that player's ESPN / 247 / Rivals ids** — a
ready-made crosswalk for Wave 3. On3, not 247, is the right primary source
here; the 247 data stays as an independent second opinion. See §2a.

## Coverage

| dataset | file | classes / years | rows |
|---|---|---|---|
| Composite TEAM rankings (247) | `team_rankings_<class>.parquet` | **2011–2027** (17) | **822** |
| Composite PLAYER rankings (247) | `player_rankings_<class>.parquet` | **2010–2027** (18) | **900** |
| **Industry PLAYER rankings (On3)** | `on3_player_rankings_<class>.parquet` | **2010–2027** (18) | **5,114** |
| **Industry TEAM rankings (On3)** | `on3_team_rankings_<class>.parquet` | **2010–2027** (18) | **4,162** |
| Transfer portal (247) | `portal_<year>.parquet` | **2019–2026** (8) | **692** |
| NBA draft (Wikipedia) | `nba_draft.parquet` | **2010–2026** (17) | **1,013** picks |

Per class year:

| class | teams (247) | **teams (On3)** | players (247) | **players (On3)** | portal |
|---|---|---|---|---|---|
| 2010 | — *(retired, §6)* | **286** | 50 | 184 | — |
| 2011 | 50 | 303 | 50 | 247 | — |
| 2012 | 50 | 164 | 50 | 217 | — |
| 2013 | 50 | 290 | 50 | 323 | — |
| 2014 | 50 | 265 | 50 | 305 | — |
| 2015 | 50 | 241 | 50 | 304 | — |
| 2016 | 50 | 245 | 50 | 263 | — |
| 2017 | 50 | 254 | 50 | 275 | — |
| 2018 | 50 | 242 | 50 | 263 | — |
| 2019 | 50 | 231 | 50 | 267 | 22 (0 ranked) |
| 2020 | 50 | 214 | 50 | 269 | 25 (0 ranked) |
| 2021 | 50 | 208 | 50 | 138 | 32 (0 ranked) |
| 2022 | 50 | 241 | 50 | 314 | 76 (50 ranked) |
| 2023 | 50 | 207 | 50 | 326 | 78 (50 ranked) |
| 2024 | 50 | 191 | 50 | 306 | 72 (50 ranked) |
| 2025 | 50 | 214 | 50 | 340 | 74 (50 ranked) |
| 2026 | 50 | 199 | 50 | **405** | **313 (247 ranked)** |
| 2027 | 22 *(forming)* | 167 | 50 | 368 | — *(window not open)* |

Cost: **415 Wayback fetches** (405×200, 4×429, 4×000, 1×503, 1×403), ~134 On3
fetches and 17 Wikipedia fetches, all cached. A re-run is free.

**Use the On3 columns as the primary feed, both for players and teams.** They
are ~5× deeper than what Wayback can recover from 247 (5,114 vs 900 players;
4,162 vs 822 teams), they are live — so the 2027 class refreshes without
waiting for anyone to archive a capture — and the player file carries the ID
crosswalk. On3 team rankings also cover **2010, the one class 247 has
retired**, so with On3 the team-level prior has no gap at all.

Keep the 247 files as a second opinion: they are a genuinely independent
service (247's 2010 #1 recruit is Harrison Barnes, On3's industry consensus
says Jared Sullinger), and 247's player `rating` is the familiar 0–1
composite.

The 2021 On3 class is genuinely thin (138 vs ~300) — that is On3's own
coverage of the COVID class, not a harvest failure: its payload reports
`count: 138, pageCount: 3`, and all 3 pages were read.

### Spot-check: the data is right

Every class's #1 recruit matches the historical record — Harrison Barnes
(2010), Anthony Davis (2011), Andrew Wiggins (2013), Jahlil Okafor (2014),
Ben Simmons (2015), Josh Jackson (2016), Marvin Bagley (2017), RJ Barrett
(2018), James Wiseman (2019), Cade Cunningham (2020), Chet Holmgren (2021),
Nick Smith (2022), Isaiah Collier (2023), Cooper Flagg (2024), AJ Dybantsa
(2025), Tyran Stokes (2026). Team #1s are Kentucky/Duke in the expected
years with Memphis #1 for 2021 (the Penny Hardaway class), and the portal's
top-ranked movers are Emoni Bates (Memphis→Eastern Michigan, 2022) and
Hunter Dickinson (Michigan→Kansas, 2023).

---

## 1. Source status

| Target | Source | Status | Route |
|---|---|---|---|
| Composite TEAM rankings | 247sports.com | **blocked live** → captured | **via Wayback** |
| Composite PLAYER rankings | 247sports.com | **blocked live** → captured | **via Wayback** |
| Transfer portal | 247sports.com | **blocked live** → captured | **via Wayback** |
| **Industry PLAYER rankings + ID crosswalk** | **on3.com** | **worked** | **direct `requests`** |
| **Industry TEAM rankings** | **on3.com** | **worked** | **direct `requests`** |
| NBA draft history | en.wikipedia.org | **worked** | direct `requests` |
| Player bios | realgm.com | not attempted | see §7 |

Only two gaps remain, both verified as real rather than scraper failures:
**247 team rankings for 2010** (247 retired the page; On3 covers the class
with 286 teams) and **portal 2027** (the window has not opened).

> **Correction worth reading.** An early probe concluded On3 was blocked
> (flat HTTP 403) — that was **wrong**, and it was wrong in an instructive
> way. On3 403s `curl` but answers a `requests` session with a Chrome UA
> with a full 783 KB page. That is the *exact opposite* of the
> stats.ncaa.org case, where `requests` is hard-blocked and only `curl` gets
> through. **Test both transports before calling a host blocked.** On3 turns
> out to be the single best source here for player-level data (§2a).

### 247Sports: a JavaScript challenge, not a fingerprint block

Every 247Sports path — rankings, portal, even `/robots.txt` — answers
**HTTP 200 with a ~3 KB Fastly "Client Challenge" shell**:

```html
<title>Client Challenge</title>
<meta http-equiv="Content-Security-Policy" content="... script-src 'self' 'sha256-a9bHdQ...'">
<link href="/_fs-ch-1T1wmsGaOgGaSxcX/assets/styles.css" rel="stylesheet" />
<noscript>JavaScript is disabled in your browser. Please enable JavaScript to proceed.</noscript>
```

This is **not** the TLS/HTTP2 fingerprint block that `hoops.scrape.ncaa`
defeats, and the `curl`-subprocess pattern does **not** help here:

| Transport | Headers | Result |
|---|---|---|
| `requests` 2.32 | honest `FloorTime/1.0` UA | 200 + challenge shell |
| `requests` 2.32 | Chrome UA | 200 + challenge shell |
| `curl` 8.7.1 (SecureTransport, HTTP/2) | full Chrome header set | 200 + challenge shell |

A perfect Chrome header set gets the same shell, so the gate is purely
"execute this script bundle". Unlike the Akamai interstitial on stats.ncaa.org
— whose proof-of-work is `i + int("a"+"b")`, replayable in four lines — the
Fastly bundle is a compiled blob behind a CSP `sha256` pin, and answering it
would mean running a JS engine. **Not worth it: Wayback already has the data.**

### Why Wayback is the right answer here, not a consolation prize

247Sports' per-class ranking pages are server-rendered Razor markup and
**immutable once a class signs**. The composite for the class of 2014 has not
changed since 2014. So the newest HTTP-200 capture of
`/season/2014-basketball/compositeteamrankings/` is the final 2014 ranking,
byte for byte, with no JS needed. Captures are plentiful (31–141 per class).

Two Wayback quirks `WaybackClient` handles, both of which silently return
empty bodies if ignored:

1. **`id_` returns the original response bytes**, so a capture stored
   gzip-encoded comes back gzipped. The client sniffs the `1f 8b` magic and
   inflates. (Without this you get 58 KB of binary and zero parsed rows.)
2. **The replay URL must use the capture's own `original` spelling.**
   247Sports changed its path casing over the years — the same page is
   archived as `/Season/2024-Basketball/CompositeTeamRankings/` *and*
   `/season/2024-basketball/compositerecruitrankings/`. Requesting the wrong
   case yields a 208-byte `<title>Redirecting...</title>` stub, not the page.
   So the client always replays `cap["original"]`, never a URL it built.

`WaybackClient` subclasses `Client("wayback", browser=True)`, so the disk
cache, the per-host throttle and `_manifest.jsonl` behave as for every other
source; only the network call is replaced (curl, for gzip + redirect control).
It fetches the CDX index once per URL, then walks captures **newest first**,
stopping at the first one that parses to a non-empty frame — which makes a
late soft-404 or redirect capture a non-event.

### Wayback is reliable but not *per-request* reliable

Over the harvest, 405 of 415 Wayback fetches returned 200. The failures were
all transient, and on the first pass each one cost a whole class year:

| code | meaning | cases |
|---|---|---|
| `000` | curl hit the 90 s timeout on a busy CDX index query | 4 |
| `429` | Wayback rate-limited a replay | 2 |
| `503` | index briefly unavailable | 1 |

One slow index query losing a class year is not acceptable, so `fetch()`
retries up to 3 times with a 5 s/10 s backoff, but **only** for
`000/429/502/503/504`. A real `404` or a redirect stub breaks out
immediately — retrying those just burns the throttle.

---

## 2. Site map (all via Wayback)

| Page | Rows per capture | Note |
|---|---|---|
| `/season/<class>-basketball/compositeteamrankings/` | 50 teams | page 1 only |
| `/season/<class>-basketball/compositerecruitrankings/` | 50 players | page 1 only |
| `/season/<class>-basketball/transferportaltop/` | 50–247 players, **ranked** | the portal workhorse |
| `/season/<class>-basketball/transferportal/` | ~25 players ("Latest") | unioned across captures |

The ranked portal view is the single biggest win available here: one capture
of the 2026 page yielded **247 ranked transfers**, against ~25 for a "Latest"
capture. But its *depth varies by capture* — the archived 2022–2025 pages hold
only the top 50, while 2026's holds 247, and **2019–2021 have no ranked
capture at all** (those years are "Latest"-view unions only, 22–32 rows, no
`rank`). Portal depth therefore improves sharply from 2022 on, and the three
earliest portal years should be treated as a thin sample, not a roster.

**The 50-row ceiling is a Wayback coverage limit, not a site limit.** Live, the
pages paginate with `?Page=2`; the crawler never followed it. A CDX wildcard
sweep of every archived query variant for the 2024 class found:

- team rankings: `?Conference=<slug>` for **all ~32 conferences** — archived.
  `?Page=2` — never archived.
- player rankings: `?Position=`, `?PositionGroup=`, `?State=<all 50>`, and the
  AJAX partial `?ViewPath=~%2FViews%2FSkyNet%2FPlayerSportRanking%2F_SimpleSetForSeason.ascx&Page=2`
  — archived for *some* classes only.

So deeper coverage is reachable (see §7) but costs ~30–50 extra fetches per
class year. Top-50 teams and top-50 players per class is the cheap 80%.

## 2a. On3 — the best source here, and a free ID crosswalk

`https://on3.com/db/rankings/industry-player/basketball/<class>/?page=<n>`

On3 is a Next.js app that ships the **entire ranking as JSON** in a
`<script id="__NEXT_DATA__">` tag, so there is no HTML parsing at all — and
the JSON carries much more than the rendered table does:

- **~300 players per class instead of 50.** Pagination metadata
  (`count`, `pageCount`, `limit: 50`) is in the payload, so the harvester
  reads it rather than guessing — which matters: a first pass capped at 7
  pages silently truncated the 2026 class at exactly 350, and 2026 actually
  has 405 players over 9 pages. **A class total that is an exact multiple of
  the page size is the signature of an unread page.**
- **A team endpoint too** — `industry-team/basketball/<class>/`, 200 per
  page, ~230 teams per class, usually one fetch (two for the deep early
  classes: 2010 has 286, 2013 has 290). This is the live replacement for the
  Wayback-only 247 team composite, and unlike it, 2010 is present.
- **An ID crosswalk, free.** Each player's `ratings` array has one entry per
  service (`Industry`, `Consensus`, `On3`, `247`, `Espn`, `Rivals`), and each
  entry's `link` is *that service's own player URL*:

  ```
  247    https://247sports.com/player/cooper-flagg-46129443/
  Espn   http://www.espn.com/college-sports/basketball/recruiting/player/_/id/250591/cooper-flagg
  Rivals https://n.rivals.com/content/prospects/2025/cooper-flagg-294680
  ```

  The harvester pulls the numeric id out of each, giving `id_247`,
  `espn_id` and `rivals_id` columns next to `on3_key`.

**This is the answer to the Wave-3 crosswalk problem.** Of 5,114 On3 players,
**4,177 (82%) carry an ESPN recruiting id** and 4,652 (91%) carry at least one
external id — so recruiting can be joined to ESPN by *id*, not by fuzzy name,
for the large majority of players.

One asymmetry to know: `espn_id` and `rivals_id` are well populated across
**all** classes, but `id_247` is only populated from the **2022 class onward**
(896 rows total, concentrated in 2026–27). For older classes, joining On3 to the
247 composite still needs name matching.

---

## 3. Schemas

### `team_rankings_<class>.parquet` — 50 rows per class

| column | type | notes |
|---|---|---|
| `class_year` | int | entry year; class of 2024 enters **season 2025** |
| `rank` | int | composite team rank, 1–50 |
| `rank_other` | int | 247's own (non-composite) rank — the secondary figure |
| `team` | str | 247 school name, e.g. `Duke`, `Grand Canyon` |
| `commits` | int | number of commits in the class |
| `avg_rating` | float | average composite rating, 0–100 scale (e.g. `99.40`) |
| `five_stars` / `four_stars` / `three_stars` | int | blue-chip counts |
| `points` | float | 247 composite team points (the ranking key) |
| `source_url`, `capture_ts` | str | provenance: archived URL + capture timestamp |

### `player_rankings_<class>.parquet` — 50 rows per class

| column | type | notes |
|---|---|---|
| `class_year` | int | entry year |
| `rank`, `rank_other` | int | composite rank, 247 rank |
| `player` | str | display name, e.g. `Cooper Flagg` |
| `player_id` | str | **247 numeric player id** (from `/player/cooper-flagg-46129443/`) — the stable join key |
| `position` | str | 247 codes: `PG SG CG SF PF C` (`CG` = combo guard) |
| `height` | str | `6-9` (feet-inches) |
| `weight` | int | pounds |
| `rating` | float | composite rating, **0–1 scale** (e.g. `1.0000`) — *not* the 0–100 `avg_rating` of the team file |
| `stars` | int | 2–5 |
| `hometown` | str | raw meta string, `Montverde Academy (Montverde, FL)` |
| `school`, `city`, `state` | str | that meta string, split |
| `committed_to` | str | college, from the commit-logo `alt` |
| `pos_rank`, `state_rank` | int | rank within position / state |

### `on3_player_rankings_<class>.parquet` — ~300 rows per class

| column | type | notes |
|---|---|---|
| `class_year` | int | entry year |
| `rank` | int | **industry/consensus rank** — authoritative, populated for every class |
| `on3_rank` | int | On3's proprietary rank — **null before the 2022 class** (see the trap note under the team schema) |
| `player` | str | display name |
| `on3_key`, `slug` | str | On3's own player id and URL slug |
| `position` | str | `SF`, `CG`, … (same code set as 247) |
| `height` | str | `6-8` |
| `weight` | int | pounds |
| `high_school`, `hometown`, `state` | str | split already, unlike 247's single meta string |
| `stars` | int | industry stars |
| `rating` | float | industry rating, **0–100 scale with 4+ decimals** (`99.7375`) — a third scale, distinct from both 247 files |
| `pos_rank`, `state_rank` | int | rank within position / state |
| `committed_to` | str | **full team name** — `Duke Blue Devils`, not 247's `Duke`. Needs its own crosswalk entry. |
| `nil_value` | float | On3's NIL valuation (populated for every row) |
| `id_247`, `espn_id`, `rivals_id` | str | **cross-service ids** — see §2a |
| `page` | int | which ranking page the row came from |

### `on3_team_rankings_<class>.parquet` — 164–303 rows per class

| column | type | notes |
|---|---|---|
| `class_year` | int | entry year |
| `rank` | int | **industry/consensus class rank** — the authoritative one |
| `on3_rank` | int | On3's *proprietary* rank — **null before 2022, and wrong-looking where present**. See the warning below. |
| `team` | str | short name, `Duke` — matches 247's spelling |
| `team_full` | str | `Duke Blue Devils` |
| `team_abbr` | str | `DUKE` |
| `on3_org_key`, `slug` | str | On3 organization id and URL slug |
| `commits` | int | commits in the class |
| `five_stars` / `four_stars` / `three_stars` | int | consensus blue-chip counts |
| `avg_rating` | float | average consensus rating, 0–100 |
| `total_rating` | float | applied total consensus rating |
| `points` | float | On3's displayed consensus score — note this is **average-based, not a cumulative total like 247's `points`**, so the two are not interchangeable |
| `conference_rank` | int | rank within conference |
| `avg_nil_value` | float | mostly null for older classes |

> **Trap worth knowing — the rank field.** Both On3 endpoints return *two*
> rank numbers, and the obvious-looking one is the wrong one.
> `overallRank` / `overallConsensusRank` on teams (and `overallRank` /
> `consensusOverallRank` on players) are **not** the same series: the
> **consensus** field is the industry rank, matches the list order, and is
> populated for all 18 classes, whereas On3's own `overallRank` is **null for
> every class before 2022** on players, and on teams produces nonsense for
> old classes — it ranks the 2010 Kentucky class, the consensus #1, at **43**.
> Mapping `rank` to `overallRank` (the first thing one tries) yields a fully
> null rank column for nine player classes and a scrambled team order. Both
> parsers therefore key on the consensus field and expose the proprietary one
> as `on3_rank`.

### `portal_<year>.parquet`

| column | type | notes |
|---|---|---|
| `class_year` | int | portal year |
| `rank` | int | transfer rank — **null for rows that came from the "Latest" view only** |
| `player`, `player_id` | str | as above |
| `position`, `height`, `weight` | | as above |
| `rating` | float | 0–1 transfer rating |
| `stars` | int | counted from gold star SVGs (`fill="#FBD032"`); `0` = unrated |
| `status` | str | `Enrolled` / `Committed` / `Entered` / … |
| `from_school` | str | the `logo source` crest — the team being **left** |
| `to_school` | str | the `li.destination` crest — the commitment, or the leading Crystal Ball prediction if still uncommitted. **Null while a player is in the portal undecided.** |
| `update_date` | str | `MM/DD/YY`, "Latest"-view rows only |

Note `from_school == to_school` occurs legitimately: a player who entered the
portal and withdrew back to his own school.

### `nba_draft.parquet` — one row per selection, all years in one file

| column | type | notes |
|---|---|---|
| `year` | int | draft year |
| `round`, `pick` | int | `pick` is the **overall** pick number |
| `player` | str | trailing Wikipedia daggers (`#`, `~`, `*`) stripped |
| `position` | str | may be compound, `SG/PG` |
| `nationality` | str | representative nationality, not birthplace |
| `nba_team` | str | drafting team, with `(from Brooklyn)` trade notes stripped |
| `school` | str | **last team before the draft — not necessarily a college.** `Kentucky`, but also `JL Bourg`, `Perth Wildcats`, `APR BBC` |
| `school_class` | str | exactly `Fr.` / `So.` / `Jr.` / `Sr.` across all 17 years — **null for non-college players** (198 of 1,013 picks), which is the cheap test for "was this a college prospect" |

Validated: 510 first-round and 503 second-round picks, **no duplicate
`(year, round, pick)`**, no null names or teams, and `2010 pick 1 = John
Wall (Kentucky, Fr.)`. The pick counts below 60 are real, not parse losses —
2022/2023/2024 had 58 selections and 2025 had 59 after forfeitures.

---

## 4. Name-format notes for the Wave-3 crosswalk

The thing that matters for joining these tables to ESPN/NCAA rosters:

- **Start with ids, not names.** For any player in `on3_player_rankings_*`,
  `espn_id` (82%) / `rivals_id` (71%) / `id_247` (2022+ only) remove the need
  to match names at all. Fall back to name matching only for the ~9% with no
  external id. The rules below are for that remainder, and for the 247 and
  draft files, which carry no external ids.
- **Player names are clean display names** in all five datasets — `Cooper
  Flagg`, mixed case, no reordering. This is *unlike* NCAA's legacy
  play-by-play (`MOODY,AANEN`), so a `Last,First` normalizer is **not** needed
  here; a casefold + punctuation strip is enough.
- **Suffixes are attached and inconsistent**: `Kevin McCullar Jr.` in the
  draft file. Strip `Jr|Sr|II|III|IV` before matching.
- **`player_id` is the real key within 247.** The numeric id in
  `/player/<slug>-<id>/` is stable across the recruiting ranking, the portal
  and the player page, so recruit→transfer→draft chains can be assembled
  *inside* this dataset without any name matching at all. Only the hop to
  ESPN/NCAA needs fuzzy names.
- **School names are 247's own spellings** and need a team crosswalk:
  `UConn` (not `Connecticut`), `Ole Miss`, `Pitt`, `UMass`, `Cal State
  Northridge`, `NC State`, `Grand Canyon`. The draft file uses *Wikipedia's*
  spellings instead, which agree with 247 more often than not but not always.
  **On3 is different again and the most awkward: it uses full team names with
  the nickname attached** — `Duke Blue Devils`, `North Carolina Tar Heels`,
  `Kansas Jayhawks`. Stripping the trailing nickname is not safe in general
  (`St. John's Red Storm` vs `Miami Hurricanes`), so give On3 its own
  crosswalk column. Budget **three** school-name spellings per team, not one.
- **Diacritics are present and NFC-normalized** (`Zaccharie Risacher` is
  plain, but non-ASCII names do appear in the draft file) — normalize to NFKD
  and drop combining marks before matching.
- **The `/player/<slug>-<id>/` URL shape changed.** Older captures (through
  ~2022) use `/Player/Ben-Simmons-23590` — CamelCase slug, no trailing slash
  — while modern ones use `/player/cooper-flagg-46129443/`. The id regex is
  case-insensitive for this reason; a case-sensitive one silently yields a
  whole class year of null `player_id`. Ids themselves also changed width:
  early-class ids are 5 digits (`11586`), modern ones 8 (`46129443`). Treat
  `player_id` as an opaque **string**, never an int.
- **Class-year convention**: `class_year` is the **entry** year. The class of
  2024 plays its freshman season in **season 2025** (2024-25). Portal
  `class_year` is likewise the year the player *enters* the new roster.

---

## 5. Refresh commands

```bash
cd src && python3 -m hoops.scrape.recruiting probe                     # access check per source
cd src && python3 -m hoops.scrape.recruiting teams   --classes 2010-2027
cd src && python3 -m hoops.scrape.recruiting players --classes 2010-2027
cd src && python3 -m hoops.scrape.recruiting portal  --classes 2019-2027
cd src && python3 -m hoops.scrape.recruiting on3     --classes 2010-2027   # live, deepest
cd src && python3 -m hoops.scrape.recruiting draft   --years 2010-2026
cd src && python3 -m hoops.scrape.recruiting all                           # all five
```

Idempotent twice over: a class whose parquet already exists is skipped
entirely, and every HTTP body (CDX responses included) is cached under
`data/raw/wayback/`, `data/raw/on3/` and `data/raw/wikipedia/`. A re-run
therefore costs **zero network traffic** — verified by re-running `all` to
completion with no fetches. `--refresh` forces both layers.

What needs periodic re-running:

- **`on3 --classes 2027 --refresh`** — the cheapest and most useful refresh,
  since On3 is live: the in-progress class updates immediately rather than
  waiting for someone to archive a capture. Monthly during the cycle.
- `teams --classes 2027 --refresh` for the team-level prior, which has no On3
  equivalent and so does depend on a fresh capture existing.
- `portal --classes 2027 --refresh` in spring 2027, once that window opens
  (it is empty now — see §6).
- `draft --years 2027` each June, after the draft page is written.

---

## 6. Caveats

- **Wayback captures lag the live site.** For settled classes this is
  irrelevant (the page never changes). For the in-progress class the data is
  as of `capture_ts`, which every row carries — always check it before
  treating 2027 as current.
- **Portal "Latest"-view rows have no `rank`** and are a biased sample: they
  are whatever was most recent at capture time, so late-summer captures
  over-represent late movers. Prefer `rank`-bearing rows for modeling and
  treat the rest as presence/absence only. All of 2019–2021 is this kind of
  row.
- **Portal 2027 is legitimately empty, not failed.** Its captures exist and
  fetch fine but contain zero `transfer-player` items — the 2027 portal
  window does not open until after the 2026-27 season. Re-run `portal
  --classes 2027 --refresh` in spring 2027.
- **Team rankings are top-50 per class**, so a team absent from a class year
  means "outside the top 50", not "no recruits". Impute as low, not as null.
- **The 2010 team composite does not exist and was not faked.** 247Sports has
  retired it: the modern page renders `No Results for 2010 Basketball`. A
  ~2017-era capture does carry a 50-team list in the old `ul.metrics-list`
  layout, but its numbers are on 247's retired ~100–120 rating scale and
  disagree with the composite — it ranks St. Joseph's #1 for 2010 and omits
  Kentucky entirely, which is simply wrong. A parser for that layout was
  written, validated against the capture, and then **deliberately removed**
  rather than ship 50 plausible-looking bad rows. `parse_team_rankings`
  returns an empty frame for pre-2018 markup on purpose.
  The 2010 **player** composite is unaffected and correct (Harrison Barnes
  #1, Kyrie Irving #2), so only the team-level prior is missing for 2010.
- Star counts and commit counts are fully populated for every class **2011
  onward** — the early classes are not degraded, contrary to what the
  retired-page situation might suggest.

---

## 7. Future options (not done, with costs)

- ~~Full team coverage per class from 247~~ — **done, via On3 instead**
  (§2a): ~230 teams per class in 1–2 live fetches, versus the ~32 archived
  `?Conference=<slug>` Wayback variants per class (576 fetches, ~25 min) that
  would have been needed to get past 247's top 50. The Wayback conference
  route is still the only way to get *247's own* ratings below rank 50, if
  that specific thing is ever wanted.
- ~~Top ~300 players per class from 247~~ — **done, via On3 instead** (§2a),
  which is live, deeper and better structured than chasing the patchily
  archived 247 AJAX partial
  `?ViewPath=~/Views/SkyNet/PlayerSportRanking/_SimpleSetForSeason.ascx&Page=<n>`.
  That route remains available if a 247-native deep list is ever specifically
  wanted — `parse_player_rankings` already handles its markup, so it is a URL
  change, not a parser change.
- **RealGM player bios** — *not attempted, deliberately.* ESPN rosters already
  carry height/weight/class/hometown for 2025+, so RealGM would only add
  pre-2025 bios. The URL patterns for when that is wanted:
  - `https://basketball.realgm.com/player/<Name-Slug>/Summary/<realgm_id>` —
    one bio per fetch, ~1.5 s each; thousands of players, so **hours**.
  - `https://basketball.realgm.com/ncaa/conferences/<conf>/<id>/<Team>/<team_id>/rosters/<season>`
    — **a whole team-season roster with bios in one fetch**, ~360 teams ×
    N seasons. This is the right entry point: ~360 fetches per season (~10
    min) rather than per-player. Access is untested; RealGM has historically
    served plain `requests` fine.
- **247 player pages** (`/player/<slug>-<id>/`) for per-recruit detail —
  commit timeline, offer list, Crystal Ball. One fetch per player, and they
  would all have to come from Wayback, where individual player pages are far
  more sparsely captured than the ranking indexes.
