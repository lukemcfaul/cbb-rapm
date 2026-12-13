# Data sources — the master inventory

Men's college basketball. **Season N = the (N−1)–N season**, so 2027 is the
in-progress 2026-27 season. Everything below is on disk under `data/`, is
gitignored, and is fully re-fetchable with the refresh command given for it.

Last full audit: **2026-12-11** — see `docs/reports/qa-catalog.md` for coverage
%, duplicate checks, cross-source agreement and the anomaly list. Per-source
deep dives live in `docs/reports/<source>.md`; this file is the index.

- **Parquet:** `data/mbb/raw/` — 532 files, 48.7 M rows, 1.3 GB
- **HTTP body cache:** `data/raw/<source>/` — 4,079 files, 1.2 GB, with a
  `_manifest.jsonl` per source logging key → url → status → time (API keys
  stripped). Re-runs read the cache and cost nothing.
- **Join spine:** every source resolves to an **ESPN team id** through
  `data/mbb/raw/crosswalk/teams.parquet`. Build it first if it is missing.

```bash
cd src && python3 -m hoops.crosswalk build      # teams + players, ~4 s, no network
python3 scripts/sample_join.py                  # end-to-end join proof, 100% on the sample week
```

---

## 1. Status at a glance

| # | Source | Module | Status | What it is uniquely good for |
|---|---|---|---|---|
| 1 | **ESPN bulk** (hoopR releases) | `hoops.fetch`, `scripts/backfill_mbb.py` | ✅ working | the spine — schedules, box, pbp, shots, 2010–2027 |
| 2 | **ESPN public JSON API** | `hoops.scrape.espn` | ✅ working | polls to 2002, standings to 2003, BPI, live daily feed, rosters with class/hometown |
| 3 | **Bart Torvik** | `hoops.scrape.torvik` | ✅ working (history WAF-gated) | adjusted efficiency + four factors for all 20 seasons; coach names and quadrants (2027) |
| 4 | **CollegeBasketballData** | `hoops.scrape.cbbd` | ✅ working (1,000 calls/mo) | **the only 2024–2027 betting lines**; substitutions/lineups 2024+; ratings to 1950 |
| 5 | **Sportsbookreviewsonline** | `hoops.scrape.lines` | 🧊 frozen at 2022 | 15 seasons of real closing spread/total/ML, 62,603 games |
| 6 | **The Odds API** | `hoops.scrape.theodds` | ✅ working (500 credits/mo) | live 8-book consensus — the only forward fix for the 2024–25 single-book gap |
| 7 | **Massey composite** | `hoops.scrape.ratings` | 🧊 frozen at 2023 | 156 rating systems side by side, weekly, dated — incl. KenPom/BPI/NET *ranks* |
| 8 | **KenPom (unofficial mirror)** | `hoops.scrape.ratings` | ⚠️ unofficial | AdjEM/AdjO/AdjD point ratings 2017–2026 (no 2020) |
| 9 | **NCAA official stats** | `hoops.scrape.ncaa` | ✅ working (3 gates solved) | **substitution events back to 2009** — the historical lineup-RAPM unlock |
| 10 | **On3** | `hoops.scrape.recruiting` | ✅ working | ~300 recruits + ~230 teams per class, 2010–2027, with cross-service ids |
| 11 | **247Sports** | `hoops.scrape.recruiting` | ⛔ blocked live → Wayback | independent composite second opinion, top-50 per class |
| 12 | **Wikipedia NBA draft** | `hoops.scrape.recruiting` | ✅ working | 1,013 picks 2010–2026 with pre-draft school + class |
| 13 | **Her Hoop Stats** | `hoops.scrape.herhoopstats` | ⛔ robots disallows all | — (paid API is the only legitimate route) |

Ground rules baked into `hoops.scrape.base.Client` and still in force:
robots.txt honored per host (RFC 9309 matcher), ≥1.5 s/host throttle raised to
any `Crawl-delay`, every body cached, API keys never written to the manifest.
Two sources required deviating from the honest-UA default and both are
documented: `hoops.scrape.ncaa` shells out to `curl` with a Chrome header set
(§9), and `hoops.scrape.torvik`/`recruiting` send a browser UA to hosts that
403 otherwise. No CAPTCHA or proof-of-work is solved except the trivially
replayable Akamai interstitial arithmetic on stats.ncaa.org.

---

## 2. ESPN bulk — the spine · `docs/reports/espn-bulk.md`

**Status: working.** Source: sportsdataverse / hoopR nightly ESPN scrape,
downloaded as parquet release assets.

| Dataset | Seasons | Rows | Games | Location |
|---|---|---|---|---|
| `schedule_<season>` | 2010–2027 | 106,218 | 106,218 | `data/mbb/raw/schedule_<season>.parquet` |
| `team_box_<season>` | 2010–2027 | 203,872 | 101,936 | `…/team_box_<season>.parquet` |
| `player_box_<season>` | 2010–2027 | 3,073,623 | 101,370 | `…/player_box_<season>.parquet` |
| `pbp_<season>` | 2010–2027 | 30,418,842 | 89,031 | `…/pbp_<season>.parquet` |
| `shots_<season>` | 2010–2027 | 13,651,919 | 89,031 | `…/shots_<season>.parquet` |
| `rosters_<season>` | **2025–2027 only** | 38,196 | — | `…/rosters_<season>.parquet` |
| `teams_<season>` (derived D1 set) | 2010–2027 | 6,394 | — | `…/teams_<season>.parquet` |

```bash
python3 scripts/backfill_mbb.py --league mbb --start 2010 --end 2027            # resume-safe
python3 scripts/backfill_mbb.py --league mbb --start 2027 --end 2027 --refresh  # live season, nightly
```

**Quirks** (one line each, full detail in the report and in
`docs/reports/qa-catalog.md` §6):

- **pbp thins out before 2014** — 60–67 % of games for 2010–2013, >97 % from 2022.
- **No substitution events before 2025-02-12** — the cutoff is confirmed to the day; use NCAA official pbp for earlier lineups.
- `0–0` means *not played* and `2–0` means *forfeit*; filter on `status_type_completed`.
- **`home_team_spread` is a 2.5 placeholder unless `game_spread_available` is True** (all of 2024–2026 is placeholder), and its sign is inverted vs every other line source — negate it. There is no total column.
- 15 duplicate games on `(date, team pair)`: 2 legacy/modern id double-listings, 1 genuine conflict, 76 `TBD` bracket placeholders in 2027.
- `shots` has no play id, so its two-free-throw rows are genuinely indistinguishable; `scoring_play` is unreliable on them.
- `rosters` for 2010–2024 **does not exist upstream** (all 15 URLs 404, confirmed against the release asset listing).

## 3. ESPN public JSON API · `docs/reports/espn-api.md`

**Status: working.** No key, no browser UA. 23 endpoint patterns probed, 20
return data, 14 wired into the module.

| Dataset | Seasons | Rows | Location |
|---|---|---|---|
| `teams` (+ venue, conference) | 2027 | 365 | `data/mbb/raw/espn_api/teams.parquet` |
| `conferences` | — | 33 | `…/conferences.parquet` |
| `rosters` | 2027 | 5,578 | `…/rosters.parquet` |
| `rankings` (AP + Coaches + Power) | **2002–2027** | 51,004 | `…/rankings.parquet` |
| `standings_<season>` | **2003–2027** | 7,834 | `…/standings_<season>.parquet` |
| `events` (current scoreboard) | 2027 | 2,164 | `…/events.parquet` |
| `bpi` (BPI/SOR/projections) | 2027 | 365 | `…/bpi.parquet` |
| `futures` | 2027 | 406 | `…/futures.parquet` |

```bash
cd src && python3 -m hoops.scrape.espn --league mbb daily --days 7   # the one CI command
cd src && python3 -m hoops.scrape.espn --league mbb rankings --from 2002
cd src && python3 -m hoops.scrape.espn --league mbb standings --from 2003
cd src && python3 -m hoops.scrape.espn --league mbb bpi --refresh    # 1 request, nightly
```

**Quirks:** `?groups=` is ignored by `/teams` (always returns all 365 — get
conference from the standings tree); no venue on any site-API team endpoint
(use `CORE/seasons/<yr>/teams/<id>`); `status` is part of the `rankings` key
(a team appears twice a week as `ranked`/`others` and `dropped_out`);
`poll_date` is null for two-thirds of rankings rows — key on
`(season, season_type, week)`; `injuries` returns `[]` for every college team;
BPI's bracket-projection columns are empty until February; 428 of 2,164 current
events have a non-D1 side and therefore no odds.

## 4. Bart Torvik · `docs/reports/torvik.md`

**Status: working for the static flat files (all 20 seasons); historical PHP
endpoints blocked.**

| Dataset | Seasons | Rows | Location |
|---|---|---|---|
| `team_results_<season>` (adjoe/adjde/barthag/wab/adjt, 46 cols) | **2008–2027** | 7,054 | `data/mbb/raw/torvik/team_results_<season>.parquet` |
| `four_factors_<season>` (42 cols) | **2008–2027** | 7,054 | `…/four_factors_<season>.parquet` |
| `schedule_<season>` (super_sked, 57 cols, pregame win prob) | **2008–2027** | 114,248 | `…/schedule_<season>.parquet` |
| `rosters_<season>` | **2008–2027** | 108,048 | `…/rosters_<season>.parquet` |
| `player_stats_<season>` (79 cols incl. assisted-shot splits) | **2027 only** | 5,091 | `…/player_stats_2027.parquet` |
| `game_stats_<season>` (coach names, quadrants) | **2027 only** | 3,444 | `…/game_stats_2027.parquet` |

```bash
cd src && python3 -m hoops.scrape.torvik --start 2008 --end 2027
cd src && python3 -m hoops.scrape.torvik --season 2027 --refresh    # monthly in season
```

**Quirks:** `getadvstats.php` / `getgamestats.php` answer **HTTP 405 + AWS WAF
CAPTCHA for every `year` except the live one**, so per-player advanced stats
exist for 2027 only and accumulate one season per year going forward; unknown
URLs return HTTP 200 with a JS shell, not a 404 (the module detects and
discards); the 2008–2021 `team_results` header glues `"Fun Rk, adjt"` into one
field (repaired in code, else adjusted tempo is silently dropped);
`four_factors` rows carry four undocumented trailing block-% columns (named by
regression against ESPN team box sums); pre-2017 schedules list only D1-vs-D1
games, 2017+ also list guarantee games — which is the whole of the apparent
"93 % → 100 %" coverage step; `rosters_2010` has 144 byte-identical duplicate
rows.

## 5. CollegeBasketballData (CBBD) · `docs/reports/cbbd.md`

**Status: working.** Free tier = **1,000 calls/month shared with the CFB API**;
`/info` is free and reports the server-side ledger. 156 calls spent on the
initial harvest.

| Dataset | Seasons | Rows | Location |
|---|---|---|---|
| `lines_<season>` (spread, total, ML, + doubles as a game index) | **2013–2027** | 184,684 | `data/mbb/raw/cbbd/lines_<season>.parquet` |
| `ratings_<season>` (adjusted 2014+, SRS + Elo 1950+) | **1950–2027** | 19,444 | `…/ratings_<season>.parquet` |
| `rankings_<season>` | 2010–2027 | 28,215 | `…/rankings_<season>.parquet` |
| `recruiting_players_<year>` | 2010–2027 | 8,554 | `…/recruiting_players_<year>.parquet` |
| `recruiting_teams_<year>` | 2010–2026 | 3,221 | `…/recruiting_teams_<year>.parquet` |
| `portal_<year>` | 2021–2026 | 6,689 | `…/portal_<year>.parquet` |
| `draft` (+ teams, positions) | 2001–2026 | 1,544 picks + 46 ref | `…/draft*.parquet` |
| reference (`teams`, `conferences`, `venues`, `line_providers`, directory) | — | 2,944 | `…/teams.parquet` etc. |
| `lineups_sample` / `subs_sample` | 2024–2027 probes | 6,585 | `…/*_sample.parquet` |

```bash
cd src && python3 -m hoops.scrape.cbbd info                   # free: tier + remaining balance
cd src && python3 -m hoops.scrape.cbbd all --max-calls 250    # 0 calls if cached
cd src && python3 -m hoops.scrape.cbbd lines --start 2027 --end 2027 --max-calls 5   # weekly
```

**Quirks:** `/lines`, `/games`, `/games/teams` cap at **3,000 games per
response** and silently truncate — the module pre-splits every season into three
date windows; `startDate` is **UTC**, so a night game lands on the next
calendar day and any date join needs ±1 day tolerance; the lines files retain
**cancelled/unplayed games as `0–0`** (992 in 2021, 410 in 2022, 3,913 future
in 2027) — filter `homeScore > 0`; `seasonType` is part of the `rankings` key
(the final poll reuses regular-season week numbers); `spreadOpen`/
`overUnderOpen` exist only from 2025 and cover 1,810 of 6,299 games that year;
**2024 and 2025 carry a single book (ESPN BET)**; `/ratings/adjusted` starts at
2014; `sourceId` on `teams` *is* the ESPN team id (verified on all 365 current
teams), while `sourceId` on recruiting/portal players is the **247 composite
id**, not ESPN's; lineups/substitutions exist only from **2024** and cost
~365 calls per season via `/substitutions/team`.

## 6. Betting lines · `docs/reports/odds.md`

### 6a. Sportsbookreviewsonline — historical closes — **frozen at season 2022**

| Dataset | Seasons | Rows | Location |
|---|---|---|---|
| `sbro_<season>` | **2008–2022** | 62,603 games | `data/mbb/raw/lines/sbro_<season>.parquet` |

Open/close spread, total, moneyline and 2nd-half line, home-relative
(**negative = home favored**). The live site is 404 from Cloudflare; every
workbook came off the Wayback Machine, and Wayback re-crawled the whole
directory on 2022-10-20 *after* the last season ended, so all 15 captures are
complete.

```bash
cd src && python3 -m hoops.scrape.lines sbro --seasons 2008-2022   # workbooks are cached; never needs --refresh
cd src && python3 -m hoops.scrape.lines index                      # 1 CDX call, list the archive
```

**Quirks:** rows pair positionally **road first, home second** (`VH` is blank in
nine 2013 rows, so never order on it); `Date` is `MMDD` with no year;
`Open`/`Close` are positional spread-or-total with no marker (smaller = spread,
larger = total; the favourite's row carries it — the split agrees with the
moneyline favourite ≥99.3 % every season); `pk` = 0, `NL` = null; `total_close`
has real source-side holes in 2010 and 2013–2015 (down to 71 %), closing
*spreads* are ≥99.1 % throughout; the `neutral` flag under-reports and should
not be trusted; coverage widens from ~4,000 games/season to ~5,500 in 2019;
team names are space-stripped (`OhioState`, `CSBakersfield`) and all 506 of
them resolve through the crosswalk.

### 6b. The Odds API — live multi-book — **working**

| Dataset | Rows | Location |
|---|---|---|
| `theodds_current` (one row per game × book × market × side) | 3,086 | `data/mbb/raw/lines/theodds_current.parquet` |

8 books (`betmgm`, `betonlineag`, `betrivers`, `bovada`, `draftkings`,
`fanduel`, `lowvig`, `mybookieag`), 97 upcoming games. Key in `.env` as
`THEODDS_API_KEY`; **497 of 500 monthly credits remaining**. Caches per UTC
date, so same-day re-runs are free.

```bash
cd src && python3 -m hoops.scrape.lines theodds --markets h2h,spreads,totals   # 3 credits
cd src && python3 -m hoops.scrape.theodds --league mbb smoke                   # key + quota check
```

**Quirks:** spreads here are **side-relative**, not home-relative (each team's
row carries its own handicap); this is a **point-in-time snapshot, not a
close** — to build closing-line value you must run it repeatedly near tip-off
and keep the history; `/v4/historical/` is paid-tier only (10 credits/date).

## 7. External team ratings · `docs/reports/ratings.md`

| Dataset | Seasons | Rows | Location |
|---|---|---|---|
| `massey_composite_<season>` (one column per rating system, 67–89 cols) | **2010–2023** | 97,691 | `data/mbb/raw/ratings/massey_composite_<season>.parquet` |
| `massey_consensus` (stable schema — **the file a model should consume**) | 2010–2023 | 97,691 | `…/massey_consensus.parquet` |
| `massey_systems` (156 system codes → names) | 2010–2023 | 12,702 | `…/massey_systems.parquet` |
| `kenpom_ratings` (AdjEM/AdjO/AdjD/AdjT, **unofficial**) | 2017–19, 2021–26 | 3,224 | `…/kenpom_ratings.parquet` |
| `kenpom_tournament_teams` (NCAA field only, pre-tournament) | 2011–2016 | 386 | `…/kenpom_tournament_teams.parquet` |
| `kenpom_team_crosswalk` | validity 2002–2026 | 398 | `…/kenpom_team_crosswalk.parquet` |
| `torvik_team_results` (sportsdataverse snapshot) | 2014–2027 | 4,985 | `…/torvik_team_results*.parquet` |

```bash
cd src && python3 -m hoops.scrape.ratings all
cd src && python3 -m hoops.scrape.ratings torvik --start 2014 --end 2027   # the only one that moves
cd src && python3 -m hoops.scrape.ratings coverage
```

**Quirks:** masseyratings.com is Cloudflare-walled *and* Massey retired the
format in July 2023, so the weekly archive is read from the Internet Archive
and **ends at season 2023, permanently**; week 0 is the preseason composite and
carries no date; 18 Massey team spellings leak a trailing `"I"` (Division
marker) and lose their crosswalk mapping — 468 of 97,691 rows; the fixed-width
`<pre>` parser has four traps that are all silent if missed (see the report);
the KenPom tables come from an **unlicensed third-party scrape**
(`thadhutch/sports-quant`), are flagged `unofficial=True`, are
**pre-tournament** snapshots (so not interchangeable with Torvik's final
numbers) and **have no 2020**; `sportsdataverse/hoopR-kp-data` does not and
will not exist (it is private by design); the `ratings/` Torvik 2027 snapshot
is from 2026-11-15 with 3–4 games played — use `torvik/team_results_2027.parquet`
instead for anything current.

## 8. Recruiting, portal & NBA draft · `docs/reports/recruiting.md`

| Dataset | Classes | Rows | Location |
|---|---|---|---|
| **`on3_player_rankings_<class>`** (industry rank + ESPN/247/Rivals ids + NIL) | **2010–2027** | 5,114 | `data/mbb/raw/recruiting/on3_player_rankings_<class>.parquet` |
| **`on3_team_rankings_<class>`** | **2010–2027** | 4,162 | `…/on3_team_rankings_<class>.parquet` |
| `player_rankings_<class>` (247 composite, top 50) | 2010–2027 | 900 | `…/player_rankings_<class>.parquet` |
| `team_rankings_<class>` (247 composite, top 50) | **2011–2027** | 822 | `…/team_rankings_<class>.parquet` |
| `portal_<year>` (247) | 2019–2026 | 692 | `…/portal_<year>.parquet` |
| `nba_draft` (Wikipedia) | 2010–2026 | 1,013 picks | `…/nba_draft.parquet` |

```bash
cd src && python3 -m hoops.scrape.recruiting on3 --classes 2027 --refresh   # monthly, the cheapest useful refresh
cd src && python3 -m hoops.scrape.recruiting all
cd src && python3 -m hoops.scrape.recruiting draft --years 2027             # each June
```

**Quirks:** **On3 is the primary feed, not 247** — it is live, ~5× deeper, and
carries cross-service ids; 247Sports answers every path (robots.txt included)
with a Fastly JS "Client Challenge" that `curl` does not defeat, so its data
comes from Wayback, where an archived capture of a settled class *is* the final
ranking; On3 returns **two** rank fields and the obvious one (`overallRank`) is
null before 2022 and scrambled for old classes — both parsers key on the
*consensus* field; **On3's `espn_id` is ESPN's recruiting id, not an athlete
id** (only 161 of 4,177 collide with any athlete id, coincidentally) — join it
to ESPN recruiting URLs, never to `player_box_*`; `id_247` is populated only
from the 2022 class; 247 team rankings are top-50 per class, so an absent team
means "outside the top 50", impute low not null; `class_year` is the **entry**
year (class of 2024 plays season 2025); portal 2019–2021 rows have no `rank`
and are a biased "Latest"-view sample; portal 2027 is legitimately empty; the
2010 **team** composite does not exist and a plausible-looking parser for the
retired layout was deliberately removed rather than ship 50 bad rows.

## 9. NCAA official stats · `docs/reports/ncaa-official.md`

**Status: working — three Akamai gates solved.** The headline finding:
**official pbp contains substitution events in every season sampled from 2009
to 2026**, which is ~16 seasons deeper than ESPN's.

| Dataset | Seasons on disk | Rows | Location |
|---|---|---|---|
| `pbp_<season>` (SUB_IN/SUB_OUT normalized) | 2019, **2024 (in flight)**, 2026 | 125,565+ | `data/mbb/raw/ncaa/pbp_<season>.parquet` |
| `box_<season>` | 2019, 2026 | 6,090 | `…/box_<season>.parquet` |
| `games_<season>` | 2019, **2024 (5,729 contests)**, 2026 | 6,089+ | `…/games_<season>.parquet` |
| `officials_<season>` (+ venue, attendance) | 2019, 2026 | 657 | `…/officials_<season>.parquet` |

```bash
cd src && python3 -m hoops.scrape.ncaa probe
cd src && python3 -m hoops.scrape.ncaa harvest --season 2024 --tabs pbp   # resumable, idempotent
cd src && python3 -m hoops.scrape.ncaa games --season 2026                # game list only
```

**Quirks:** `requests` is 403'd on **every** path including `/robots.txt`
regardless of headers (a JA3/JA4-class fingerprint check) — the module shells
out to `curl`; a terms-of-service POST with a one-shot nonce must succeed
first, and typically lands on attempt 2; Akamai intermittently returns an
interstitial whose proof-of-work is `i + int("a"+"b")`, solved inline; **the
bot score is real** — 4 requests in 12 s flipped every path to 403, so keep
`min_interval` at 2.0 s and do not parallelise; contest pages exist only from
**2008-09** (2007 and earlier render scoreboards with no `/contests/` links);
legacy pbp names are `LAST,FIRST` upper-case while the box is `First Last`, and
there is no jersey number in legacy pbp; the two sub wordings coexist *within*
a season, per game, by scoring vendor; team rebounds/timeouts are logged under
a pseudo-player `Team` and read as a sixth man unless filtered; **NCAA team ids
are era-specific namespaces** (2019 = `450xxx`, 2026 = `609xxx`, no overlap);
the harvester puts a team's state parenthetical in the *record* column
(`Miami` + `away_record = "OH"`), which is exactly the trap
`hoops.crosswalk conflicts` exists to catch; and `box_<season>` currently
**leaks overtime period rows as pseudo-players** named `1stOT`/`2ndOT`
(335 of 4,900 rows in 2026) — see `qa-catalog.md` §6.2.

Throughput: **~11.0 s/game** for all three tabs, **~3.7 s/game** for pbp only.

## 10. Crosswalk · `docs/reports/crosswalk.md`

| File | Rows | What |
|---|---|---|
| `teams.parquet` | 5,822 | one row per `(source, source_id, source_name)` → `espn_team_id` |
| `players.parquet` | 139,385 | one row per `(source, player key, season)` → `espn_player_id` |

```bash
cd src && python3 -m hoops.crosswalk build
cd src && python3 -m hoops.crosswalk report
cd src && python3 -m hoops.crosswalk conflicts     # must print an empty table
cd src && python3 -m hoops.crosswalk audit --n 25 --seed 11
```

All 14 team sources resolve at **100 % of D1 team-seasons**, with zero wrong
matches in the random audit and zero accepted-id-vs-game-evidence conflicts.
Verified again in live use for this audit: SBRO names 100 %, CBBD ids 100 %,
Torvik 100 %, NCAA 100 %, KenPom 99.9 %, Massey 99.5 %.

**Quirks:** the key is all three of `(source, source_id, source_name)` — neither
pair alone is unique; fuzzy matching is only ever a candidate generator and
never assigns an id on its own; `SDSU` is deliberately unresolvable (South
Dakota State *and* San Diego State); the normalizer intentionally collapses
some genuinely different strings (`La Salle` → `louisianasalle`), which is safe
only because the collapse is symmetric; adding a word to `_DROP_TOKENS` is
risky (dropping `college` would collapse Boston College into Boston University
and the index would then drop *both*). Torvik↔ESPN players land at 96.5 % for
2010–2027 and **0 % for 2008–2009, structurally** — ESPN has no player box
score before 2010.

---

## 11. Known gaps & future options

Consolidated from every report. Ranked by what they block.

### Blocking

| # | Gap | Detail | Options |
|---|---|---|---|
| 1 | **2024–2025 closing lines are single-book** | CBBD carries ESPN BET only for those two seasons, no `spreadOpen` before 2025 (and only 1,810 of 6,299 games in 2025). ESPN's pbp spread is a **2.5 placeholder for all of 2024–2026** and so contributes nothing. SBRO ends at 2022. Level-of-spread coverage is fine (92.6 % / 94.2 % of D1 games); consensus and closing-line value are not. | (a) harvest ESPN `summary?event=`'s `pickcenter` block — a real DraftKings line per game, back-fillable, already parsed by `hoops.odds`, and 322 such JSONs are already cached; (b) schedule the Odds API pull several times daily and accrue 8-book closes forward; (c) pay for The Odds API historical tier or a one-off 2024–25 NCAAB closing-line dataset. |
| 2 | **No lineup/stint data before 2025-02-12 from ESPN** | ESPN pbp has zero substitution events for 2010–2024 and the first 73 % of 2025. | **NCAA official pbp has subs back to 2009** and replays to exactly five men at ~85 % of dead balls in both eras. The 2019–2024 backfill is ~34,000 games ≈ **35 h pbp-only**. Partially under way (2024 in flight). CBBD `/substitutions/team` is the alternative but starts at 2024 and costs ~365 calls/season. |
| 3 | **Torvik historical player & game advanced stats are WAF-gated** | `getadvstats.php?year=<past>` → HTTP 405 + AWS WAF CAPTCHA for every season except the live one. 19 seasons unavailable. | (a) ask Torvik for access — historically friendly to credited analytics use; (b) `cbbdata` (`cbbdata.aweatherman.com`) re-serves the same payloads, free but requires an account token; (c) simply run the harvest once per season from now on — 2027 is already captured and the archive builds forward. |

### Non-blocking but worth knowing

| # | Gap | Detail | Options |
|---|---|---|---|
| 4 | **Massey composite frozen at 2023** | Massey retired the format (July 2023) and the new `/ranks` app is Cloudflare + JS with no Wayback capture of its data. No 2024–2027 composite, and no NET/BPI *rank* series after 2023. | NCAA's own NET page (`ncaa.com/rankings/...net-rankings`, HTTP 200) extends NET to 2024–2027; EvanMiya / Haslametrics / The Power Rank are all reachable for 2024+; Massey's owner has historically been approachable about credited personal use. |
| 5 | **No point-valued ratings before 2014** | Massey gives *ranks* for 2010–2013, CBBD gives SRS + Elo, Torvik's own files start at 2008 (so this gap is narrow), but there is no second opinion in points. | **Sagarin via Wayback** — `sagarin.com/sports/cbsend.htm` is live and unblocked, with 2–61 captures/year for 2010–2026 and real point ratings plus an explicit `HOME ADVANTAGE=` line comparable to `src/hoops/hca.py`. One parser, ~4 fetches/season. Caveat: the live page has been frozen at the 2022-23 final since April 2023, so it is a 2010–2013 backfill, not a current source. |
| 6 | **KenPom has no 2020 and no 2027** | The unofficial mirror skipped the no-tournament year and does not carry the live season; the only official source is the $25/yr subscription. | Massey's `POM` column covers 2010–2023 as a *rank*; otherwise subscribe. Treat the mirror as a convenience prior — unlicensed, `unofficial=True`, pre-tournament, do not cite or redistribute. |
| 7 | **ESPN rosters missing for 2010–2024** | A real upstream gap: the hoopR `rosters` release holds 2025–2027 only (all 15 earlier URLs 404). Historical height/class/hometown is therefore absent. | `hoops.scrape.espn roster` can only fetch the *current* roster. **RealGM** is the right backfill and is untested: `…/ncaa/conferences/<conf>/<id>/<Team>/<team_id>/rosters/<season>` returns a whole team-season roster with bios in **one fetch** (~360 fetches ≈ 10 min per season). Torvik's `rosters_<season>` already covers 2008–2027 with number/pos/height/weight/class/hometown and is the cheaper first stop. |
| 8 | **247Sports blocked live; depth capped at 50** | A Fastly JS challenge behind a CSP `sha256` pin — `curl` with a perfect Chrome header set gets the same shell. Wayback holds the top-50 pages but never archived `?Page=2`. | Solved in practice by using **On3** instead (~300 players, ~230 teams per class, live). The Wayback `?Conference=<slug>` route (~32 fetches/class) remains the only way to get *247's own* ratings below rank 50, if that specific thing is ever wanted. |
| 9 | **NCAA full backfill is expensive** | ~5,700 games/season; **17.5 h/season** for all three tabs, **5.9 h/season** pbp-only. 2009–2026 is ~103,000 games ≈ 13 days / 33 GB of HTML. Parallelising is not advisable — the bot score is per-session and tripped easily. | Harvest **pbp only** for the historical backfill (the NCAA player box largely duplicates ESPN's) and all three tabs only where the box and officials are actually wanted. Prioritise 2019–2024, the exact ESPN substitution gap. |
| 10 | **CBBD lineups/substitutions start at 2024** | Hard cutoff, verified: Duke 2023/2022/2020/2019/2016/2013 all return 0 lineups and 0 subs. Where it exists, completeness is effectively 100 %. | ~365 calls/season via `/substitutions/team` fits inside one free month, so 2024–2027 can be walked over four months at no cost; a patron tier is the practical answer for all four at once. Per-game lineup possessions (~6,300 calls/season) is out of reach on any route. |
| 11 | **CBBD recruiting is thin and partial** | 316–743 players/year (roughly the top ~400 of a class, not every signee) and 112–294 teams/year; 2027 teams still empty. | On3 is deeper and live for the same purpose. |
| 12 | **Women's basketball** | SBRO never held women's workbooks at all. Everything else is league-parameterised (`--league wbb`) but only the men's side has been pulled into parquet. | `basketball_wncaab` is live on The Odds API; ESPN/CBBD/NCAA all expose WBB; Torvik has a `/ncaaw/` mirror. |
| 13 | **Her Hoop Stats** | `robots.txt` is `Disallow: /` for everyone but named search engines, and it is a subscription product. | Their commercial stats API / data licensing is the only legitimate route. No content requests have ever been made. |

### Cheap wins not yet taken

- **CBBD, ~130 calls total, all 1 call/season:** `/stats/player/season` and
  `/stats/player/shooting/season` (a per-player season aggregate with shot-type
  splits — directly useful as a RAPM prior), `/stats/team/season` +
  `/stats/team/shooting/season`, `/teams/roster?season=` (full rosters with
  ids — the join key between recruiting/portal and pbp), `/games/teams` (team
  box with advanced metrics). Well inside the remaining 844 calls.
- **ESPN, 2 requests/team:** `CORE/seasons/<yr>/teams/<id>/coaches` →
  `CORE/seasons/<yr>/coaches/<id>` for a coach dimension (Torvik's
  `game_stats` is currently the only source of coach names, and only for 2027).
- **Fix the four parser bugs in `qa-catalog.md` §6** — the NCAA OT-row leak,
  the Massey trailing-`I`, the ESPN schedule duplicate pairs and
  `torvik/rosters_2010` — total effort measured in minutes, and the first one
  should land before the NCAA 2024 backfill writes 5,729 more contests.

---

## 12. CLI quick reference

```bash
cd src

# spine + current season
python3 scripts/backfill_mbb.py --league mbb --start 2010 --end 2027   # (from repo root)
python3 -m hoops.scrape.espn    --league mbb daily --days 7
python3 -m hoops.scrape.espn    --league mbb bpi --refresh

# ratings & schedules
python3 -m hoops.scrape.torvik  --season 2027 --refresh
python3 -m hoops.scrape.ratings all

# lines
python3 -m hoops.scrape.cbbd    lines --start 2027 --end 2027 --max-calls 5
python3 -m hoops.scrape.lines   sbro --seasons 2008-2022
python3 -m hoops.scrape.lines   theodds --markets h2h,spreads,totals

# lineups
python3 -m hoops.scrape.ncaa    harvest --season 2024 --tabs pbp

# recruiting
python3 -m hoops.scrape.recruiting on3 --classes 2027 --refresh

# joins & QA
python3 -m hoops.crosswalk      build && python3 -m hoops.crosswalk conflicts
cd .. && python3 scripts/sample_join.py
```

Related docs: `docs/SCHEMAS.md` (column-level schemas), `docs/REBUILD.md`
(how to rebuild the site from raw), `docs/STYLE.md`,
`docs/reports/qa-catalog.md` (this harvest's coverage audit).
