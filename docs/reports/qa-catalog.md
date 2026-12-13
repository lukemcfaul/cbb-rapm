# QA & coverage audit — every men's source, cross-checked

Audited 2026-12-11 · read-only against `data/mbb/raw/` · reproducible scripts:
`scripts/sample_join.py` (the integration proof) and the figures below, all
derived from the parquet on disk with no network.

**Headline:** the harvest is in good shape — **532 parquet files, 48.7 M rows,
1.3 GB** across nine sources. The ESPN schedule spine has **zero missing scores, zero impossible
scores and 15 duplicate games out of 106,218**; Torvik and CBBD each cover
**≥99.7 %** of ESPN's games from 2017 on; the crosswalk resolves **100 % of
SBRO names and 100 % of CBBD team ids** to ESPN ids in live use; and a one-week
end-to-end join of ESPN ↔ Torvik ↔ CBBD landed at **340/340 games (100 %)**.

**But the single most important finding is a trap, not a gap:** ESPN's pbp
`home_team_spread` column is a **hard-coded 2.5 placeholder** wherever
`game_spread_available` is `False` — which is **every game in seasons 2024,
2025 and 2026** (18,562 games). Read naively it looks like 100 % spread
coverage and is 100 % fiction. The correct answer to the lines-gap question is
therefore **no** — ESPN does not help after 2023, and CBBD is carrying 2024-2027
alone (see §5).

---

## 1. Method and the reference

- **Reference for game counts:** `data/mbb/raw/schedule_<season>.parquet`
  (ESPN, via hoopR), one row per game, `id` = ESPN event id. 18 seasons,
  **106,218 games**, no duplicate `id` in any season.
- Because ESPN's schedule includes **350–680 games per season against non-D1
  opponents** (6–11 %), two denominators are reported where it matters:
  `espn_all` (every scheduled game) and `espn_d1` (both teams present in
  `teams_<season>.parquet`). Non-D1 games are never priced and mostly absent
  from Torvik's early seasons, so `espn_d1` is the fair denominator for lines
  and ratings.
- **Joins all go through `data/mbb/raw/crosswalk/teams.parquet`** (ESPN team id
  is the spine) exactly as `docs/reports/crosswalk.md` describes. Where a game
  key was needed and no shared id exists, the key is
  `(date, espn_home_id, espn_away_id)`; CBBD's `startDate` is UTC so its join
  allows ±1 day (without the tolerance, 40 % of CBBD's night games silently
  miss).

---

## 2. Coverage — per source × dataset × season

### 2.1 ESPN bulk (hoopR releases) — `data/mbb/raw/<kind>_<season>.parquet`

`rows / games` = parquet rows / distinct game id. `pbp %` is against the
season's full ESPN schedule.

| Season | schedule | team_box | player_box | pbp | shots | rosters | teams | pbp % |
|---|---|---|---|---|---|---|---|---|
| 2010 | 5,761 / 5,761 | 11,496 / 5,748 | 149,692 / 5,569 | 1,271,470 / 3,836 | 588,378 / 3,836 | — | 349 | 66.6 % |
| 2011 | 5,771 / 5,771 | 11,508 / 5,754 | 146,552 / 5,556 | 1,131,683 / 3,469 | 523,999 / 3,469 | — | 350 | 60.1 % |
| 2012 | 5,776 / 5,776 | 11,518 / 5,759 | 148,383 / 5,603 | 1,118,161 / 3,448 | 515,845 / 3,448 | — | 348 | 59.7 % |
| 2013 | 5,817 / 5,817 | 11,598 / 5,799 | 152,419 / 5,735 | 1,257,727 / 3,895 | 580,497 / 3,895 | — | 349 | 67.0 % |
| 2014 | 5,948 / 5,948 | 11,850 / 5,925 | 182,736 / 5,932 | 1,670,308 / 5,084 | 784,865 / 5,084 | — | 352 | 85.5 % |
| 2015 | 5,932 / 5,932 | 11,854 / 5,927 | 182,630 / 5,930 | 1,737,302 / 5,280 | 803,389 / 5,280 | — | 353 | 89.0 % |
| 2016 | 5,893 / 5,893 | 11,762 / 5,881 | 182,524 / 5,884 | 1,803,531 / 5,390 | 851,494 / 5,390 | — | 352 | 91.5 % |
| 2017 | 5,960 / 5,960 | 11,844 / 5,922 | 182,413 / 5,921 | 1,818,853 / 5,479 | 857,941 / 5,479 | — | 352 | 91.9 % |
| 2018 | 6,003 / 6,003 | 12,004 / 6,002 | 186,065 / 6,002 | 1,827,395 / 5,645 | 860,585 / 5,645 | — | 352 | 94.0 % |
| 2019 | 6,049 / 6,049 | 12,094 / 6,047 | 185,819 / 6,047 | 1,787,332 / 5,474 | 839,915 / 5,474 | — | 356 | 90.5 % |
| 2020 | 5,767 / 5,767 | 11,514 / 5,757 | 181,646 / 5,766 | 1,746,980 / 5,394 | 818,482 / 5,394 | — | 355 | 93.5 % |
| 2021 | 4,285 / 4,285 | 8,566 / 4,283 | 134,912 / 4,285 | 1,296,252 / 4,015 | 608,140 / 4,015 | — | 348 | 93.7 % |
| 2022 | 5,976 / 5,976 | 11,930 / 5,965 | 191,548 / 5,965 | 1,860,561 / 5,830 | 873,219 / 5,830 | — | 358 | 97.6 % |
| 2023 | 6,261 / 6,261 | 12,440 / 6,220 | 196,589 / 6,221 | 1,957,375 / 6,116 | 920,595 / 6,116 | — | 363 | 97.7 % |
| 2024 | 6,249 / 6,249 | 12,480 / 6,240 | 198,586 / 6,241 | 2,004,997 / 6,151 | 957,173 / 6,151 | — | 363 | 98.4 % |
| 2025 | 6,299 / 6,299 | 12,572 / 6,286 | 207,613 / 6,290 | 2,190,101 / 6,136 | 936,510 / 6,136 | 13,056 | 364 | 97.4 % |
| 2026 | 6,318 / 6,318 | 12,598 / 6,299 | 196,876 / 6,300 | 2,915,731 / 6,275 | 991,836 / 6,275 | 12,438 | 365 | 99.3 % |
| **2027** | 6,153 / 6,153 | 4,244 / 2,122 | 66,620 / 2,123 | 1,023,083 / 2,114 | 339,056 / 2,114 | 12,702 | 365 | 34.4 %¹ |

¹ 2027 is in progress: the schedule is full-season, the event files cover the
2,114 games played through the snapshot. Against **played** games the pbp rate
is ~100 %.

**Duplicate checks (all 18 seasons):**

| Table | Key tested | Result |
|---|---|---|
| `schedule` | `id` | **0 duplicates**, 106,218/106,218 unique |
| `schedule` | `(date, unordered team pair)` | **15 duplicate games** — see §6.2 |
| `team_box` | `(game_id, team_id)` | **0** |
| `player_box` | `(game_id, athlete_id)` | **27 total** — 2014 (21), 2015 (1), 2024 (3), 2026 (2) |
| `pbp` | `id` (play id) | **0** across 30.4 M rows |
| `shots` | full shot key² | 1.44 M "duplicates" — **benign, verified**: 185,341 of 186,059 in 2025 are `MadeFreeThrow`, i.e. the two free throws of one trip, identical in every field the table carries. `shots` has no play-id column, so it simply cannot be deduped on content. Not a defect. |

² `(game_id, period_number, clock_display_value, team_id, athlete_id_1, type_id, score_value, coordinate_x, coordinate_y)`.

One minor quirk surfaced while checking: on those paired free throws
`scoring_play` is inconsistently `True`/`False` between the two rows of the same
made pair. Use `type_text` / `score_value`, not `scoring_play`, for shot
accounting.

### 2.2 ESPN public JSON API — `data/mbb/raw/espn_api/`

| Dataset | Files | Seasons | Rows | Dupes on its natural key |
|---|---|---|---|---|
| `teams` | 1 | 2027 | 365 | 0 |
| `conferences` | 1 | — | 33 | 0 |
| `rosters` | 1 | 2027 | 5,578 | 0 |
| `rankings` | 1 | **2002–2027** | 51,004 | 0³ |
| `standings_<season>` | 25 | **2003–2027** | 7,834 | 0 |
| `events` | 1 | 2027 | 2,164 | 0 on `event_id` |
| `bpi` | 1 | 2027 | 365 | 0 |
| `futures` | 1 | 2027 | 406 | — |
| `endpoint_probe` | 1 | — | 14 | — |

³ `(season, season_type, week, poll_id, team_id)` shows 3,588 collisions, but
`(…, status)` is clean: a team can appear once as `ranked`/`others` and once as
`dropped_out` in the same poll week. **`status` is part of the key.**

`standings_<season>` team counts grow 252 (2003) → 365 (2027); coverage is
~70–80 % of D1 for 2003–2013, ~90 % for 2014–2022, effectively complete 2023+.
That is ESPN's own history, not a harvest failure.

### 2.3 Torvik — `data/mbb/raw/torvik/`

| Dataset | Files | Seasons | Rows | Dupes |
|---|---|---|---|---|
| `team_results_<season>` | 20 | 2008–2027 | 7,054 | 0 on `team` |
| `four_factors_<season>` | 20 | 2008–2027 | 7,054 | 0 on `team_name` |
| `schedule_<season>` | 20 | 2008–2027 | 114,248 | **0 on `muid`**, all 20 seasons |
| `rosters_<season>` | 20 | 2008–2027 | 108,048 | **577 duplicate `player_id`** — see §6.3 |
| `player_stats_<season>` | 1 | 2027 only | 5,091 | 0 |
| `game_stats_<season>` | 1 | 2027 only | 3,444 | 0 (1,722 games × 2 sides) |

Game coverage vs ESPN:

| Season | ESPN all | ESPN D1-only | Torvik played | vs ESPN all | vs ESPN D1 |
|---|---|---|---|---|---|
| 2010 | 5,761 | 5,391 | 5,386 | 93.5 % | **99.9 %** |
| 2011 | 5,771 | 5,389 | 5,380 | 93.2 % | 99.8 % |
| 2012 | 5,776 | 5,410 | 5,398 | 93.5 % | 99.8 % |
| 2013 | 5,817 | 5,470 | 5,461 | 93.9 % | 99.8 % |
| 2014 | 5,948 | 5,510 | 5,503 | 92.5 % | 99.9 % |
| 2015 | 5,932 | 5,501 | 5,499 | 92.7 % | 100.0 % |
| 2016 | 5,893 | 5,471 | 5,516 | 93.6 % | 100.8 % |
| 2017 | 5,960 | 5,523 | 5,977 | 100.3 % | 108.2 % |
| 2018 | 6,003 | 5,542 | 6,002 | 100.0 % | 108.3 % |
| 2019 | 6,049 | 5,607 | 6,049 | 100.0 % | 107.9 % |
| 2020 | 5,767 | 5,331 | 5,762 | 99.9 % | 108.1 % |
| 2021 | 4,285 | 3,947 | 4,285 | 100.0 % | 108.6 % |
| 2022 | 5,976 | 5,485 | 5,967 | 99.8 % | 108.8 % |
| 2023 | 6,261 | 5,749 | 6,221 | 99.4 % | 108.2 % |
| 2024 | 6,249 | 5,732 | 6,243 | 99.9 % | 108.9 % |
| 2025 | 6,299 | 5,769 | 6,293 | 99.9 % | 109.1 % |
| 2026 | 6,318 | 5,767 | 6,300 | 99.7 % | 109.2 % |
| 2027 | 6,153 | 5,474 | 2,147 played | 34.9 %⁴ | — |

⁴ 2027 in progress. **The "93 % then 100 %" step at 2017 is explained, not a
hole:** before 2017 Torvik lists only D1-vs-D1 games, so its count matches
`espn_d1` almost exactly; from 2017 it also lists the ~450 guarantee games
against non-D1 opponents, which pushes it past `espn_d1` and up to parity with
`espn_all`. Nothing is missing in either era.

### 2.4 CollegeBasketballData — `data/mbb/raw/cbbd/`

| Dataset | Files | Seasons | Rows | Dupes |
|---|---|---|---|---|
| `lines_<season>` | 15 | 2013–2027 | 184,684 (90,533 games) | **0** on `(gameId, provider)` |
| `ratings_<season>` | 78 | 1950–2027 | 19,444 | **15** on `(season, teamId)` — 2003 (8), 2012 (5), 2013 (2) |
| `rankings_<season>` | 18 | 2010–2027 | 28,215 | 697 on `(season, week, pollType, teamId)` — **benign**, 0 once `seasonType` joins the key⁵ |
| `recruiting_players_<year>` | 18 | 2010–2027 | 8,554 | 0 |
| `recruiting_teams_<year>` | 17 | 2010–2026 | 3,221 | 0 |
| `portal_<year>` | 6 | 2021–2026 | 6,689 | 13 on `(name, season)` |
| `draft` | 1 | 2001–2026 | 1,544 | 0 on `(year, round, pick)` |
| `teams` / `teams_directory` / `conferences` / `venues` / `line_providers` | 5 | — | 2,944 | — |
| `lineups_sample` / `subs_sample` | 2 | 2024–2027 probes | 6,585 | — |

⁵ CBBD files the **final (postseason) poll under the same `week` numbers as the
regular season**, so `(season, week, pollType, teamId)` collides with itself.
Always include `seasonType`.

Game coverage (CBBD's `lines` table doubles as a game index):

| Season | games listed | games with a final score | vs ESPN all |
|---|---|---|---|
| 2013 | 5,838 | 5,766 | 99.1 % |
| 2014 | 5,995 | 5,948 | 100.0 % |
| 2015 | 5,949 | 5,932 | 100.0 % |
| 2016 | 5,991 | 5,951 | 101.0 % |
| 2017 | 5,982 | 5,964 | 100.1 % |
| 2018 | 5,987 | 5,968 | 99.4 % |
| 2019 | 6,066 | 6,049 | 100.0 % |
| 2020 | 5,856 | 5,768 | 100.0 % |
| 2021 | **5,282** | 4,290 | 100.1 % |
| 2022 | 6,387 | 5,977 | 100.0 % |
| 2023 | 6,261 | 6,228 | 99.5 % |
| 2024 | 6,249 | 6,243 | 99.9 % |
| 2025 | 6,299 | 6,292 | 99.9 % |
| 2026 | 6,318 | 6,300 | 99.7 % |
| 2027 | 6,073 | 2,154 played | 35.0 %⁴ |

**CBBD retains games that were scheduled and never played**, carrying them as
`homeScore = awayScore = 0`: 992 in 2021 and 410 in 2022 (the COVID
cancellations ESPN deleted from its schedule outright), 17–88 in every other
season, and 3,913 future games in 2027. **Filter `homeScore > 0 | awayScore > 0`
before using CBBD scores** — this is the cause of all 381 of the 2021
ESPN↔CBBD score "disagreements" in §4.3.

### 2.5 Betting lines — `data/mbb/raw/lines/`

| Dataset | Files | Seasons | Rows | Dupes |
|---|---|---|---|---|
| `sbro_<season>` | 15 | **2008–2022** | 62,603 games | **0** on `(season, date, road_team, home_team)` |
| `theodds_current` | 1 | live snapshot | 3,086 | — |

SBRO games vs the ESPN D1 slate: **69–74 %** for 2010–2018 (SBR priced only the
major slate), **99.6–100 %** for 2019–2022 (coverage widened). Nothing after
season 2022 exists — the archive is frozen.

### 2.6 External ratings — `data/mbb/raw/ratings/`

| Dataset | Files | Seasons | Rows | Crosswalk hit rate |
|---|---|---|---|---|
| `massey_composite_<season>` | 14 | 2010–2023 | 97,691 | — |
| `massey_consensus` | 1 | 2010–2023 | 97,691 | **99.52 %** to ESPN ids — the 0.48 % miss is a parser bug, §6.4 |
| `massey_systems` | 1 | 2010–2023 | 12,702 | — |
| `kenpom_ratings` | 1 | 2017–19, 2021–26 | 3,224 | **99.91 %** |
| `kenpom_tournament_teams` | 1 | 2011–2016 | 386 | 100 % |
| `kenpom_team_crosswalk` | 1 | validity 2002–2026 | 398 | — |
| `torvik_team_results` (+ per-season) | 15 | 2014–2027 | 4,985 | **100.00 %** |

Team-season coverage, all rating/standings sources:

| Season | ESPN D1 | ESPN API standings | Torvik | CBBD (adj non-null) | KenPom | Massey (teams × weeks) |
|---|---|---|---|---|---|---|
| 2010 | 349 | 286 | 347 | 335 (0) | — | 357 × 20 |
| 2011 | 350 | 286 | 345 | 346 (0) | — | 349 × 20 |
| 2012 | 348 | 296 | 345 | 350 (0) | — | 346 × 20 |
| 2013 | 349 | 288 | 347 | 349 (0) | — | 348 × 21 |
| 2014 | 352 | 315 | 351 | 351 (348) | — | 351 × 21 |
| 2015 | 353 | 327 | 351 | 351 (348) | — | 351 × 20 |
| 2016 | 352 | 327 | 351 | 351 (348) | — | 352 × 20 |
| 2017 | 352 | 327 | 351 | 351 (347) | 351 | 351 × 20 |
| 2018 | 352 | 339 | 351 | 351 (348) | 351 | 353 × 20 |
| 2019 | 356 | 341 | 353 | 353 (350) | 353 | 354 × 21 |
| 2020 | 355 | 341 | 353 | 353 (351) | **—** | 353 × 18 |
| 2021 | 348 | 302 | 347 | 347 (345) | 357 | 358 × 18 |
| 2022 | 358 | 320 | 358 | 358 (356) | 358 | 358 × 20 |
| 2023 | 363 | 363 | 363 | 363 (361) | 363 | 365 × 19 |
| 2024 | 363 | 362 | 362 | 362 (362) | 362 | **—** |
| 2025 | 364 | 364 | 364 | 364 (364) | 364 | — |
| 2026 | 365 | 365 | 365 | 365 (365) | 365 | — |
| 2027 | 365 | 365 | 365 | 365 (365) | **—** | — |

**Every season 2010–2027 has at least two independent point-valued team ratings
except 2010–2013**, which have Torvik + CBBD Elo/SRS but no CBBD adjusted
efficiency (that series starts in 2014) and no KenPom.

### 2.7 Recruiting / portal / draft — `data/mbb/raw/recruiting/`

| Dataset | Files | Classes | Rows | Dupes |
|---|---|---|---|---|
| `on3_player_rankings_<class>` | 18 | 2010–2027 | 5,114 | 2 |
| `on3_team_rankings_<class>` | 18 | 2010–2027 | 4,162 | 0 |
| `player_rankings_<class>` (247) | 18 | 2010–2027 | 900 | 0 |
| `team_rankings_<class>` (247) | 17 | **2011–2027** | 822 | 0 |
| `portal_<class>` (247) | 8 | 2019–2026 | 692 | 1 |
| `nba_draft` | 1 | 2010–2026 | 1,013 | 0 on `(year, round, pick)` |

On3 players carry `committed_to` for 75.9 % of rows, and **100 % of those
resolve to an ESPN team id** through the crosswalk — the 24 % without a
commitment are uncommitted or pro-bound, which is correct, not a join failure.

### 2.8 NCAA official — `data/mbb/raw/ncaa/`

| Dataset | Seasons on disk | Rows | Contests | Dupes |
|---|---|---|---|---|
| `games_<season>` | 2019, **2024**, 2026 | 6,089 | 6,089 | 0 |
| `pbp_<season>` | 2019, **2024**, 2026 | 125,565+ | 248+ | 0 on `(contest_id, event_idx)` |
| `box_<season>` | 2019, 2026 | 6,090 | 248 | **318** — see §6.1 |
| `officials_<season>` | 2019, 2026 | 657 | 219 | 0 |

**In-flight — status only, not audited:** a background harvester is writing
NCAA 2024. `games_2024.parquet` already holds the complete season game list
(**5,729 contests, 2023-11-06 → 2024-04-08, 0 duplicates, 2 null scores**) and
`pbp_2024.parquet` is growing (140 contests at the time of the audit). Likewise
`data/mbb/raw/cbbd/substitutions_2024.parquet` has landed from another agent.
Neither is included in the coverage figures above, and
`docs/reports/cbbd.md` was deliberately left untouched.

Sampled coverage is tiny by design (248 of ~103,000 harvestable games); see
`docs/reports/ncaa-official.md` §6 for the backfill cost model.

### 2.9 Crosswalk — `data/mbb/raw/crosswalk/`

| File | Rows | Natural key | Dupes |
|---|---|---|---|
| `teams.parquet` | 5,822 | `(source, source_id, source_name)` | **0** |
| `players.parquet` | 139,385 | `(source, source_id, season, source_name)` | 236 |

`(source, source_name)` alone shows 370 collisions and `(source, source_id)`
shows 2,847 — both expected and both benign: CBBD ships several internal ids
for the same defunct school name, and name-keyed sources have a null
`source_id`. **Use all three columns.** On the player side,
`(source, source_id, season)` shows 7,487 collisions, almost entirely
`247_portal` rows with a null `source_id`; 236 remain with a real id, which are
near-duplicate name spellings of the same transfer (`EJ Neal` / `EJ Neal Jr.`).

Live spot-check of the crosswalk in anger (not a re-run of its own audit):

| Join attempted | Rate |
|---|---|
| SBRO `home_team` / `road_team` → ESPN id, all 62,603 games | **100.0 % / 100.0 %** |
| CBBD `homeTeamId` / `awayTeamId` → ESPN id, all 184,684 line rows | **100.0 % / 100.0 %** |
| Torvik `team` → ESPN id, `ratings/torvik_team_results` | **100.0 %** |
| Massey `team` → ESPN id, 97,691 team-weeks | 99.52 % |
| KenPom `team` → ESPN id, 3,224 team-seasons | 99.91 % |
| NCAA `home_team_id` / `away_team_id` → ESPN id (2019 + 2026 samples) | 100 % |

---

## 3. Sample integration join — the end-to-end proof

`scripts/sample_join.py`, committed and re-runnable:

```bash
python3 scripts/sample_join.py                                        # 2025-01-20..26
python3 scripts/sample_join.py --season 2019 --start 2019-02-01 --end 2019-02-02
python3 scripts/sample_join.py --all-games --out /tmp/joined.parquet
```

It takes the ESPN schedule as the spine and left-joins ESPN pbp, Torvik
`team_results` (both teams' `adjoe`/`adjde`/`barthag`/`adjt`/`wab`), CBBD lines
and SBRO lines, all through `crosswalk/teams.parquet`, and emits one tidy row
per game with a single home-relative `spread_home` plus the `spread_source` it
came from.

### Result — season 2025, 2025-01-20 … 2025-01-26

| Leg | Joined |
|---|---|
| ESPN schedule (spine) | 340 / 340 (100.0 %) |
| final score present | 340 / 340 (100.0 %) |
| ESPN pbp | 340 / 340 (100.0 %) |
| Torvik `adjoe`/`adjde`, home team | 340 / 340 (100.0 %) |
| Torvik `adjoe`/`adjde`, away team | 340 / 340 (100.0 %) |
| Torvik, **both** teams | 340 / 340 (100.0 %) |
| CBBD closing spread | 340 / 340 (100.0 %) |
| SBRO closing spread | 0 / 340 (archive ends at 2022) |
| ESPN pbp spread (`available=True` only) | **0 / 340** (the 2024-26 placebo, §5) |
| **FULLY JOINED** (scores + both ratings + a line) | **340 / 340 — 100.0 %** |

Orientation sanity on the joined frame:
`corr(home_margin, −spread_home) = +0.618`, `mean(home_margin + spread_home) =
−0.83` (no sign error), and `corr(torvik_margin_proj, −spread_home) = +0.916` —
the Torvik ratings and the market agree on which side is better, which is the
real test that the *ratings* leg joined to the right teams and not merely to
*some* teams.

Including the three games against non-D1 opponents (`--all-games`) the rate is
**340 / 343 = 99.1 %**; those three have no Torvik rating and no line by
construction, and the script prints each one with its reason.

### Control run — season 2019, 2019-02-01 … 2019-02-02

**162 / 162 = 100 %** fully joined, with *all four* line sources present:
SBRO 162/162, CBBD 162/162, ESPN pbp 149/162 (= the 92 % of games that have
pbp at all). `corr(torvik_margin_proj, −spread_home) = +0.932`.

---

## 4. Cross-source agreement — three known games

Scores are shown as (home, away) from the ESPN schedule's perspective; every
other source is re-oriented onto it via the crosswalk. `spread_home_rel` is
**home-relative, negative = home favored**.

### 4.1 Game A — 2025 national title, 2025-04-07, Florida @ Houston (ESPN `401746082`)

| Source | Key | home | away | spread (home-rel) | Note |
|---|---|---|---|---|---|
| ESPN schedule | `id=401746082` | 63 | 65 | — | reference, neutral site |
| ESPN pbp | 448 plays | 63 | 65 | (−2.5) | `home_team_spread=2.5`, **`available=False` → placeholder** |
| Torvik schedule | `FloridaHouston4-7` | 63 | 65 | — | model line, not market: `Houston −3.5, 70-67 (64 %)` |
| CBBD lines [ESPN BET] | `gameId=209751` | 63 | 65 | **+1.5** | O/U 140.5, `spreadOpen` 1.5 → Florida −1.5 |
| SBRO | — | — | — | — | out of range (archive ends 2022) |
| NCAA official | — | — | — | — | 2025 not in the sample |

**Scores: unanimous, 63–65.** One real market line exists and it is a single
book. The ESPN pbp "spread" here is the fictitious 2.5 and must be discarded.

### 4.2 Game B — 2019-02-02, UC Santa Barbara @ Hawai'i (ESPN `401087260`)

| Source | Key | home | away | spread (home-rel) | Note |
|---|---|---|---|---|---|
| ESPN schedule | `id=401087260` | 54 | 75 | — | reference |
| ESPN pbp | 299 plays | 54 | 75 | **−3.5** | `home_team_spread=3.5`, `available=True` |
| Torvik schedule | `UC Santa BarbaraHawaii2-2` | 54 | 75 | — | `Hawaii −3.1, 69-66 (63 %)` |
| CBBD [teamrankings] | `gameId=40028` | 54 | 75 | **−3.5** | O/U 136.0 |
| CBBD [numberfire] | `gameId=40028` | 54 | 75 | **−3.5** | O/U 136.5 |
| SBRO close | `CalSantaBarb@Hawaii` | 54 | 75 | **−3.5** | total 136.5, open −3.5 |
| NCAA official | `contest=1614820` | 54 | 75 | — | attendance 6,060 |

**Scores: unanimous across six sources, 54–75. Spreads: all four line sources
at exactly −3.5, max pairwise difference 0.00.** This is the clean case.

### 4.3 Game C — 2026-12-09, Michigan State @ Maryland (ESPN `401921886`, season 2027)

| Source | Key | home | away | spread (home-rel) | Note |
|---|---|---|---|---|---|
| ESPN schedule | `id=401921886` | 66 | 76 | — | reference |
| ESPN pbp | 539 plays | 66 | 76 | **+3.5** | `home_team_spread=−3.5`, `available=True` |
| ESPN API `events` | `event=401921886` | 66 | 76 | — | `STATUS_FINAL` |
| Torvik schedule | `Michigan St.Maryland12-9` | 66 | 76 | — | `Michigan St. −3.7, 75-71 (64 %)` |
| CBBD [Draft Kings] | `gameId=375743` | 66 | 76 | **+3.5** | O/U 143.5, open +3.5 |
| CBBD [Bovada] | `gameId=375743` | 66 | 76 | **+4.0** | O/U 143.0, open +4.5 |

**Scores: unanimous, 66–76. Spreads within 0.50** (3.5 / 3.5 / 4.0) — inside
the ±1.5 tolerance.

### 4.4 The same test at scale

Spot checks are only worth as much as the population behind them, so the three
games were backed by whole-archive comparisons:

| Comparison | Games | Mean diff | MAE | Within ±1.5 | corr |
|---|---|---|---|---|---|
| ESPN pbp (real spreads) vs SBRO close, 2013–2022 | 39,372 | +0.089 | **0.406** | **96.8 %** | +0.981 |
| CBBD vs SBRO close, 2013–2022 | 17,193 | +0.002 | **0.284** | **98.4 %** | +0.994 |
| CBBD vs ESPN pbp (real spreads), 2013–2023 + 2027 | 19,280 | −0.099 | **0.394** | **96.3 %** | +0.971 |
| ESPN schedule vs CBBD **final scores**, all seasons | 88,582 | — | — | — | **0.611 % disagree** |

The 541 score disagreements are not randomly spread: **381 are in 2021 and 80
in 2013**, and almost all are CBBD rows carrying `0–0` for a cancelled game
(§2.4) or a partial score. Filtering CBBD on `homeScore > 0` removes nearly all
of them.

Per-season spread agreement (ESPN pbp vs SBRO) never drops below **93.1 %**
within ±1.5 and reaches 99.4 % in 2021.

---

## 5. The lines-gap question — answered

### 5.1 What ESPN's pbp actually carries

`pbp_<season>.parquet` has four line columns — `game_spread`,
`home_team_spread`, `home_favorite`, `game_spread_available` — repeated on
every play of a game. **There is no total / over-under column in ESPN pbp at
all.**

Measured per season, one row per pbp game:

| Season | pbp games | `game_spread_available = True` | `home_team_spread` non-null | **real** spread % of pbp games | real % of full schedule |
|---|---|---|---|---|---|
| 2010 | 3,836 | 0 | 0 | 0 % | 0 % |
| 2011 | 3,469 | 0 | 0 | 0 % | 0 % |
| 2012 | 3,448 | 0 | 0 | 0 % | 0 % |
| 2013 | 3,895 | 2,766 | 2,766 | 71.0 % | 47.6 % |
| 2014 | 5,084 | 3,497 | 3,497 | 68.8 % | 58.8 % |
| 2015 | 5,280 | 3,675 | 3,675 | 69.6 % | 62.0 % |
| 2016 | 5,390 | 3,777 | 3,777 | 70.1 % | 64.1 % |
| 2017 | 5,479 | 3,775 | 3,775 | 68.9 % | 63.3 % |
| 2018 | 5,645 | 3,942 | 3,942 | 69.8 % | 65.7 % |
| 2019 | 5,474 | 5,094 | 5,094 | 93.1 % | 84.2 % |
| 2020 | 5,394 | 5,023 | 5,023 | 93.1 % | 87.1 % |
| 2021 | 4,015 | 3,723 | 3,723 | 92.7 % | 86.9 % |
| 2022 | 5,830 | 5,296 | **5,830** | 90.8 % | 88.6 % |
| 2023 | 6,116 | 5,510 | **6,116** | 90.1 % | 88.0 % |
| **2024** | 6,151 | **0** | **6,151** | **0 %** | **0 %** |
| **2025** | 6,136 | **0** | **6,136** | **0 %** | **0 %** |
| **2026** | 6,275 | **0** | **6,275** | **0 %** | **0 %** |
| 2027 | 2,114 | 1,694 | 1,694 | 80.1 % | 27.5 %⁴ |

> **`home_team_spread` is a 2.5 placeholder wherever `game_spread_available` is
> `False`.** In seasons 2024, 2025 and 2026 it takes exactly one distinct value
> — `2.5` — across all 18,562 games. In 2022 and 2023 the 534 and 606 games
> with `available = False` are likewise all 2.5, while the games with
> `available = True` span 129 and 117 distinct values. **Always filter
> `game_spread_available == True` before reading this column.** Also note
> `home_favorite` is null for 21,557 games and is `True` for 53,656 of the
> remaining 67,474 — do not rely on it either.

### 5.2 Sign convention — ESPN is inverted

Validated against 39,372 overlapping games:

| Reading | Mean diff vs SBRO `spread_close` | MAE | Within ±1.5 | corr |
|---|---|---|---|---|
| `+home_team_spread` | +9.826 | 15.420 | 3.8 % | **−0.981** |
| **`−home_team_spread`** | **+0.089** | **0.406** | **96.8 %** | **+0.981** |

So ESPN's `home_team_spread` is **positive when the home team is favored** —
the opposite of the betting convention used by SBRO (`spread_close`) and CBBD
(`spread`), both of which are negative-when-home-favored (CBBD confirmed
independently: `mean(home_margin + spread) = +0.004` over 68,805 games). Negate
ESPN's column on the way in; `scripts/sample_join.py` does.

### 5.3 CBBD's coverage of the gap

| Season | games listed | games with a spread | with a total | with `spreadOpen` | providers |
|---|---|---|---|---|---|
| 2013–2018 | ~6,000 | 3,929–4,050 (66–69 %) | 2,719–4,048 | 0 | numberfire, teamrankings, consensus |
| 2019 | 6,066 | 5,556 (91.8 %) | 5,561 | 0 | same |
| 2020 | 5,856 | 5,388 (93.4 %) | 5,388 | 0 | same |
| 2021 | 5,282 | 4,190 (97.8 %) | 4,193 | 0 | same |
| 2022 | 6,387 | 5,562 (93.1 %) | 5,577 | 0 | consensus, teamrankings |
| 2023 | 6,261 | 5,789 (92.5 %) | 5,842 | 0 | **ESPN BET**, teamrankings, consensus |
| **2024** | 6,249 | 5,311 (85.0 %) | 5,310 | **0** | **ESPN BET only** |
| **2025** | 6,299 | 5,440 (86.4 %) | 5,438 | **1,810** | **ESPN BET only** |
| **2026** | 6,318 | 5,754 (91.1 %) | 5,753 | 5,732 | Bovada, Draft Kings, ESPN BET |
| 2027 | 6,073 | 1,816 (29.5 %)⁴ | 1,816 | 1,816 | Bovada, Draft Kings |

### 5.4 Union coverage, and the verdict

Share of **D1-vs-D1** ESPN schedule games with a closing spread from *any*
source (SBRO ∪ CBBD ∪ real ESPN pbp), joined on team ids + date ±1 day:

| Season | D1 games | SBRO | CBBD | ESPN pbp | **any** | **%** |
|---|---|---|---|---|---|---|
| 2010 | 5,391 | 3,596 | — | — | 3,596 | 66.7 % |
| 2011 | 5,389 | 3,678 | — | — | 3,678 | 68.3 % |
| 2012 | 5,410 | 3,661 | — | — | 3,661 | 67.7 % |
| 2013 | 5,470 | 3,819 | 4,006 | 2,765 | 4,228 | 77.3 % |
| 2014 | 5,510 | 3,778 | 3,893 | 3,488 | 3,902 | 70.8 % |
| 2015 | 5,501 | 3,872 | 3,989 | 3,672 | 4,003 | 72.8 % |
| 2016 | 5,471 | 3,863 | 3,959 | 3,773 | 3,982 | 72.8 % |
| 2017 | 5,523 | 3,897 | 3,972 | 3,770 | 4,006 | 72.5 % |
| 2018 | 5,542 | 3,941 | 4,035 | 3,937 | 4,072 | 73.5 % |
| 2019 | 5,607 | 5,467 | 5,537 | 5,094 | 5,599 | **99.9 %** |
| 2020 | 5,331 | 5,201 | 5,323 | 5,020 | 5,326 | **99.9 %** |
| 2021 | 3,947 | 3,871 | 3,931 | 3,723 | 3,936 | **99.7 %** |
| 2022 | 5,485 | 5,367 | 5,459 | 5,292 | 5,477 | **99.9 %** |
| 2023 | 5,749 | — | 5,732 | 5,510 | 5,732 | **99.7 %** |
| **2024** | 5,732 | — | 5,307 | **0** | 5,307 | **92.6 %** |
| **2025** | 5,769 | — | 5,435 | **0** | 5,435 | **94.2 %** |
| **2026** | 5,767 | — | 5,755 | **0** | 5,755 | **99.8 %** |
| 2027 | 5,474 | — | 1,705 | 1,694 | 1,821 | 33.3 % (**86.1 % of the 2,114 games played**) |

> ### Verdict: **partially — and not for the reason the question assumes.**
>
> **ESPN contributes nothing to 2024–2026.** Its pbp spread column is 100 %
> placeholder in exactly those three seasons, and it carries no total at any
> time. The useful ESPN spread history is 2013–2023 and the live 2027 season,
> and over that range it agrees with SBRO to a 0.41-point MAE.
>
> **CBBD alone covers 2023–2027**, and on *level of the number* it does so
> adequately: **92.6 %, 94.2 %, 99.8 %** of D1-vs-D1 games for 2024/2025/2026
> and 86.1 % of games played so far in 2027, agreeing with SBRO to a
> 0.28-point MAE over the 17,193 games where both exist. For "what was the
> spread on this game", 2023–2027 is covered.
>
> **It is *not* adequate for market-microstructure work.** 2024 and 2025 are a
> **single book** (ESPN BET), so there is no consensus, no line shopping and no
> dispersion signal; `spreadOpen` does not exist at all before 2025 and covers
> only 1,810 of 6,299 games in 2025, so closing-line value is reliably
> computable only for **2026–2027**. CBBD's `spread` is also not labelled a
> *closing* number — its 0.28 MAE against SBRO closes is the only evidence it
> behaves like one, and that evidence stops at 2022.
>
> **The honest residual gap is 2024–2025 multi-book / opening lines**, ~11,500
> games. Options, cheapest first: (a) keep running the Track-A Odds API pull on
> a schedule and accrue closes forward (free, 8 books, builds forward only);
> (b) harvest ESPN's `summary?event=` `pickcenter` block, which carries a real
> DraftKings line per game and is back-fillable — `data/raw/espn/` already
> holds 322 such JSON files and `hoops.odds` already parses the shape;
> (c) pay for The Odds API historical tier or a one-off 2024–2025 NCAAB
> closing-line dataset.

---

## 6. Anomalies to act on

Ranked by how much damage they do if unnoticed.

### 6.1 ESPN pbp `home_team_spread` is a 2.5 placeholder for all of 2024–2026 — **critical**

18,562 games (2024: 6,151; 2025: 6,136; 2026: 6,275) carry `home_team_spread =
2.5` and `game_spread_available = False`, plus 1,140 more in 2022–2023. A model
that reads the column without the flag gets a constant, and a model that also
gets the sign wrong (§5.2) gets a constant with the wrong sign. **Action:**
always `WHERE game_spread_available IS TRUE`, and negate.

### 6.2 NCAA `box_<season>` leaks overtime period rows as pseudo-players — **real parser bug**

`box_2026.parquet` has **335 rows of 4,900 (6.8 %, 14 of 198 contests)** whose
`player` value is a period label — `1stOT` or `2ndOT` — with a blank jersey and
real-looking stat lines; `box_2019.parquet` has 19 such rows in 1 contest. The
overtime per-period split tables are being appended as if they were players, so
a naive `groupby(player).sum()` double-counts OT. They survive the existing
`is_team` filter (`is_team = False` on all of them) but are caught by the
crosswalk's "require a non-blank jersey" rule. **Action:** fix
`hoops.scrape.ncaa`'s box parser to key on the period table it is reading, or
at minimum drop rows whose `player` matches `^\d+(st|nd|rd|th)(OT|Half)$`.
Worth doing before the 2024 backfill lands 5,729 contests' worth.

### 6.3 15 duplicate games in the ESPN schedule — **small but exact**

Same date, same unordered team pair, two different `id`s:

| Season | Date | Matchup | Scores | Verdict |
|---|---|---|---|---|
| 2012 | 2011-11-11 | Central Connecticut @ Yale | 69–73 **and** 69–73 (`313150043`, `400207381`) | true duplicate; keep one |
| 2013 | 2013-02-09 | Houston Christian @ New Orleans | 75–68 **and** 75–68 (`400419060`, `330402443`) | true duplicate; keep one |
| 2021 | 2020-12-19 | Kansas Christian @ Kansas City | 36–95 **and** 42–98 (`401270453/4`) | two *different* scores for one date — one is wrong |
| 2027 | 2026-12-21 → 2027-03-18 | 76 rows of `TBD` vs `TBD` | 0–0 | tournament bracket placeholders |

The 2012/2013 pairs are the legacy-id / modern-id double-listing ESPN
occasionally leaves behind (note the `3xxxxxxxx` vs `4xxxxxxxx` id forms).
**Action:** dedupe the schedule on `(game_date, sorted(home_id, away_id))`
keeping the higher `id`, and drop `home_display_name == 'TBD'`.

### 6.4 Massey team names carry a stray `"I"` — **cheap fix, costs 468 team-weeks**

18 team spellings in `massey_composite_*` / `massey_consensus` end in padded
whitespace plus `I` — `'Utah Val St      I'`, `'NJIT             I'`,
`'CS Bakersfield   I'` — the Division column bleeding into the name slice.
All 18 are Massey-`Ind` (Independent) schools, and all 468 affected rows fail
the crosswalk, which is the entire 0.48 % miss rate. Seasons hit: 2010 (176),
2011 (93), 2012 (80), 2013 (42), 2014 (21), 2015 (20), 2023 (36).
**Action:** strip a trailing `\s+I$` in `hoops.scrape.ratings`' Massey parser
(or add the 18 spellings to `team_aliases.json` under a `massey` table).

### 6.5 Torvik `rosters_2010` has 144 fully duplicated rows — **isolated**

`rosters_2010.parquet`: 5,090 rows, **353 duplicate `player_id`s of which 144
are byte-identical duplicate rows**. Every other season is 0–61 duplicate ids
and ≤11 identical rows, and 2017–2027 are clean. Looks like a double-append of
one upstream page. **Action:** `drop_duplicates()` on read, or re-fetch 2010
with `--refresh`.

### 6.6 Seasons whose coverage is genuinely below expectation

| What | Season(s) | Expected | Actual | Status |
|---|---|---|---|---|
| ESPN pbp | 2010–2013 | ~95 % | **60–67 %** | upstream; documented in `espn-bulk.md`. Weight or filter on pbp availability, don't assume a full slate |
| ESPN pbp substitutions | 2010 – 2025-02-11 | — | **zero sub events** | upstream; NCAA official pbp has them back to 2009 (the whole point of that harvest) |
| CBBD adjusted efficiency | 1950–2013 | — | **SRS + Elo only** | `/ratings/adjusted` starts at 2014 |
| KenPom | **2020** | present | **absent from the mirror** | the mirror skipped the no-tournament year |
| Torvik player/game advanced stats | 2008–2026 | 20 seasons | **2027 only** | AWS WAF year-scoped block |
| Massey composite | 2024–2027 | — | **source retired** | ends at 2023, unfixable |
| SBRO | 2023–2027 | — | **archive frozen** | ends at 2022, unfixable |
| 247 team rankings | **2010** | present | **page retired** | On3 covers the class with 286 teams |
| ESPN rosters | 2010–2024 | 15 seasons | **2025–2027 only** | missing upstream (confirmed 404 on all 15) |
| ESPN API standings | 2003–2013 | ~350 teams | **252–296** | ESPN's own history |
| Torvik 2027 snapshot in `ratings/` | 2027 | current | **2026-11-15, 3–4 games in** | use `torvik/team_results_2027.parquet` instead, which is current |

### 6.7 Score conventions that are *not* bugs but will look like them

| Convention | Where | Scale |
|---|---|---|
| **0–0 means not played** | ESPN `schedule_*` | 4,094 rows — 6–33 per completed season (all `STATUS_CANCELED`/`STATUS_POSTPONED`, never `status_type_completed = True`) plus 4,030 future 2027 games. **Filter on `status_type_completed`.** |
| **2–0 means forfeit** | ESPN `schedule_*` | 14 games — COVID no-contests in 2022 and the New Mexico State program suspension in 2023. No pbp or box exists for them. |
| **0–0 retained for cancelled games** | CBBD `lines_*` | 5,733 games, concentrated in 2021 (992) and 2022 (410). **Filter `homeScore > 0`.** |
| Blowouts below 20 / above 160 points | ESPN, Torvik | 12 games, every one of them against a non-D1 opponent (Grinnell 179–104, Southern 116–12 Champion Christian, …). Real. |
| Half scores pasted into the final | SBRO | 3 games (2017 Morehead/E. Washington 9–11, two 2020-12-30 rows). Already bounded by the parser; see `odds.md` quirk #6. |
| `|spread| > 50` | CBBD | 7 rows, all ESPN BET prices on D1-vs-non-D1 games (Mid-Atlantic Christian @ Liberty −63.5). Real. |
| Torvik `gp = 1` with 0–0 | Torvik `schedule_2021` | 1 game (St. Andrews @ VMI, 2020-11-25). A real error, 1 row. |

---

## 7. Reproducing this audit

```bash
# the integration proof (the only committed artefact)
python3 scripts/sample_join.py
python3 scripts/sample_join.py --season 2019 --start 2019-02-01 --end 2019-02-02

# the crosswalk this audit leans on
cd src && python3 -m hoops.crosswalk build
cd src && python3 -m hoops.crosswalk report
cd src && python3 -m hoops.crosswalk conflicts     # must print an empty table
```

The coverage and duplicate figures are all `pyarrow`-column reads over
`data/mbb/raw/`; the only expensive step is the pbp spread sweep (18 files,
five columns, ~3 minutes).
