# ESPN bulk backfill — men's basketball, seasons 2010–2027

Owner: espn-bulk (data agent). Source: the sportsdataverse data releases
(hoopR's nightly ESPN scrape), pulled with `hoops.fetch` via
`scripts/backfill_mbb.py`. Landing zone: `data/mbb/raw/<kind>_<season>.parquet`
(gitignored; everything is re-fetchable). Season N = the (N−1)–N season, so
2027 is the in-progress 2026-27 season.

Run date: **2026-12-11**. Total on disk: **1.2 GB** across 111 files —
18 seasons × 6 downloaded kinds (108) − 15 roster seasons missing upstream
+ 18 derived `teams_<season>` files. A re-run downloads nothing (verified).

## 1. What landed — rows / distinct games per file

`rows / games` = parquet row count / distinct `game_id` (for `schedule`, the
`id` column, one row per game). `pbp %` is pbp games ÷ scheduled games — the
real play-by-play coverage of the season.

| Season | schedule | team_box | player_box | pbp | shots | rosters | teams (D1) | pbp % |
|---|---|---|---|---|---|---|---|---|
| 2010 | 5,761 / 5,761 | 11,496 / 5,748 | 149,692 / 5,569 | 1,271,470 / 3,836 | 588,378 / 3,836 | — | 349 | 66.6% |
| 2011 | 5,771 / 5,771 | 11,508 / 5,754 | 146,552 / 5,556 | 1,131,683 / 3,469 | 523,999 / 3,469 | — | 350 | 60.1% |
| 2012 | 5,776 / 5,776 | 11,518 / 5,759 | 148,383 / 5,603 | 1,118,161 / 3,448 | 515,845 / 3,448 | — | 348 | 59.7% |
| 2013 | 5,817 / 5,817 | 11,598 / 5,799 | 152,419 / 5,735 | 1,257,727 / 3,895 | 580,497 / 3,895 | — | 349 | 67.0% |
| 2014 | 5,948 / 5,948 | 11,850 / 5,925 | 182,736 / 5,932 | 1,670,308 / 5,084 | 784,865 / 5,084 | — | 352 | 85.5% |
| 2015 | 5,932 / 5,932 | 11,854 / 5,927 | 182,630 / 5,930 | 1,737,302 / 5,280 | 803,389 / 5,280 | — | 353 | 89.0% |
| 2016 | 5,893 / 5,893 | 11,762 / 5,881 | 182,524 / 5,884 | 1,803,531 / 5,390 | 851,494 / 5,390 | — | 352 | 91.5% |
| 2017 | 5,960 / 5,960 | 11,844 / 5,922 | 182,413 / 5,921 | 1,818,853 / 5,479 | 857,941 / 5,479 | — | 352 | 91.9% |
| 2018 | 6,003 / 6,003 | 12,004 / 6,002 | 186,065 / 6,002 | 1,827,395 / 5,645 | 860,585 / 5,645 | — | 352 | 94.0% |
| 2019 | 6,049 / 6,049 | 12,094 / 6,047 | 185,819 / 6,047 | 1,787,332 / 5,474 | 839,915 / 5,474 | — | 356 | 90.5% |
| 2020 | 5,767 / 5,767 | 11,514 / 5,757 | 181,646 / 5,766 | 1,746,980 / 5,394 | 818,482 / 5,394 | — | 355 | 93.5% |
| 2021 | 4,285 / 4,285 | 8,566 / 4,283 | 134,912 / 4,285 | 1,296,252 / 4,015 | 608,140 / 4,015 | — | 348 | 93.7% |
| 2022 | 5,976 / 5,976 | 11,930 / 5,965 | 191,548 / 5,965 | 1,860,561 / 5,830 | 873,219 / 5,830 | — | 358 | 97.6% |
| 2023 | 6,261 / 6,261 | 12,440 / 6,220 | 196,589 / 6,221 | 1,957,375 / 6,116 | 920,595 / 6,116 | — | 363 | 97.7% |
| 2024 | 6,249 / 6,249 | 12,480 / 6,240 | 198,586 / 6,241 | 2,004,997 / 6,151 | 957,173 / 6,151 | — | 363 | 98.4% |
| 2025 | 6,299 / 6,299 | 12,572 / 6,286 | 207,613 / 6,290 | 2,190,101 / 6,136 | 936,510 / 6,136 | 13,056 | 364 | 97.4% |
| 2026 | 6,318 / 6,318 | 12,598 / 6,299 | 196,876 / 6,300 | 2,915,731 / 6,275 | 991,836 / 6,275 | 12,438 | 365 | 99.3% |
| 2027 | 6,153 / 6,153 | 4,244 / 2,122 | 66,620 / 2,123 | 1,023,083 / 2,114 | 339,056 / 2,114 | 12,702 | 365 | 34.4% |

Reading notes:

- **2027 is in progress** — the schedule is full-season, the box/pbp/shots
  files cover only games played through the snapshot (2,114 games, 34%).
  Those files were already on disk from the 2026-12-10 deploy and were left
  alone by the backfill (skip-if-exists); upstream had refreshed them since,
  so re-pull 2027 with `--refresh` before using it (see §4).
- **pbp thins out before 2014.** 2011–2013 have play-by-play for only ~60–67%
  of scheduled games, 2010 66.6%; coverage crosses 90% in 2015–16 and 97%+
  from 2022. Anything RAPM-like should weight/filter on pbp availability per
  season rather than assume a full slate.
- `shots` is derived from pbp upstream — its game count matches pbp exactly in
  every season, so it adds no games, only shot coordinates.
- `team_box` is 2 rows/game; `player_box` games occasionally exceeds
  `team_box` games by 1–10 (box rows exist for a few games with no team row).
- `teams_<season>` is the derived D1 reference set (`fetch.build_teams`),
  349–365 teams/season, built from conference-game membership plus carry-over
  from the prior season's file. 2010 is the chain's root, so it has no
  prior-season union.

## 2. Substitution events in pbp — the hypothesis holds

Detection: case-insensitive match of `enters the game|substitution|subs`
against `type_text` **and** `text` over every pbp row. Every hit found is
`type_text == "Substitution"`; no other wording appears in any season.

| Season | has subs | sub events | first sub date | games with subs / pbp games |
|---|---|---|---|---|
| 2010 | False | 0 | — | 0 / 3,836 |
| 2011 | False | 0 | — | 0 / 3,469 |
| 2012 | False | 0 | — | 0 / 3,448 |
| 2013 | False | 0 | — | 0 / 3,895 |
| 2014 | False | 0 | — | 0 / 5,084 |
| 2015 | False | 0 | — | 0 / 5,280 |
| 2016 | False | 0 | — | 0 / 5,390 |
| 2017 | False | 0 | — | 0 / 5,479 |
| 2018 | False | 0 | — | 0 / 5,645 |
| 2019 | False | 0 | — | 0 / 5,474 |
| 2020 | False | 0 | — | 0 / 5,394 |
| 2021 | False | 0 | — | 0 / 4,015 |
| 2022 | False | 0 | — | 0 / 5,830 |
| 2023 | False | 0 | — | 0 / 6,116 |
| 2024 | False | 0 | — | 0 / 6,151 |
| 2025 | True | 195,930 | 2025-02-11 | 1,586 / 6,136 |
| 2026 | True | 829,632 | 2025-11-03 | 6,275 / 6,275 |
| 2027 | True | 301,488 | 2026-11-01 | 2,114 / 2,114 |

**The 2025-02-12 cutoff is confirmed, to the day.** Per-date game counts in
`pbp_2025.parquet`:

| game date | pbp games | games with subs |
|---|---|---|
| 2025-02-05 … 02-10 | 302 | 0 |
| 2025-02-11 | 37 | 1 |
| 2025-02-12 | 44 | 44 |
| 2025-02-13 onward | every date | 100% |

- Before 2025-02-11: 4,514 games, **zero** sub events.
- On/after 2025-02-12: 1,585 games, **1,585** with subs (100.0%).
- 2025-02-11 is the switch-on day: 1 of 37 games (a late game) already carries
  subs, the rest don't.
- 2026 and 2027 are 100% — every pbp game in those files has sub events.

Consequence for modelling: **true on/off lineup state is only available from
2025-02-12 forward** (≈1,586 games in season 2025, then all of 2026 and 2027).
For 2010–2024 and the first 73% of season 2025 there is no stint information in
ESPN pbp at all — lineups have to be inferred from box-score minutes or that
era has to be modelled without them.

## 3. Missing upstream (every URL tried)

Only one kind is missing, and it's a genuine upstream gap: the mens `rosters`
release holds **2025, 2026, 2027 only**. All 15 earlier seasons 404:

```
https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_mens_college_basketball_rosters/rosters_2010.parquet  → HTTP 404
...same URL pattern for 2011 … 2024 (15 files total)             → HTTP 404
```

Confirmed against the release asset listing
(`GET /repos/sportsdataverse/sportsdataverse-data/releases/tags/espn_mens_college_basketball_rosters`):
assets are `rosters_{2025,2026,2027}.{csv,parquet,rds}` and nothing older.

Everything else requested exists upstream for all 18 seasons and downloaded
cleanly — `pbp` (release tag `..._pbp`, file `play_by_play_<y>.parquet`),
`player_box` (`..._player_boxscores`), `team_box` (`..._team_boxscores`),
`schedule` (`..._schedules`, file `mbb_schedule_<y>.parquet`), `shots`
(`..._shots`). For reference, the mens pbp release is also missing 2004 and
2005, and shots is missing 2004/2005 — outside the requested range.

Historical roster bios (height, class year, hometown) therefore need the
ESPN JSON API path (`hoops.scrape.espn roster`) or nothing; see
`docs/DATA-SOURCES.md` §1, which already flags the sportsdataverse `rosters`
parquet as unreliable.

## 4. Refresh / re-run commands

```sh
# full backfill (resume-safe; skips files already on disk, 404s are logged and skipped)
cd /Users/lukemcfaul/Desktop/wbb/cbb-rapm
python3 scripts/backfill_mbb.py --league mbb --start 2010 --end 2027

# re-pull a stale season in place (needed for the live season — files change nightly)
python3 scripts/backfill_mbb.py --league mbb --start 2027 --end 2027 --refresh
# equivalent, via the per-season entry point:
cd src && python3 -m hoops.fetch --league mbb --season 2027 --refresh

# one kind only, e.g. just the shot files
python3 scripts/backfill_mbb.py --league mbb --start 2010 --end 2027 --kinds shots
```

`scripts/backfill_mbb.py` is a thin loop over `hoops.fetch` — same URLs, same
downloader, same `teams_<season>` derivation; it adds only range iteration,
skip-if-present, and continue-on-404 with a missing-file summary at the end.
`hoops.fetch`'s own behaviour is unchanged.
