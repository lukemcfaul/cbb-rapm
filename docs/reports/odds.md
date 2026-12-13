# Betting lines — live multi-book odds + historical closing lines

**Module:** `src/hoops/scrape/lines.py` (+ `src/hoops/scrape/theodds.py`) · **Output:** `data/mbb/raw/lines/`
**Built:** 2026-12-12 · **Scope:** men's CBB. Season N = the (N-1)–N season.

**Headline:** the Sportsbookreviewsonline closing-line archive is **recovered in
full — 15 seasons, 2008 through 2022, 62,603 games** with open/close spread,
total, moneyline and 2nd-half line. The live site is dead; every workbook came
off the Wayback Machine. The Odds API key **works** (497/500 credits left) and
now writes tidy current multi-book lines, 8 books deep.

| Track | Source | Output | Rows | Status |
|---|---|---|---|---|
| A — live | The Odds API `/v4/.../odds` | `theodds_current.parquet` | 3,086 (97 games × 8 books × 3 markets) | ✅ working |
| B — history | SBRO workbooks via Wayback | `sbro_2008.parquet` … `sbro_2022.parquet` | 62,603 games | ✅ 2008–2022, archive ends there |

---

## Track A — The Odds API

**Status: working.** `THEODDS_API_KEY` is present in `.env` and authenticates.

- `GET /v4/sports` — 200, 75 sports. Both CBB keys live and `active: true`:
  `basketball_ncaab` (NCAAB) and `basketball_wncaab` (WNCAAB).
- `GET /v4/sports/basketball_ncaab/odds?regions=us&markets=h2h,spreads,totals&oddsFormat=american`
  — 200. **97 upcoming games, 8 books, 3,086 outcome rows.**
- Books returned: `betmgm`, `betonlineag`, `betrivers`, `bovada`, `draftkings`,
  `fanduel`, `lowvig`, `mybookieag`.

**Quota: 2 live HTTP requests spent in total (well under the 10-request budget).**
`/sports` is free; the one odds call cost 3 credits (1 per market × 1 region).

| Header | Value |
|---|---|
| `x-requests-remaining` | **497** |
| `x-requests-used` | 3 |
| `x-requests-last` | 3 |

No historical endpoint was touched — `/v4/historical/...` is paid-tier only and
would burn 10 credits per date.

### Bug fixed in `theodds.py`

The docstring promised "Remaining quota is echoed in the `x-requests-remaining`
response header (printed after each call)" but nothing captured or printed it —
`base.Client.get` returns only the response body, so the headers were discarded.
Fixed by attaching a `requests` response hook to the client session that stashes
every `x-requests-*` header, exposed as `theodds.last_quota()` and printed by
both CLIs. It returns `{}` when the response came from the on-disk cache (so
"no quota shown" now correctly means "no credits spent"). Also added
`--markets` to the `theodds.py` CLI, which previously hard-coded
`spreads,totals` and so could never pull moneylines.

### Schema — `data/mbb/raw/lines/theodds_current.parquet`

One row per (game, book, market, side).

| Column | Type | Notes |
|---|---|---|
| `game` | string | `"{away} @ {home}"` |
| `commence_time` | datetime64[ns, UTC] | tip-off |
| `book` | string | bookmaker key |
| `market` | string | `h2h` (moneyline), `spreads`, `totals` |
| `side` | string | team name for `h2h`/`spreads`; `Over`/`Under` for `totals` |
| `price` | int64 | American odds |
| `point` | float64 | handicap (`spreads`) or line (`totals`); null for `h2h` |
| `fetched_at` | datetime64[us, UTC] | pull time |
| `game_id` | string | API game id — extra, for joining |
| `home_team`, `away_team` | string | extra, for the crosswalk |

Spreads are **side-relative** here, not home-relative: each team's row carries
its own handicap, so the home team's number is the home-relative spread.

Caching is per UTC date, so re-running the same day is free. The current-season
snapshot is a *point-in-time* pull — to build closing-line value you must run it
repeatedly near tip-off and keep the history; nothing in this file is a close.

---

## Track B — Sportsbookreviewsonline historical closing lines

### Where the archive actually is

The live site is **gone**: `https://sportsbookreviewsonline.com/` and every
`/scoresoddsarchives/...` path return **HTTP 404 from Cloudflare** (checked
2026-12-12). `sportsbookreview.com/picks/tools` no longer carries the workbooks
either. **The Wayback Machine is the only surviving source**, and the files are
all there.

Discovery is one CDX call, no scraping:

```
https://web.archive.org/cdx/search/cdx
  ?url=sportsbookreviewsonline.com/scoresoddsarchives/ncaabasketball/*
  &output=json&limit=3000
```

That returns 191 captures; 15 of them are HTTP-200 snapshots of
`ncaa basketball YYYY-YY.xlsx`. We take the **newest 200 capture per file** —
important, because older snapshots of an in-progress season are truncated
mid-year (the 2021-22 file also has a 2022-01-14 capture that stops in January).
Conveniently, Wayback re-crawled the whole directory on **2022-10-20**, after
the last season ended, so every workbook has a complete capture.

Bytes are pulled with the `id_` modifier, which serves the untouched original:

```
https://web.archive.org/web/20221020195705id_/https://sportsbookreviewsonline.com/scoresoddsarchives/ncaabasketball/ncaa%20basketball%202021-22.xlsx
```

Full index (`python3 -m hoops.scrape.lines index`):

| Season | Workbook | Wayback capture | Host in the captured URL |
|---|---|---|---|
| 2008 | `ncaa basketball 2007-08.xlsx` | `20221020195718` | `www.sportsbookreviewsonline.com` |
| 2009 | `ncaa basketball 2008-09.xlsx` | `20221020195658` | `www.` |
| 2010 | `ncaa basketball 2009-10.xlsx` | `20221020195652` | `www.` |
| 2011 | `ncaa basketball 2010-11.xlsx` | `20221020195703` | `www.` |
| 2012 | `ncaa basketball 2011-12.xlsx` | `20221020195720` | `www.` |
| 2013 | `ncaa basketball 2012-13.xlsx` | `20221020195709` | `www.` |
| 2014 | `ncaa basketball 2013-14.xlsx` | `20221020195655` | `www.` |
| 2015 | `ncaa basketball 2014-15.xlsx` | `20221020195724` | `www.` |
| 2016 | `ncaa basketball 2015-16.xlsx` | `20221020195654` | `www.` |
| 2017 | `ncaa basketball 2016-17.xlsx` | `20221020195654` | `www.` |
| 2018 | `ncaa basketball 2017-18.xlsx` | `20221020195704` | `www.` |
| 2019 | `ncaa basketball 2018-19.xlsx` | `20221020195655` | `www.` |
| 2020 | `ncaa basketball 2019-20.xlsx` | `20221020195709` | `www.` |
| 2021 | `ncaa basketball 2020-21.xlsx` | `20221020195648` | `www.` |
| 2022 | `ncaa basketball 2021-22.xlsx` | `20221020195705` | `www.` |

**Coverage ends at 2021-22 (season 2022).** There is no
`ncaa basketball 2022-23.xlsx` capture at any status code, and no later file —
SBRO kept publishing NBA/NFL/NCAAF through 2022-23 but **stopped updating the
college-basketball archive after the 2021-22 season**. For 2023+ closing lines
we need a different source (see *Gaps* below).

No GitHub mirror or alternative host was needed — Wayback served all 15 files
directly. Kaggle was skipped (login-walled), as instructed.

Raw workbooks are cached at `data/raw/sbro/ncaab_<season>.xlsx` (7.4 MB total);
the CDX response is cached as `data/raw/sbro/cdx_ncaab_all.json`. `openpyxl
3.1.5` was already installed, so nothing new was added to the environment.

### Workbook format and its quirks

Every one of the 15 workbooks has the **same 11 columns** —
`Date, Rot, VH, Team, 1st, 2nd, Final, Open, Close, ML, 2H` — on `Sheet1`
(2008–2016 also carry empty `Sheet2`/`Sheet3`). **Two rows per game.** The
quirks that matter:

1. **Positional pairing, road first.** Rows come in consecutive pairs: **road
   team first, home team second.** `VH` is `V`/`H` normally and `N`/`N` for
   neutral-site games (~350–600 per season). It is **blank in nine 2013 rows**,
   which is why we pair positionally and only read `VH` to detect neutrality,
   never to order the pair. (A pair explicitly stored `H` then `V` is swapped
   back.) `Rot` is *not* reliable as a key either — 2022 contains rotation
   numbers like `306101`.

2. **`Date` is `MMDD`, no year, no zero padding.** `1109` = Nov 9, `407` =
   Apr 7. Month ≥ 8 → the first calendar year of the season. A few cells are
   typo'd (2011-12 has a lone `7` where its partner row says `323`); the date is
   taken from whichever row of the pair parses, so these are repaired.

3. **`Open`/`Close`/`2H` are positional spread-or-total with no marker.** One
   row of the pair holds the **spread** (always as a *positive* number — the
   favorite's row carries it) and the other holds the **total**. Nothing says
   which. We take the **smaller of the pair as the spread and the larger as the
   total**; when only one of the two is priced we classify by magnitude (< 60 is
   a spread, ≥ 60 a total; < 30 / ≥ 30 for `2H`). The team whose row carries the
   spread is the favorite.

4. **`pk` / `PK` means pick'em → spread 0.** Occasionally written with the vig
   attached (`pk-111`). **`NL` means no line → null.** Stray junk also nulls
   out: `-` (2021 `ML`), `.5+03` (2022 `2H`), `p` (2017 `Open`).

5. **Postponed and cancelled games** appear as full rows with empty scores and
   lines (eight in 2022, e.g. 2022-02-10 UC Davis @ UC San Diego). Rows with
   neither a score nor a line are dropped.

6. **A handful of corrupt cells** split into an impossible pair and are rejected
   by plausibility bounds rather than passed through: 2014-03-11
   N.Carolina A&T @ Howard closes `133 / 134.5` (two totals, no spread); a
   suspended 2020-12-30 George Mason @ UMass closes `68 / -64`; and seven rows
   (mostly 2008-11-30) paste the **full-game total into the `2H` column**
   (`156.5`, and one `696`). Bounds: full-game |spread| ≤ 60 and total in
   [90, 250]; 2H |spread| ≤ 30 and total in [40, 120]. Three games lose a
   full-game line this way and seven lose a 2H total — out of 62,603.

7. **`1st`/`2nd`/`Final` are half scores, `2H` is a betting line.** Easy to
   confuse; renamed on output (`road_h1`/`road_h2` for points, `spread_2h`/
   `total_2h` for the line).

8. **Coverage widens in 2019.** Seasons 2008–2018 carry ~3,500–4,100 games
   (roughly the priced D1 slate); 2019 onwards jumps to ~5,300–5,600 as SBR
   began pricing more low-major games. 2020 stops at **2020-03-11** (COVID) and
   2021 starts late at **2020-11-25**.

### Schema — `data/mbb/raw/lines/sbro_<season>.parquet`

One row per game, 20 columns, 1.3 MB total.

| Column | Type | Notes |
|---|---|---|
| `season` | int64 | 2008–2022 |
| `date` | datetime64[ns] | game date, year reconstructed |
| `road_team`, `home_team` | string | SBRO's squashed names — see below |
| `road_score`, `home_score` | float64 | final; null for the 4 score-less games kept for their lines |
| `spread_close` | float64 | **home-relative: negative = home favored.** 0 = pick'em |
| `total_close` | float64 | closing game total |
| `ml_home`, `ml_road` | float64 | closing American moneyline |
| `spread_open`, `total_open` | float64 | same conventions, opening number |
| `spread_2h`, `total_2h` | float64 | second-half line, home-relative spread |
| `road_h1`, `home_h1` | float64 | 1st-half points |
| `road_h2`, `home_h2` | float64 | 2nd-half points |
| `neutral` | bool | `VH` coded `N`/`N`. **SBRO under-reports this** — the 2019 title game (Texas Tech/Virginia in Minneapolis) is coded `V`/`H`. Trust the schedule table, not this flag |
| `rot` | string | SBRO rotation number, kept for tracing back to the workbook |

### Per-season coverage and QA

`fav agrees with ML` is the integrity check on quirk #3: of games with a
non-zero spread and asymmetric moneylines, the share where the team we assigned
the spread to is also the moneyline favorite. **≥ 99.3 % every season** —
the positional split is sound.

| Season | Games | `spread_close` | `total_close` | `ml` | `2H` | fav agrees with ML | Date range |
|---|---|---|---|---|---|---|---|
| 2008 | 3,523 | 99.9 % | 99.7 % | 98.6 % | 99.6 % | 99.91 % | 2007-11-05 → 2008-04-07 |
| 2009 | 3,478 | 99.5 % | 97.7 % | 98.9 % | 99.4 % | 99.97 % | 2008-11-10 → 2009-04-06 |
| 2010 | 3,719 | 99.1 % | 90.8 % | 97.8 % | 98.7 % | 99.75 % | 2009-11-09 → 2010-04-05 |
| 2011 | 3,790 | 99.7 % | 97.0 % | 99.0 % | 99.1 % | 99.73 % | 2010-11-08 → 2011-04-04 |
| 2012 | 3,769 | 99.8 % | 99.5 % | 99.2 % | 99.6 % | 99.95 % | 2011-11-07 → 2012-04-02 |
| 2013 | 3,940 | 99.9 % | **74.9 %** | 98.2 % | 98.5 % | 99.84 % | 2012-11-09 → 2013-04-08 |
| 2014 | 3,921 | 99.7 % | 88.8 % | 98.6 % | 98.6 % | 99.92 % | 2013-11-08 → 2014-04-07 |
| 2015 | 4,008 | 99.9 % | **71.4 %** | 97.0 % | 98.9 % | 99.92 % | 2014-11-14 → 2015-04-06 |
| 2016 | 4,017 | 100 % | 100 % | 97.4 % | 99.6 % | 99.95 % | 2015-11-13 → 2016-04-04 |
| 2017 | 4,023 | 100 % | 99.9 % | 96.6 % | 99.7 % | 100 % | 2016-11-11 → 2017-04-03 |
| 2018 | 4,077 | 100 % | 99.6 % | 96.2 % | 99.5 % | 99.97 % | 2017-11-10 → 2018-04-02 |
| 2019 | 5,599 | 99.9 % | 99.9 % | 99.5 % | 97.3 % | 99.93 % | 2018-11-06 → 2019-04-08 |
| 2020 | 5,329 | 100 % | 100 % | 99.8 % | 99.7 % | 99.98 % | 2019-11-05 → **2020-03-11** |
| 2021 | 3,931 | 99.9 % | 99.9 % | 96.9 % | 99.4 % | 99.76 % | **2020-11-25** → 2021-04-05 |
| 2022 | 5,479 | 99.9 % | 99.9 % | 97.6 % | 99.6 % | 99.32 % | 2021-11-09 → 2022-04-04 |

The **`total_close` dips in 2013 / 2015 / 2014 / 2010 are real holes in the
source**, not parse failures — those workbooks carry literal `NL` in 996 / 1,149
/ 452 / 374 `Close` cells. `total_open` is worse still in those years (2013 has
2,685 `NL` opens). Closing *spreads* are essentially complete throughout.

### Whole-archive validation

Against the workbooks' own final scores (62,603 games):

- `corr(home_margin, −spread_close)` = **0.623**
- mean `home_margin + spread_close` = **−0.08 points** (no systematic sign or
  orientation error)
- home cover rate **48.4 %**, push rate **2.0 %**
- `total_close` mean **139.5** vs actual points mean **139.9**; over rate **49.0 %**
- Spot checks: 2022 final — `NorthCarolina @ Kansas`, `spread_close −4.0`,
  `total_close 152.0` (Kansas −4, 152 ✅). 2019 final — `TexasTech @ Virginia`,
  `spread_close −2.0`, `total_close 119.5` ✅.
- Ranges after bounds: spread −46 → +35, total 99.5 → 208, 2H spread −25 →
  +25.5, 2H total 53.5 → 100.5. The extremes are real (2014-11-25 BYU 121–85
  Chaminade closed at a 208 total; 2016-12-17 The Citadel @ Virginia Tech at
  192.5).
- Zero duplicate `(season, date, road_team, home_team)` keys; zero null dates.

### Team-name format — needs the Wave-3 crosswalk

SBRO names are **space-stripped and abbreviated, matching neither ESPN nor
Torvik**: `OhioState`, `VaCommonwealth`, `UCSanDiego`, `St.Peter's`,
`AlabamaA&M`, `ArkansasLR`, `No.Colorado`, `E.Washington`, `CSBakersfield`,
`StephenF.Austin`, `TexasA&MCorpus`. **506 distinct strings all-time**,
~295–400 per season. Points for whoever builds the crosswalk:

- **Punctuation is inconsistent and must not be stripped blindly**: periods
  (`St.Bonaventure`), apostrophes (`Mt.St.Mary's`), ampersands (`TexasA&M`),
  hyphens (`USC-Upstate`).
- **Season 2008 uses a different suffix style**: 18 teams end in `St.`
  (`OhioSt.`, `MichiganSt.`, `OregonSt.`) where 2009+ write `State`. Only one
  such name survives after 2008 (`ChicagoSt.`, 2013).
- **Genuine duplicate spellings of the same school** exist across seasons:
  `AlabamaA&M` / `AlabamaAM`, `N.CarolinaA&T` / `N.CarolinaAT`,
  `SCarUpstate` / `SCUpstate` / `USC-Upstate`. **89 strings appear fewer than
  6 times** all-time — that set is where nearly all the aliases and typos live
  and is the right place to start the manual pass.
- **One sort sentinel leaked into the data**: `zzzzNDakotaSt` (5 games) — SBRO
  used a `zzzz` prefix to force rows to the bottom of a sheet.
- **Not every name is D1.** Non-D1 opponents are priced occasionally and appear
  as ordinary rows: `StillmanCollege`, `WestAlabama`, `MetroState`,
  `AlaskaFairbanks`, `PRMayaguez`, `LaSierra`. Expect these to fail the
  crosswalk — that's correct, not a bug.

The Odds API strings are a **different format again** — full school + nickname
(`Alabama Crimson Tide`, `Arkansas-Little Rock Trojans`, `Colorado St Rams`) —
so they need their own crosswalk entries.

---

## Refresh commands

```bash
# Track B — historical closing lines (idempotent; cached workbooks are reparsed,
# nothing re-downloads). ~2 min cold, seconds warm.
cd src && python3 -m hoops.scrape.lines sbro --seasons 2008-2022
cd src && python3 -m hoops.scrape.lines sbro --seasons 2019,2020   # subset
cd src && python3 -m hoops.scrape.lines index                     # 1 CDX call, list the archive

# Track A — live multi-book lines (COSTS CREDITS: 1 per market, cached per UTC day)
cd src && python3 -m hoops.scrape.lines theodds --markets h2h,spreads,totals
cd src && python3 -m hoops.scrape.lines theodds --markets spreads,totals   # 2 credits
cd src && python3 -m hoops.scrape.theodds --league mbb smoke               # key + quota check
```

The SBRO track never needs `--refresh` — the workbooks are frozen 2022 captures.
Wayback **429s readily** on bulk pulls, so the client throttles to 8 s between
requests and retries 429/503 with 20/40/60 s backoff; a cold run of all 15
seasons takes a few minutes.

---

## Gaps and next options

1. **No closing lines for 2023–2027.** This is the real hole: the SBRO archive
   stopped at 2021-22 and The Odds API's historical endpoint is paid-only.
   Options, cheapest first:
   - **Start accruing our own closes now** — schedule the Track A pull a few
     times daily and append to a dated store. Free, but only builds forward.
   - **ESPN's pickcenter** (already in `hoops.odds`) carries a single book's
     line per game and goes back several seasons — one book, not a consensus,
     but it is free and covers the gap retrospectively.
   - **Paid**: The Odds API historical tier, or a one-off purchase of a
     2023–2026 NCAAB closing-line dataset.
2. **`total_open`/`total_close` holes in 2010 and 2013–2015** are source-side
   and unrecoverable from this archive. Spreads are fine; model work that needs
   totals should treat those four seasons as partially covered.
3. **Women's basketball has no SBRO archive at all** — the directory only ever
   held men's workbooks. `basketball_wncaab` on The Odds API is live, so Track A
   covers WBB going forward (`--league wbb`, not written to parquet yet).
4. **The `neutral` flag is unreliable** (quirk, above). Derive neutrality from
   the schedule tables instead and use this column only as a hint.
