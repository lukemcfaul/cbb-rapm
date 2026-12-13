# External men's team-rating archives (model priors)

**Module:** `src/hoops/scrape/ratings.py` · **Output:** `data/mbb/raw/ratings/` (34 parquet, 12.6 MB)
**Built:** 2026-12-12 · **Scope:** men's D1, seasons 2010–2027 (season N = the (N-1)–N season)

Goal: free, dated, external team ratings to use as priors for our own model. No paid
subscriptions, and kenpom.com itself is never touched.

## Coverage at a glance

| Season | Massey composite (ranks, weekly) | Torvik (ratings) | KenPom (ratings) |
|---|---|---|---|
| 2010–2013 | ✅ 20–21 weeks each | — | tournament field only (2011–2013) |
| 2014–2016 | ✅ 20–21 weeks each | ✅ final | tournament field only |
| 2017–2019 | ✅ 20–21 weeks each | ✅ final | ✅ full D1 |
| 2020 | ✅ 18 weeks (season cut short) | ✅ final | ❌ absent from the mirror |
| 2021–2023 | ✅ 18–20 weeks each | ✅ final | ✅ full D1 |
| 2024–2026 | ❌ source retired | ✅ final | ✅ full D1 |
| 2027 (current) | ❌ source retired | ⚠️ 2026-11-15 snapshot, 3–4 games in | ❌ |

Every season 2010–2027 has at least one external rating. The honest gaps are
**point-valued ratings before 2014** (we have ranks, not ratings) and **anything current for
2027** (the Torvik snapshot is a month stale). Both have concrete fixes — see *Next options*.

---

## 1. The KenPom mirror in the brief does not exist (and never will)

`sportsdataverse/hoopR-kp-data` returns 404, and not because of a typo: it is a **private**
repo, and sportsdataverse deliberately publishes none of its contents. Their own build code
says so — `hoopR-mbb-data/python/mbb_data_build/kenpom.py`:

> KenPom's per-team pages are a paid feed, captured into the private `hoopR-kp-data`
> checkout (`data/team_schedules/csv`, `data/players/csv`). Only the ids and the join keys
> leave that repo; the KenPom stats never do.

No KenPom ratings table exists anywhere in the 83-repo sportsdataverse org (checked by repo
listing + recursive tree search for `kenpom|kp_|pomeroy`). There is nothing to wait for or
poll here. What *is* public, and what this module takes, is the join-key crosswalk.

**What we got instead** (three independent angles on KenPom):

| File | Rows | Seasons | What |
|---|---|---|---|
| `kenpom_ratings.parquet` | 3,224 | 2017–2019, 2021–2026 | full D1 season-end tables: AdjEM, AdjO/AdjD/AdjT + ranks, Luck, SOS AdjEM/OppO/OppD, NCSOS |
| `kenpom_tournament_teams.parquet` | 386 | 2011–2016 | the 64–66-team NCAA field only, pre-tournament: AdjEM (Pyth in 2011), AdjO/AdjD/AdjT, Luck, SOS, seed, round-win probabilities |
| `kenpom_team_crosswalk.parquet` | 398 | validity 2002–2026 | `kenpom_team` → `espn_team_id`, with `first_year`/`last_year` |
| `massey_composite_*.parquet` → `POM` column | — | 2010–2023, every week | KenPom's **rank** for every team, precisely dated |

Provenance and caveats, all of which matter:

- The two ratings tables come from **`thadhutch/sports-quant`** (branch `master`), a
  third-party scrape with **no license**. Every row carries `source_repo`, `source_commit`
  and `unofficial=True`. Use it as a convenience prior; do not cite it, redistribute it, or
  treat a disagreement with KenPom as our bug.
- They are **pre-tournament** tables, not post-tournament. 2017's #1 Gonzaga shows 32-1, not
  the 37-2 it finished; Torvik's 2026 #1 is Michigan at 37-3 while this table's 2026 #1 is
  Duke at 32-2. That is an as-of difference, not a contradiction — but it means the two
  sources are **not** interchangeable for the same season.
- **2020 is missing** from the mirror (there was no tournament). KenPom's 2020 ratings do
  exist upstream; this scrape simply skipped the year.
- Two header quirks are repaired in code, not left to the reader: the 2011 file's "AdjEM"
  column is really KenPom's **Pyth** (a 0–1 win percentage, so it lands in `pyth` and
  `adjem` is null for 2011), and the 2011 file uses a wholly different header from
  2012–2016, folded onto one schema by `_KP_TOURNEY_RENAME`.
- `POM` in the Massey composite is the useful cross-check: an independent, weekly, dated
  record of where KenPom had each team. If the unofficial table ever looks wrong, `POM` is
  how you find out.

---

## 2. Massey composite — the main prize, 2010–2023 weekly

Kenneth Massey's *College Basketball Ranking Composite* lines up 9–75 independent rating
systems side by side, every week, with his own consensus rank, mean, median and standard
deviation. It is the single richest free prior we found: **97,691 team-weeks, 156 distinct
rating systems, 20 dated snapshots per season.**

### Access: archive-only, and the source is dead

Two independent walls, both verified:

1. **Cloudflare.** Every path on masseyratings.com answers HTTP 403 with a managed JS
   challenge — `/cb/compare.htm`, `/cb/compare.csv`, `/cb/ncaa-d1/ratings`, `/json/rate.php`,
   `/`, www and non-www alike. Nothing is fetchable without executing the challenge, which
   this project does not do.
2. **Massey retired the format.** The live page now reads: *"After a good 28 year (1996-2023)
   run, the format of this page has been changed"* and points at
   `masseyratings.com/ranks` (July 2023). The weekly archive directory
   `cb/arch/index.htm` ends at `compare2023-19.htm`. `compare.csv` stopped updating even
   earlier — the snapshot captured in May 2024 still contains data from **8 April 2019**.

So the module reads the frozen weekly archive files
`masseyratings.com/cb/arch/compare<season>-<week>.htm` out of the **Internet Archive**.
Those are fully crawled (weeks 0–20 for every season 2003–2023), immutable once written, and
cost Massey's server nothing. One CDX query builds the `(season, week) → timestamp` index;
278 page fetches fill the cache (one per archived week).

**Coverage stops at season 2023 and cannot be extended.** This is a property of the source,
not of our scraper. The post-2023 `/ranks` app is Cloudflare + JS and has no Wayback capture
of its data.

### What landed

| Season | Weeks | Range | Teams | Rows | First date | Last date | Systems (min–max) |
|---|---|---|---|---|---|---|---|
| 2010 | 20 | 0–19 | 357 | 6,940 | 2009-11-16 | 2010-04-05 | 9–52 |
| 2011 | 20 | 0–19 | 349 | 6,900 | 2010-11-15 | 2011-04-04 | 11–52 |
| 2012 | 20 | 0–19 | 346 | 6,893 | 2011-11-13 | 2012-04-02 | 12–61 |
| 2013 | 21 | 0–20 | 348 | 7,287 | 2012-11-11 | 2013-04-08 | 12–61 |
| 2014 | 21 | 0–20 | 351 | 7,371 | 2013-11-10 | 2014-04-07 | 17–65 |
| 2015 | 20 | 0–19 | 351 | 7,020 | 2014-11-16 | 2015-04-06 | 16–62 |
| 2016 | 20 | 0–19 | 352 | 7,020 | 2015-11-15 | 2016-04-04 | 20–65 |
| 2017 | 20 | 0–19 | 351 | 7,020 | 2016-11-13 | 2017-04-03 | 19–75 |
| 2018 | 20 | 0–19 | 353 | 7,020 | 2017-11-12 | 2018-04-02 | 17–68 |
| 2019 | 21 | 0–20 | 354 | 7,413 | 2018-10-27 | 2019-04-08 | 18–68 |
| 2020 | 18 | 0–19 | 353 | 6,354 | 2019-11-10 | 2020-03-11 | 18–65 |
| 2021 | 18 | 0–17 | 358 | 6,396 | 2020-11-29 | 2021-04-05 | 21–56 |
| 2022 | 20 | 0–19 | 358 | 7,160 | 2021-11-05 | 2022-04-04 | 21–66 |
| 2023 | 19 | 0–18 | 365 | 6,897 | 2022-11-13 | 2023-03-12 | 21–66 |

- **Week 0 is the preseason composite** and carries no date (`as_of` is null for 4,211 of
  97,691 rows — all week 0). Every other week is dated to the day.
- The last week of each season is **post-tournament** (e.g. 2016-04-04, the night of the
  final) except **2023**, whose week 19 was never crawled, so 2023 ends at 2023-03-12 —
  pre-tournament. 2020 ends 2020-03-11, the day before the tournament was cancelled.
- Only two weeks are missing inside any season's range: **2020 weeks 4 and 6**.
- System count grows through each season because systems come online as games accumulate,
  and drops in the final week as some stop publishing.

### Schemas

`massey_composite_<season>.parquet` — one row per (team, week), 67–89 columns:

| Column | Type | Notes |
|---|---|---|
| `season` | int64 | |
| `as_of` | datetime64 | the "through games of" date; null for week 0 |
| `week` | int64 | 0 = preseason, last = post-tournament (usually) |
| `team` | str | **Massey's own team names** — no ESPN crosswalk exists yet |
| `conf` | str | Massey conference abbreviation (`B12`, `ACC`, `MWC`…) |
| `record` | str | `"33-5"` |
| `consensus_rank` | int64 | Massey's composite rank (ties occur and are real) |
| `massey_mean`, `massey_median`, `massey_stdev` | float64 | over the member systems — `stdev` is a ready-made "how much do the systems disagree" feature |
| `n_ranked` | int16 | member systems that ranked *this* team (polls stop at 25) |
| `n_systems` | int64 | systems in that week's composite |
| one column per system code | Int64 | e.g. `POM`, `SAG`, `TRK`, `EBP`, `RPI`, `COL`, `KRA`, `NET`, `LMC` — nullable; the set varies by season, which is why these files are per-season |

`massey_consensus.parquet` — 97,691 × 12: the identity + consensus columns above, with a
schema that is stable across all seasons. **This is the file a model should consume.**

`massey_systems.parquet` — 12,702 × 5: `season, week, code, name, url`. 156 codes, 151 with a
resolved name (99.9% of rows). Named systems include `POM`=Pomeroy, `SAG`=Sagarin,
`TRK`=T-Rank, `EBP`=ESPN BPI, `NET`=NCAA NET, `RPI`=RPI, `COL`=Colley, `KRA`=Krach,
`LMC`=LRMC, `MAS`=Massey MOV, `TPR`=The Power Rank, `KPI`=KPI Sports, `DC`=Dance Card.

Notable system availability: `POM` in all 14 seasons (16–21 weeks each), `SAG` all 14,
`EBP` (ESPN BPI) from 2012, `TRK` (Torvik) from 2015, `NET` (NCAA NET) from 2019.

### Parsing notes (the format is genuinely hostile)

The composite is a fixed-width `<pre>` block that lays panels of five systems side by side,
repeating a `Rank, Team, Conf, Record` identity block between panels, with the header
re-printed every twelve rows and a per-conference table appended after the per-team one.
Four traps, all now handled and all silent if missed:

1. The name grid above the abbreviation line contains "TeamRankings Pred", which holds both
   `Team` and `Rank` — a substring test picks the wrong line as the header.
2. Columns must be bounded by **field** spans, not token spans. Bound the identity block at
   the neighbouring token's start and the hundreds digit of that system's rank leaks onto the
   end of the team text — which breaks the record for exactly those teams whose neighbour is
   ranked 100+ (248 of 347 rows in one week before the fix).
3. A 2-letter code (`SP`, `DC`, `RT`) has a 3-digit field to the left of it, so slicing from
   the code's own start truncates every rank over 99.
4. Massey pads the repeated team alias to a fixed width, but an alias too long for its slot
   ("N Kentucky" where "N Colo" fits) **overflows and shifts every column to its right**,
   cumulatively. Each repeated identity block restates the team's consensus rank, which the
   parser uses as an exact anchor to re-measure and undo the drift; the trailing
   Mean/Median/St.Dev are read off the end of the line against a per-page baseline, because
   the right-edge convention moves by one character between eras.

Validation on the written parquet: **0 problems** across all 14 seasons — no null team,
conf, record or consensus stat anywhere; `consensus_rank` monotonic within every week; every
system column with ≥90% coverage lies inside `[1, n_teams+10]`.

---

## 3. Torvik snapshots — the only point-valued ratings through 2027

barttorvik.com's own `<season>_team_results.csv`, committed to
`sportsdataverse/hoopR-mbb-data` under `torvik/` because (per their README) "CloudFront
answers 403 to every datacenter IP" — the same wall `src/hoops/scrape/torvik.py` documents.
They refresh it from a residential IP before each season.

`torvik_team_results.parquet` (+ one file per season) — 4,985 × 50, seasons **2014–2027**:
`rank, team, conf, record, adjoe, oe_rank, adjde, de_rank, barthag, proj_w/l, con_rec, sos,
ncsos, consos, opp_oe/de, con_adj_oe/de, qual_o/d/barthag, wab, wab_rk, fun, adjt`, plus
`source_fetched_at`, `source_sha256`, `source_repo`, `source_commit`.

**Freshness is knowable, not guessed** — the repo ships a `manifest.json` with each file's
fetch time and sha256, carried onto every row:

- **2014–2026: fetched 2026-11-03.** Final, complete seasons; this will not change.
- **2027: fetched 2026-11-15** — 365 teams, but 3–4 games played (Duke 3-1 at #1). As of
  today (2026-12-11) that is **~4 weeks stale** and barely informative. It will improve only
  when sportsdataverse re-snapshots.

One upstream bug is repaired in code: in the 2014–2021 files Torvik emits the last two column
names as a single quoted field, `"Fun Rk, adjt"`, so the header has 44 names for 45 data
columns. Read naively, pandas promotes the first data column to the index and everything from
`Conf Win%` rightward shifts by one — `rank` ends up holding team names. `_read_torvik_csv`
splits any header name containing a comma, which restores the real 45-name schema for every
season. Verified against known results: 2014 Louisville #1, 2015 Kentucky 38-1, 2021 Gonzaga
31-1, 2025 Houston 35-5.

---

## Refresh

```sh
cd src
python3 -m hoops.scrape.ratings all                        # all three sources + coverage
python3 -m hoops.scrape.ratings massey --start 2010 --end 2023
python3 -m hoops.scrape.ratings torvik --start 2014 --end 2027
python3 -m hoops.scrape.ratings kenpom
python3 -m hoops.scrape.ratings coverage                   # what is on disk, per file
python3 -m hoops.scrape.ratings index                      # archived Massey weeks per season
```

Add `--refresh` to force re-fetching. Everything else is **idempotent and offline**: raw
bodies are cached by `hoops.scrape.base.Client` under `data/raw/wayback/` (278 files) and
`data/raw/github/`, so a re-run rebuilds byte-identical parquet with no network traffic.
A cold Massey pull is 279 requests at a 1.5 s throttle (≈20 min); `web.archive.org`
rate-limits in bursts, so transient 429/5xx are retried with linear backoff.

Practical cadence:

- **Massey** — one-time. The source is dead; re-run only if a Wayback gap gets backfilled.
- **Torvik** — worth re-running monthly during the season; it is the only thing that moves.
- **KenPom** — re-run after each March to pick up the new season (the mirror added 2026).

## Next options

Ranked by value for the two real gaps (pre-2014 point ratings, current-season 2027).

1. **Sagarin via the Wayback Machine** — *fills 2010–2013 with point ratings.*
   `sagarin.com/sports/cbsend.htm` is **live and completely unblocked** (HTTP 200, 303 KB, no
   robots.txt), and Wayback holds 2–61 captures per year for 2010–2026. The format is a
   fixed-width `<pre>` with real ratings in points: `RATING`, `PREDICTOR`, `GOLDEN_MEAN`,
   `RECENT`, schedule strength, and an explicit `HOME ADVANTAGE=[3.09]` line that is directly
   comparable to `src/hoops/hca.py`. Sample row:
   `1  Ohio State  =  96.73   34   2   79.13(  29) …`.
   **Caveat found:** the live page has been frozen at the **2022-23 final** since April 2023
   (the 2026 Wayback capture still shows "Final COLLEGE BASKETBALL 2022-2023"), so Sagarin
   stops at season 2023 too — same cliff as Massey. It is a backfill for 2010–2013, not a
   source of current data. Effort: one parser, ~4 fetches per season (pick a capture from
   March/April of each year); note 2010 has only 2 captures all year, so the 2010 as-of date
   may not be season-end.
2. **Ask sportsdataverse to re-snapshot Torvik 2027 more often** — *fixes the 2027 gap at
   zero cost to us.* Their script is `mbb_data_build.torvik_snapshot -s 2027 -e 2027`, run
   manually from a residential IP. One issue or PR on `hoopR-mbb-data` asking for a weekly
   in-season cadence is the cheapest possible fix. Failing that, the same CSV can be fetched
   directly from `barttorvik.com/2027_team_results.csv` from a residential IP, which is what
   a local run would be.
3. **cbbdata** (`andreweatherman/cbbdata`, API at `cbbdata.aweatherman.com`, HTTP 200) —
   free but requires registering for an account token; advertises Torvik- and KenPom-derived
   team metrics "updated every 15 minutes during the season". Would cover 2024–2027 with
   proper ratings. Needs a token and a coverage check before relying on it; it is also a
   derived mirror, so the same provenance caveats as #1 in section 1 apply.
4. **NCAA NET** (`ncaa.com/rankings/basketball-men/d1/ncaa-mens-basketball-net-rankings`,
   HTTP 200) — official, current, 2019-present only. We already have NET's *rank* inside the
   Massey composite (`NET`) for 2019–2023; this would extend it to 2024–2027.
5. **ESPN BPI — investigated and not available.** `site.api.espn.com`'s `bpi` and
   `powerindex` paths 404 for every shape tried. The historical `standings?season=YYYY`
   endpoint does work and returns full D1 standings back to at least 2016, but its stat list
   is records and point differentials only — no BPI. The Massey composite's `EBP` column is
   the cheap substitute (BPI's rank, 2012–2023).
6. **Massey's new `/ranks` app** — the only route to a current Massey composite. Cloudflare +
   JS, and Wayback has no capture of its data. Would need the owner's permission or a
   browser session; he has historically been approachable about credited personal use.
7. **KenPom subscription** ($25/yr) — the only official, complete, current-season KenPom
   source, and the only way to get 2020 and 2027. Out of scope for this task by instruction,
   but it is the clean answer if KenPom specifically is wanted.
8. **Other free systems with history, not yet investigated:** EvanMiya (HTTP 200),
   Haslametrics (HTTP 200), Dokter Entropy, The Power Rank, Wobus. All appear as columns in
   the Massey composite already, so the marginal value is only for 2024+.
9. **Not ours, by instruction:** sports-reference SRS.

## Team-name joining (open work)

Nothing in this directory is keyed to our ESPN team ids yet:

- `kenpom_ratings.parquet` / `kenpom_tournament_teams.parquet` → joinable via
  `kenpom_team_crosswalk.parquet` (398 teams, `kenpom_team` → `espn_team_id`), modulo the
  usual name drift; check `first_year`/`last_year`.
- `torvik_team_results.parquet` uses **Torvik** names (`team`, `conf`).
  `sportsdataverse/hoopR-mbb-data` builds a Torvik↔ESPN crosswalk internally
  (`mbb_data_build.torvik_snapshot.bart_teams`) and publishes crosswalk parquet in
  `mbb/crosswalk/` — the next logical fetch.
- `massey_composite_*.parquet` uses **Massey** names, often heavily abbreviated
  (`V'nova`, `SD St`, `Cent Arkansas`). **No crosswalk exists** for these in
  `sdv-reference-data` (checked). Building one is the main blocker to using the composite,
  and the long-form `team` column in the first identity block (full names, e.g. "North
  Carolina", "Michigan St") is the right side to match on — not the abbreviated aliases.
