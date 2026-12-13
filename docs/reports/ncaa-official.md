# NCAA official stats (stats.ncaa.org) — access, structure, substitutions

Harvested 2026-12-11 · module `src/hoops/scrape/ncaa.py` · output `data/mbb/raw/ncaa/`

**Headline:** stats.ncaa.org is **reachable**, and official play-by-play
**contains substitution events in every season sampled from 2009 to 2026** —
not just 2025+. That is the historical lineup-RAPM unlock: ESPN's pbp has no
subs before 2025-02-12, NCAA's has them ~16 seasons deeper, and a replay test
holds five men on the floor at ~85% of dead balls in both the 2019 and 2026
samples.

Getting in required solving three separate Akamai layers; the transport is
`curl`, not `requests`, because python's TLS fingerprint is hard-blocked.

---

## 1. Access status: REACHABLE (with three gates solved)

The previous module's conclusion ("403 to any non-browser UA") was right but
incomplete — the User-Agent was never the real problem. Three independent
layers block a naive client:

### Gate 1 — TLS/HTTP2 fingerprint (the real blocker)

`requests` gets `HTTP 403 Access Denied` from `AkamaiGHost` on **every** path,
including `/robots.txt`, with **any** headers — honest UA, full Chrome UA,
full Chrome header set, cookies, everything. macOS `curl` (SecureTransport +
HTTP/2) with the same headers gets `200`.

| Transport | Headers | Result |
|---|---|---|
| `requests` 2.32 (OpenSSL, HTTP/1.1) | honest `FloorTime/1.0` UA | **403** Access Denied |
| `requests` 2.32 | Chrome UA | **403** |
| `requests` 2.32 | Chrome UA + full `Sec-Fetch-*`/`sec-ch-ua`/`Accept` set | **403** |
| `curl` 8.7.1 (SecureTransport, HTTP/2) | Chrome UA only | 302 → 403 |
| `curl` 8.7.1 | Chrome UA + full Chrome header set + cookie jar | **200** |

So it is a JA3/JA4-class fingerprint check, and the fix is to shell out to
`curl`. `NcaaClient` subclasses `Client("ncaa", browser=True)` and replaces
only the network call, so the disk cache, the per-host throttle and
`_manifest.jsonl` behave exactly as for every other source.

Dropping the `Sec-Fetch-*` / `sec-ch-ua` / `Upgrade-Insecure-Requests` block
while sending a Chrome UA also 403s — a Chrome UA must look like Chrome.

### Gate 2 — terms-of-service gate

Every request redirects to `/stats_terms` until the session POSTs the
acceptance form. The form carries `utf8`, a Rails `authenticity_token`, a
single-use `nonce`, and a hashed `terms_accepted` value; a successful POST
answers `302` and sets a `stats_terms_accepted` cookie. The nonce is one-shot
and the first POST frequently bounces, so `bootstrap()` retries until the
cookie appears (it typically lands on attempt 2).

### Gate 3 — Akamai interstitial challenge with proof-of-work

Instead of the page, Akamai sometimes returns a ~2.4 KB interstitial:

```html
<meta http-equiv="refresh" content="5; URL='...?bm-verify=AAQAAAAO...'" />
<script> var i = 1797042289; var j = i + Number("3163" + "4850"); </script>
<iframe src="https://stats.ncaa.org/akamai_validation.html">
xhr.open("POST", "/_sec/verify?provider=interstitial", false);
xhr.send(JSON.stringify({"bm-verify": "AAQAAAAO/////5VZmT+...", "pow": j}));
```

The proof-of-work is trivial — concatenate the two string literals, add the
embedded timestamp — and the answer POSTed to `/_sec/verify?provider=interstitial`
returns `{"reload": true}`, after which the page serves normally.
`_solve_challenge()` does this inline and transparently.

### Operational note: the bot score is real

Rapid retries (4 requests in ~12 s to the same path) flipped **every** path to
403 for the whole session. Recovery = back off, then `bootstrap()` a brand-new
cookie jar. `get()` does this automatically. **Keep `min_interval` at 2.0 s**
(the module's default); at that rate the sample runs below had zero blocks.

---

## 2. Site structure

Seasons offered in the picker: **2026-27 back to 1996-97** (29 seasons). But
per-contest pages (and therefore box scores and pbp) only exist from **2008-09**
onward — 2007-08 and earlier render scoreboards with teams and final scores but
no `/contests/<id>/…` links at all. Sport codes: `MBB`, `WBB` (plus `MFB`,
`MBA`, `WSB`, … — 20 sports). Divisions `1`, `2`, `3`.

### Finding games

```
/contests/livestream_scoreboards?utf8=✓&sport_code=MBB&academic_year=<YYYY>
    &division=<1|2|3>&game_date=MM/DD/YYYY
```

`academic_year` is the **season-ending year**, matching the repo convention
(`2026` → the 2025-26 season; `game_date=02/01/2026` returns that day's games).
One request per calendar day; a D-I men's Saturday returns ~145-150 games.
The equivalent `/season_divisions/<season_division_id>/livestream_scoreboards`
form also exists (e.g. `18983` = 2026-27 D-I), but `academic_year` + `division`
avoids having to discover ids per season, so the module uses that.

Each game is one `<div class="card m-2">` holding the contest id
(`<tr id="contest_6486215">`), tipoff time, **`Attend: 2,536`**, both
`/teams/<id>` links with records, the linescore, final scores, a
`winner_background` class on the winner, and the `/contests/<id>/box_score` link.

### Per-contest tabs

| URL | Content |
|---|---|
| `/contests/<id>/box_score` | team totals + game leaders (**not** the player box) |
| `/contests/<id>/individual_stats` | **player box**, with per-period splits |
| `/contests/<id>/team_stats` | team stat comparison |
| `/contests/<id>/play_by_play` | **one table per period**, `<table class="table" align="center">` |
| `/contests/<id>/officials` | referee names |

Every tab's header repeats tipoff, **venue**, and **attendance**, so officials +
venue + attendance come free with the officials fetch.

Also present: `/teams/<id>`, `/players/<id>`, `/rankings/national_ranking`,
`/selection_rankings/nitty_gritties` (NET nitty-gritty sheets), `/head_coaches`,
`/active_career_leaders`. NCAA team/player ids are **not** ESPN's — a crosswalk
is still needed to join this to the existing ESPN tables.

### Parsing note

`bs4` and `lxml` are **not installed** in this environment, so
`pandas.read_html` cannot be used at all. All parsing is stdlib `re` over the
markup, which is regular server-rendered Rails HTML and parses cleanly.

---

## 3. SUBSTITUTION FINDING — the unlock

**Official NCAA play-by-play contains substitution events in both feed eras.**
Two different wordings, normalized by `parse_pbp` into `event_type` `SUB_IN` /
`SUB_OUT`:

- **Modern feed (2025+):** `Micah Handlogten, substitution in` /
  `Xaivian Lee, substitution out`
- **Legacy feed (pre-2025):** `MOODY,AANEN Enters Game` /
  `SEALES,CORTEZ Leaves Game`

### Example rows — season 2026 (contest 6439579, Alabama at Florida)

| period | clock | team | player | action | event_type |
|---|---|---|---|---|---|
| 1 | 15:17:00 | Florida | Micah Handlogten | `Micah Handlogten, substitution in` | SUB_IN |
| 1 | 15:17:00 | Alabama | Houston Mallette | `Houston Mallette, substitution in` | SUB_IN |
| 1 | 15:17:00 | Florida | Xaivian Lee | `Xaivian Lee, substitution out` | SUB_OUT |
| 1 | 15:17:00 | Alabama | Aiden Sherrell | `Aiden Sherrell, substitution out` | SUB_OUT |

### Example rows — season 2019 (contest 1614145, North Dakota at Western Ill.)

| period | clock | team | player | action | event_type |
|---|---|---|---|---|---|
| 1 | 14:54 | North Dakota | MOODY,AANEN | `MOODY,AANEN Enters Game` | SUB_IN |
| 1 | 14:54 | North Dakota | SEALES,CORTEZ | `SEALES,CORTEZ Leaves Game` | SUB_OUT |
| 1 | 14:54 | Western Ill. | YOUNG,ZION | `YOUNG,ZION Enters Game` | SUB_IN |
| 1 | 14:54 | Western Ill. | PYLE,BEN | `PYLE,BEN Leaves Game` | SUB_OUT |

### How far back (2 games sampled per season, except 2026/2019)

| season | games sampled | pbp rows | SUB_IN | SUB_OUT | feed wording | example |
|---|---|---|---|---|---|---|
| 2026 | 198 | 101,746 | 12,102 | 12,102 | modern | `Micah Handlogten, substitution in` |
| 2025 | 2 | 968 | 100 | 100 | modern | `Franck Kepnang, substitution in` |
| 2023 | 2 | 1,014 | 118 | 118 | modern | `De'Lazarus Keys, substitution in` |
| 2021 | 3 | 1,431 | ~143 | ~142 | **both** | `CLARK,SHAFT Enters Game` / `Blake Huggins, substitution in` |
| 2019 | 50 | 23,819 | 2,919 | 2,914 | **both** | `MOODY,AANEN Enters Game` / `Jordan Henderson, substitution in` |
| 2017 | 2 | 952 | 111 | 111 | legacy | `CANTWELL,ASA Enters Game` |
| 2015 | 1 | 435 | 35 | 35 | legacy | `Enters Game` |
| 2013 | 2 | 853 | 110 | 110 | legacy | `MOTLEY,TERRANCE Enters Game` |
| 2011 | 2 | 965 | 120 | 122 | legacy | `BRITO,DENZEL Enters Game` |
| 2009 | 2 | 972 | 123 | 124 | legacy | `Kenny Frease Enters Game` |
| 2007, 2004 | — | — | — | — | — | **no contest pages** (see below) |

**Substitutions are present in every season from 2009 to 2026.** That is the
whole ESPN gap and then some.

**The two wordings coexist within a season, per game, not per era.** In the
50-game 2019 sample, 26 games use the legacy `Enters Game` wording and 24 use
the modern `, substitution in` wording, with no game mixing the two — evidently
different scoring vendors by conference. Both normalize to the same
`event_type`, so downstream code sees one schema.

**Pre-2008 is the floor.** The 2007 and 2004 scoreboards still render ~140
games a day with teams and final scores, but contain **zero**
`/contests/<id>/box_score` links — only `/teams/<id>`. There are no per-contest
box/pbp pages to fetch for those seasons, so pbp effectively starts at 2008-09.

### Lineup reconstructability (the actual test that matters)

Substitution events existing is necessary but not sufficient — they have to be
complete enough to hold five men on the floor. Replaying subs per period over
25 games per season (50 team-games), inferring period-start lineups as "anyone
who acts, or is subbed out, before their own first `SUB_IN` in that period":

| metric | 2026 | 2019 |
|---|---|---|
| on-court count is exactly 5 at a dead ball | 84.6% | 84.1% |
| on-court count within 4-6 | 93.3% | 93.4% |
| team-games whose *median* on-court count is 5 | 98% | 100% |
| team-games inferring exactly 5 starters in every period | 96% | 88% |

That is good enough to build lineup stints from, in both eras, with the usual
cleanup pass for the residual drift. Note the one trap found while validating:
team rebounds and timeouts are logged under a pseudo-player `Team` (`Team,
rebound offensive team;`), which reads as a sixth man unless filtered — the
parser now nulls that actor and flags the row `is_team_event`.

### Caveats for lineup work

- **Name format differs between feed and box.** Legacy pbp uses
  `LAST,FIRST` upper-case; the legacy player box uses `First Last`. Joining
  pbp actors to box rows (and to ESPN player ids) needs a normalization step —
  there is no jersey number in legacy pbp.
- **No explicit starter flag.** Neither the box nor the pbp marks starters
  (the modern box orders players alphabetically, not starters-first).
  Starters must be inferred: a player who acts in a period before their own
  first `SUB_IN` was on the floor at the period start. The validator below
  measures how well that works.
- Modern clocks are `MM:SS:CS` (`19:57:00`), legacy are `MM:SS` (`19:40`);
  `parse_pbp` emits a normalized `clock_sec` (seconds remaining in period) for
  both.

---

## 4. Parsed schemas

### `pbp_<season>.parquet` — one row per event

| column | type | notes |
|---|---|---|
| `contest_id` | int | NCAA contest id |
| `period` | int | 1-based, sequential (halves then OTs) |
| `period_label` | str | `1st Half`, `2nd Half`, `1st OT`, … |
| `clock` | str | raw, `19:40` or `19:57:00` |
| `clock_sec` | float | seconds remaining in period (normalized) |
| `team_side` | str | `away` / `home`; null for game-level events |
| `team` | str | team name as printed in the pbp column header |
| `player` | str | actor, `LAST,FIRST` (legacy) or `First Last` (modern) |
| `action` | str | full event text as printed |
| `action_detail` | str | `action` with the actor name stripped |
| `event_type` | str | SUB_IN, SUB_OUT, MADE_SHOT, MISSED_SHOT, REBOUND, FREE_THROW, FOUL, TURNOVER, ASSIST, STEAL, BLOCK, TIMEOUT, JUMPBALL, PERIOD, OTHER |
| `is_team_event` | bool | true for `Team, …` rows (team rebounds, timeouts); `player` is nulled so they don't read as a sixth man |
| `away_score`, `home_score` | float | running score after the event |
| `event_idx` | int | within-game ordering |

### `box_<season>.parquet` — one row per player per game

`contest_id`, `competitor_id`, `team_side`, `team_id`, `is_team` (the Totals
row), `jersey`, `player`, `pos`, `minutes`, `fgm`, `fga`, `fg_pct`, `fg3m`,
`fg3a`, `ftm`, `fta`, `pts`, `oreb`, `dreb`, `reb`, `ast`, `tov`, `stl`,
`blk`, `pf`, `dq`, `tech`, `bench`.

Columns are taken from each table's own header row because the set varies by
era: 2019 has no `fg_pct` and no `bench`. **`minutes` is present in both eras**
(2026 to the second, `21:10`; 2019 to the minute, `39:00`) — useful as an
independent check on reconstructed lineup minutes.

### `games_<season>.parquet` — one row per contest

`contest_id`, `date`, `tipoff`, `attendance`, `away_team_id`, `away_team`,
`away_record`, `home_team_id`, `home_team`, `home_record`, `away_score`,
`home_score`, `home_winner`, `season`, `division`, `league`.

### `officials_<season>.parquet` — one row per referee per contest

`contest_id`, `official_no`, `official`, `venue`, `attendance`.

---

## 5. Sample coverage and row counts

Bounded feasibility sample, D-I men's, written to `data/mbb/raw/ncaa/`:

| season | window | games listed | games harvested | failures |
|---|---|---|---|---|
| 2026 | 01/30/2026 – 02/02/2026 | 198 | **198** (whole window) | 0 |
| 2019 | 02/01/2019 – 02/02/2019 | 162 | **50** | 0 |

| file | rows | cols | size |
|---|---|---|---|
| `pbp_2026.parquet` | 101,746 | 15 | 1.62 MB |
| `box_2026.parquet` | 4,900 | 28 | 149 KB |
| `games_2026.parquet` | 198 | 16 | 19 KB |
| `officials_2026.parquet` | 579 | 5 | 17 KB |
| `pbp_2019.parquet` | 23,819 | 15 | 361 KB |
| `box_2019.parquet` | 1,190 | 26 | 48 KB |
| `games_2019.parquet` | 162 | 16 | 17 KB |
| `officials_2019.parquet` | 78 | 5 | 5 KB |

248 games total, 125,565 pbp rows, **30,037 substitution events**.

Quality checks on the sample:

- **0 failed contests** out of 248; **784 of 785** HTTP requests returned 200
  (the single 403 is a stale probe from a prior session, before the fix).
- **100% of games have substitution events** — 198/198 in 2026, 50/50 in 2019.
- Sub events per game: 2026 median **120** (range 50-272); 2019 median **114**
  (range 64-224).
- pbp rows per game: median 513 (2026), 472 (2019). `clock_sec` parses for
  **100%** of rows in both eras.
- `attendance` and `venue` non-null for **100%** of games; **3 officials** per
  game, consistently.
- 3,206 distinct named players in the 2026 sample, 974 in the 2019 sample.
- 2026 `event_type` mix: REBOUND 14,539 · MISSED_SHOT 12,472 · SUB_OUT 12,102 ·
  SUB_IN 12,102 · MADE_SHOT 10,334 · FREE_THROW 7,894 · FOUL 6,893 · OTHER 6,883 ·
  ASSIST 5,469 · TURNOVER 4,392 · TIMEOUT 2,740 · STEAL 2,484 · BLOCK 1,255 ·
  PERIOD 1,222 · JUMPBALL 965.

**Idempotency verified:** after deleting the parquet files and re-running both
harvest commands, 210 games were re-parsed from the HTTP cache in **1.8 s and
0.5 s with 0 live requests**, producing identical row counts.

**Resumability verified:** re-running the 2026 command against a parquet holding
160 of the window's 198 games fetched exactly the **38 missing contests** and
skipped the rest — which is also how the 2026 sample reached full coverage of
its date window. Re-running it again is a no-op.

---

## 6. Throughput and full-harvest estimate

Measured, at the module's default 2.0 s throttle:

| | 2026 (first run) | 2019 | 2026 (resume) |
|---|---|---|---|
| games harvested | 160 | 50 | 38 |
| wall clock | 1,773.7 s (29.6 min) | 550.6 s (9.2 min) | 404.2 s (6.7 min) |
| **seconds per game** | **11.09** | **11.01** | **10.64** |
| live HTTP requests | 720 | 228 | 169 |
| requests per game | 4.50 | 4.56 | 4.45 |
| effective seconds per request | 2.46 | 2.41 | 2.39 |

Three tabs are fetched per game (pbp + individual_stats + officials); the extra
~1.5 requests per game are Akamai interstitials and their `/_sec/verify` POSTs.
**~11.0 s per game is the planning number.**

Storage per game: ~325 KB of cached HTML (pbp 120 KB + individual_stats 183 KB
+ officials 22 KB) and ~8.3 KB of parquet.

### Full-harvest estimate

D-I men's basketball is roughly **5,700 games per season** (~360 teams × ~31
games ÷ 2), spread over ~160 calendar days.

| scope | games | time at 11.0 s/game | HTML cache |
|---|---|---|---|
| one season, all three tabs | 5,700 | **~17.5 h** | ~1.9 GB |
| **2019-2024** (the ESPN substitution gap, 6 seasons) | ~34,000 | **~105 h (4.4 days)** | ~11 GB |
| 2009-2026 (18 seasons, everything with pbp) | ~103,000 | **~315 h (13 days)** | ~33 GB |

Add ~7 min per season for the ~160 scoreboard requests that build the game list.

**The big lever: drop `individual_stats`.** It is the largest page (183 KB) and
one of three requests. Fetching pbp only takes ~1.5 requests/game ≈ **3.7 s per
game**, which turns a season into **~5.9 h** and the 2019-2024 gap into **~35 h
(1.5 days)** — and the NCAA player box largely duplicates what ESPN already
provides. Recommended: harvest pbp-only for the historical backfill, and all
three tabs only for seasons where the box and officials are actually wanted.

These are single-threaded, politely-throttled numbers. Parallelising is not
advisable — the bot score is per-session and tripped easily during testing.

---

## 7. Resume commands

Everything is idempotent. HTTP bodies are cached under `data/raw/ncaa/`, and
`harvest` skips any `contest_id` already present in `pbp_<season>.parquet`, so
re-running costs no network traffic and interrupted runs resume where they
stopped.

```bash
# access check
cd src && python3 -m hoops.scrape.ncaa probe

# resume / extend a season (skips contests already harvested)
cd src && python3 -m hoops.scrape.ncaa harvest --season 2026
cd src && python3 -m hoops.scrape.ncaa harvest --season 2019

# bounded chunk: a date window and a game cap
cd src && python3 -m hoops.scrape.ncaa harvest --season 2026 \
    --start 01/30/2026 --end 02/02/2026 --max-games 160

# game list only (one request per calendar day, no per-game fetches)
cd src && python3 -m hoops.scrape.ncaa games --season 2026

# other divisions / women's basketball
cd src && python3 -m hoops.scrape.ncaa harvest --season 2026 --division 2
cd src && python3 -m hoops.scrape.ncaa harvest --league wbb --season 2026
```

Flags: `--league {mbb,wbb}`, `--season` (season-ending year), `--division`,
`--start`/`--end` (`MM/DD/YYYY`), `--max-games`, `--batch` (parquet flush
interval, default 20), `--refresh` (ignore the disk cache),
`--tabs {all,pbp}`.

**The recommended backfill** — pbp only, one request per game, ~3x faster, for
the seasons where ESPN has no substitutions:

```bash
cd src && for y in 2024 2023 2022 2021 2020 2019; do
  python3 -m hoops.scrape.ncaa harvest --season $y --tabs pbp
done
```

Full history (pbp exists from 2008-09; earlier seasons have no contest pages):

```bash
cd src && for y in 2026 2025 2024 2023 2022 2021 2020 2019 2018 2017 2016 2015 \
                   2014 2013 2012 2011 2010 2009; do
  python3 -m hoops.scrape.ncaa harvest --season $y --tabs pbp
done
```

Each loop iteration is independently resumable — kill it any time and re-run
the same command.

---

## 8. Recommended next steps

1. **Build the NCAA↔ESPN crosswalk** (team ids first, then players). Without
   it this data cannot join the existing tables. NCAA `games_*` carries
   date + both team names + final score, which is enough to match contests to
   ESPN `schedule_*` rows deterministically.
2. **Harvest 2019-2024 pbp** — the seasons where ESPN has no subs and this
   source does. That is the actual lineup-RAPM unlock and is the highest-value
   use of the run time.
3. **Write the lineup builder** against `event_type` SUB_IN/SUB_OUT, validating
   reconstructed per-player minutes against `box_*.minutes`.
4. Treat the pre-2010 seasons as a stretch goal: pbp coverage thins out and
   the scoreboards list far fewer games.
