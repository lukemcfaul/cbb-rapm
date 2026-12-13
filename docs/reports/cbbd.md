# CollegeBasketballData.com API — men's harvest

Harvested 2026-12-11 · module `src/hoops/scrape/cbbd.py` · output `data/mbb/raw/cbbd/`

> **Update 2026-12-11 (second run):** the recommended next step below has been
> executed — `/substitutions/team` for all 362 D1 teams of season 2024, 361
> calls. See [Substitutions 2024: the full pull](#substitutions-2024-the-full-pull).
>
> **Update 2026-12-12 (third run):** season 2025 pulled as well — all 364 D1
> teams, 364 calls, **119 of the 1,000 monthly calls left**. 2025 is far
> cleaner than 2024 (98.9% vs 93.1% exactly-five court-time). See
> [Substitutions 2025](#substitutions-2025-the-second-season). **The pool is
> now too thin for anything else this month; 2026/2027 wait for the
> 2027-01-01 reset.**

**Headline:** the API is cheap where it matters. `season` is an *optional*
filter on most endpoints, so a whole dataset often costs **one call**, and the
season-keyed ones cost **one call per season**. This run spent **156 of the
1,000 monthly calls** (844 left, pool resets 2027-01-01) and came away with
**15 seasons of betting lines (184,684 rows), 6 portal cycles, 18 recruiting
classes, every NBA draft pick since 2001, team ratings back to 1950, and 18
seasons of polls** — 162 parquet files, 283,000 rows, 7.1 MB.

The one expensive family is **lineups/substitutions**, which is keyed by team
or by game, not by season. Verdict below: the data is **excellent and
essentially complete, but only from season 2024 onward**, and a full pull costs
**~365 calls per season** — more than a third of a free month per season.

## Budget mechanics

The free tier is **1,000 calls/month shared with the CFB API** (`sharedPool:
true`). Two things make this manageable:

- **`/info` costs nothing** and returns `tierName`, `monthlyLimit`,
  `usedCalls`, `remainingCalls`, `resetAt`. The module prints it before and
  after every run, so the ledger is the server's, not a guess.
- **Every response body is cached** under `data/raw/cbbd/` by
  `hoops.scrape.base.Client`. Re-running any command is free: a full
  `cbbd all` replay is 0 live calls / 135 cache hits.

`Api.get` checks the cache *before* charging the budget and raises
`BudgetExhausted` rather than exceeding `--max-calls` (default 120). The key
travels in an `Authorization: Bearer` header, so it never reaches the cache
manifest URLs.

The OpenAPI spec is not served at `/openapi.json` (404). It is embedded in
`/swagger/v1/swagger-ui-init.js` as `swaggerDoc`, which is a static asset and
**did not consume any calls** — `usedCalls` was still 0 after fetching it.

## Endpoint inventory and per-call cost model

42 GET endpoints. Cost is governed by the narrowest *required* parameter:

| Endpoint | Required | Cost of the whole dataset | Status |
|---|---|---|---|
| `/info` | — | **0 calls** (documented as free) | used every run |
| `/ratings/adjusted` | — | **1 call, all seasons** (2014–2027) | harvested |
| `/ratings/srs` | — | **1 call, all seasons** (1950–2027) | harvested |
| `/ratings/elo` | — | **1 call, all seasons** (1950–2027) | harvested |
| `/draft/picks` | — | **1 call, all years** (2001–2026) | harvested |
| `/draft/positions`, `/draft/teams` | — | 1 call each | harvested |
| `/teams`, `/conferences`, `/venues`, `/lines/providers` | — | 1 call each | harvested |
| `/lines` | — | **3 calls/season** (3,000-game response cap) | harvested 2013–2027 |
| `/recruiting/portal` | — | 1 call/season | harvested 2021–2027 |
| `/recruiting/players` | — | 1 call/class year | harvested 2010–2027 |
| `/recruiting/teams` | — | 1 call/class year | harvested 2010–2027 |
| `/rankings` | — | 1 call/season (all weeks + polls) | harvested 2010–2027 |
| `/teams/directory` | `season` | 1 call/season | harvested (2026) |
| `/teams/roster` | `season` | 1 call/season (all teams) | not pulled |
| `/stats/team/season`, `/stats/team/shooting/season` | `season` | 1 call/season | not pulled |
| `/stats/player/season`, `/stats/player/shooting/season` | `season` | 1 call/season | not pulled |
| `/stats/team/leaderboard` | — | 1 call/season | not pulled |
| `/games`, `/games/teams`, `/games/media` | — | ~3 calls/season (3,000 cap) | 1 probe call |
| `/games/players` | — | ~7 calls/season (**1,000**-game cap) | not pulled |
| `/substitutions/team` | `season`+`team` | **~366 calls/season** | **harvested 2024 + 2025** |
| `/plays/team`, `/lineups/team` | `season`+`team` | **~365 calls/season** | sampled only |
| `/plays/player`, `/substitutions/player` | `playerId`+`season` | 1 call/player-season | not pulled |
| `/plays/game`, `/lineups/game`, `/substitutions/game` | `gameId` | **~6,300 calls/season** | sampled only |
| `/plays/date` | `date` | ~150 calls/season | not pulled |
| `/plays/tournament` | `tournament`+`season` | 1 call per tournament-season | not pulled |
| `/teams/{id}/season/{s}/overview` | both | 1 call/team-season | not pulled |
| `/scoreboard` | — | 1 call (live only) | not pulled |
| `/conferences/history`, `/plays/types`, `/ratings/history` | varies | 1 call each / per season | not pulled |

**Response caps.** `/lines`, `/games`, `/games/teams` and `/games/media` return
at most 3,000 games; `/games/players` at most 1,000. A men's D1 season is
~6,300 games, so a bare `?season=` request **silently truncates**. The module
pre-splits every season into three date windows (Oct 1 – Dec 20, Dec 21 –
Feb 1, Feb 2 – Jun 30; observed as ~2.3k / ~1.8k / ~2.2k games) and still
halves a window recursively if it comes back at exactly 3,000. Naive halving
cost 5 calls/season; the pre-split costs 3.

## Calls spent

| Category | Calls | What it bought |
|---|---:|---|
| lines | 45 | 15 seasons x 3 date windows |
| recruiting | 36 | 18 class years x (players + teams) |
| portal | 15 | 2013–2027 probed; only 2021–2026 non-empty |
| rankings | 18 | 18 seasons |
| feasibility | 26 | 19 team-season probes (12 distinct team-seasons) + 1 schedule + 6 per-game pulls |
| reference | 5 | teams, conferences, venues, providers, directory |
| ratings | 3 | adjusted + srs + elo, every season |
| draft | 3 | picks (all years), positions, teams |
| overhead | 5 | first `/lines` season before the window pre-split was tuned |
| **total** | **156** | |

Server ledger: `usedCalls` 0 → 156, **`remainingCalls` 844**, resets
2027-01-01T00:00:00Z. Spec fetches and `/info` calls were not charged.

Avoidable waste in hindsight: the 15 portal calls for 2013–2020 all came back
empty (the defaults now start at 2021), and 5 calls went to the first lines
season before the windowing was tuned. ~20 calls, ~13% of the run.

## Coverage

All files are `data/mbb/raw/cbbd/<name>.parquet`.

| Dataset | Files | Seasons with data | Rows |
|---|---:|---|---:|
| `lines_<season>` | 15 | 2013–2027 | 184,684 |
| `ratings_<season>` | 78 | 1950–2027 | 19,444 |
| `rankings_<season>` | 18 | 2010–2027 | 28,215 |
| `recruiting_players_<year>` | 18 | 2010–2027 | 8,554 |
| `recruiting_teams_<year>` | 17 | 2010–2026 | 3,221 |
| `portal_<year>` | 6 | 2021–2026 | 6,689 |
| `draft` | 1 | 2001–2026 | 1,544 |
| `draft_teams` / `draft_positions` | 2 | — | 46 |
| `teams` / `teams_directory` / `conferences` / `venues` / `line_providers` | 5 | — | 2,944 |
| `lineups_sample` | 1 | 2024–2027 probes | 800 |
| `subs_sample` | 1 | 2024–2027 probes | 5,785 |
| `substitutions_2024` | 1 | 2024 (full D1) | 409,218 |
| `substitutions_2025` | 1 | 2025 (full D1) | 430,190 |
| `teams_directory_<2024,2025>` | 2 | 2024, 2025 | 726 |

**Lines** (`gameId, season, startDate, home/away team+id+conference+score,
provider, spread, overUnder, homeMoneyline, awayMoneyline, spreadOpen,
overUnderOpen`). Game rows with no line at all are kept, so these files double
as a game index. Provider mix moves a lot across the history:

| Seasons | Providers | Games with a spread |
|---|---|---:|
| 2013–2018 | numberfire, teamrankings, consensus | ~4,000 of ~6,000 (67%) |
| 2019–2022 | teamrankings, consensus (+numberfire to 2021) | ~5,400 (90%) |
| 2023 | ESPN BET, teamrankings, consensus | 5,789 (92%) |
| 2024–2025 | **ESPN BET only** | ~5,400 (86%) |
| 2026–2027 | Bovada, Draft Kings, ESPN BET | 5,754 / 1,816 so far |

Two caveats for market modelling: 2024 and 2025 carry a **single book**, so
there is no consensus or line-shopping signal in those two seasons; and
**`spreadOpen`/`overUnderOpen` only exist from 2025 on**, so closing-line-value
work is limited to 2025–2027.

**Ratings** merge all three flavors on `(season, teamId)`:
`adjusted_{offensive,defensive,net}Rating` + their ranks (2014+), `srs_rating`
and `elo_elo` (1950+). Seasons before 2014 contain SRS and Elo only.

**Portal** rows carry `firstName/lastName, position, stars, rating,
eligibility, yearsRemaining` and both `origin_*` and `destination_*`
(id/name/conference) — destination is null for unsigned entrants. Volume grows
619 (2021) → 1,611 (2025). 2027 is empty because that cycle has not happened.

**Recruiting players** include `stars, rating, ranking, heightInches,
weightPounds, hometown_{city,state,country,latitude,longitude}` and
`committedTo_*`. Counts are thin and uneven (316–743/year), i.e. roughly the
top ~400 of each class, not every signee. `recruiting_teams` class rankings are
similarly partial (112–294 teams/year) and 2027 is still empty.

**Draft** gives `overall, round, pick, overallRank, positionRank, height,
weight, position, draftTeam, sourceTeam*` for 1,544 picks, 2001–2026, ~58–60
per year. Note `sourceTeam` is the pre-draft team of record, so international
and G-League picks appear with non-college source teams.

## Lineups / substitutions: feasibility verdict

Probed 12 team-seasons plus 3 full games, 26 calls.

**Earliest season: 2024 (the 2023-24 season).** Hard cutoff, not a gap:

| Probe | `/lineups/team` | `/substitutions/team` |
|---|---:|---:|
| Vermont 2027 (season in progress) | 102 lineups / 525 unit-min | 426 events / 13 games |
| Duke 2026 | 98 / 1,535 unit-min | 1,294 / 38 games |
| Duke 2025 | 159 / 1,557 unit-min | 1,310 / 39 games |
| Duke 2024 | 129 / 1,441 unit-min | 1,082 / 36 games |
| Vermont 2024 | 207 / 1,403 unit-min | 1,439 / 35 games |
| Duke 2023, Purdue 2023 | **0** | **0** |
| Duke 2022 / 2020 / 2019 / 2016 / 2013 | **0** | **0** |

**Completeness: effectively 100% in aggregate** — but see the full-pull
section, which found that this aggregate test is too forgiving: it passes even
on team-games whose individual substitution events are incomplete. Divide
lineup `totalSeconds` by 2,400 (40
minutes) and you get the implied games covered: Duke 2024 → 36.0 vs 36 games
in the substitution feed; 2025 → 38.9 vs 39; 2026 → 38.4 vs 38 (overtime).
Vermont 2024 → 35.1 vs 35. Every minute of every game is attributed to a
five-man unit, for a one-bid league as well as a blue blood, and the
in-progress 2027 season is being populated live.

**Is it enough for lineup RAPM? Yes — and `/substitutions` is the better
input.** Each substitution row is a complete on-court *interval*, not an event:
`gameId, teamId, athleteId, athlete, position, opponentId, subIn_{period,
secondsRemaining, teamPoints, opponentPoints}, subOut_{...}`. Points at entry
and exit mean every player's stint plus/minus and duration falls straight out,
and intersecting the five concurrent intervals reconstructs exact five-man
stints with score margin — the design matrix for stint-level RAPM, without
touching play-by-play. `/lineups/{team,game}` is the complementary aggregate
view: 87 columns per lineup including `teamStats_possessions`, `pace`,
`offenseRating`, `defenseRating`, four factors and a full shot-type breakdown,
for both the unit and its opponents. Use substitutions for the stint geometry
and lineups for possession counts.

**Cost of a full pull.** With 365 D1 teams (per `/teams/directory`, season
2026):

| Route | Calls per season | Notes |
|---|---:|---|
| `/substitutions/team` for every team | **~365** | game-level rows; covers all ~6,300 games (each game twice, home + away) |
| `/lineups/team` for every team | **~365** | season aggregates only — loses game granularity |
| `/lineups/game` per game | ~6,300 | both teams per call; the only route to per-game lineup possessions |
| `/substitutions/game` per game | ~6,300 | redundant with the team route |

So **stint-level data for one season = ~365 calls**, and all four available
seasons (2024–2027) = **~1,460 calls**. Per-game lineup possessions for even
one season = ~6,300 calls and is out of reach on any route.

**Does that need the Patreon tier?** Not strictly — 365 calls fits inside one
free month with room to spare, so the four seasons can be walked over four
months, one season per month, spending nothing. But the free pool is shared
with CFB and resets monthly, so a patron tier is the practical answer if you
want all four seasons in one sitting or want per-game lineup possessions at
all. Recommendation: pull **`/substitutions/team` for season 2024 next month**
(~365 calls, leaves ~635 for everything else), validate stint reconstruction
against the play-by-play already in `data/mbb/raw/pbp_2024.parquet`, and only
then decide whether 2025–2027 justify paying. **Done — see the next section.**

## Substitutions 2024: the full pull

Run 2026-12-11, `cbbd subs --season 2024 --max-calls 400 --min-pool 380`.

### Calls spent

| Item | Calls |
|---|---:|
| `/teams/directory?season=2024` (the team list) | 1 |
| `/substitutions/team?season=2024&team=…` x 362 | 360 |
| already cached from the feasibility probe (Duke, Vermont) | 0 |
| `/info` before and after | 0 |
| **total this run** | **361** |

Server ledger: `usedCalls` 156 → 517, **`remainingCalls` 483**, pool resets
2027-01-01T00:00:00Z. Cumulative for the project: 517 of 1,000.

Two guards were used. `--max-calls 400` is the hard per-run ceiling
(`BudgetExhausted`); `--min-pool 380` is a new pre-flight check that aborts
**before** any fetch if `remainingCalls - max_calls` would fall under the
floor — so a run can never quietly drain the reserve. Neither fired.

**Spending the team list on the right season paid for itself.** The directory
for 2024 has **362** schools; the 2026 one has 365. The three extras
(Mercyhurst, New Haven, West Georgia) joined D1 after 2023-24, so reusing the
cached 2026 list would have burned 3 calls on guaranteed-empty responses.
`d1_teams()` therefore always fetches `/teams/directory` for the season being
pulled and caches it as `teams_directory_<season>.parquet`.

### Coverage

`data/mbb/raw/cbbd/substitutions_2024.parquet` — **409,218 rows x 26 cols,
7.5 MB**.

| | |
|---|---:|
| teams requested / fetched | 362 / **362** (0 empty, 0 HTTP failures) |
| games | **6,125** |
| distinct players | 4,974 |
| on-court intervals | 409,218 (median 34 per team-game) |
| D1-vs-D1 games with **both** sides | **5,721 of 5,731 (99.83%)** |
| games with one side only (D1 vs non-D1 opponent) | 404 |

The 5,731 denominator is the `lines_2024` game index filtered to pairs of 2024
D1 schools (5,611 regular season + 120 postseason). Only **10** such games are
absent entirely. The 404 one-sided games are D1 teams hosting non-D1
opponents: we get the D1 team's intervals, and the opponent is never queried
because it is not in the directory — expected, not a gap.

Schema is the raw payload (`gameId, startDate, teamId, team, conference,
athleteId, athlete, position, opponentId, opponent, opponentConference,
subIn_{period, secondsRemaining, teamPoints, opponentPoints},
subOut_{…}`) plus `season` and six derived columns computed at write time:

- `subIn_elapsed` / `subOut_elapsed` — seconds since tip-off, period-aware
  (two 1,200s halves then 300s overtimes), so intervals are directly
  intersectable across the two teams of a game;
- `seconds_played`, `team_points`, `opponent_points`, `plus_minus` — the
  interval's duration and its score deltas.

`position` is never null; no interval has a negative duration or a missing
`subOut`; 826 intervals are zero-length (a player subbed in and out at the
same dead ball); 62,179 intervals legitimately span a period boundary (a
player who stays on through the break is one interval, not two).

### Validation against ESPN play-by-play

CBBD game ids are its own; games were matched to `data/mbb/raw/pbp_2024.parquet`
on **(date ±1 day, unordered pair of ESPN team ids)**, mapping CBBD `teamId` →
ESPN id through `teams.parquet.sourceId`. **6,036 of 6,125** CBBD games matched
an ESPN game (11,677 team-games); the unmatched remainder are mostly
one-sided non-D1 games whose opponent has no ESPN id in the CBBD team table.

**Five-game spot check** (random, both teams present in the pull). Four of the
five reconcile *exactly* on both sides — every instant has exactly five players,
player-seconds = 5 x game length, and `sum(plus_minus)/5` equals the ESPN final
margin (each point is counted by all five players on the floor, so dividing by
five recovers the margin):

| Game | Teams | ESPN final | 5-man at all times | player-sec vs 5x game | Σpm/5 vs ESPN margin |
|---|---|---|---|---|---|
| 9990 / 401599513 | Butler–Creighton | 99–98 | both | 12,000 / 12,000 | +1 / +1 and −1 / −1 |
| 10326 / 401607415 | Oregon St–Washington St | 58–64 | both | 12,000 / 12,000 | −6 / −6 and +6 / +6 |
| 11813 / 401625648 | Gonzaga–San Francisco | 89–77 | both | 12,000 / 12,000 | +12 / +12 and −12 / −12 |
| 9728 / 401587291 | Morehead St–W. Illinois | 64–50 | both | 12,000 / 12,000 | +14 / +14 and −14 / −14 |
| 11546 / 401596936 | Duquesne–VCU | 69–59 | **Duquesne only** | 12,000 vs **10,743** (VCU) | +10 / +10; VCU **−6.8 / −10** |

The VCU discrepancy is a **missing interval in the source feed**, not a parsing
bug: VCU runs with four recorded players for nine segments totalling 1,257s
(e.g. `[412, 573)` has Bairstow, Bamisile, Jackson, Billups and nobody else),
so a fifth player who entered at 412s and left at 573s never appears. With a
player's stint absent, his plus/minus is missing from the sum and the margin
comes up short.

**Season-wide, this is the one real caveat.** Sweeping every team-game:

| Players on court | Share of all team-game seconds |
|---:|---:|
| 5 (correct) | **93.06%** |
| 4 | 3.68% |
| 6 | 2.84% |
| 3 or fewer / 7 or more | 0.42% |

| Metric | Result |
|---|---:|
| team-games correct at **every** instant | 9,200 / 11,846 = **77.66%** |
| team-games correct ≥99% of the game | 78.9% |
| games clean on **both** sides (usable for joint 10-man stints) | 3,457 / 5,721 = **60.43%** |
| matched team-games where Σ`plus_minus`/5 == ESPN margin exactly | **78.45%** |
| median \|margin error\| / p90 / p99 / max | **0** / 1.2 / 4.2 / 13.4 |
| CBBD final score == ESPN final score | **97.35%** (309 of 11,677 differ) |

The two defect rates agree (77.7% vs 78.5%) because they have the same cause:
**where the lineup reconstruction is complete, the margin reconciles exactly.**
There are no self-overlapping intervals (0 cases of a player recorded on court
twice at once), so the errors are dropped sub-in events (→ 4-man segments) and
dropped sub-out events (→ 6-man segments), both inherited from the upstream
play-by-play.

Defects are **not** spread evenly — they track feed quality by league, and are
flat across the calendar (76–79% perfect every month):

| Worst | Perfect team-games | Best | Perfect team-games |
|---|---:|---|---:|
| SWAC | 41.5% | Big Sky | 97.0% |
| Southland | 57.2% | MVC | 96.0% |
| ACC | 61.2% | Big West | 92.0% |
| Metro | 65.5% | Big Ten | 90.9% |
| Big South | 66.8% | Pac-12 | 90.6% |

The middle of the distribution runs 68–89% (MEAC 67.3, Ivy 68.3, A-10 68.4,
WCC 68.6, Big 12 74.1, SEC 75.5, Big East 78.0, up through OVC 88.7).

**Verdict: usable, with filtering.** This corrects the earlier feasibility
read of "effectively 100% complete" — that judgement came from `/lineups`
aggregate `totalSeconds`, which sums to the right total *even when individual
substitution events are missing*, because the aggregate is built on a
different reconstruction. At interval level, 93% of court-time is exactly
five-man and 60% of games are clean on both sides. For stint-level RAPM the
practical recipe is to compute the 5-man sweep per team-game, keep the
**9,200 clean team-games / 3,457 clean games** (or keep only the segments
where both teams have exactly five), and drop the rest — a filter, not a
blocker, but it does mean an ACC- or SWAC-heavy design matrix loses
noticeably more data than a Big Sky one, which is a selection effect worth
carrying into the model. **Season 2025 is much cleaner — see below — so 2024
is the worst of the available seasons, not the typical one.**

## Substitutions 2025: the second season

Run 2026-12-12, same recipe. Pulled because the stint-RAPM experiment
(`docs/reports/player-stint.md`) found season 2025 had only **27% lineup
coverage** from ESPN play-by-play — ESPN's substitution events do not start
until 2025-02-12 — and named this the highest-value outstanding fix.

### Calls spent

| Item | Calls |
|---|---:|
| `/teams/directory?season=2025` | 1 |
| `/substitutions/team?season=2025&team=…` x 364 | 363 (Duke already cached from the probe) |
| **total this run** | **364** |

Server ledger: `usedCalls` 517 → **881**, **`remainingCalls` 119**, resets
2027-01-01. Cumulative project spend: 881 of 1,000 — **725 of that is the two
substitution seasons.**

This run deliberately lowered the shipped `--min-pool` floor from 380 to **80**
(`483 - 400 = 83 ≥ 80`, passing by 3 calls of headroom). That was an explicit,
user-approved trade: it buys the season the stint lane needed and accepts ~119
calls for the remainder of December.

### Coverage

`data/mbb/raw/cbbd/substitutions_2025.parquet` — **430,190 rows x 26 cols,
7.8 MB**, columns byte-identical to the 2024 file (same code path, so the same
six derived columns).

| | 2024 | 2025 |
|---|---:|---:|
| D1 teams requested / fetched | 362 / 362 | **364 / 364** (0 empty, 0 failures) |
| games | 6,125 | **6,281** |
| on-court intervals | 409,218 | **430,190** (median 36 per team-game) |
| distinct players | 4,974 | **5,093** |
| D1-vs-D1 games with both sides | 5,721 / 5,731 = 99.83% | **5,755 / 5,769 = 99.76%** |
| one-sided games (vs non-D1) | 404 | 526 |

D1 membership grew by exactly two — **Mercyhurst** and **West Georgia** joined
for 2024-25 and none left, so 362 → 364 (New Haven arrives in 2026). Only 13
D1-vs-D1 games are missing outright. As in 2024, `position` is never null, no
interval has a negative duration, 773 are zero-length dead-ball swaps, and
63,135 legitimately span a period boundary.

### Validation against ESPN play-by-play — and it is much cleaner

Same method: matched on (date ±1 day, unordered ESPN team-id pair) via
`teams.parquet.sourceId`; **6,124 of 6,281** games matched `pbp_2025.parquet`
(11,767 team-games).

| Metric | 2024 | 2025 | Change |
|---|---:|---:|:--|
| **exactly-5 share of all court-time** | 93.06% | **98.94%** | **+5.9pp** |
| team-games correct at every instant | 77.66% | **93.86%** (11,297/12,036) | **+16.2pp** |
| team-games ≥99% correct | 78.9% | **95.33%** | +16.4pp |
| **games clean on both sides** | 60.43% | **88.51%** (5,094/5,755) | **+28.1pp** |
| Σ`plus_minus`/5 == ESPN margin exactly | 78.45% | **93.86%** | +15.4pp |
| CBBD final score == ESPN final score | 97.35% | **98.33%** (196 differ) | +1.0pp |
| median / p90 / p99 / max abs margin error | 0 / 1.2 / 4.2 / 13.4 | **0 / 0 / 2.0 / 28.0** | p90 now 0 |

Time at the wrong lineup size collapses: 0.71% at four players (was 3.68%) and
0.32% at six (was 2.84%). Still **zero** self-overlapping intervals, so the
residual errors remain dropped sub-in/sub-out events upstream, not duplicates.

**Five-game spot check** (random, both sides present): **9 of 10 team-games
perfect** — Iowa–Wisconsin, Howard–Morgan State, Morehead St–SIU Edwardsville
and the BYU–Iowa State overtime game (15,000 player-seconds for a 25-minute
game, margin ±3, both sides exact) all reconcile to the point. The single
defect is NC State at Clemson: 70.96% five-man coverage, 11,303 of 12,000
player-seconds, margin −8.2 against ESPN's −10 — the same missing-interval
signature as 2024's VCU case.

Per-conference spread narrows sharply. The worst league in 2025 (NEC, 81.3%
perfect) is better than 2024's *median*, and 2024's problem leagues largely
recovered — the ACC goes 61.2% → above the 2025 worst-six cutoff, SWAC 41.5% →
85.6%. Best: CUSA 97.9%, Am. East 97.6%, Big Ten 97.2%, A-10 97.0%, Mountain
West 97.0%, MVC 97.0%. Monthly rates are flat at 92–96%.

Two anomalies worth knowing, both negligible: 402 team-games exceed 5x game
length (median overage 75s) against 324 that fall short, and **one** team-game
(`gameId 209587`) has its whole roster recorded twice, giving 2,400s of ≥8
players on court. Filter on the five-man sweep and all of it drops out.

### Combined 2024 + 2025, as the stint lane should consume it

| | 2024 | 2025 | **Combined** |
|---|---:|---:|---:|
| intervals | 409,218 | 430,190 | **839,408** |
| games | 6,125 | 6,281 | **12,406** |
| team-games | 11,846 | 12,036 | **23,882** |
| clean team-games (5-man throughout) | 9,200 | 11,297 | **20,497 (85.8%)** |
| **games clean on both sides** | 3,457 | 5,094 | **8,551** |

So the two seasons together hand the stint lane **8,551 fully reconstructable
games** — both teams, every second a known five-man unit, margin reconciling
exactly to ESPN. Against `player-stint.md`'s 27% ESPN-derived coverage for
2025, the CBBD route takes 2025 alone to **88.5% of games usable on both
sides**, and it does not depend on ESPN emitting substitution events at all.

### Per-season plan for 2026 / 2027

**Nothing further can be pulled in December 2026** — 119 calls remain and a
season costs ~366. Both pulls below wait for the **2027-01-01 reset**. Each
season is ~366 calls (1 directory + ~365 teams); the 2024 and 2025 pulls are
cached and replay at zero cost.

| Month | Command | Calls | Note |
|---|---|---:|---|
| Jan 2027 | `cbbd subs --season 2026 --max-calls 400 --min-pool 380` | ~366 | 2025-26; complete season. 365 teams (New Haven joins) |
| Feb 2027 | `cbbd subs --season 2027 --max-calls 400 --min-pool 380` | ~366 | **in progress** — pulls the season to date |
| Apr/May 2027 | `cbbd subs --season 2027 --refresh --max-calls 400` | ~366 | re-pull 2027 once the season ends, to pick up games played after the February snapshot |

Notes for those runs:

- `--min-pool 380` is the default safety rail; lower it only as a deliberate,
  approved trade the way the 2025 run did, and raise it if the CFB side of the
  shared pool has claims on the month.
- The run is **resumable**: a budget stop still writes the partial parquet, and
  the next run skips every team already in the cache, so a season can be split
  across two months if the pool is tight.
- Always let `d1_teams()` fetch the directory for *that* season (1 call) — team
  counts move: 362 in 2024, 364 in 2025, 365 in 2026.
- Season 2027 is live, so the mid-season pull plus the post-season `--refresh`
  double its cost. If the in-progress season is not urgent, pull 2027 once in
  April 2027 and save ~366 calls.
- `/substitutions/team` only exists from 2024 on, so 2024–2027 is the whole
  universe. After the 2027 refresh the dataset is complete and the endpoint
  needs no further calls until the 2028 season.

## Not pulled, worth considering

Cheap and high-value, all 1 call per season:

- `/stats/player/season` and `/stats/player/shooting/season` — 18 calls each
  for 2010–2027; a per-player season aggregate with shot-type splits, directly
  useful as a RAPM prior.
- `/stats/team/season` + `/stats/team/shooting/season` — 18 calls each.
- `/teams/roster?season=` — 18 calls, full rosters with ids, the join key
  between recruiting/portal and play-by-play.
- `/games/teams` — ~3 calls/season, team box scores with advanced metrics.

That whole list is ~130 calls, which **no longer fits** in the **119** left
after the two substitution pulls — it is the natural first claim on the
2027-01-01 pool, before or alongside the season-2026 subs pull (~366 + ~130 =
~496, comfortably inside a fresh 1,000).

## Refresh commands

```bash
cd src && python3 -m hoops.scrape.cbbd info                 # free: tier + remaining balance
cd src && python3 -m hoops.scrape.cbbd all --max-calls 250  # everything (0 calls if cached)
```

Per step, with its own season range:

```bash
cd src && python3 -m hoops.scrape.cbbd lines       --start 2027 --end 2027 --max-calls 5
cd src && python3 -m hoops.scrape.cbbd portal      --start 2027 --end 2027 --max-calls 2
cd src && python3 -m hoops.scrape.cbbd recruiting  --start 2027 --end 2027 --max-calls 3
cd src && python3 -m hoops.scrape.cbbd ratings     --max-calls 3   # 3 calls = all seasons
cd src && python3 -m hoops.scrape.cbbd rankings    --start 2027 --end 2027 --max-calls 2
cd src && python3 -m hoops.scrape.cbbd draft       --max-calls 3
cd src && python3 -m hoops.scrape.cbbd reference   --max-calls 5
cd src && python3 -m hoops.scrape.cbbd feasibility --max-calls 30
cd src && python3 -m hoops.scrape.cbbd subs --season 2024 --max-calls 400 --min-pool 380
cd src && python3 -m hoops.scrape.cbbd subs --season 2025 --max-calls 400 --min-pool 380
```

`subs` is the only expensive step and is deliberately **excluded from `all`**:
one call per team-season, ~366 for a full season. `--min-pool N` aborts before
the first fetch if `remainingCalls - max_calls` would drop below `N`.

Nothing re-fetches unless you pass `--refresh`, which **spends calls** — for
the live season only, and check `info` first. `--max-calls` is a hard stop: the
run aborts with `[budget] stopping at N/N` and reports how far it got.

In-season refresh worth repeating (5 calls/week): `lines`, `rankings` and
`ratings` for 2027.
