# Team + player ID crosswalk — every harvested source → ESPN

Built 2026-12-11 · module `src/hoops/crosswalk.py` · overrides
`src/hoops/team_aliases.json` · output `data/mbb/raw/crosswalk/`

**Headline:** every one of the eight team sources now resolves to ESPN team ids
at **100 % of D1 team-seasons**, with **zero wrong matches** in the random
25-row-per-source audit and **zero** disagreements between the accepted id and
the independent (date, score) game evidence. The thing that made that possible
is not better fuzzy matching — it is refusing to use fuzzy matching as
evidence. 1,276 team keys were settled or corroborated by an actual ESPN game
matched on date and final score; the rest are exact normalized-name hits,
CBBD's and KenPom's own ESPN ids, and 347 hand-checked entries in
`team_aliases.json` (140 pointing at an id, 207 declaring a key non-D1 or
ESPN-id-less).

The player side is deliberately bounded: deterministic (season, team, name)
joins only, no tail-chasing. Torvik↔ESPN lands at **96.5 % for 2010–2027**
(2008–2009 are structurally impossible — ESPN has no player box scores before
2010), NCAA official at **98.2 %**, and On3's 4,177 embedded ESPN recruiting
ids come across for free.

---

## 1. What got built

| file | rows | what it is |
|---|---|---|
| `data/mbb/raw/crosswalk/teams.parquet` | 5,822 | long format, one row per (source, source key) |
| `data/mbb/raw/crosswalk/players.parquet` | 139,385 | one row per (source, player key, season) |

Both are gitignored and fully rebuildable from `data/mbb/raw/`.

### `teams.parquet`

| column | type | notes |
|---|---|---|
| `source` | str | `espn`, `torvik`, `ncaa`, `massey`, `kenpom`, `cbbd`, `sbro`, `theodds`, `on3_team`, `on3_commit`, `247_team`, `247_commit`, `247_portal`, `nba_draft_school` |
| `source_id` | str | the source's own id where it has one (CBBD team id, NCAA team id, On3 org key, ESPN id for the spine); null for name-keyed sources |
| `source_name` | str | the raw spelling, exactly as harvested |
| `espn_team_id` | Int64 | **the spine.** Null only for declared non-D1 / no-ESPN-id keys |
| `season_first`, `season_last` | Int64 | the span over which that spelling was seen in that source |
| `match_method` | str | see §3 |
| `confidence` | str | `high` / `medium` / `none` |

### `players.parquet`

| column | type | notes |
|---|---|---|
| `source` | str | `torvik`, `ncaa`, `on3_recruit`, `on3_recruit_athlete`, `247_recruit`, `247_portal`, `cbbd_recruit`, `cbbd_portal`, `cbbd_athlete` |
| `source_id` | str | Torvik `player_id`, On3 `on3_key`, 247 `player_id`, CBBD `athleteId`/`id` |
| `source_alt_id` | str | a second id the source ships: On3's `id_247`, CBBD's `sourceId` (**which is the 247 composite id, not ESPN's** — verified: Cooper Flagg = `46129443` in both) |
| `source_name` | str | raw player name |
| `espn_player_id` | Int64 | ESPN athlete id — except for `on3_recruit`, see the warning in §5 |
| `espn_team_id` | Int64 | the team the join went through |
| `season` | Int64 | |
| `match_method` | str | `season_team_name`, `commit_team_name`, `from_team_name`, `embedded_espn_recruiting_id`, `no_team`, `ambiguous_name`, `unmatched` |

---

## 2. Method — and why it is not fuzzy matching

Four stages, in strict precedence order:

1. **Normalize** (`normalize_team`). HTML-unescape (NCAA ships `A&amp;M`),
   NFKD-fold accents, split camel case (SBRO ships `OhioState` and
   `CSBakersfield` with no spaces), drop punctuation, then expand tokens and
   join **without spaces**. The space-free key is what makes SBRO's format
   solvable by the same function as everyone else's.
   - `st` → `state` when it is the last token, `saint` anywhere else
     (`Ohio St.` → `ohiostate`, `St. John's` → `saintjohns`,
     `Mt. St. Mary's` → `mountsaintmarys`).
   - directional and state abbreviations: `N./No./Northern` → `north`,
     `Ky.` → `kentucky`, `Ark.` → `arkansas`, `Caro.` → `carolina`, …
   - `cal` / `UC` → `california`, `CS` / `CSU` → `cal state`,
     `NC` / `N.C.` / `UNC` → `north carolina`, `UMass` → `massachusetts`.
     These are applied **symmetrically to both sides**, so a rewrite that
     looks wrong in isolation (`La Salle` → `louisianasalle`) is still a
     correct join key. Only *cross-team* collisions matter, and the index
     builder detects those: exactly one survives
     (`SDSU` = South Dakota State *and* San Diego State), and it is dropped
     rather than guessed.
2. **Exact match** against the ESPN name index: 1,190 keys built from every
   historical spelling of every ESPN team — `teams_<yr>.parquet` 2010–2027,
   `espn_api/teams.parquet`, `espn_api/standings_<yr>.parquet` back to 2003
   (which is also how pre-2010 D1 membership is known), across display name,
   short name, location, abbreviation and slug, plus mascot-stripped forms.
3. **`team_aliases.json`** — 347 committed manual entries, each one looked at:
   140 point at an ESPN id, 207 declare a key non-D1 or ESPN-id-less. Keys are
   raw source spellings and are normalized at load, so one entry covers
   `Grambling St.`, `GramblingSt` and On3's `Grambling State Tigers`.
4. **Game evidence** (`GameEvidence`). For each source game, look up the ESPN
   schedule by `(date, unordered score pair)`. If exactly one ESPN game
   matches, orient it by **which side carries which score** — so the source's
   home/away convention never matters — and cast one vote per side. A key is
   accepted on evidence alone when it has ≥3 votes at ≥80 % share, or ≥2
   unanimous votes. 96.1 % of ESPN's 98,319 `(date, score pair)` keys are
   unique, which is what makes this work.

**Fuzzy matching (`difflib`) is only ever a candidate generator.** It can
confirm a thin unanimous vote (`fuzzy+games`); it can never produce a match on
its own. There is no code path where string similarity alone assigns an id.

### Precedence, and the one case where evidence beats spelling

Alias > strong game evidence > exact name > unanimous-thin evidence > nothing.
The reason evidence outranks spelling is a real trap found in the NCAA feed:

> NCAA `games_2019.parquet` contains a team named plainly **`Miami`** whose
> `away_record` field reads `OH`. The parenthetical `(OH)` leaked out of the
> name and into the record column. Matching on the name gives Miami (FL),
> id 2390. The game — 2019-02-02, 59–48 at Eastern Michigan — is Miami (OH),
> id 193, and the (date, score) vote says so. `python3 -m hoops.crosswalk
> conflicts` exists to surface exactly this class of disagreement; it now
> prints an empty table.

### A verifier that was removed for being wrong

An earlier version voted Massey names onto ESPN ids by matching
end-of-season W-L records against ESPN standings. It produced **three wrong
matches** (Boston College, Northern Iowa and Tennessee Tech all landed on
Maine / Chicago State) because a 20–12 record is shared by dozens of teams
and the "unique hit" was coincidence. It is gone. Massey is resolved by
spelling and verified out-of-band by **conference agreement** (§4), which is
independent of the name.

---

## 3. Per-source results

### Team keys

| source | keys | matched | excluded | unmatched | rate |
|---|---|---|---|---|---|
| `espn` (the spine) | 373 | 373 | 0 | 0 | 100.0 % |
| `torvik` | 384 | 384 | 0 | 0 | 100.0 % |
| `ncaa` | 651 | 651 | 0 | 0 | 100.0 % |
| `massey` | 384 | 384 | 0 | 0 | 100.0 % |
| `kenpom` | 398 | 398 | 0 | 0 | 100.0 % |
| `cbbd` | 1,547 | 1,492 | 55 | 0 | 100.0 % |
| `sbro` | 506 | 498 | 8 | 0 | 100.0 % |
| `theodds` | 194 | 194 | 0 | 0 | 100.0 % |
| `on3_team` | 394 | 382 | 12 | 0 | 100.0 % |
| `on3_commit` | 235 | 233 | 2 | 0 | 100.0 % |
| `247_team` | 104 | 104 | 0 | 0 | 100.0 % |
| `247_commit` | 87 | 86 | 1 | 0 | 100.0 % |
| `247_portal` | 280 | 278 | 2 | 0 | 100.0 % |
| `nba_draft_school` | 285 | 158 | 127 | 0 | 100.0 % |

"Excluded" = keys declared in `team_aliases.json` as non-D1 or as having no
ESPN id at all. They are listed individually in §6, not swept under a rug.

### Team-seasons (the actual quality bar)

| source | team-season spans | matched | rate |
|---|---|---|---|
| `espn` | 8,404 | 8,404 | 100.00 % |
| `torvik` | 7,237 | 7,237 | 100.00 % |
| `ncaa` | 651 | 651 | 100.00 % |
| `massey` | 4,932 | 4,932 | 100.00 % |
| `kenpom` | 8,684 | 8,684 | 100.00 % |
| `cbbd` | 20,258 | 20,258 | 100.00 % |
| `sbro` | 5,505 | 5,505 | 100.00 % |
| `theodds` | 194 | 194 | 100.00 % |
| `on3_team` | 5,573 | 5,573 | 100.00 % |
| `on3_commit` | 2,244 | 2,244 | 100.00 % |
| `247_team` | 1,262 | 1,262 | 100.00 % |
| `247_commit` | 864 | 864 | 100.00 % |
| `247_portal` | 979 | 979 | 100.00 % |
| `nba_draft_school` | 1,220 | 1,220 | 100.00 % |

Independently: CBBD's own `ratings_<yr>` tables are 19,444 team-season rows
across 1950–2027, of which **19,388 (99.71 %)** carry a mapped ESPN id, and
**100.00 %** from season 2001 onward.

### How each id was established

| source | method | n |
|---|---|---|
| torvik | `exact_name+games` | 351 |
| torvik | `alias` | 33 |
| ncaa | `exact_name+games` | 528 |
| ncaa | `alias` | 23 |
| ncaa | `exact_name` | 99 |
| ncaa | `games_over_name` | 1 |
| sbro | `exact_name+games` | 383 |
| sbro | `alias` | 65 |
| sbro | `exact_name` | 37 |
| sbro | `games` | 12 |
| sbro | `games_weak` | 1 |
| sbro | `non_d1` | 8 |
| massey | `exact_name` | 333 |
| massey | `alias` | 51 |
| kenpom | `source_id+exact_name` | 369 |
| kenpom | `source_id` | 29 |
| cbbd | `source_id+exact_name` | 373 |
| cbbd | `source_id` | 1,056 |
| cbbd | `exact_name` | 62 |
| cbbd | `alias` | 1 |
| cbbd | `no_espn_id` | 55 |
| theodds | `exact_name` | 186 |
| theodds | `alias` | 8 |
| on3_team | `exact_name` 346 · `alias` 36 · `non_d1` 12 | 394 |
| on3_commit | `exact_name` 214 · `alias` 19 · `non_d1` 2 | 235 |
| 247_team | `exact_name` 101 · `alias` 3 | 104 |
| 247_commit | `exact_name` 82 · `alias` 4 · `non_d1` 1 | 87 |
| 247_portal | `exact_name` 265 · `alias` 13 · `non_d1` 2 | 280 |
| nba_draft_school | `exact_name` 148 · `alias` 10 · `non_d1` 127 | 285 |

`exact_name+games` means the name match and the (date, score) vote
independently agreed — **1,262 keys carry that double confirmation** (torvik
351, ncaa 528, sbro 383). A further 14 were settled by game evidence where the
name gave nothing (`games` 12, `games_weak` 1) or where the evidence overrode
the name (`games_over_name` 1), for **1,276 game-backed keys** in total.

### Two sources that came in cheaper than expected

- **CBBD ships ESPN's id.** `cbbd/teams.parquet` has a `sourceId` column that
  *is* the ESPN team id — verified on all 365 current D1 teams (names agree on
  363 of 365; the two "disagreements" are `New Orleans`/`LSU New Orleans` and
  `St. Thomas-Minnesota`/`St. Thomas`, both the same school). Since CBBD's
  lines, portal, recruiting, ratings, rankings, lineups and subs tables all key
  on CBBD's internal `teamId`, that one mapping unlocks the whole directory.
  This is not documented in `docs/reports/cbbd.md` — it was found by checking.
- **The KenPom crosswalk is correct.** All 398 rows of
  `kenpom_team_crosswalk.parquet` were re-derived independently by name; where
  both methods resolve (369 of 398) they agree **100 %**, with zero conflicts.
  The remaining 29 are names our normalizer alone cannot place (`Morris Brown`,
  `Birmingham Southern`, `Southwest Texas St.`) and are taken on the
  crosswalk's authority. `kenpom_ratings.parquet` adds exactly one spelling the
  crosswalk lacks, `North Carolina St.`, now aliased.

---

## 4. Audit — 25 random keys per source, zero wrong matches

Reproduce with `cd src && python3 -m hoops.crosswalk audit --n 25 --seed 11`.
Game-verified sources show one real game whose date and final score pin the
mapping; the verifier prints `MISMATCH` if the resolved id is not one of the
two teams in that game. **No row printed `MISMATCH`.**

#### torvik — verified by date + score against the ESPN schedule

| source team | → ESPN team | verified game | ESPN opponent |
|---|---|---|---|
| Oregon | Oregon Ducks | 2009-11-13 94–43 | Winston Salem Rams |
| Southern Miss | Southern Miss Golden Eagles | 2009-11-14 79–72 | Louisiana Ragin' Cajuns |
| Portland | Portland Pilots | 2009-11-14 64–58 | Eastern Washington Eagles |
| Saint Joseph's | Saint Joseph's Hawks | 2009-11-13 77–67 | Drexel Dragons |
| Temple | Temple Owls | 2009-11-14 76–56 | Delaware Blue Hens |
| Gardner Webb | Gardner-Webb Runnin' Bulldogs | 2009-11-23 72–93 | North Carolina Tar Heels |
| Fordham | Fordham Rams | 2009-11-13 73–76 | Maine Black Bears |
| Saint Mary's | Saint Mary's Gaels | 2009-11-13 100–68 | New Mexico State Aggies |
| Providence | Providence Friars | 2009-11-13 96–53 | Bryant Bulldogs |
| UC San Diego | UC San Diego Tritons | 2020-12-22 77–51 | University of Saint Katherine Firebirds |
| Towson | Towson Tigers | 2009-11-13 82–71 | Miami (OH) RedHawks |
| Fresno St. | Fresno State Bulldogs | 2009-11-17 65–59 | Northern Arizona Lumberjacks |
| Charleston Southern | Charleston Southern Buccaneers | 2009-11-13 51–89 | Maryland Terrapins |
| Oklahoma St. | Oklahoma State Cowboys | 2009-11-14 86–64 | Seattle U Redhawks |
| Louisiana Monroe | UL Monroe Warhawks | 2009-11-13 62–82 | LSU Tigers |
| **Dixie St.** | Utah Tech Trailblazers | *(no uniquely-scored game)* | — |
| Central Michigan | Central Michigan Chippewas | 2009-11-14 68–71 | Princeton Tigers |
| South Alabama | South Alabama Jaguars | 2009-11-13 76–64 | Houston Christian Huskies |
| Weber St. | Weber State Wildcats | 2009-11-13 60–66 | Utah State Aggies |
| UCF | UCF Knights | 2009-11-13 84–67 | Massachusetts Minutemen |
| Bellarmine | Bellarmine Knights | 2020-12-04 54–76 | Duke Blue Devils |
| Tennessee Tech | Tennessee Tech Golden Eagles | 2009-11-13 50–87 | Minnesota Golden Gophers |
| New Mexico St. | New Mexico State Aggies | 2009-11-13 68–100 | Saint Mary's Gaels |
| USC Upstate | South Carolina Upstate Spartans | 2009-11-14 49–76 | Nebraska Cornhuskers |
| Troy | Troy Trojans | 2009-11-20 58–80 | Florida Gators |

24 / 25 game-verified, 0 mismatches. `Dixie St.` is the pre-rebrand spelling
Torvik used for only 2021–2022; both of its sampled games shared a
(date, score) key with another game, so the sampler had nothing unique to
show. Its id comes from the alias table (`Dixie St` → Utah Tech, 3101).

#### sbro — verified by date + score

| source team | → ESPN team | verified game | ESPN opponent |
|---|---|---|---|
| Rutgers | Rutgers Scarlet Knights | 2009-11-14 74–67 | Marist Red Foxes |
| **ColoradoSt.** | Colorado State Rams | *(2008 only — before ESPN coverage)* | — |
| PrairieViewAM | Prairie View A&M Panthers | 2019-11-23 78–72 | Central Arkansas Bears |
| AlabamaState | Alabama State Hornets | 2010-01-11 75–73 | Arkansas-Pine Bluff Golden Lions |
| UCSanDiego | UC San Diego Tritons | 2021-01-09 65–79 | UC Irvine Anteaters |
| No.Colorado | Northern Colorado Bears | 2009-11-20 66–62 | Texas Southern Tigers |
| BethuneCookman | Bethune-Cookman Wildcats | 2010-02-05 65–58 | Coppin State Eagles |
| Bellarmine | Bellarmine Knights | 2020-12-04 54–76 | Duke Blue Devils |
| ArkMonticello | Arkansas-Monticello Weevils | 2009-11-23 44–70 | Western Carolina Catamounts |
| Detroit | Detroit Mercy Titans | 2020-01-23 76–64 | IU Indianapolis Jaguars |
| Valparaiso | Valparaiso Beacons | 2009-11-13 78–88 | Ball State Cardinals |
| FlaAtlantic | Florida Atlantic Owls | 2009-11-23 66–73 | Manhattan Jaspers |
| **OregonSt.** | Oregon State Beavers | *(2008 only)* | — |
| Arizona | Arizona Wildcats | 2009-11-15 87–70 | Northern Arizona Lumberjacks |
| TennesseeChat | Chattanooga Mocs | 2009-11-22 49–75 | Richmond Spiders |
| Monmouth | Monmouth Hawks | 2009-11-17 34–58 | Saint Peter's Peacocks |
| IllinoisState | Illinois State Redbirds | 2009-11-27 79–66 | Norfolk State Spartans |
| MiddleTennSt | Middle Tennessee Blue Raiders | 2009-11-15 68–81 | Ohio Bobcats |
| **OklahomaSt.** | Oklahoma State Cowboys | *(2008 only)* | — |
| UMassLowell | UMass Lowell River Hawks | 2015-12-28 66–89 | Rutgers Scarlet Knights |
| DixieState | Utah Tech Trailblazers | 2020-12-02 74–73 | North Dakota Fighting Hawks |
| NewMexicoState | New Mexico State Aggies | 2009-11-13 68–100 | Saint Mary's Gaels |
| Evansville | Evansville Purple Aces | 2009-11-21 60–64 | Butler Bulldogs |
| Rice | Rice Owls | 2009-11-13 81–51 | Sacramento State Hornets |
| Harvard | Harvard Crimson | 2009-11-15 87–85 | William & Mary Tribe |

22 / 25 game-verified, 0 mismatches. The three blanks are all 2008-only `St.`
spellings — SBRO 2008 covers Nov 2007–Mar 2008 and ESPN's schedule parquet
starts with season 2010 (Nov 2009), so there is nothing to check them against.
All three are plain `exact_name` hits (`OhioSt.` → `ohiostate`).

#### ncaa — verified by date + score, keyed on the NCAA team id

| NCAA id (name) | → ESPN team | verified game | ESPN opponent |
|---|---|---|---|
| 609681 (UNC Asheville) | UNC Asheville Bulldogs | 2026-01-31 71–84 | Winthrop Eagles |
| 450467 (UAB) | UAB Blazers | 2019-02-02 78–79 | Middle Tennessee Blue Raiders |
| 450563 (Grambling) | Grambling Tigers | 2019-02-02 79–55 | Arkansas-Pine Bluff Golden Lions |
| 609634 (Boston College) | Boston College Eagles | 2026-01-31 66–73 | Virginia Cavaliers |
| 450779 (Western Ky.) | Western Kentucky Hilltoppers | 2019-02-02 76–59 | UTEP Miners |
| 609574 (Indiana) | Indiana Hoosiers | 2026-01-31 98–97 | UCLA Bruins |
| 609737 (George Mason) | George Mason Patriots | 2026-01-31 77–73 | St. Bonaventure Bonnies |
| **450561 (Georgia)** | Georgia Bulldogs | *(sample has 1 game, non-unique score)* | — |
| 450752 (UTSA) | UTSA Roadrunners | 2019-02-02 116–106 | Marshall Thundering Herd |
| 609476 (Missouri St.) | Missouri State Bears | 2026-01-31 74–67 | Jacksonville State Gamecocks |
| 450726 (SIUE) | SIU Edwardsville Cougars | 2019-02-02 88–82 | Eastern Kentucky Colonels |
| **609697 (UCF)** | UCF Knights | *(non-unique score)* | — |
| 450792 (Central Ark.) | Central Arkansas Bears | 2019-02-02 75–80 | Northwestern State Demons |
| 450495 (Cal Poly) | Cal Poly Mustangs | 2019-02-02 65–83 | Cal State Northridge Matadors |
| 450544 (Eastern Wash.) | Eastern Washington Eagles | 2019-02-02 82–79 | Southern Utah Thunderbirds |
| 609750 (Houston Christian) | Houston Christian Huskies | 2026-01-31 71–73 | Texas A&M-Corpus Christi Islanders |
| 450587 (James Madison) | James Madison Dukes | 2019-02-02 104–95 | UNC Wilmington Seahawks |
| 609567 (Yale) | Yale Bulldogs | 2026-01-30 83–68 | Dartmouth Big Green |
| **450794 (Elon)** | Elon Phoenix | *(non-unique score)* | — |
| 609551 (Duquesne) | Duquesne Dukes | 2026-02-01 76–61 | Rhode Island Rams |
| **450541 (Eastern Ill.)** | Eastern Illinois Panthers | *(non-unique score)* | — |
| 450482 (Bethune-Cookman) | Bethune-Cookman Wildcats | 2019-02-02 74–64 | North Carolina Central Eagles |
| 450463 (Akron) | Akron Zips | 2019-02-02 65–53 | Ohio Bobcats |
| 450707 (Samford) | Samford Bulldogs | 2019-02-02 92–81 | Western Carolina Catamounts |
| **450703 (Saint Louis)** | Saint Louis Billikens | *(non-unique score)* | — |

20 / 25 game-verified, 0 mismatches. The NCAA 2019 sample is 162 games, so most
2019 team ids appear exactly once; when that one game shares a (date, score)
key with another ESPN game there is nothing unique to show. All five fall back
to `exact_name`.

#### massey / kenpom / cbbd — verified by conference agreement

Massey has no game table and no team id, so conference is the independent
check. Sample of 25 each; the full tables are in the command output. Every row
agreed except one, and that one is a real realignment, not an error:

| source | source team | source conf | → ESPN team | ESPN conf | verdict |
|---|---|---|---|---|---|
| massey | Boise St | MWC | Boise State Broncos | Mountain West | ✓ |
| massey | Monmouth NJ | CAA | Monmouth Hawks | CAA | ✓ |
| massey | N Kentucky | HL | Northern Kentucky Norse | Horizon | ✓ |
| massey | CS Bakersfield | BWC | Cal State Bakersfield Roadrunners | Big West | ✓ |
| massey | IUPU Ft Wayne | SL | Purdue Fort Wayne Mastodons | Summit | ✓ |
| massey | California | P12 | California Golden Bears | Pac-12 | ✓ |
| kenpom | Fort Wayne | Sum | Purdue Fort Wayne Mastodons | Summit | ✓ |
| kenpom | NJIT | AE | NJIT Highlanders | Am. East | ✓ |
| kenpom | Nicholls St. | Slnd | Nicholls Colonels | Southland | ✓ |
| kenpom | **Abilene Christian** | **WAC** | Abilene Christian Wildcats | **UAC** | realignment (ACU left the WAC for the UAC in 2024) — mapping is correct |
| cbbd | Miami (OH) | MAC | Miami (OH) RedHawks | MAC | ✓ |
| cbbd | California | ACC | California Golden Bears | ACC | ✓ |
| cbbd | Texas A&M-Corpus Christi | Southland | Texas A&M-Corpus Christi Islanders | Southland | ✓ |

**25 / 25 agreed for massey, 25 / 25 for cbbd, 24 / 25 for kenpom** (the 25th
being the realignment above).

#### theodds — verified by "do these two ids form a real ESPN game?"

The Odds API carries no scores (lines are pre-game), so each sampled matchup
was checked against the ESPN schedule for an actual game between the two
resolved ids on the commence date ±1 day. **25 / 25 found a real game**,
including the awkward ones: `Texas A&M-CC Islanders @ Boise State Broncos`,
`Sam Houston St Bearkats @ Nevada Wolf Pack`, `Prairie View Panthers @ San
Diego Toreros`, `Arkansas St Red Wolves @ St. Thomas (MN) Tommies`,
`Fort Wayne Mastodons @ Buffalo Bulls`.

#### on3_commit / 247_commit — verified by "did a recruit show up there?"

A commit-team mapping is corroborated when players On3 lists as committing to
that school later appear in that ESPN team's box scores. Sample of 25:

| commit team | → ESPN team | recruits found on that ESPN roster |
|---|---|---|
| The University of Texas at Arlington Mavericks | UT Arlington Mavericks | 3/3 |
| Gonzaga University Bulldogs | Gonzaga Bulldogs | 28/28 |
| North Carolina Tar Heels | North Carolina Tar Heels | 55/55 |
| Indiana Hoosiers | Indiana Hoosiers | 53/54 |
| LSU Tigers | LSU Tigers | 44/46 |
| Michigan State Spartans | Michigan State Spartans | 42/45 |
| Grand Canyon University Antelopes | Grand Canyon Lopes | 3/3 |
| California State University-Fullerton Titans | Cal State Fullerton Titans | 1/1 |
| Detroit Mercy Titans | Detroit Mercy Titans | 2/2 |
| Northwestern State Demons | Northwestern State Demons | 2/2 |
| Valparaiso Beacons | Valparaiso Beacons | 0/1 |

24 / 25 had at least one recruit land on the mapped ESPN roster (Valparaiso's
single sampled recruit never played, which is a player-side miss, not a team
mismapping).

### Cross-check: accepted id vs. game evidence, all sources

```
cd src && python3 -m hoops.crosswalk conflicts
```

Prints an empty table. There is **no key anywhere** whose accepted ESPN id
disagrees with what its games say.

---

## 5. Player crosswalk

| source | rows | matched | rate | rate on joinable rows | top non-match reason |
|---|---|---|---|---|---|
| `torvik` | 108,048 | 93,330 | 86.4 % | 86.4 % | unmatched (14,570) |
| `torvik` **2010–2027 only** | 96,690 | 93,330 | **96.5 %** | | |
| `ncaa` | 4,206 | 4,130 | **98.2 %** | 98.2 % | unmatched (74) |
| `on3_recruit` (embedded ids) | 5,114 | 4,177 | 81.7 % | 81.7 % | no_espn_id (937) |
| `on3_recruit_athlete` (name join) | 5,114 | 3,665 | 71.7 % | **94.5 %** | no_team (1,235) |
| `247_recruit` | 900 | 754 | 83.8 % | 95.6 % | no_team (111) |
| `247_portal` | 692 | 663 | 95.8 % | 96.1 % | unmatched (27) |
| `cbbd_recruit` | 8,554 | 6,398 | 74.8 % | 84.5 % | unmatched (1,168) |
| `cbbd_portal` | 6,689 | 6,327 | 94.6 % | 94.6 % | unmatched (358) |
| `cbbd_athlete` (subs sample) | 68 | 67 | 98.5 % | 98.5 % | unmatched (1) |

"Joinable rows" excludes rows whose *team* never resolved (an uncommitted or
pro-bound recruit has no team to join through), which is the denominator the
join itself is actually responsible for.

### Torvik ↔ ESPN, all 20 seasons

| season | roster rows | matched | rate |  | season | roster rows | matched | rate |
|---|---|---|---|---|---|---|---|---|
| 2008 | 4,742 | 0 | **0.0 %** | | 2018 | 5,536 | 5,309 | 95.9 % |
| 2009 | 6,616 | 0 | **0.0 %** | | 2019 | 5,494 | 5,333 | 97.1 % |
| 2010 | 5,090 | 4,934 | 96.9 % | | 2020 | 5,646 | 5,422 | 96.0 % |
| 2011 | 4,602 | 4,447 | 96.6 % | | 2021 | 5,490 | 5,315 | 96.8 % |
| 2012 | 4,655 | 4,508 | 96.8 % | | 2022 | 5,867 | 5,618 | 95.8 % |
| 2013 | 4,680 | 4,474 | 95.6 % | | 2023 | 5,743 | 5,595 | 97.4 % |
| 2014 | 4,798 | 4,628 | 96.5 % | | 2024 | 5,769 | 5,565 | 96.5 % |
| 2015 | 5,247 | 4,968 | 94.7 % | | 2025 | 5,797 | 5,678 | 97.9 % |
| 2016 | 5,448 | 5,273 | 96.8 % | | 2026 | 5,634 | 5,532 | 98.2 % |
| 2017 | 5,600 | 5,280 | 94.3 % | | 2027 | 5,594 | 5,451 | 97.4 % |

**2008 and 2009 are structurally impossible, not a failure.** This repo's
earliest ESPN player box score is `player_box_2010.parquet`, and
`rosters_*.parquet` only exists for 2025–2027, so there is no ESPN player
record of any kind for those two Torvik seasons. The 3.5 % residual in
2010–2027 is mostly roster players who never recorded a box-score appearance
(walk-ons, redshirts) plus spelling variants ESPN and Torvik disagree on
(`Dom Welch` / `Dominick Welch`). Chasing that tail was explicitly out of
scope.

### ⚠ On3's `espn_id` is NOT ESPN's athlete id

On3's player payload embeds each service's own player URL, and the ESPN one
points at **ESPN's recruiting database**, a different id namespace from the
`athlete_id` in ESPN's box scores. Of the 4,177 On3 players carrying an
`espn_id`, only **161 collide with any ESPN athlete id at all**, and those
collisions are coincidental (the ranges merely overlap: recruiting ids run
~50–250 k, athlete ids ~100 k–5 M).

The crosswalk therefore keeps them apart:

- `source = "on3_recruit"` → `espn_player_id` is the **ESPN recruiting id**,
  `match_method = "embedded_espn_recruiting_id"`. 4,177 / 5,114 (81.7 %), as
  `docs/reports/recruiting.md` promised. Join this to ESPN *recruiting* URLs,
  never to `player_box_*`.
- `source = "on3_recruit_athlete"` → `espn_player_id` is a real **ESPN athlete
  id**, obtained by joining (commit team, name, class_year + 1) against ESPN
  box scores. 3,665 / 3,879 joinable rows (94.5 %).

### CBBD player ids

CBBD's `recruiting_players_*` and `portal_*` carry a `sourceId` that is the
**247Sports composite id**, not ESPN's — Cooper Flagg is `46129443` in CBBD and
`46129443` in `recruiting/player_rankings_2024.parquet`. That id is preserved
in `source_alt_id`, which makes CBBD↔247 a free exact join. `lineups_sample`
and `subs_sample` carry only CBBD's internal `athleteId` with no `sourceId`, so
those are mapped by (season, team, name) — 67 / 68 on the sample.

### NCAA player names

The legacy feed's `LAST,FIRST` convention (`MOODY,AANEN`) is handled by
`normalize_player`, which flips on the comma, strips accents, punctuation and
generational suffixes (`Jr`, `Sr`, `II`–`V`), and lowercases. One parser trap
found on the way: the NCAA box has **two** pseudo-player rows per team — the
`TEAM` rebound row (flagged `is_team`) *and* an unflagged team-totals row that
carries the team's own name with a blank jersey and `200:00` minutes. Filtering
only on `is_team` leaves the totals row in and it reads as a player named
"Penn". Both are dropped by requiring a non-blank jersey.

---

## 6. The unmatched remainder, in full

Every key below is **declared** in `team_aliases.json`, so it is excluded from
the denominators rather than quietly failing. Nothing else is unmatched.

**`_non_d1` (3) + `sbro` nulls (5)** — SBRO prices the occasional non-D1
opponent, exactly as `docs/reports/odds.md` warned. ESPN has no team id for
these eight: `Alaska-Fairbanks`, `AlaskaFairbanks`, `RollinsCollege`,
`California,PA`, `CentralMissouriSt`, `ECentralOklahoma`, `PRMayaguez`,
`StillmanCollege`.

A further **25 SBRO names did resolve to real ESPN non-D1 ids** and are kept
rather than discarded — `Alabama-Huntsville` (2008), `Alaska-Anchorage` (1),
`Chaminade` (2124), `Michigan Tech` (2392), `Metro State` (2389),
`St. Leo` (2605), `West Alabama` (2695), `La Sierra` (3167), … — recovered by
walking every ESPN id that ever appears in `schedule_*.parquet` (1,350 ids),
not just the 373 D1 teams.

**`_no_espn_id` (55, all CBBD)** — programs CBBD tracks from the 1950s that
have no ESPN team id at any point in ESPN's coverage, every one of them gone
from D1 before 2000: `Brooklyn`, `New York University`, `U.S. International`,
`Northeastern Illinois`, `Armstrong`, `Baltimore`, `Loyola (LA)`, `Catholic`,
`Wabash`, `Williams`, `MIT`, `Grinnell`, … The latest season any of them
appears is **1998**, and CBBD coverage is 100 % from 2001 on.

**`nba_draft_school` (127)** — Basketball-Reference's `school` column is "last
team before the draft", which for international and G-League prospects is a pro
club: `Real Madrid`, `FC Barcelona`, `Žalgiris`, `Mega Basket`,
`NBA G League Ignite`, `Adelaide 36ers`, `Santa Cruz Warriors`, plus prep and
JUCO (`IMG Academy`, `John A. Logan`, `Chalmette HS`). Correctly unmappable to
a D1 team id. Two that *looked* like clubs but were real and are now aliased:
`Louisiana State` → LSU (99) and `Texas-Arlington` → UT Arlington (250).

**`on3_team` / `on3_commit` / `247_commit` / `247_portal` (17)** — On3 and 247
rank D2/D3/NAIA programs and prep schools alongside D1: `California, Pa.
Vulcans`, `Lincoln Memorial Railsplitters`, `Saginaw Valley State Cardinals`,
`Seattle Pacific University Falcon`, `Williams College Ephs`, `Grand Valley
State`, … plus the sentinel `Professional`, which is what On3 writes for a
player going straight to the pros. One genuinely ambiguous key is declared
null on purpose: 247's bare `Loyola` could be Chicago, Marymount or Maryland,
and guessing would be a wrong match.

### D1 teams no source covers

| ESPN id | team | why |
|---|---|---|
| 3 | Birmingham-Southern | D1 only 2003–2006 (ESPN standings); Torvik starts 2008, SBRO 2008, Massey 2010 |
| 2417 | Morris Brown | appears once, in ESPN's 2009 standings; left D1 in 2003 |

Both are reachable through `kenpom` and `cbbd`, which go back further. Every
other gap is a coverage-window artefact and is expected: Massey ends at 2023 so
it has no Le Moyne / Mercyhurst / New Haven / West Florida / West Georgia; SBRO
ends at 2022 so it also lacks Southern Indiana, Stonehill, Queens, Lindenwood
and East Texas A&M; the NCAA sample is 360 games on four dates so it only
touches 363 of 373 teams; The Odds API is one day's slate (194 teams).

---

## 7. How to re-run

```bash
cd src && python3 -m hoops.crosswalk build        # teams + players, ~4 s cold
cd src && python3 -m hoops.crosswalk teams        # teams only
cd src && python3 -m hoops.crosswalk players      # players only (needs teams)
cd src && python3 -m hoops.crosswalk report       # the match-rate tables above
cd src && python3 -m hoops.crosswalk audit --n 25 --seed 11
cd src && python3 -m hoops.crosswalk conflicts    # must print an empty table
```

Everything is read-only against `data/mbb/raw/` and deterministic — same
inputs, same output, no network.

**When a new source or season lands:**

1. `build`, then `report`. Anything with a nonzero `unmatched` count is new.
2. `conflicts` **must stay empty.** A row there means either a bad alias or a
   source whose game data disagrees with its own names — investigate before
   trusting the mapping.
3. For names in the new unmatched tail, run them through
   `EspnSpine.candidates()` for suggestions, confirm each against
   (date, score) or conference, then add it to `team_aliases.json` under
   `_global` (safe everywhere) or the source's own table (format-specific).
   Use `null` to declare a key non-D1, `_no_espn_id` for a real D1 program ESPN
   never had an id for.
4. Re-run `audit` and eyeball the new source's 25 rows.

### Watch-outs for whoever touches this next

- **Never accept a fuzzy match without independent confirmation.** The
  normalizer deliberately collapses some genuinely different strings
  (`La Salle` → `louisianasalle`); that is safe only because the collapse is
  symmetric and collisions are detected. A looser matcher is not.
- **`SDSU` is ambiguous** (South Dakota State *and* San Diego State) and is the
  one key the index refuses to resolve. If a source uses it, give that source
  its own alias entry.
- Adding a word to `_DROP_TOKENS` is risky: dropping `college` would collapse
  Boston College into Boston University and the index would then drop *both*.
- NCAA team ids are **era-specific namespaces** — 2019 ids are `450xxx`, 2026
  ids are `609xxx`, and they do not overlap. The crosswalk keys on the id and
  records `season_first`/`season_last`, so never assume one id spans eras.
- The NCAA harvester puts a team's state parenthetical in the *record* column
  (`Miami` + `away_record = "OH"`). If you add NCAA seasons, re-check
  `conflicts` — that is the trap it is built to catch.
