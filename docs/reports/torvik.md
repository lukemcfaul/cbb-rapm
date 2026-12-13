# Bart Torvik (barttorvik.com) — men's harvest

Harvested 2026-12-11 · module `src/hoops/scrape/torvik.py` · output `data/mbb/raw/torvik/`

**Headline:** barttorvik.com's **static flat files are wide open** — team
ratings, four factors, full schedule/results with pregame win probability, and
rosters, for **every season 2008–2027** (20 seasons, no gaps). Its **PHP
endpoints sit behind an AWS WAF CAPTCHA that is year-scoped**: a request with
no `year` (or `year` = the live season) is served, every historical `year` is
challenged. So the per-player advanced stats and the per-team-game log are
harvestable for **2027 only**.

Total: **82 parquet files, 244,939 rows, 54 MB.**

## Refresh command

```bash
cd src && python3 -m hoops.scrape.torvik --start 2008 --end 2027
```

Idempotent: a season-dataset already on disk is reported from the parquet and
never re-fetched, and HTTP bodies are cached under `data/raw/torvik/`. To pull
updated numbers for the live season (the only one that changes):

```bash
cd src && python3 -m hoops.scrape.torvik --season 2027 --refresh
cd src && python3 -m hoops.scrape.torvik --probe --season 2027   # endpoint status check
```

Other flags: `--dataset player_stats` (repeatable) to limit the pull.

## Endpoint status

Tested with a Chrome User-Agent plus `Referer: https://barttorvik.com/` and
standard `Accept` / `Accept-Language` headers (`Client("torvik", browser=True)`).

| Endpoint | HTTP | Bytes | Verdict |
|---|---|---|---|
| `/{year}_team_results.csv` | 200 | 212 KB | **works, all years** — harvested |
| `/{year}_team_results.json` | 200 | 365 KB | works (same data, positional arrays; we take the CSV for its header) |
| `/{year}_fffinal.csv` | 200 | 78 KB | **works, all years** — harvested |
| `/{year}_fffinal.json` | 200 | 308 KB | works (dict keyed by team) |
| `/{year}_super_sked.json` | 200 | 7.3 MB | **works, all years** — harvested |
| `/{year}_super_sked.csv` | 200 | 6.8 MB | works (same 55 positional fields, headerless) |
| `/{year}_rosters.json` | 200 | 534 KB | **works, all years** — harvested (bonus find, not on the target list) |
| `/robots.txt` | 200 | 1.7 KB | works |
| `getadvstats.php?csv=1` (no year) | 200 | 2.1 MB | **works** — live season |
| `getadvstats.php?year=2027&csv=1` | 200 | 2.1 MB | **works** — live season, harvested |
| `getadvstats.php?year=2026&csv=1` | **405** | 2,107 | **BLOCKED** — AWS WAF CAPTCHA |
| `getadvstats.php?year=2026&json=1` | **405** | 2,107 | BLOCKED (same, so it is not the format flag) |
| `getgamestats.php?year=2027&csv=1` | 200 | 1.7 MB | **works** — live season, harvested |
| `getgamestats.php?year=2026&csv=1` | **405** | 2,107 | **BLOCKED** |
| `trank.php?year=2027&json=1` | 200 | 0 | missing-file JS page (data is in `team_results` anyway) |
| `trank.php?year=2024&json=1` | **405** | 2,107 | **BLOCKED** |

### The gate

Blocked requests answer `HTTP 405` with a 2,107-byte
`<title>Human Verification</title>` page containing:

```
window.awsWafCookieDomainList = [];
window.gokuProps = {"key":"AQIDAHjcYu/GjX+Qlghic…","iv":"…","context":"…"};
<script src="https://deed7796c9e6.52237b9c.us-west-1.token.awswaf.com/…/challenge.js"></script>
<script src="https://deed7796c9e6.52237b9c.us-west-1.captcha.awswaf.com/…/captcha.js"></script>
```

That is AWS WAF Captcha — a managed, server-verified token, not something a
header tweak gets past. **Not circumvented** (per instructions: no
proof-of-work / CAPTCHA solving).

What was ruled out before concluding it is year-scoped: adding
`Referer` + `Accept` + `Accept-Language`; reusing a session that had already
succeeded on a static file (no cookie is set, and the WAF does not relent);
`json=1` instead of `csv=1`; extra params (`conyes=0`); repeated spaced-out
retries. `year=2027` and no-`year` succeed every time; `year=2026`, `2025`,
`2024` fail every time. The rule is almost certainly load-shedding —
historical `year=` queries hit Torvik's database while the current season is
served from a cached file — rather than anything aimed at us.

**To get the history**, the realistic options are (a) ask Torvik for access;
or (b) a third-party mirror such as `cbbdata` (aweatherman.com), which
re-serves the same `getadvstats`/`getgamestats` payloads from its own API.
Neither is in this module. A cheaper mitigation is simply to **run this
harvest once per season from now on**, since the live season is always
available — `player_stats_2027` and `game_stats_2027` accumulate a history
going forward.

### Missing paths are not 404s

barttorvik answers any unknown URL with `HTTP 200` and a 5,240-byte
`<title>Verifying Browser...</title>` JS page. `_data()` detects that body,
treats it as "no such file", and deletes the cache entry it would otherwise
have poisoned. That is how these guessed filenames were ruled out:
`{year}_advgames.{csv,json}`, `{year}_gamestats.json`,
`{year}_playerstats.csv`, `{year}_advstats.csv`, `{year}_players.json`,
`{year}_playerbase.json`, `{year}_pstats.json`, `{year}_adv.json`,
`{year}_shots.csv`, `{year}_shotdist.csv`, `{year}_trank.csv`,
`{year}_quadrants.csv`, `{year}_coach_results.csv`, `{year}_coaches.json`,
`{year}_teams.json`, `{year}_wab.csv`, `{year}_heights.csv`,
`{year}_team_schedule.json`, `{year}_playercards.json`,
`{year}_conf_results.csv`, `{year}_confonly_fffinal.csv`, `{year}_hca.csv`,
`{year}_mins.json`, `sitemap.xml`, plus the HTML pages `playerstat.php`,
`playerstats.php`, `advstats.php`, `teamstats.php`. Only `{year}_results.json`
exists, and it is an empty array for completed seasons.

## Coverage and row counts

The four static datasets are complete for every season 2008–2027 — no gaps, no
partial seasons, and byte-identical column sets across all 20 seasons.

| season | team_results | four_factors | schedule | rosters | player_stats | game_stats |
|---:|---:|---:|---:|---:|---:|---:|
| 2008 | 341 | 341 | 5,595 | 4,742 | — | — |
| 2009 | 344 | 344 | 5,336 | 6,616 | — | — |
| 2010 | 347 | 347 | 5,386 | 5,090 | — | — |
| 2011 | 345 | 345 | 5,380 | 4,602 | — | — |
| 2012 | 345 | 345 | 5,398 | 4,655 | — | — |
| 2013 | 347 | 347 | 5,461 | 4,680 | — | — |
| 2014 | 351 | 351 | 5,503 | 4,798 | — | — |
| 2015 | 351 | 351 | 5,499 | 5,247 | — | — |
| 2016 | 351 | 351 | 5,516 | 5,448 | — | — |
| 2017 | 351 | 351 | 5,977 | 5,600 | — | — |
| 2018 | 351 | 351 | 6,002 | 5,536 | — | — |
| 2019 | 353 | 353 | 6,049 | 5,494 | — | — |
| 2020 | 353 | 353 | 5,762 | 5,646 | — | — |
| 2021 | 347 | 347 | 4,285 | 5,490 | — | — |
| 2022 | 358 | 358 | 5,967 | 5,867 | — | — |
| 2023 | 363 | 363 | 6,221 | 5,743 | — | — |
| 2024 | 362 | 362 | 6,243 | 5,769 | — | — |
| 2025 | 364 | 364 | 6,293 | 5,797 | — | — |
| 2026 | 365 | 365 | 6,300 | 5,634 | — | — |
| 2027 | 365 | 365 | 6,075 | 5,594 | 5,091 | 3,444 |
| **total** | **7,054** | **7,054** | **114,248** | **108,048** | **5,091** | **3,444** |

Dashes are the WAF block, not a scrape failure — `harvest` logs them as
`http 405` and keeps going.

Sanity notes: 2021's short schedule (4,285) is COVID. 2027 is in progress —
2,147 of its 6,075 schedule rows are played (`gp == 1`), the rest carry
Torvik's pregame projections, which is the point of `super_sked`. Every file
carries a `season` column. `game_stats_2027.muid` joins to
`schedule_2027.muid` for **100%** of rows.

## Schemas

### `team_results_{season}.parquet` — 46 columns, one row per team
Source `/{year}_team_results.csv`, self-describing header, snake-cased:

```
rank, team, conf, record, adjoe, oe_rank, adjde, de_rank, barthag, rank_2,
proj_w, proj_l, pro_con_w, pro_con_l, con_rec, sos, ncsos, consos, proj_sos,
proj_noncon_sos, proj_con_sos, elite_sos, elite_noncon_sos, opp_oe, opp_de,
opp_proj_oe, opp_proj_de, con_adj_oe, con_adj_de, qual_o, qual_d,
qual_barthag, qual_games, fun, con_pf, con_pa, con_poss, con_oe, con_de,
con_sosremain, conf_win_percent, wab, wab_rk, fun_rk, adjt, season
```

Text: `team`, `conf`, `record`, `con_rec`. Everything else numeric. `rank_2` is
Torvik's second (barthag) rank column — the header repeats `rank`, so the
duplicate is suffixed.

**Gotcha handled:** for 2008–2021 the header's last cell is the quoted string
`"Fun Rk, adjt"` — two names glued into one, leaving the header one field
narrower than the rows. Read naively, that silently drops adjusted tempo and
mislabels `fun_rk`. `_header_csv()` comma-splits a short header to reconcile,
so both are correct in all 20 seasons.

### `four_factors_{season}.parquet` — 42 columns, one row per team
Source `/{year}_fffinal.csv`. Each stat is followed by its rank column, hence
the `rk_2 … rk_18` suffixes:

```
team_name, e_fg_percent, rk, e_fg_percent_def, rk_2, ftr, rk_3, ftr_def, rk_4,
or_percent, rk_5, dr_percent, rk_6, to_percent, rk_7, to_percent_def, rk_8,
x3_p_percent, rk_9, x3p_d_percent, rk_10, x2p_percent, rk_11, x2p_percent_d,
rk_12, ft_percent, rk_13, ft_percent_d, rk_14, x3_p_rate, rk_15, x3_p_rate_d,
rk_16, arate, rk_17, arate_d, rk_18,
blk_percent_def, blk_percent_def_rk, blk_percent_allowed, blk_percent_allowed_rk,
season
```

**Gotcha handled:** the rows carry **four cells past the end of the header** in
every season, so a header-driven read drops them. They are undocumented
upstream; identified here by regressing them on ESPN team-box sums for 2024
(`data/mbb/raw/team_box_2024.parquet`, 325 name-matched teams):

| field | identified as | r |
|---|---|---|
| 38th cell | team blocks / opponent 2PA → `blk_percent_def` | **0.994** |
| 39th cell | its rank (high is good) | — |
| 40th cell | opponent blocks / team 2PA → `blk_percent_allowed` | **0.988** |
| 41st cell | its rank (low is good) | — |

### `schedule_{season}.parquet` — 57 columns, one row per game
Source `/{year}_super_sked.json` — a headerless JSON array of 55-element
arrays. Field order per sportsdataverse-py's `SUPER_SKED_FIELDS`
(`_crosswalk_basketball_sources.py`) / hoopR's `bart_game_schedule`:

```
muid, date, conmatch, matchup, prediction, ttq, conf, venue,
team1, t1oe, t1de, t1py, t1wp, t1propt,
team2, t2oe, t2de, t2py, t2wp, t2propt,
tpro, t1qual, t2qual, gp, result, tempo, possessions, t1pts, t2pts, winner,
loser, t1adjt, t2adjt, t1adjo, t1adjd, t2adjo, t2adjd, gamevalue, mismatch,
blowout, t1elite, t2elite, ord_date, t1ppp, t2ppp, gameppp, t1rk, t2rk, t1gs,
t2gs, gamestats, overtimes, t1fun, t2fun, results
```

plus `game_date` (`date` parsed from `%m/%d/%y`) and `season`.

Text columns: `muid, date, conmatch, matchup, prediction, conf, venue, team1,
team2, result, winner, loser, gamestats, results`; the rest numeric. Nested
sub-arrays are flattened to `;`-joined strings, matching the R readers — which
matters for two fields:

- `gamestats` — the full two-team box score as a `;`-joined string
  (`date;minutes;team1;team2;` then each team's FGM/FGA/3PM/3PA/FTM/FTA/OR/DR/
  AST/TO/STL/BLK/PF/PTS block, then tempo, then winner/loser).
- `results` — a second `;`-joined record carrying Torvik's **retro**
  (end-of-season) prediction for the game alongside the actual score.

Useful bits: `t1wp`/`t2wp` are the pregame win probabilities, `prediction` the
human-readable line ("Missouri -20.8, 90-69 (94%)"),
`gamevalue`/`mismatch`/`blowout`/`ttq` Torvik's game-quality scores,
`t1gs`/`t2gs` the per-team game scores, `gp` the played flag.

### `rosters_{season}.parquet` — 10 columns, one row per player
Source `/{year}_rosters.json` — an object mapping Torvik's `player_id` to 8
positional fields:

```
player_id, number, player_name, team, pos, height, weight, class, hometown, season
```

`player_id` is `Int64`; the rest are text on purpose — jersey `"00"` is not
`"0"`, and heights come as `"6-3"`. `player_id` is the same identifier
`getadvstats.php` uses, so this is the join key between the two tiers, and the
one table that gives us Torvik player identity for the 19 seasons whose
advanced stats are gated.

### `player_stats_{season}.parquet` — 79 columns, one row per player (2027 only)
Source `getadvstats.php?year={year}&csv=1` — headerless CSV. The first 67
fields are sportsdataverse-py's documented `PLAYER_STATS_COLS`:

```
player_name, team, conf, games, min_pct, o_rtg, usage, e_fg, ts_pct, orb_pct,
drb_pct, ast_pct, to_pct, ftm, fta, ft_pct, two_pm, two_pa, two_p_pct,
three_pm, three_pa, three_p_pct, blk_pct, stl_pct, ftr, class, height, number,
porpag, adj_oe, pfr, year, player_id, hometown, rec_rank, ast_to, rim_made,
rim_attempts, mid_made, mid_attempts, rim_pct, mid_pct, dunks_made,
dunks_attempts, dunks_pct, pick, drtg, adrtg, dporpag, stops, bpm, obpm, dbpm,
gbpm, minutes, ogbpm, dgbpm, oreb, dreb, treb, ast, stl, blk, pts, role,
threat, recruit_date
```

Text: `player_name, team, conf, class, height, number, hometown, role,
recruit_date`. Int: `games, year, player_id`. Note `minutes`, `oreb`, `dreb`,
`treb`, `ast`, `stl`, `blk`, `pts` are **per game**, while `ftm/fta/two_pm/
two_pa/three_pm/three_pa/rim_*/mid_*/dunks_*` are **season totals**.

**The file is 78 fields wide, not 67.** The 11 undocumented trailing fields
were identified arithmetically against the documented ones over all 5,091
players in 2027, and are named rather than left as `field_67…`:

| field | name | evidence |
|---|---|---|
| 68 | `ast_dunk_pct` | `== 100 * ast_dunks_made / dunks_made`, exact for 100% of rows |
| 69 | `ast_rim_pct` | `== 100 * ast_rim_made / rim_made`, 100% |
| 70 | `ast_mid_pct` | `== 100 * ast_mid_made / mid_made`, 100% |
| 71 | `ast_two_pct` | `== 100 * (ast_rim_made + ast_mid_made) / (rim_made + mid_made)`, 100% |
| 72 | `ast_three_pct` | `== 100 * ast_three_made / three_pm`, 100% |
| 73–76 | `ast_dunks_made`, `ast_rim_made`, `ast_mid_made`, `ast_three_made` | the assisted-makes counts the rates above are built from |
| 77 | `fouls_drawn_per40` | `== 40 * fouls_drawn / (minutes * games)` |
| 78 | `fouls_drawn` | season total; r=0.92 with `fta`, median `fta / fouls_drawn` = 1.18 (two FTs per shooting foul, one per and-one, none per non-shooting), `>= fta/2` for 99.6% of rows, and only r=0.15 with `pfr` — i.e. fouls *drawn*, not committed. Leaders are post players and foul-magnet guards (Payne, Krivas, Iwuchukwu, Freitag) |

So this feed gives us an assisted-vs-unassisted shot breakdown by zone and a
fouls-drawn rate that no published Torvik schema mentions.

### `game_stats_{season}.parquet` — 33 columns, one row per team-game (2027 only)
Source `getgamestats.php?year={year}&csv=1` — headerless CSV, 31 positional
fields per sportsdataverse-py's `GAME_STATS_COLS`, plus `season` and
`game_date`:

```
date, type, team, conf, opp, venue, result, adj_oe, adj_de, oe, off_efg,
off_to, off_or, off_ftr, de, def_efg, def_to, def_or, def_ftr, game_score,
opp_conf, quad, year, tempo, muid, coach, opp_coach, margin, win_prob,
game_stats, overtimes, season, game_date
```

Text: `date, team, conf, opp, venue, result, opp_conf, muid, coach, opp_coach,
game_stats`. Int: `type, quad, year, overtimes`. Both teams of a game appear
as separate rows (`venue` H/A/N). `game_stats` is the JSON-encoded per-game box
score as Torvik ships it. This is the **only source of coach names and
quadrant tags** in our data; `muid` joins to `schedule` at 100%.

## Files

- `data/mbb/raw/torvik/{team_results,four_factors,schedule,rosters}_{2008..2027}.parquet`
  — 80 files
- `data/mbb/raw/torvik/{player_stats,game_stats}_2027.parquet` — 2 files
- 82 files, 53.8 MB, 244,939 rows
- `data/raw/torvik/` — HTTP body cache, 158 MB, plus `_manifest.jsonl`
  (key → url → status → timestamp) for every fetch
