# Availability foresight — the shared infrastructure

Who actually played, who was missing, and what that information is worth.
Built for the player-rating phase: three rating agents import
`hoops.exp.foresight` and must obey its two-channel rule.

Built 2026-12-12 on the QA-verified game spine of `docs/reports/harness.md` §1.
Module `src/hoops/exp/foresight.py`, tests `tests/test_exp_foresight.py` (25,
synthetic frames only), tables in `data/mbb/exp/` (gitignored).

```bash
cd src
python3 -m hoops.exp.foresight build        # player_games.parquet   9 s
python3 -m hoops.exp.foresight absences     # absences.parquet      19 s
python3 -m hoops.exp.foresight stats        # the §3 tables         24 s
python3 -m pytest tests/test_exp_foresight.py -q
```

---

## 0. The headline, first

For the 7,368 lined team-games in which a team's **top-3 trailing-minutes player
did not play** and the opponent had no top-3 absence, the shorthanded side
underperformed its closing line by

> **−0.98 points of margin, 95 % CI [−1.23, −0.73]** (n = 7,368)

against **0.00 [−0.09, +0.08]** for a placebo one-sided cut of games with nobody
out. **The market does not fully price star absences.** Against
`b_torvik_sked`'s own pregame projection the same cut is **−1.50 [−1.76, −1.23]**
— Torvik, which knows nothing about availability, misses shorthanded teams
*half a point worse* than the market does, so the market prices roughly a third
of the effect and leaves two thirds on the table.

Two qualifiers that matter as much as the number:

* The bias survives when the absence was **already public** — a player who had
  also missed his team's previous game still leaves −1.09 [−1.61, −0.56] on the
  line. "The book hadn't heard yet" does not explain it.
* **It is a bias, not much MAE.** A residual sd of 11 points swamps a 1-point
  mean, so bolting a linear minute-share correction onto the closing line
  recovers **0.004** of margin MAE pooled (0.034 on the affected games) and
  **0.023** against Torvik (0.114 on the affected games). The honest
  expectation for the rating lane is *calibration and ATS*, not a leaderboard
  MAE jump. §4.4 has the arithmetic.

---

## 1. The two channels — the rule the rating agents must follow

| channel | accessor | legality |
|---|---|---|
| **actual availability** | `dressed`, `dressed_minutes`, `expected_absences`, `absent_share` | **FORESIGHT MODE ONLY** |
| **trailing rotation** | `rotation_before`, `rotation_arrays_before`, `rotation_matrix_before` | **always legal** |

`dressed(game_id)` reads the box score of the game being predicted. It is a
deliberate leak, and the point of the exercise: it mimics — in a perfect,
unattainable form — what a sportsbook buys with an injury desk, so that the
value of availability information can be *measured* instead of guessed. A model
that calls it is **not** out of sample.

Rules:

1. A model that touches the foresight channel sets `MODEL_FORESIGHT = True` in
   its module and says so in its report's first paragraph.
2. Foresight-mode leaderboard rows are only comparable with other foresight-mode
   rows. Never quote one against `b_line` / `b_torvik_sked` as if it were a
   like-for-like result.
3. Every foresight model should ship a **paired leak-free twin** that replaces
   `dressed` with `rotation_before` (plus whatever availability *forecast* the
   agent can build from leak-free inputs). The gap between the twins is the
   phase's deliverable.
4. `rotation_before` is unconditionally safe: it reads only games strictly before
   the date passed, and `test_rotation_is_leak_free_future_rows_cannot_change_it`
   pins that.

---

## 2. `data/mbb/exp/player_games.parquet`

One row per (game, athlete). **3,073,489 rows, 37.1 MB**, seasons 2010–2027,
from `data/mbb/raw/player_box_<season>.parquet`.

| column | type | meaning |
|---|---|---|
| `game_id` | int64 | ESPN event id — joins to `games.parquet` |
| `date` | datetime64[ns] | game date; from `games.parquet` when `spine`, else the raw `game_date` |
| `season` | int16 | season N = the (N−1)–N season |
| `season_type` | int16 | ESPN: 2 regular, 3 postseason |
| `team_id` | int64 | the player's ESPN team |
| `opponent_id` | int64 | ESPN `opponent_team_id` |
| `home` | bool | from ESPN `home_away`; **agrees with the spine's `home_id` on 100 %** of joined rows |
| `neutral` | bool | from `games.parquet`; False for non-spine rows |
| `spine` | bool | the game is one of the 94,224 D1-vs-D1 rows of `games.parquet` |
| `athlete_id` | int64 | ESPN athlete id |
| `name` | object | `athlete_display_name` |
| `pos` | object | `athlete_position_abbreviation` |
| `played` | bool | **appeared**: `did_not_play` is False *and* `minutes` is non-null |
| `starter` | bool | ESPN `starter` |
| `ejected` | bool | ESPN `ejected` |
| `minutes` | float32 | minutes played, **NaN when `played` is False** |
| `team_minutes` | float32 | the team's total logged minutes in that game (≈200, 225/250 in OT) |
| `min_share` | float32 | `minutes / team_minutes` — capped near **0.20** by construction (40 of 200) |
| box stats | float32 | `pts, fgm, fga, fg3m, fg3a, ftm, fta, oreb, dreb, reb, ast, stl, blk, tov, pf` |

Not carried: the 40-odd colour/logo/slug/name columns, `active` (all-False or
all-null in most seasons, unusable), and the `sc_*` shot-chart columns (absent
from 2023–2026).

### Does the source list DNPs? Yes.

**It does** — ESPN publishes the whole dressed roster, so ~15.6 rows per
team-game of which ~10 are appearances. 1,021,941 of the 3,073,489 rows (33.2 %)
are `played = False` listings. They are kept.

The catch that shapes the whole design: a player who is out **long enough** stops
being listed at all — no row, not a DNP row. So absences cannot be read off the
DNP flag; they have to be derived by comparing the box score against the team's
*trailing rotation*, which is what §3 does. The flag is still useful (it
separates "dressed and didn't play" from "not with the team"), and
`test_listed_dnp_and_no_row_at_all_are_both_absences` pins that both routes
produce an absence.

### Join rate to the game spine

| season | player-games | appearances | DNP rows | athletes | non-D1 games | spine games covered / total | join % |
|---|---|---|---|---|---|---|---|
| 2010 | 149,692 | 112,469 | 37,223 | 5,568 | 184 | 5,385 / 5,391 | 99.89 |
| 2011 | 146,551 | 111,091 | 35,460 | 5,455 | 175 | 5,381 / 5,389 | 99.85 |
| 2012 | 148,383 | 111,705 | 36,678 | 5,493 | 202 | 5,401 / 5,409 | 99.85 |
| 2013 | 152,419 | 113,748 | 38,671 | 5,800 | 271 | 5,464 / 5,469 | 99.91 |
| 2014 | 182,655 | 121,356 | 61,299 | 10,593 | 429 | 5,503 / 5,510 | 99.87 |
| 2015 | 182,623 | 120,900 | 61,723 | 10,847 | 429 | 5,501 / 5,501 | 100.00 |
| 2016 | 182,524 | 120,407 | 62,117 | 10,915 | 419 | 5,465 / 5,471 | 99.89 |
| 2017 | 182,413 | 121,325 | 61,088 | 10,815 | 433 | 5,488 / 5,523 | **99.37** |
| 2018 | 186,065 | 121,035 | 65,030 | 11,401 | 461 | 5,541 / 5,541 | 100.00 |
| 2019 | 185,819 | 121,368 | 64,451 | 10,931 | 442 | 5,605 / 5,607 | 99.96 |
| 2020 | 181,645 | 115,014 | 66,631 | 13,154 | 435 | 5,331 / 5,331 | 100.00 |
| 2021 | 134,912 | 87,004 | 47,908 | 8,799 | 338 | 3,947 / 3,947 | 100.00 |
| 2022 | 191,548 | 120,233 | 71,315 | 12,234 | 490 | 5,475 / 5,475 | 100.00 |
| 2023 | 196,589 | 125,343 | 71,246 | 12,697 | 506 | 5,715 / 5,715 | 100.00 |
| 2024 | 198,554 | 125,918 | 72,636 | 12,600 | 516 | 5,725 / 5,727 | 99.97 |
| 2025 | 207,612 | 127,421 | 80,191 | 15,235 | 527 | 5,763 / 5,764 | 99.98 |
| 2026 | 196,865 | 127,532 | 69,333 | 12,481 | 548 | 5,752 / 5,752 | 100.00 |
| 2027 | 66,620 | 47,679 | 18,941 | 11,276 | 421 | 1,702 / 1,702 | 100.00 |
| **all** | **3,073,489** | **2,051,548** | **1,021,941** | **91,502** | **7,226** | **94,144 / 94,224** | **99.915** |

**80 spine games out of 94,224 have no player box score** — 35 of them in 2017,
which is the only season below 99.8 %. These are games the ESPN schedule has and
the ESPN box-score feed does not; nothing can be done about them here, and they
simply have no availability information.

Three notes on the table:

* **`athletes` nearly doubles at 2014.** That is the DNP listing widening (37 k →
  61 k DNP rows), not a roster change: ESPN began publishing the full inactive
  bench. Before 2014 the DNP coverage is thinner, so §3's absence rates for
  2010–2013 lean a little harder on the "no row at all" route. The absence rates
  themselves (§3) show no step at 2014, which is reassuring.
* **Non-D1 games are kept** (`spine = False`, 7,226 games, 7.8 % of rows). A
  team's trailing rotation runs through its guarantee games and the minutes were
  real, so excluding them would distort every November minute share. They are
  excluded from the absence *catalog*.
* 2027 stops at 2026-12-09, matching the spine.

---

## 3. `data/mbb/exp/absences.parquet`

**21,854 rows, 0.5 MB.** One row per (spine game, team, rotation player who did
not play). 20,177 distinct team-games, 8,895 distinct players.

**Rotation** means, as of that game and from strictly earlier games only:
`trailing_min_share ≥ 0.10` **and** `trailing_games ≥ 3`, over the team's last
**8** games (`WINDOW_GAMES`, `ROTATION_MIN_SHARE`, `ROTATION_MIN_GAMES` in the
module). A 0.10 minute share is about 20 minutes a game — in practice 5 to 7
players a team clear the bar.

| column | type | meaning | leak? |
|---|---|---|---|
| `game_id`, `date`, `season`, `team_id` | | the team-game | no |
| `athlete_id`, `name` | | the missing player | no |
| `trailing_min_share` | float64 | his minute share over the trailing window | **no** |
| `trailing_games` | int32 | his appearances in the window (3–8) | **no** |
| `trailing_rank` | int32 | his rank by `trailing_min_share` among everyone with trailing minutes, 1 = the team's biggest minute-eater | **no** |
| `top3` | bool | `trailing_rank <= 3` | no |
| `consecutive_games_missed_so_far` | int32 | counting this one; 1 on the first game missed | **yes** |
| `absence_streak_len` | int64 | the full length of the contiguous missed-game run containing this game | **yes, and it looks ahead** |
| `returned_later_that_season` | bool | he appears again for this team later this season | **yes, and it looks ahead** |
| `permanent` | bool | `not returned_later_that_season` — transfer, dismissal, or season-ending injury | **yes** |
| `absence_type` | object | `one_off` · `multi_game` · `permanent` · `season_over` | **yes** |
| `team_game_no`, `team_games_left` | int32 | position in the team's season (1-based, all games including non-D1) | no |

`absence_streak_len`, `returned_later_that_season`, `permanent` and
`absence_type` are **retrospective by construction** — they describe how the
absence turned out. They are catalog metadata for analysis and for conditioning
a *study*, not features: even in foresight mode, handing a model
"he never played again this season" is a second, much larger leak than
availability. Use `consecutive_games_missed_so_far` if you want an
absence-duration signal in a model; it only looks backwards.

`absence_type` reads:

| type | n | meaning |
|---|---|---|
| `multi_game` | 10,579 | missed a run of games and came back — injury, suspension |
| `one_off` | 6,525 | exactly one game missed and back next time — minor knock, illness, rest, a one-game suspension |
| `permanent` | 4,015 | never appeared again this season with games still to play — season-ending injury, transfer, dismissal |
| `season_over` | 735 | absent in the team's last game of the season |

### The fade-out, and why it is the right behaviour

A rotation player who misses a long stretch generates rows only while his
*trailing* share stays above 0.10 — typically 3 to 5 games — after which the
8-game window has forgotten him and he is no longer part of the team's current
rotation. Boogie Fland (Arkansas 2025, §4.1) missed 15 games and has 4 rows.

This is deliberate. The catalog measures **deviation from the rotation a
leak-free observer would currently expect**, which is exactly the quantity a
rating model is mispricing. By game 6 of an absence, `rotation_before` has
already rebuilt the team around the replacements, so there is nothing left to
correct. `absence_streak_len` records the true run length for anyone who wants
the other framing. `test_streak_counters_and_the_fade_out_of_a_long_absence`
pins it.

The arithmetic consequence: the catalog counts **absence events as they bite**,
not player-games missed. Summed naively, a season has ~12.5 missed games per
team among ≥20-mpg players; the catalog keeps the ~4 of them per team that the
trailing rotation still expects.

### Per season

`team_games` = 2 per spine game. `pct_any` = share with ≥1 rotation player out;
`pct_top3` = with a top-3-minutes player out; `pct_two_plus` = with 2+ out;
`mean_abs_share` = mean summed absent minute share.

| season | team-games | pct_any | pct_top3 | pct_two_plus | mean_abs_share | absence rows | of which permanent |
|---|---|---|---|---|---|---|---|
| 2010 | 10,782 | 7.91 | 3.61 | 0.33 | 0.011 | 888 | 201 |
| 2011 | 10,778 | 8.81 | 4.00 | 0.47 | 0.012 | 1,003 | 225 |
| 2012 | 10,818 | 8.44 | 3.71 | 0.48 | 0.012 | 970 | 275 |
| 2013 | 10,938 | 9.58 | 4.21 | 0.56 | 0.013 | 1,110 | 255 |
| 2014 | 11,020 | 8.52 | 3.80 | 0.54 | 0.012 | 1,024 | 212 |
| 2015 | 11,002 | 9.52 | 4.55 | 0.65 | 0.013 | 1,147 | 251 |
| 2016 | 10,942 | 9.13 | 4.38 | 0.65 | 0.013 | 1,091 | 249 |
| 2017 | 11,046 | 8.76 | 3.88 | 0.53 | 0.012 | 1,067 | 228 |
| 2018 | 11,082 | 10.36 | 5.04 | 0.63 | 0.014 | 1,230 | 256 |
| 2019 | 11,214 | 10.16 | 4.66 | 0.62 | 0.014 | 1,221 | 286 |
| 2020 | 10,662 | 11.54 | 5.06 | 0.78 | 0.016 | 1,315 | 272 |
| 2021 | 7,894 | **15.16** | **7.64** | **1.82** | 0.022 | 1,353 | 333 |
| 2022 | 10,950 | 14.64 | 7.24 | 1.53 | 0.021 | 1,783 | 316 |
| 2023 | 11,430 | 13.37 | 6.04 | 0.91 | 0.018 | 1,641 | 271 |
| 2024 | 11,454 | 12.45 | 5.76 | 1.00 | 0.017 | 1,542 | 260 |
| 2025 | 11,528 | 12.61 | 5.97 | 1.14 | 0.018 | 1,599 | 379 |
| 2026 | 11,504 | 12.39 | 5.70 | 0.88 | 0.017 | 1,529 | 325 |
| 2027 | 3,404 | 9.14 | 4.99 | 0.85 | 0.013 | 341 | 156 |

About **one team-game in eight** has a rotation player out and **one in
seventeen** is missing a top-3 minute-eater; at the game level, **19.96 %** of
games have an absence somewhere and **9.61 %** have a top-3 absence on one side
or the other. The COVID seasons (2021 peak, 2022) are visibly the worst and the
trend since 2018 is upward — portal-era roster churn plus a real rise in
mid-season departures (`permanent` is flat in count while rosters shrank).
2027's lower rate is a November-only sample: the first three weeks have no
trailing window at all.

### Absence rate by minute share, and by rank

Minute share cannot exceed ~0.20 (40 minutes of a team's 200), so deciles of
`min_share` collapse into a narrow band; fixed bands are more readable. The
denominator is the **rotation panel** — every (team-game, rotation player) pair,
present or absent — from `absences_from_log(..., include_present=True)`.

| trailing `min_share` | rotation player-games | absences | absence rate % |
|---|---|---|---|
| 0.100 – 0.125 | 278,735 | 10,723 | **3.85** |
| 0.125 – 0.150 | 296,541 | 7,205 | 2.43 |
| 0.150 – 0.175 | 236,971 | 3,411 | 1.44 |
| 0.175 – 0.200 | 53,856 | 514 | 0.95 |
| 0.200 + | 145 | 1 | 0.69 |

| trailing rank | rotation player-games | absences | absence rate % | mean share |
|---|---|---|---|---|
| 1 | 171,663 | 2,295 | **1.34** | 0.164 |
| 2 | 171,602 | 3,205 | 1.87 | 0.151 |
| 3 | 171,008 | 4,285 | 2.51 | 0.139 |
| 4 | 165,039 | 5,331 | 3.23 | 0.127 |
| 5 | 131,562 | 4,662 | 3.54 | 0.116 |
| 6 | 49,847 | 1,875 | 3.76 | 0.108 |
| 7+ | 5,527 | 201 | 3.64 | 0.105 |

Both tables slope the same way: **the bigger the role, the less likely the
absence** — the best player misses 1.3 % of games, the sixth man 3.8 %. Part of
that is real (stars play through things; coaches rest the end of the rotation),
and part is mechanical: missing a game pulls your own trailing share down, so a
player is systematically measured at a lower share *at the moment* he is absent.
Do not read these as pure injury hazards.

---

## 4. Validation

### 4.1 Six star-absence cases, verified from the data itself

Each was found by querying the catalog for rank-1 absences with a long streak,
then checked against the player's own game log — minutes, points, the trailing
share as `rotation_before` computes it, and the catalog rows. Abridged:

**Boogie Fland — Arkansas, 2025.** 18 straight starts at 33–39 minutes
(`min_share` steady at 0.16–0.18), then nothing from 2025-01-22, then back on
2025-03-20 for 24 minutes. The catalog has exactly four rows, 2025-01-22 to
2025-02-05, with `consecutive_games_missed_so_far` 1→4, `absence_streak_len` 15,
`trailing_rank` 1→5 and `trailing_min_share` decaying 0.177 → 0.156 → 0.133 →
0.111 as the window forgets him; `absence_type = multi_game` because he came
back. That is the thumb injury and the tournament return, read straight out of
the box scores.

**Javon Small — East Carolina, 2023.** 18 games at 29–38 minutes, share 0.165–0.185,
last appearance 2023-01-11, never again that season. Four rows, streak 15,
`permanent = True` — the shutdown-then-transfer pattern, correctly distinguished
from Fland's injury-and-return.

**J.J. Starling — Syracuse, 2025.** Out for the 7 games from 2024-12-03 to
2024-12-31, four catalog rows, `multi_game`, then an uninterrupted run to the end
of the season with his trailing share climbing back from 0.021 to 0.164 — the
window refilling is visible game by game.

**KJ Simpson — Colorado, 2023.** Two separate entries in one season: a single
`one_off` on 2023-01-05 (streak 1/1, rank 2) and then a four-row `permanent` run
from 2023-03-04. One player, two absence contexts, correctly typed.

**Keonte Kennedy — UTEP, 2022.** Out from 2021-12-30 for 15 games, back
2022-02-26. His log also shows the non-spine mechanic working: games 1 and 3 of
the season were against non-D1 opponents, counted in the trailing window
(`min_share` 0.130 after game 2 includes them) but never emitted as absence rows.

**DeMarcus Sharp — Austin Peay, 2024.** 23 consecutive games at 31–43 minutes,
the highest sustained share in the catalog (0.181–0.195 — he was playing 39 of
his team's 200 minutes), out for 6 from 2024-02-03, four rows.

In all six the trailing share, the appearance count, the rank, the streak
counters and the return flag reproduce the game log exactly.

**What the six do *not* show is a team effect**, and that is worth stating
plainly. Per team, the margin residual vs the line with and without the star is:
Arkansas +0.88 → +2.42, East Carolina +1.64 → +2.20, Syracuse +0.62 → −3.21,
Colorado −0.74 → +1.92, UTEP −0.53 → +0.33, Austin Peay +0.59 → +6.50. Only
Syracuse degrades. With 5–15 games and a residual sd of 11, a single team's
without-him mean has a standard error of ±3 to ±5 points; these numbers are
noise and anyone reading a story into them is fooling themselves. The effect is
only visible in aggregate, which is §4.2.

### 4.2 Does the closing line price star absences?

Margin residual = (shorthanded side's actual margin) − (the line's implied margin
for that side), where implied-home = `−spread_close`. All seasons, every lined
spine game. Cuts are **one-sided** (the opponent is required to be healthy) so
the two sides of a game cannot cancel.

| cut | n | mean residual | 95 % CI |
|---|---|---|---|
| all lined team-games | 157,328 | 0.000 | [−0.054, +0.054] *(0 by construction)* |
| **placebo**: home side of games with no absence either team | 62,661 | **−0.004** | [−0.090, +0.082] |
| **placebo**: away side of the same games | 62,661 | +0.004 | [−0.082, +0.090] |
| deep bench only out (best absent rank ≥ 6), opp none | 1,366 | −0.609 | [−1.177, −0.041] |
| deep bench only out (rank ≥ 5), opp none | 4,458 | −0.469 | [−0.791, −0.148] |
| any rotation player out, opp none | 14,833 | −0.785 | [−0.961, −0.608] |
| **top-3 out, opp no top-3** | **7,368** | **−0.981** | **[−1.232, −0.730]** |
| top-3 out, opp no absence at all | 6,786 | −1.001 | [−1.262, −0.739] |
| rank 1–2 out, opp none | 3,903 | −1.104 | [−1.450, −0.758] |
| rank 1 out, opp no top-3 | 1,798 | −1.340 | [−1.838, −0.842] |
| 2+ rotation players out, opp none | 1,043 | −1.532 | [−2.196, −0.867] |
| *mirror*: opponent's top-3 out, self healthy | 7,368 | +0.981 | [+0.730, +1.232] |

The placebo rows are the control that matters: taking **one** side of a healthy
game, chosen by home/away, gives 0.00 ± 0.09, so the one-sided construction
itself introduces no bias. Everything below it is a real, monotone dose–response
— deep bench −0.47, any rotation player −0.79, top-3 −0.98, the single biggest
minute-eater −1.34, two or more −1.53.

**Stable across line regimes** (so it is not the CBBD sign artefact of
`harness.md` §1a):

| era | n | mean | 95 % CI |
|---|---|---|---|
| 2010–2018, SBRO, ~70 % lined | 2,588 | −0.998 | [−1.414, −0.582] |
| 2019–2022, SBRO, ~99 % lined | 2,262 | −1.032 | [−1.501, −0.563] |
| 2023–2027, CBBD | 2,518 | −0.917 | [−1.340, −0.494] |

**Stable across situations**, with one real asymmetry — the market
underprices absences on *favourites* three times as badly as on dogs, which is
what you would expect if books shade a number by a fixed hook rather than
re-rating the team:

| cut | n | mean | 95 % CI |
|---|---|---|---|
| top-3 out, at home | 3,572 | −1.128 | [−1.487, −0.769] |
| top-3 out, away or neutral | 3,796 | −0.842 | [−1.193, −0.491] |
| top-3 out, **favourite** | 3,094 | **−1.531** | [−1.922, −1.139] |
| top-3 out, underdog | 4,274 | −0.583 | [−0.909, −0.256] |

**And it is not a news-timing story.** Splitting by whether the market had
already seen the player miss a game:

| cut | n | mean | 95 % CI |
|---|---|---|---|
| first game missed (news may be late) | 5,740 | −0.951 | [−1.236, −0.666] |
| he had already missed the previous game (public) | 1,628 | −1.086 | [−1.614, −0.558] |

If anything the already-public cases are mispriced slightly worse. By context:

| context | n | mean | 95 % CI |
|---|---|---|---|
| `one_off` | 2,656 | −1.130 | [−1.545, −0.715] |
| `multi_game` | 3,291 | −0.632 | [−1.013, −0.251] |
| `permanent` | 1,147 | −0.697 | [−1.325, −0.068] |
| `season_over` | 274 | **−4.916** | [−6.025, −3.807] |

`season_over` — a rotation player absent in his team's final game of the season —
is the extreme, almost all of it postseason games a team lost badly while missing
someone. It is partly reverse causation (you play a last game *because* you lost
it) and should be excluded from any study that wants a clean estimate.

### 4.3 Does `b_torvik_sked`?

Same cuts, residual taken against Torvik's own pregame projection
(`preds_b_torvik_sked.parquet`), which contains no availability information at
all.

| cut | n | mean residual | 95 % CI |
|---|---|---|---|
| all torvik-priced team-games | 133,932 | 0.000 | [−0.061, +0.061] |
| any rotation player out, opp none | 13,216 | −1.276 | [−1.468, −1.084] |
| **top-3 out, opp no top-3** | **6,713** | **−1.496** | **[−1.763, −1.229]** |
| top-3 out, opp no absence at all | 6,160 | −1.578 | [−1.856, −1.299] |
| rank 1 out, opp no top-3 | 1,653 | −1.953 | [−2.487, −1.418] |
| 2+ rotation players out, opp none | 984 | **−2.847** | [−3.556, −2.139] |

**Torvik misses shorthanded teams high, by half a point more than the market
does**, and nearly twice as badly when two rotation players are out (−2.85 vs
−1.53). So: availability information is valuable, the market has about a third
of it priced, and a public ratings model has none of it. That gap — 0.5 points on
5 % of team-games against the market, 1.5 points against Torvik — is the
opportunity this phase exists to chase.

The same thing as one regression, `residual ~ net absent minute share`, where
net = (own absent share) − (opponent's absent share), pooled over every
team-game:

| reference | n | slope | se | t | implied cost of a 0.15-share absence |
|---|---|---|---|---|---|
| closing line | 157,328 | **−5.94** | 0.437 | −13.6 | −0.89 pts |
| `b_torvik_sked` | 133,932 | **−9.56** | 0.473 | −20.2 | −1.43 pts |

Read the slope as *points of margin per unit of missing minute share*: losing a
player who was playing 30 of 200 minutes (share 0.15) costs 0.9 points relative
to the closing line and 1.4 relative to Torvik. Both are overwhelmingly
significant.

### 4.4 How much MAE is actually in it

Fitting the §4.3 regression in-sample (so this is an optimistic ceiling for a
*linear minute-share* correction, not an out-of-sample result) and adding it to
each reference:

| reference | games | MAE before | MAE after | gain | on the games with a top-3 out |
|---|---|---|---|---|---|
| closing line | 78,664 | 8.6449 | 8.6409 | **+0.004** | 8.685 → 8.651, **+0.034** (7,648 games) |
| `b_torvik_sked` | 66,966 | 8.9325 | 8.9098 | **+0.023** | 8.870 → 8.756, **+0.114** (6,997 games) |

A one-point bias on 5–10 % of games, against a residual sd of 11, is worth two
hundredths of a point of pooled MAE. **Rating agents should calibrate their
expectations accordingly**: the honest upside of the foresight channel is
(a) calibration on the affected games, (b) ATS, and (c) whatever a *player-level*
model can extract that a minute-share scalar cannot — the identity of the missing
player, who absorbs his minutes, and how good the replacement is. The scalar
ceiling above is the floor for that, not the ceiling.

On ATS, blindly fading every shorthanded side (lined games, opponent healthy):

| rule | bets | fade wins | % | z vs the 52.38 % −110 break-even |
|---|---|---|---|---|
| top-3 out, opp no top-3 | 7,256 | 3,881 | **53.49** | +1.89 |
| rank 1 out, opp no top-3 | 1,773 | 979 | **55.22** | +2.39 |
| 2+ rotation players out, opp none | 1,030 | 578 | **56.12** | +2.40 |

All three clear break-even, two of them significantly. Unlike the high-edge ATS
numbers in `bakeoff.md` §1.7, this is **not** concentrated in the
sign-contaminated tail of large model-line disagreements — it is a flat rule over
a broad sample, and the era split of §4.2 shows it in all three line regimes.
It is still a backtest with perfect foresight of who dressed, which no bettor
has.

---

## 5. Usage for the rating agents

```python
from hoops.exp import foresight as F

fs = F.Foresight()            # lazy; ~0.3 s per season on first touch
```

### Leak-free: project a lineup

```python
# who the team was expected to play, as of the window start
rot = fs.rotation_before(team_id, store.now)        # <- store.now, never the game date
# athlete_id | name | min_share | games_played | minutes | last_seen
proj_minutes = rot["min_share"] * 200
```

`rotation_before` returns an **empty frame** before the team's first game of the
season, and only ever looks within the season containing `date` (a November
rotation is not the previous April's). Week 1 needs a preseason fallback —
`store.preseason(season)` carries `ret_min_share`, and last season's
`player_games` rows are available through `fs.team_log(team_id, season - 1)`.

In a hot loop use the array form — 25 µs a call against 525 µs for the frame, so
a 13-season walk-forward is 3 s rather than 70 s:

```python
r = fs.rotation_arrays_before(team_id, store.now)   # dict of numpy arrays
r["athlete_id"], r["min_share"], r["games_played"], r["minutes"]
```

### Foresight mode: use who actually played

```python
MODEL_FORESIGHT = True        # <- required, and say so in your report

played = fs.dressed(game_id)                  # {team_id: {athlete_id, ...}}
mins   = fs.dressed_minutes(game_id)          # {team_id: {athlete_id: minutes}}
```

The natural pattern is **re-weighting, not re-rating**: take the leak-free
trailing rotation, zero out whoever did not dress, renormalize the remaining
minute shares to 200, and project from that. Nothing else in the pipeline needs
to change, and the leak-free twin is the same code with the zeroing removed.

```python
rot = fs.rotation_before(team_id, store.now)
avail = rot[rot.athlete_id.isin(fs.dressed(game_id).get(team_id, set()))].copy()
avail["min_share"] /= avail["min_share"].sum()        # 200 minutes among who played
```

Two cheaper handles on the same information, for models that do not carry player
ratings:

```python
fs.absent_share(game_id, team_id)      # summed trailing share of the missing, 0.0 if none
fs.expected_absences(game_id)          # the catalog rows for both teams
```

`absent_share` is the regressor of §4.3; the −5.94 / −9.56 slopes there are a
sanity target for anything fitted on it.

### Rebuilding the tables with different thresholds

```python
pg = F.load_player_games(columns=["game_id","date","season","team_id",
                                  "athlete_id","name","played","minutes","spine"])
ab = F.absences_from_log(pg, window_games=5, min_share=0.08, min_games=2)
panel = F.absences_from_log(pg, include_present=True)   # with the present rows
F.share_decile_stats(panel=panel)
```

`absences_from_log` runs the whole 18-season build in 19 s, so re-deriving the
catalog under your own definition is cheap. Do not overwrite
`absences.parquet` — three agents share it.

### Performance

| call | cost |
|---|---|
| `Foresight()` | free |
| first touch of a season | ~0.12 s (one parquet row-group read) |
| `dressed` / `dressed_minutes` | 6 µs warm; the first call per season builds the index |
| `rotation_before` | 525 µs (DataFrame construction dominates) |
| `rotation_arrays_before` | **25 µs** |
| `expected_absences` | 630 µs |
| `build_player_games` | 9 s |
| `build_absences` | 19 s |

`rotation_before` has two implementations: `rotation_from_log` is the readable
reference, and `Foresight._rot_cache` is a per-team-season cumulative-minutes
fast path. `test_rotation_before_matches_rotation_from_log_and_is_empty_at_season_start`
asserts they agree at every date and five window lengths, and the two were
cross-checked on 300 random real 2026 team-games with zero mismatches.

---

## 6. Known limits

1. **80 spine games have no box score** (35 of them in 2017). No availability
   information exists for them; `dressed` raises `KeyError`.
2. **DNP listing thickens at 2014.** Pre-2014 absences rely more on the
   "no row at all" route. The absence rates show no step at the boundary, but
   a model that uses `played = False` rows *as a feature* should check 2010–2013.
3. **Minute share is capped near 0.20**, so it is a compressed scale: the gap
   between a 0.19 player and a 0.12 player is the gap between 38 and 24 minutes.
   Rank is often the more useful handle.
4. **The catalog is absence *events*, not player-games missed** (§3, fade-out).
5. **In-game injuries are invisible.** A player who tore an ACL two minutes into
   a game is `played = True` with 2 minutes. `dressed_minutes` shows the 2
   minutes; nothing flags why. The same is true of ejections, which are flagged
   in `player_games.ejected` but not modelled here.
6. **No reason codes.** Injury, illness, suspension, transfer, a coach's
   decision and a blowout benching are all one `played = False`.
   `absence_type` is an inference from the shape of the absence, nothing more.
7. **`season_over` absences are contaminated by reverse causation** and should
   be excluded from effect estimates.
8. **The foresight channel is optimistic by design.** Real injury news is
   probabilistic, late, and sometimes wrong; "he will log 0 minutes" is never
   known with certainty before tip-off. Every number in §4 is an upper bound on
   what a live model could extract.
