# `pbox` — box-score impact ratings, and what availability is worth on top of them

**`pbox_fore` sets `MODEL_FORESIGHT = True`: it calls `foresight.dressed(game_id)`,
which reads the box score of the game being predicted. Its leaderboard row is not
out of sample and is only comparable with other foresight-mode rows
(`onoff_fore`, `rapm_fore`). `pbox_blind` is its leak-free twin and the two are
identical except for where the absence list comes from.**

What a player is worth per 100 possessions, read off his box line, for every
season 2010–2027 — and then the question the phase exists to answer: *does
knowing which player is missing beat knowing how many minutes are missing?*

Module `src/hoops/exp/players_box.py` (+ `players_box_helpers.py`), models
`models/pbox_blind.py` / `models/pbox_fore.py`, tests `tests/test_exp_pbox.py`
(25, synthetic frames only), tables `data/mbb/exp/ratings_box.parquet` and
`pbox_analysis.json`.

```bash
cd src
python3 -m hoops.exp.harness run pbox_blind --seasons 2015-2027   # 30 s
python3 -m hoops.exp.harness run pbox_fore  --seasons 2015-2027   # 43 s
python3 -m hoops.exp.players_box ratings    # ratings_box.parquet, 473,604 rows, 3 min
python3 -m hoops.exp.players_box analysis   # every number below
python3 -m hoops.exp.players_box dev        # the Sec 7 ablation, 24 variants, 3 min
python3 -m pytest ../tests/test_exp_pbox.py -q
```

---

## 0. The three answers, first

1. **Perfect availability foresight is worth +0.003 of pooled margin MAE and
   +0.007 in the live era** — the same order as the infra's scalar ceiling
   (+0.004). But the gain does **not** come from star absences: on the 6,720
   games with a top-3 absence the foresight twin is **0.019 points worse**, and
   the whole of the pooled gain comes from the 52,703 games with no absence at
   all, where `dressed` is really acting as a rotation-sharpener rather than an
   injury report. Where foresight does pay honestly is *calibration*: the
   shorthanded side's bias against the blind twin falls from **−1.51 to −1.36**
   points and `reg_model` rises from 0.100 to 0.124.

2. **Player-specific loses to the scalar, and loses clearly.** On the affected
   games, `−5.94 × net absent minute share` added to the closing line is worth
   **+0.033** of MAE; my player-specific adjustment is worth **−0.083** (i.e. it
   makes things worse). Direction-of-adjustment agreement with what actually
   happened is **52.8 % for the scalar and 50.0 % for player-specific** — a coin
   flip. The adjustment is twice as noisy (sd 1.96 vs 0.97) for the same mean.
   The one thing that survives: in a joint regression the player term is
   **+0.170 (se 0.073, t = 2.3)** *on top of* a scalar that comes in at +0.983
   (se 0.148). So the identity of the missing player carries real information the
   minute share does not — about one sixth of its face value, and nowhere near
   enough to use raw.

3. **On ATS it is a different story, and the best result in the lane.** Fading
   every shorthanded side goes 53.47 % (5,970 bets). Fading only when my
   predicted absence impact clears a **walk-forward** threshold goes **61.28 % on
   359 bets, date-clustered 95 % CI [56.36, 66.03]**, against 53.32 % (sd 2.40)
   for the same number of bets drawn at random from the flat rule — a +3.3 sd
   improvement, and 59.50 % [50.00, 68.42] in 2024–27 alone. The ratings cannot
   price the *size* of an absence, but they can rank absences well enough to pick
   the 6 % of them that matter.

And the thing that holds all three back, stated up front: **the defensive half of
the box map is a rebounding metric, and it buries guards.** Zion Williamson is
1st of 1,458 in 2019 and Zach Edey 1st of 1,564 in 2024, but Ja Morant is 254th,
Reed Sheppard 193rd and RJ Davis 391st. Sec 8.1 has the evidence and the fix.

---

## 1. The leaderboard rows

2015–2027, 67,056 games, 100 % coverage. Foresight rows marked †.

| model | margin MAE | total MAE | score MAE | winner % | cal slope | corr w/ line | reg_model (se) | ats0 |
|---|---|---|---|---|---|---|---|---|
| `b_line` (87.2 %) | **8.759** | **13.133** | 7.941 | 72.78 | 1.005 | 1.000 | — | — |
| `ensemble` | 8.800 | 13.374 | 8.045 | 73.27 | 1.006 | 0.971 | 0.374 (0.021) | 51.26 |
| `b_torvik_sked` | 8.933 | 13.550 | 8.158 | 72.92 | 0.991 | 0.957 | 0.176 (0.018) | 50.49 |
| `players` | 8.934 | 13.537 | 8.144 | 72.69 | 1.000 | 0.955 | 0.161 (0.017) | 50.21 |
| `onoff_fore` † | 8.989 | 13.637 | 8.208 | 72.49 | 0.976 | 0.945 | 0.137 (0.016) | 50.48 |
| `onoff_blind` | 9.007 | 13.637 | 8.212 | 72.40 | 0.972 | 0.945 | 0.107 (0.016) | 50.08 |
| **`pbox_fore`** † | **9.061** | **13.683** | 8.249 | 72.32 | 1.006 | 0.929 | **0.124 (0.014)** | 50.61 |
| **`pbox_blind`** | **9.064** | **13.694** | 8.252 | 72.29 | 1.010 | 0.932 | **0.100 (0.015)** | 50.20 |

**It does not beat Torvik and it is not close to the line.** It is 0.13 behind
`b_torvik_sked` and 0.06 behind the other availability lane (`onoff`). It is
calibrated (slope 1.01, home bias −0.18, total bias −0.5) and it carries real
information the market does not (`reg_model` 0.100, t = 6.8; 0.124, t = 8.6 in
foresight mode). Its totals are its best relative feature — 13.68 against
`players`' 13.54 on a model with no explicit total machinery beyond pace.

**November is its worst regime and the honest weak point: 9.833** on 17,498 games
against Torvik's 9.317, `stackratings`' 9.230 and `players`' 9.476 — second-worst
of the full-slate models. The reason is structural and deliberate (Sec 3.4): this
lane has **no preseason roster projection at all.** Before a team has played, the
projection collapses to a shrunk carry of last season's team rating, because
`players`' §4.3 measured prior-season player values at *known* minutes as a
*worse* predictor (corr 0.73–0.78) than last season's team number (0.80–0.83), and
rebuilding that lane's attrition table and recruiting prior was out of scope here.
2027 (10.36 vs Torvik's 9.62) is the same effect at its worst: that season's
sample stops on 2026-12-11 and is entirely weeks 0–6.

Per season, both twins against the two references:

| season | n | `pbox_blind` | `pbox_fore` | `b_torvik_sked` | closing line |
|---|---|---|---|---|---|
| 2015 | 5,501 | 8.575 | 8.579 | 8.421 | 8.226 |
| 2016 | 5,471 | 8.814 | 8.816 | 8.695 | 8.379 |
| 2017 | 5,523 | 8.856 | 8.862 | 8.757 | 8.761 |
| 2018 | 5,541 | 8.977 | 8.986 | 8.906 | 8.728 |
| 2019 | 5,607 | 9.011 | **8.993** | 8.958 | 8.777 |
| 2020 | 5,331 | 9.060 | **9.057** | 8.952 | 8.749 |
| 2021 | 3,947 | 9.527 | **9.498** | 9.330 | 9.047 |
| 2022 | 5,475 | 8.939 | 8.942 | 8.826 | 8.640 |
| 2023 | 5,715 | 9.086 | 9.090 | 8.961 | 8.826 |
| 2024 | 5,727 | 9.174 | **9.169** | 9.075 | 8.873 |
| 2025 | 5,764 | 9.155 | **9.150** | 9.023 | 8.748 |
| 2026 | 5,752 | 9.303 | **9.283** | 9.164 | 9.002 |
| 2027 | 1,702 | 10.360 | 10.385 | 9.615 | 9.316 |

Foresight wins six seasons of thirteen and the margins are hundredths. Compare
seasons within a model, not models within a season — 2027 is November-only for
everybody.

---

## 2. What a rating is

`o_impact` and `d_impact` are on the **BPM scale**: points per 100 possessions
above league average contributed by one of the five slots on the floor, so

```
team offence above league = sum_i (minutes_i / 40) * o_impact_i
```

and a roster of five `+2.0` players is a `+10` offence. `d_impact` is positive
for good defence (points *prevented*), so `net_impact = o_impact + d_impact` is a
net rating. League average is 0 by construction; among players clearing the
qualifying minutes floor the mean season net impact runs **+0.2 to +1.7** (they
are above-replacement by selection), sd **3.2–3.6**, 5th percentile ≈ −3.8, 95th
≈ +6.9, and the single-season maximum 12–18 (Zach Edey, 2024: **+17.2**).

Everything in the lane is **per possession**, not per game — `players`' report
lists "pace is handled only implicitly" as its negative 3 and this is the fix.

---

## 3. How it is built

### 3.1 Team truth, per 100 possessions

`per100_ridge` fits every team's offence and defence as deviations from the
league level, from game scores weighted by the game's possessions
(`FGA − OREB + TOV + 0.44·FTA`, summed over both teams and averaged), and includes
the ~7,200 guarantee games with every non-D1 opponent collapsed onto one shared
pseudo-team at weight `W_GUAR = 0.3`. Possessions come from the same
`player_games.parquet` rows as everything else, so there is one source of truth
and the whole 18-season team-game table is built once per process.

### 3.2 The box map

A possession-weighted ridge at **team-season** level maps a per-100 box profile
onto that team's adjusted offence and defence, fitted on the `LOOKBACK = 4`
*completed* seasons before the test season. Applied one player at a time it gives
his impact, and that is legitimate because a team's per-100 profile is exactly the
possession-weighted mean of its players' profiles
(`test_team_profile_is_the_possession_weighted_mean`). The design is built from
standardised player rows aggregated with possession weights, so a team's row is
literally the concatenation of its per-role weighted sums and the aggregation
identity holds **exactly** even with role blocks
(`test_role_blocks_keep_the_identity_and_split_the_coefficients`).

Features, per 100 possessions: `fg2m fg2a fg3m fg3a ftm fta oreb dreb ast stl blk
tov pf` plus `mpg`, starter share, strength of opposition both ways and pace.
`pts` is deliberately absent — it is `2·fg2m + 3·fg3m + ftm`, so including it only
splits those coefficients and makes them unreadable. Scoring efficiency is encoded
as makes against attempts, which is how every statistical plus-minus since
Rosenbaum has done it, and the fitted coefficients say so: at season 2024 the
forwards' offence block reads `fg2m +19.6 / fg2a −8.7`, `fg3m +17.9 / fg3a −8.7`,
`ftm +8.3`, `tov −5.5`. Team-level R² is **0.978 (offence)** and **0.749 (defence)** on 1,424
team-seasons.

**Two structural choices, both of which were forced by measurement:**

* **Separate feature sets for offence and defence.** Fitted on all 18 features the
  defensive target prices "takes threes, grabs no offensive rebounds" as bad
  defence — at team level guard-heavy teams happened to defend worse in the
  training seasons — and the resulting player ratings put every team's biggest
  minute-eater at **−3.3 defensive impact**, which inverted the whole model: the
  foresight twin's response to a star absence came out at **+2.92 points per unit
  of net absent minute share** when the infra measured the true effect at −5.94.
  Restricting `DFN_FEATS` to `dreb stl blk pf sos_d pace` costs little team-level
  R² (0.77 → 0.75) and flips the sign.
* **Role blocks by position group (G/F/C).** A guard with three defensive
  rebounds per 100 is a normal guard; a centre with three is a bad centre. Adding
  positional blocks moved the mean net impact of a team's rank-1 minute-eater from
  −0.83 to +0.02 and doubled the absence response from −0.86 to −1.69. It is
  worth ~0.001 of MAE and is in the model for the ratings, not the leaderboard.

### 3.3 As-of accumulation

A player's profile at date D is the season-decayed sum of his box lines from games
strictly before D — current season at weight 1, the one before at `DECAY = 0.5`,
and so on — shrunk toward the league rate line with `PSEUDO = 250` possessions of
league-average production. Carryover from his *own* earlier seasons is allowed;
nothing else is. The accumulation is incremental and date-ordered: the harness's
clock only moves forward, so a 13-season walk-forward touches each of the
1,950,610 played player-games once, which is why a full run is 30 seconds.

Strength of opposition is accumulated with the opponent ratings that were current
*when the row entered the accumulator* (stale by at most one window, never
forward-looking), blended toward the opponent's carried prior-season rating while
it has played fewer than four games.

### 3.4 The game

```
off_hat  = [ n * off_ridge + K0 * (CARRY * off_prev + ROSTER_W * turnover) ] / (n + K0)
off_team = off_hat + LINEUP_W * (roster_proj - roster_season)
poss     = pace_home * pace_away / league_pace
home_p100 = level + hca(week)/2 + off_home - dfn_away
pred_home = (total_p100 * poss + margin_p100 * poss) / 200
```

The decomposition is the point. A team's rating splits into a part its own results
measure directly and two roster deltas, and the two deltas are different claims:

* **turnover** `roster_season − roster_prev` — this season's rotation against last
  season's. It competes with the carried team rating and loses:
  `ROSTER_W = 0.5` costs 0.019 pooled and 0.094 November and raising it further
  costs more, so it ships at **0**. That is `players`' §4.3 again, measured
  independently in a different lane.
* **lineup** `roster_proj − roster_season` — tonight's projected lineup against
  the one that produced the season's results. The team's own game record contains
  **no** information about this, so it enters at `LINEUP_W = 1.0`. It is the
  availability channel and the only place the two twins differ. Written this way
  the team residual is constant with respect to tonight's lineup, so the response
  is one-for-one arithmetic rather than a fitted coefficient
  (`test_taking_a_player_out_moves_the_team_by_his_value_and_his_replacements`).

Three scalars — the level, the league pace and the home edge — are re-estimated
as-of from the season's completed **spine** games against the model's own team
ratings, because the ridge is fitted on all of a team's games including guarantee
games and that is right for the team effects and wrong for the scalars. Before the
calibration the model ran a **+6.1-point total bias**; after it, −0.5. The home
edge is the exception: `HCA_W = 1200` makes it almost entirely the prior season's
number, because the in-season estimate is noise (Sec 7 — letting it move costs
0.026 pooled and 0.088 November).

### 3.5 Minutes, and the two channels

Projected minutes blend the trailing 8-game rotation (`RECENT_W = 0.60`) with the
season-to-date one, water-filled to 200 with a cap of `MAX_MIN = 34` — 40 minutes
is a regulation game with no rest and almost never happens, and a realistic cap
pushes an absent starter's minutes onto the bench instead of onto the other
starters, which moves the absence response from −1.69 to −1.95.

| | absence source |
|---|---|
| `pbox_blind` | **forecast**: a rotation player with no minutes in the team's last `OUT_GAMES = 3` games is projected out |
| `pbox_fore` | **`foresight.dressed(game_id)`**: the players who actually appeared |

Both twins apply the same `ABS_MIN_SHARE = 0.05` floor — only a player the
rotation expects to play can be "out". This matters more than it looks: ESPN marks
about five of a team's fifteen dressed players `played = False` every night, most
of them end-of-bench, and treating those as absences concentrates every team's
rotation onto its best players and over-disperses the ratings. Without the floor
the foresight twin was 0.07 *worse* than the blind one on the dev seasons.

Minutes *actually played* are deliberately not used. They carry in-game
information — foul trouble, blowout benchings, an ejection — that is not
availability, and using them would make the comparison with the blind twin
meaningless.

### 3.6 Data honesty

The lane reads `data/mbb/exp/player_games.parquet` directly rather than
`store.player_box_before`, because it needs 18 seasons of box lines in a tidy
frame and the parquet is exactly that. Every row is filtered on `date < store.now`
with `np.searchsorted(..., side="left")` before it enters any accumulator — the
same guarantee the Store gives — and
`test_accumulator_only_sees_rows_before_the_clock` pins that a game dated *on* the
clock is excluded. Completed-season fits (`final_fit`, the box map's targets, the
carried ratings) are only ever read for seasons strictly before `store.season`.

---

## 4. Blind versus foresight

Both twins on the same 67,056 games; `delta` is blind MAE − foresight MAE, so
positive means foresight helped.

| cut | n | blind MAE | fore MAE | **delta** | blind `reg_model` | fore `reg_model` | blind total | fore total |
|---|---|---|---|---|---|---|---|---|
| pooled 2015–2027 | 67,056 | 9.0640 | 9.0608 | **+0.0032** | 0.100 (0.015) | 0.124 (0.014) | 13.694 | 13.683 |
| live era 2024–27 | 18,945 | 9.3142 | 9.3069 | **+0.0072** | 0.033 (0.026) | 0.063 (0.025) | 13.662 | 13.645 |
| **top-3 absence** | **6,720** | **8.9271** | **8.9460** | **−0.0189** | 0.196 (0.048) | 0.225 (0.042) | 13.712 | 13.646 |
| top-3 absence, 2024–27 | 1,976 | 8.8145 | 8.8229 | −0.0084 | 0.187 (0.078) | 0.222 (0.069) | 13.677 | 13.575 |
| any rotation absence | 14,353 | 9.0138 | 9.0265 | −0.0127 | 0.133 (0.034) | 0.194 (0.031) | 13.641 | 13.594 |
| no absence either side | 52,703 | 9.0776 | 9.0702 | **+0.0075** | 0.094 (0.016) | 0.105 (0.016) | 13.709 | 13.708 |

Read that table carefully, because it does not say what the lane was built to
find. The pooled gain of +0.003 is real and it is in the *right* range — the
infra's in-sample scalar ceiling against the closing line is +0.004. But it is
**entirely in the games with no absence**, and on the games the phase is about the
foresight twin is **worse**. `dressed` on a no-absence game is not an injury
report; it is the night's actual bench usage, and sharpening the projected
rotation toward it is a small genuine edge that has nothing to do with
availability.

What foresight *does* buy on the affected games is bias, which is exactly what the
infra predicted for this lane ("the honest expectation is calibration and ATS,
not a leaderboard MAE jump"):

| reference | n | shorthanded side's mean residual | 95 % CI |
|---|---|---|---|
| closing line | 6,049 | **−0.892** | [−1.171, −0.613] |
| `pbox_blind` | 6,049 | **−1.506** | [−1.791, −1.221] |
| `pbox_fore` | 6,049 | **−1.363** | [−1.649, −1.077] |

The blind twin misses shorthanded teams by half a point *more* than the market
does — the same shape the infra found for Torvik (−1.50) — and the foresight
channel removes **0.14 of the 1.51**, about one tenth. `reg_model` on the affected
games goes 0.196 → 0.225 and total MAE 13.712 → 13.646, so the information is
landing; it is just small against a residual sd of 11.5.

---

## 5. Does player-specific beat the scalar?

The infra's rule is `−5.94 × net absent minute share`, net = own share − opponent's.
"Player" is `pbox_fore` margin − `pbox_blind` margin, the whole player-specific
adjustment. "Scalar wf" refits the slope walk-forward on seasons strictly before
each test season (it lands within 3 % of the published −5.94 every year, so the
published number is not an in-sample flatter).

| base | cut | n | base MAE | + scalar (published) | + scalar (walk-forward) | + player | + ½ player |
|---|---|---|---|---|---|---|---|
| closing line | all lined | 59,895 | 8.7587 | **8.7540** | 8.7542 | 8.7656 | 8.7529 |
| closing line | **top-3 absence** | 6,049 | 8.7229 | **8.6896** | 8.6926 | **8.8062** | 8.7250 |
| `pbox_blind` | all lined | 59,895 | 9.0671 | **9.0553** | 9.0545 | 9.0624 | 9.0566 |
| `pbox_blind` | **top-3 absence** | 6,049 | 8.9838 | **8.9006** | 8.8943 | **9.0019** | 8.9559 |

**The scalar wins, and it is not close.** On the affected games it is worth
+0.033 against the line (reproducing the infra's +0.034 on its 7,648) and +0.083
against my own blind twin; the raw player-specific adjustment is worth −0.083 and
−0.018. Even halved it only breaks even against the line.

Why, in one table — direction of adjustment against what actually happened:

| adjustment | reference | n | mean | sd | direction agreement | corr with residual |
|---|---|---|---|---|---|---|
| player-specific | closing line | 6,043 | −0.000 | **1.964** | **49.99 %** | 0.038 |
| scalar | closing line | 6,047 | +0.038 | 0.967 | **52.84 %** | 0.088 |
| player-specific | `pbox_blind` | 6,043 | −0.000 | **1.964** | 51.37 % | 0.067 |
| scalar | `pbox_blind` | 6,047 | +0.038 | 0.967 | **55.25 %** | 0.147 |

The player-specific adjustment is **twice as noisy for the same mean**, and
against the market its sign is a coin flip. That is the cost of pricing an absence
through a box-score rating whose within-team ordering is only roughly right
(Sec 8.1): the scalar is wrong about *who* but right about *how much*, and on a
one-point effect buried in an eleven-point residual, being right about how much is
all that is scoreable.

**But the two are not the same information.** Regressing the line's residual on
both at once, on the affected games:

```
residual_vs_line ~ 1 + scalar + player        (n = 6,049)
    scalar  +0.983 (0.148)        player  +0.170 (0.073)
```

The scalar enters at its face value — a coefficient of 1.0 means the −5.94 slope
is correctly calibrated out of sample — and the player term is **positive and
significant at t = 2.3 on top of it**. So the identity of the missing player, who
absorbs his minutes and how good the replacement is *does* carry margin
information the minute share cannot see. It is worth about one sixth of its face
value, which means the honest way to use these ratings is
`line + scalar + 0.17 × player_delta`, not `line + player_delta`. Shipping
`LINEUP_W = 1.0` and reporting the fitted 0.17 is the honest presentation; tuning
`LINEUP_W` to 0.17 would be fitting the model to the answer this section exists to
measure.

---

## 6. Star-out ATS, walk-forward

One row per (lined game, shorthanded side) where that side is missing a top-3
trailing-minutes player and the opponent is not. `impact` is how much worse the
foresight twin thinks that side is than the blind twin does, in points of its own
margin. The fade wins when the shorthanded side fails to cover. Pushes dropped;
all CIs are date-clustered bootstraps, 2,000 resamples, per `edges.md` §3.4.

**The baseline reproduces.** Fading every shorthanded side:
**53.47 % on 5,970 bets, 95 % CI [52.20, 54.69]** — the infra's 53.49 % on 7,256,
the difference being my lined-game join and the push handling.

The in-sample sweep, which is *not* a result:

| threshold | −99 | 0.0 | 0.5 | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 | 3.5 | 4.0 | 5.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bets | 5,970 | 2,943 | 2,316 | 1,737 | 1,282 | 946 | 667 | 473 | 311 | 207 | 96 |
| fade % | 53.47 | 54.20 | 54.66 | 55.56 | 55.54 | 56.66 | 57.87 | **60.04** | **60.45** | 60.39 | 57.29 |

Monotone to threshold 3.5 and then it turns over, which is what a real signal
running out of sample size looks like rather than a grid-boundary artefact — the
grid was extended to 6.0 specifically to check that.

**The honest path.** For each evaluation season S from 2018, the threshold is
chosen on seasons strictly before S by shrunk win rate
`(W + 250·0.52381)/(W + L + 250)` with a 150-bet floor, then graded on S alone:

| season | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 | 2027 |
|---|---|---|---|---|---|---|---|---|---|---|
| threshold | 2.50 | 3.00 | 3.00 | 3.00 | 3.00 | 3.00 | 3.00 | 3.00 | 3.00 | 3.00 |
| bets | 37 | 37 | 27 | 36 | 47 | 54 | 44 | 24 | 50 | 3 |
| fade % | 51.35 | 64.86 | 70.37 | 58.33 | 61.70 | 66.67 | 56.82 | 62.50 | 62.00 | 33.33 |

| | bets | win % | clustered 95 % CI |
|---|---|---|---|
| **honest path, 2018–2027** | **359** | **61.28** | **[56.36, 66.03]** |
| honest path, 2024–27 | 121 | 59.50 | [50.00, 68.42] |
| flat fade, all | 5,970 | 53.47 | [52.20, 54.69] |
| *same number of bets drawn at random from the flat rule* | *359* | *53.32* | *(sd 2.40)* |

**Yes — the player ratings sharpen the 53.5 %.** 61.28 % is 3.3 sd above what the
flat rule delivers at the same volume, the lower CI bound clears break-even by four
points, and nine of ten honest seasons are above 52.38 %. Three cautions that
belong next to it: (a) 359 bets over ten seasons is 36 a year, which is a real
constraint on anything you would do with it; (b) the selector picks essentially
the same threshold every year, so this is closer to "a pre-committed threshold of
3" than to a live search, and the pre-committed version is the honest reading;
(c) it rests on perfect foresight of who dressed, which no bettor has — Sec 9.

The mirror rule does **not** work. *Backing* the shorthanded side when the ratings
say the absence is harmless runs 47.2 % at impact ≤ 0 and never clears 52.5 % at
any threshold. The market under-prices absences; it does not over-price the
harmless ones.

---

## 7. Ablation, on the development seasons {2016, 2019, 2023}

All tuning happened here; the 2015–2027 runs were made once, afterwards.
`python3 -m hoops.exp.players_box dev`.

| variant | pooled MAE | total MAE | November MAE |
|---|---|---|---|
| **full** | **8.998** | 13.755 | **9.774** |
| flat home edge (`HCA_W` → ∞) | 8.972 (**−0.026**) | 13.755 | 9.686 (**−0.088**) |
| `CARRY = 1.0` | 8.994 | 13.765 | 9.760 |
| no out-forecast (`OUT_GAMES = 99`) | 8.996 | 13.758 | 9.773 |
| minutes cap 40 | 8.997 | 13.756 | 9.772 |
| `PSEUDO = 450` | 8.997 | 13.755 | 9.773 |
| `DECAY = 0.3` / `0.7` | 8.998 / 8.998 | 13.755 | 9.774 |
| `K0 = 1` | 8.998 | 13.785 | 9.744 |
| no pace in the margin | 8.999 | 13.755 | 9.773 |
| blocks by mpg / no role blocks | 8.999 / 9.000 | 13.757 | 9.774 |
| `PSEUDO = 120` | 9.000 | 13.755 | 9.775 |
| **no player channel** (`PSEUDO` → ∞) | **9.001** | 13.758 | 9.772 |
| **no lineup channel** (`LINEUP_W = 0`) | **9.001** | 13.759 | 9.771 |
| no recency blend | 9.003 | 13.757 | 9.774 |
| box defence on all features | 9.006 | 13.747 | 9.773 |
| `CARRY = 0.8` | 9.012 | 13.747 | 9.817 |
| `K0 = 4` | 9.014 | 13.723 | 9.838 |
| roster turnover on (`ROSTER_W = 0.5`) | 9.017 | 13.751 | 9.868 |
| guarantee games at full weight | 9.040 | 13.738 | 9.810 |
| `LAM = 4` / `8` | 9.026 / 9.108 | 13.713 / 13.701 | 9.853 / 9.964 |

The table has one loud finding and one quiet one. **Loud:** the only knobs that
matter are the ones about the *team* ridge — `LAM` is worth 0.11 across its
plausible range, the guarantee-game weight 0.04, `K0` 0.02 — and the in-season
home-edge estimate is actively harmful. **Quiet, and the one that matters for this
lane: the player channel is worth 0.003 and the lineup channel 0.003.** Flattening
every player to the league rate line costs three thousandths of a point. The
flat-home-edge row was adopted after the ablation (`HCA_W = 1200`), which is why
the shipped 2015–2027 numbers in Sec 1 and 4 are better than the "full" row here;
nothing else moved.

---

## 8. Face validity

From `ratings_box.parquet`, using `net_season` — the rating from **that season's**
box line alone. The headline `net_impact` carries a player's own earlier seasons
at `DECAY` per season, which would put a senior ahead of an equally good
sophomore for reasons that are not about this season. Qualifying floor is 60 % of
the season's 99th-percentile minutes, so a part-season like 2027 is not filtered
to nothing.

**2019, top 12 of 1,458 qualified** (floor 736 minutes):

| name | o | d | net | | name | o | d | net |
|---|---|---|---|---|---|---|---|---|
| Zion Williamson | 8.52 | 6.00 | **14.52** | | Bruno Fernando | 3.39 | 7.43 | 10.82 |
| John Mooney | 3.31 | 8.49 | 11.80 | | Cameron Jackson | 4.33 | 6.38 | 10.71 |
| Mike Daum | 5.23 | 6.41 | 11.65 | | Tyler Bey | 2.88 | 7.82 | 10.70 |
| Brandon Clarke | 6.19 | 5.41 | 11.61 | | Ethan Happ | 2.59 | 8.06 | 10.64 |
| Dedric Lawson | 4.81 | 6.46 | 11.27 | | Devontae Cacok | 3.22 | 7.36 | 10.58 |
| Dylan Windler | 4.87 | 6.40 | 11.27 | | Nico Carvacho | 3.52 | 6.78 | 10.30 |

**2024, top 12 of 1,564** (floor 720 minutes):

| name | o | d | net | | name | o | d | net |
|---|---|---|---|---|---|---|---|---|
| Zach Edey | 11.09 | 6.11 | **17.20** | | Jonathan Mogbo | 4.64 | 6.84 | 11.48 |
| Enrique Freeman | 5.65 | 8.00 | 13.65 | | Oumar Ballo | 5.05 | 6.31 | 11.35 |
| Hunter Dickinson | 5.42 | 7.38 | 12.80 | | Graham Ike | 6.99 | 4.03 | 11.01 |
| Johni Broome | 6.06 | 6.65 | 12.71 | | Norchad Omier | 5.11 | 5.55 | 10.65 |
| DaRon Holmes II | 6.29 | 5.63 | 11.92 | | Devin Carter | 4.26 | 6.28 | 10.54 |
| Donovan Clingan | 5.89 | 5.94 | 11.82 | | Dillon Jones | 3.67 | 6.84 | 10.51 |

**2027 as of 2026-12-11, top 10 by the carried `net_impact`** — ten games of
sample, so read it as a shortlist, not a ranking:

| name | o_impact | d_impact | net_impact | min |
|---|---|---|---|---|
| Rueben Chinyelu | 4.73 | 10.20 | **14.93** | 257 |
| Motiejus Krivas | 3.87 | 7.55 | 11.42 | 284 |
| Flory Bidunga | 4.65 | 6.29 | 10.94 | 283 |
| Patrick Wessler | 5.39 | 5.46 | 10.85 | 308 |
| Jaxon Kohler | 5.17 | 5.28 | 10.45 | 232 |
| Logan Duncomb | 5.70 | 4.68 | 10.38 | 288 |
| Tomislav Buljan | 4.38 | 5.92 | 10.30 | 241 |
| Baye Ndongo | 4.17 | 6.07 | 10.25 | 326 |
| William Berg | 3.68 | 6.28 | 9.96 | 254 |
| Delrecco Gillespie | 3.91 | 5.91 | 9.82 | 251 |

### 8.1 The lane's central negative: it is a big man's metric

Every one of those ten is a centre, and the 2019 and 2024 lists are nine-tenths
frontcourt. Where some players you would expect actually land:

| season | player | rank | of | net | o | d |
|---|---|---|---|---|---|---|
| 2019 | **Zion Williamson** | **1** | 1,458 | 14.52 | 8.52 | 6.00 |
| 2019 | Grant Williams | 20 | 1,458 | 8.98 | 5.22 | 3.75 |
| 2019 | Rui Hachimura | 38 | 1,458 | 7.85 | 5.14 | 2.71 |
| 2019 | Carsen Edwards | 213 | 1,458 | 4.21 | 3.93 | 0.28 |
| 2019 | Markus Howard | 241 | 1,458 | 3.91 | 4.38 | −0.47 |
| 2019 | **Ja Morant** | **254** | 1,458 | 3.70 | 3.13 | 0.56 |
| 2019 | Cassius Winston | 356 | 1,458 | 2.74 | 3.61 | −0.87 |
| 2024 | **Zach Edey** | **1** | 1,564 | 17.20 | 11.09 | 6.11 |
| 2024 | Donovan Clingan | 6 | 1,564 | 11.82 | 5.89 | 5.94 |
| 2024 | Dalton Knecht | 83 | 1,564 | 6.89 | 6.26 | 0.64 |
| 2024 | Mark Sears | 153 | 1,564 | 5.64 | 5.97 | −0.33 |
| 2024 | Tristen Newton | 174 | 1,564 | 5.41 | 3.06 | 2.35 |
| 2024 | **Reed Sheppard** | **193** | 1,564 | 5.13 | 1.96 | 3.17 |
| 2024 | RJ Davis | 391 | 1,564 | 3.32 | 4.65 | −1.33 |

The *offensive* half is credible on its own. 2024's offence leaders are Edey,
Jaedon LeDee, Graham Ike, DaRon Holmes II, Dalton Knecht, Terrence Shannon Jr.,
Vladislav Goldin, Johni Broome, Riley Minix, Mark Sears — a defensible list of the
season's most efficient high-usage scorers, with the elite guards present. 2019's
is Zion, Brandon Clarke, Chris Clemons, Mike Daum, Grant Williams, Rui Hachimura,
Justin Wright-Foreman, Cameron Johnson. The damage is all on the defensive side,
and it is structural: with `DFN_FEATS` reduced to rebounds, steals, blocks and
fouls, `dreb` carries a standardised coefficient of +16.7 and the metric becomes a
defensive-rebounding rate with decorations. Team defensive rebounding *is* a real
four-factor skill; attributing it to the individual who collected the ball
over-credits bigs, because a guard who boxes out so his centre can rebound shows
up nowhere. Mean season net impact by minutes bucket in 2024 is **+1.62 under 20
mpg, +1.09 at 20–28, +1.17 above 28** — flat to inverted against the coach's own
revealed ranking of his players, which is the cleanest single statement of the
problem.

Two fixes a successor should try, in order: (a) split defensive-rebound credit
between the individual and the team, the way DBPM does, instead of giving it all
to the collector; (b) regress the box profile on an actual plus-minus target
(this repo has an RAPM lane) rather than on team season ratings, which is what
BPM does and is the only way to learn the usage–efficiency trade-off that team-level
fitting cannot see.

### 8.2 Distribution and year-over-year stability

Season net impact, qualified players:

| season | n | mean | sd | p5 | p50 | p95 | max |
|---|---|---|---|---|---|---|---|
| 2015 | 1,456 | 1.43 | 3.42 | −3.61 | 1.11 | 7.58 | 15.03 |
| 2019 | 1,458 | 0.67 | 3.25 | −3.73 | 0.19 | 6.62 | 14.52 |
| 2022 | 1,466 | 0.81 | 3.11 | −3.50 | 0.46 | 6.46 | 18.18 |
| 2024 | 1,564 | 1.17 | 3.31 | −3.66 | 0.77 | 6.97 | 17.20 |
| 2026 | 1,573 | 1.07 | 3.30 | −3.91 | 0.86 | 7.01 | 14.83 |
| 2027 (partial) | 1,447 | 0.40 | 1.87 | −2.36 | 0.24 | 3.71 | 8.15 |

Year over year, players qualified in both seasons (n = 10,390 pairs, 2011–2026):

| | corr |
|---|---|
| offensive impact, season-only | **0.679** |
| defensive impact, season-only | **0.827** |
| net impact, season-only | **0.798** |
| net impact, *carried* rating | 0.941 |

Per season the season-only net correlation runs 0.740–0.853 with no trend. Two
things to take from this. First, **0.94 for the carried rating is not stability,
it is construction** — half of a season-s rating is still inside the season-(s+1)
rating at `DECAY = 0.5`, so anyone quoting that number as evidence that box
ratings persist is quoting the decay constant. The ratings file carries both, and
the `*_season` columns are the ones to use for a persistence question. Second, the
defensive rating is *more* stable than the offensive one, which sounds like good
news and is the opposite: rebounding rate is a very stable trait and actual
defence is not, so the stability is itself evidence for Sec 8.1.

---

## 9. `data/mbb/exp/ratings_box.parquet`

**473,604 rows, 34.9 MB.** Six as-of snapshots a season (15 November, 15 December,
15 January, 15 February, 15 March, 20 April), seasons **2011–2027**, one row per
(athlete, snapshot) for every player who has logged minutes that season. Each row
uses only games strictly before its own `asof`.

| column | meaning |
|---|---|
| `athlete_id`, `name`, `season`, `asof`, `team_id` | the key; `team_id` is the team he logged the most minutes for that season |
| `o_impact`, `d_impact`, `net_impact` | the model's rating: points per 100 above league average per floor slot, his own prior seasons carried at `DECAY` per season. **This is what the harness models use.** |
| `o_season`, `d_season`, `net_season` | the same rating from this season's games only — the right column for ranking a season and for persistence questions |
| `minutes_basis`, `poss_basis`, `games_basis` | the decayed minutes / possessions / games the carried rating rests on |
| `season_minutes`, `season_games`, `mpg` | this season to date, and minutes per appearance on the carried basis |

`net_impact` is interpretable directly: a team whose ten-man rotation averages
`+1.0` weighted by minutes is a `+5` team per 100 possessions.

---

## 10. Negatives, in full

1. **November, 9.833**, second-worst of the full-slate models and 0.52 behind
   Torvik. The lane ships with no preseason roster projection: before a team has
   played, the projection is a shrunk carry of last season's team rating. That is
   a defensible choice given `players` §4.3, but it is a choice, not a result, and
   `players`' attrition table plus recruiting prior would plug straight into
   `off_hat`'s prior term.
2. **The defensive rating is a rebounding metric** (Sec 8.1). It inverts the
   within-team ordering for guards, which is the root cause of the weak absence
   response.
3. **The player channel is worth 0.003 of pooled MAE.** Flattening every player to
   the league rate line costs almost nothing. This lane's player ratings are a
   *product*, not a source of leaderboard accuracy, and the honest reading of
   Sec 7 is that the team ridge is doing nearly all of the work.
4. **The foresight gain is in the wrong place** (Sec 4): positive on no-absence
   games, negative on absence games. The pooled +0.003 should not be quoted as
   "availability is worth 0.003" — it is mostly rotation sharpening.
5. **Player-specific loses to a scalar** on every MAE cut and on direction
   agreement (Sec 5). The +0.170 joint coefficient is the only part of the
   player-specific claim that survives contact with the data.
6. **359 honest ATS bets over ten seasons** is 36 a year, and the selector picks
   the same threshold almost every year, so the result is better described as "a
   pre-committed threshold of 3.0 would have gone 61 %" than as a live selection
   process clearing a search.
7. **The whole foresight side assumes perfect knowledge of who dressed.** Real
   injury news is probabilistic, late and sometimes wrong. Every foresight number
   here is an upper bound, and the blind twin's out-forecast (no minutes in the
   last three games) is worth nothing on its own — removing it *improves* dev
   pooled MAE by 0.002 (8.996 against 8.998), and it is kept only so the twins
   are structurally identical.
8. **`sos_d` does a lot of work in the defensive map** and at player level it is
   essentially his team's schedule strength, shared by every player on the roster.
   It does not distort within-team ordering (which is what the availability
   channel uses) but it inflates the cross-team spread of defensive ratings, and
   the team residual then silently corrects for it.
9. **Positions come from ESPN's `pos` string**, which is `G`/`F`/`C` for 98 % of
   player-games and a modal career listing for the rest. A stretch four and a rim
   protector share a block.
10. **80 spine games have no box score** and 7,226 guarantee games are priced
    against one shared non-D1 pseudo-team — both inherited from the infra and the
    `players` lane, and both documented there.

---

## 11. Reproducing

```bash
cd src
python3 -m hoops.exp.harness run pbox_blind --seasons 2015-2027   # 30 s
python3 -m hoops.exp.harness run pbox_fore  --seasons 2015-2027   # 43 s
python3 -m hoops.exp.players_box ratings                          # 3 min
python3 -m hoops.exp.players_box analysis                         # 2 min
python3 -m hoops.exp.players_box coefs 2024                       # the fitted box map
python3 -m hoops.exp.players_box dev                              # Sec 7, 3 min
python3 -m pytest ../tests/test_exp_pbox.py -q                    # 25 passed
```

Every knob is a class attribute on `BoxEngine` and can be overridden per instance
(`BoxEngine(LAM=4.0)`), which is how Sec 7 was produced. `analysis` writes
`data/mbb/exp/pbox_analysis.json` with every table above in machine-readable form.
Tuned on {2016, 2019, 2023} only; the 2015–2027 runs were made once after tuning
stopped, except for the `HCA_W` change, which came out of the Sec 7 ablation on
the dev seasons and was applied before the final runs.
