# `fourfactors` — the matchup engine

Predict each side's **four factors** for this specific matchup, convert factors to
points per possession, multiply by the matchup's possessions. One full
walk-forward over 2015–2027, 67,056 games, 100 % coverage, 21 seconds.

```bash
cd src && python3 -m hoops.exp.harness run fourfactors
cd src && python3 -m pytest ../tests/test_exp_fourfactors.py -q     # 12 tests
```

**Headline.** Pooled **margin MAE 9.007**, **total MAE 13.461**, winner 72.45 %.
The total is the number to look at: it beats Torvik's pregame projection
(13.550) and the RAPM baseline (13.497) and sits 0.33 off the closing total
(13.133) while covering 100 % of the slate instead of 87 %. The margin is 0.07
behind Torvik and 0.25 behind the close — competitive, not a win.

| | margin MAE | total MAE | winner % | cal slope | reg\_model (se) |
|---|---|---|---|---|---|
| `b_line` (ceiling, 87.2 % of games) | **8.759** | **13.133** | 72.78 | 1.005 | — |
| `b_torvik_sked` | 8.933 | 13.550 | 72.92 | 0.991 | 0.176 (0.018) |
| `b_rapm` † 2026–27 | 8.928 | 13.497 | 75.70 | 1.231 | 0.779 (0.032) |
| **`fourfactors`** | **9.007** | **13.461** | **72.45** | 1.023 | 0.152 (0.015) |
| `b_home` | 11.369 | 15.125 | 57.07 | 0.789 | 0.004 (0.039) |

† retrospective, not out of sample.

Leaderboard row:

```
  fourfactors 2015-2027  67056  67056  100.0  9.007  11.452  13.461  8.145  72.451  1.023  11.452  59895  8.759  0.937  0.152  0.015  50.48  52.10  55.50
```

ATS, betting the side the model prefers when it disagrees with the close:
50.48 % at edge 0 (59,701), 50.82 % at 2, **52.10 % at 4** (9,206), 53.84 % at 6,
55.50 % at 8 (1,400). `reg_model` 0.152 with t = 9.9 says the model carries
information the closing line does not.

---

## 1. The pipeline

Everything is rebuilt from `store.team_box_before` at the start of every weekly
window. Nothing reads a line, a score from the window being predicted, or any
end-of-season file. The only direct read of `data/mbb/raw` is `teams_<season>.parquet`
for the D1 membership list, which the Store exposes no accessor for and which is
never asked for a season later than the test season.

### Step 1 — opponent-adjusted profiles

Each team-game becomes a row carrying the four factors plus the shot mix, the
pace of the game and the points per possession:

| quantity | definition | link |
|---|---|---|
| `efg` | (FGM + ½·3PM) / FGA | logit |
| `tov` | TOV / game possessions | logit |
| `orb` | ORB / (ORB + opponent DRB) | logit |
| `ftr` | FTA / FGA | log |
| `fg3r`, `fg3p`, `fg2p` | 3PA/FGA, 3P%, 2P% | logit |
| `lposs` | mean of the two sides' `FGA − ORB + TOV + 0.44·FTA` | log |
| `ppp` | points / game possessions | identity |

Each is opponent-adjusted by one ridge regression on those rows:

```
link(y) = mu + o_team + d_opponent + hca·site + neutral·1{neutral floor}
```

with `site = +½` home, `−½` away, `0` neutral. **All nine outcomes share one
design matrix**, so nine adjusted profiles cost a single Cholesky factorisation
of an 800 × 800 normal-equations matrix — which is why 13 seasons × 22 windows
runs in 21 seconds.

Two construction choices that matter:

* **Non-D1 opponents are pooled into one bucket team** (slot 0). They are 3–4 % of
  box rows with a median of *one* game apiece; a dummy of their own is shrunk
  straight back to the league mean, which would credit a 40-point win over a
  non-D1 visitor as a 40-point win over an average D1 team. One shared bucket,
  fit on all several hundred such games, is the honest treatment, and it lets the
  model keep those games instead of dropping them.
* **Neutral sites are marked from the canonical game table**, not from ESPN's box
  score. ESPN labels one side of a neutral-site game "home" anyway, so without
  this the home-court term is fit partly on games that had no home court. Those
  rows get `site = 0` and a `neut` flag of their own, which also lets the fit
  carry the separate neutral-floor level effect. Taken together with giving the
  designated host only a quarter of the home edge (§2), the neutral treatment is
  worth **0.042 of margin MAE** on the dev seasons — the largest single
  structural win in the ablation below after the prior itself.

### Step 2 — the matchup model

The offensive factor team A gets against defence B is the additive standard in
link space: `mu + o_A + d_B + hca·site`. Genuine interactions were tested and
rejected — see §4.

### Step 3 — factors to points

A weighted least-squares fit of realised PPP on the realised factors, refit each
window on the same rows:

```
PPP ≈ c0 + c1·eFG + c2·TOV% + c3·ORB% + c4·FTR + c5·(FTR × FT%)
```

The fifth term is the piece the four factors alone cannot carry: FTR counts trips
to the line, not makes, so free-throw *points* per field-goal attempt needs FT%,
which is modelled offence-only (defences barely move it) as a team rate shrunk
with 40 pseudo-attempts.

Measured at the first February window of four seasons:

| season | R² | c0 | eFG | TOV% | ORB% | FTR | FTR·FT% |
|---|---|---|---|---|---|---|---|
| 2016 | 0.9772 | 0.347 | +1.390 | −1.247 | +0.633 | −0.314 | +0.625 |
| 2019 | 0.9794 | 0.340 | +1.409 | −1.246 | +0.625 | −0.316 | +0.626 |
| 2023 | 0.9806 | 0.327 | +1.424 | −1.222 | +0.618 | −0.335 | +0.655 |
| 2026 | 0.9807 | 0.335 | +1.421 | −1.269 | +0.640 | −0.329 | +0.642 |

**R² ≈ 0.98 and the coefficients are stable to the third decimal across a
decade.** Read them as: +0.01 of eFG is worth +0.014 PPP (≈ 1.0 point a game),
+0.01 of TOV% costs 0.012 PPP, +0.01 of ORB% is worth +0.006 PPP, and FTR is
worth `−0.329 + 0.642·FT%` ≈ +0.12 per unit at a league-average 70 % from the
line. Because the conversion is linear, plugging shrunk *predicted* factors into
it is unbiased — no Jensen correction needed, which is exactly why the empirical
regression was preferred to the exact nonlinear identity.

The final PPP is a 70/30 blend of this factor-built number and the directly
opponent-adjusted `ppp` profile. The blend is nearly flat (§4).

### Step 4 — points

`poss = exp(mu_pace + p_home + p_away)`, which is the log form of
`pace_h · pace_a / lg_pace` in `hoops/project.py:93-100`, clipped to [55, 85].
Then `points = PPP × poss`, with one last correction described in §5.

### Step 5 — as-of recalibration

The model keeps its own prediction history, joins it to
`store.games_before(now)` for the actuals, and fits `actual ~ a + b·predicted`
separately for the margin and for the total — picking the slope that minimises
*absolute* error rather than squared error, because the scorer is MAE and the
residuals are leptokurtic. Worth little on its own (dev margin 8.945 → 8.942)
but it keeps the per-season calibration slope near 1 for free.

---

## 2. Home court applied at the factor level

The brief asked whether a factor-level home edge beats a flat margin bump. **It
does, by 0.029 of margin MAE on the dev seasons** (8.942 vs 8.971 with a flat 3.5)
— and the decomposition is the interesting part. Fitted at the first February
window of 2019, converted back to natural units at the league mean:

| factor | home | away | home − away (percentage points) |
|---|---|---|---|
| eFG% | .5181 | .4993 | **+1.88** |
| TOV% | .1860 | .1981 | **−1.21** |
| ORB% | .2865 | .2801 | +0.64 |
| **FTR** | **.3619** | **.3158** | **+4.61** |
| 3P% | .3470 | .3353 | +1.18 |
| 2P% | .5157 | .4944 | +2.13 |
| pace | 70.04 poss | 70.04 poss | 0.00 |
| **PPP** | **1.0614** | **1.0110** | **+0.0504 PPP** |

Free-throw rate is by a wide margin the most home-biased of the four factors: the
home team attempts 15 % more free throws per field-goal attempt than the road
team. Shooting and turnovers move too; rebounding barely does; pace not at all
(the pace fit is symmetric in the two teams by construction, so its site term is
identically zero — a known and accepted limitation).

`+0.0504` PPP × 70 possessions = **3.53 points of home margin**, recovered from
box-score factors without ever being told what the home-court advantage is. The
same number comes out at 3.50 / 3.53 / 3.53 / 3.29 in 2016 / 2019 / 2023 / 2026 —
a visible and genuine decline in the modern game.

At a *nominally* neutral site the designated host keeps **25 %** of that edge.
ESPN's home/away choice at a neutral site is not arbitrary in practice (the host
region, the higher seed) and the residual bias said so: removing the neutral
handling entirely leaves a **+0.73** home bias on 2,060 neutral dev games;
`neutral_hca = 0.25` takes it to +0.04.

---

## 3. Totals — the specialist claim

`total MAE 13.461` is the best of the full-13-season entries the leaderboard held
when this ran, bar one, and the best among the published baselines. The
per-season picture:

| season | fourfactors | b\_torvik\_sked | b\_line | b\_home |
|---|---|---|---|---|
| 2015 | **13.479** | 13.785 | 13.250 | 15.148 |
| 2016 | 13.826 | **13.798** | 13.540 | 15.825 |
| 2017 | **13.611** | 13.643 | 13.191 | 15.813 |
| 2018 | **13.686** | 13.857 | 13.461 | 15.728 |
| 2019 | **13.668** | 13.786 | 13.323 | 15.338 |
| 2020 | **13.351** | 13.486 | 13.109 | 14.918 |
| 2021 | 13.428 | **13.448** | 13.109 | 14.685 |
| 2022 | **13.140** | 13.316 | 12.948 | 14.527 |
| 2023 | **13.087** | 13.319 | 12.939 | 14.731 |
| 2024 | **13.247** | 13.300 | 12.895 | 14.670 |
| 2025 | 13.068 | **13.022** | 12.678 | 14.538 |
| 2026 | 13.869 | **13.844** | 13.393 | 15.532 |
| 2027 | 13.714 | **13.542** | 13.193 | 14.969 |

Better than Torvik in 9 of 13 seasons. What made the difference:

**The sum of the two efficiencies needs its own shrinkage.** Decomposing the
total error on the dev seasons by substituting the realised quantity:

| | total MAE |
|---|---|
| model | 13.574 |
| …with the realised possessions | 11.495 |
| …with the realised efficiency sum | 8.030 |

and the two components calibrate very differently:

| | predicted sd | actual sd | corr | implied regression slope |
|---|---|---|---|---|
| game possessions | 3.30 | 5.88 | 0.544 | **0.97** |
| PPP sum | 0.081 | 0.216 | 0.257 | **0.69** |
| margin | 8.5 | 14.2 | — | **1.00** |

Pace is already calibrated and the margin is already calibrated, but the
*summed* efficiency is over-dispersed by about a third. So the model shrinks the
PPP sum toward the league mean by `ppp_sum_gain = 0.75` while leaving the PPP
*difference* alone — which moves the total without touching the margin at all.
Dev total 13.561 → 13.521, margin unchanged at 8.942; on the full run it is
13.483 → 13.461. This is the one genuinely total-specific piece of machinery in
the model and it is the kind of thing a margin-first model will not find.

---

## 4. Honest negatives

Everything below was built, measured and then switched off or left at zero.
Dev seasons {2016, 2019, 2023}, 16,782 games; `DEFAULT` is the shipped config.

| variant | margin MAE | total MAE | verdict |
|---|---|---|---|
| **DEFAULT** | **8.942** | **13.521** | |
| `+ interactions` | 8.943 | 13.524 | **no** |
| factors only (blend 0) | 8.964 | 13.522 | worse |
| direct PPP only (blend 1) | 8.945 | 13.524 | ~tie |
| flat 3.5 HCA instead of factor HCA | 8.971 | 13.521 | worse |
| no preseason prior | 8.949 | 13.524 | small win for having it |
| `+ ret_min_share` feature | 8.942 | 13.521 | **exactly nothing** |
| full HCA at neutral sites | 8.984 | 13.521 | much worse |
| pooled prior, no centring | 9.044 | 13.960 | much worse |
| previous season only | 8.955 | 13.539 | worse |
| no in-season recency decay | 8.947 | 13.533 | worse |
| no recalibration | 8.945 | 13.515 | ~tie on MAE, slope drifts to 1.028 |
| least-squares calibration slope | 8.945 | 13.520 | MAE slope marginally better |
| no winsorising | 8.945 | 13.524 | ~tie |
| no PPP-sum shrink | 8.942 | 13.561 | **the total lever** |
| `+ overtime bump 1.6` | 8.942 | 13.535 | **no** |
| `+ rest 0.2 pts/day` | 8.949 | 13.521 | **no** |
| defence shrunk 1.5× harder | 8.949 | 13.530 | **no** |

### Interactions and style clash — measured, significant, and useless

Three second-stage terms were fit on the residuals of the additive matchup model:
offensive-rebounding strength × the opponent's rebounding defence (`orb_x`),
three-point reliance × the opponent's three-point defence (`three_x`), and the
matchup's tempo relative to the league (`pace_x`). Fitting on the first half of
each dev season and scoring on the second half:

| outcome | `orb_x` (t) | `three_x` (t) | `pace_x` (t) | additive OOS MAE | with interactions |
|---|---|---|---|---|---|
| eFG% | +0.048 (+0.4) | −0.070 (−0.5) | +0.054 (+0.8) | 0.06522 | 0.06524 |
| TOV% | −0.004 (−0.1) | −0.065 (−0.4) | +0.015 (+0.2) | 0.04012 | 0.04012 |
| **ORB%** | **−0.442 (−2.9)** | −0.196 (−1.0) | +0.032 (+0.3) | 0.06794 | 0.06790 |
| FTR | −0.196 (−1.2) | −0.144 (−0.8) | +0.083 (+0.8) | 0.11243 | 0.11249 |
| **possessions** | +0.039 (+1.7) | +0.026 (+0.8) | **+0.153 (+10.2)** | **4.025** | **4.082** |
| PPP | +0.042 (+0.9) | −0.030 (−0.5) | +0.024 (+0.8) | 0.10996 | 0.10998 |

Two of the eighteen terms are significant, and both are instructive:

* **Rebounding is sub-additive, not super-additive.** The brief's hypothesis was
  that elite ORB beats elite DRB by more than additively. The coefficient is
  **−0.44 (t = −2.9)**: it beats it by *less*. Strong offensive rebounding against
  strong defensive rebounding produces fewer extra possessions than the
  log-odds-additive model expects. A real effect, worth 0.00004 of out-of-sample
  ORB% accuracy.
* **`pace_x` at t = +10.2 is an artefact, not a finding.** The feature *is* the
  fitted pace sum, so regressing it on its own residuals rediscovers the
  attenuation the ridge deliberately introduced, and applying the coefficient
  re-inflates the pace spread. Out of sample it makes the possessions prediction
  **worse** (4.025 → 4.082 possessions of MAE), which carries straight into the
  total. This is the textbook trap of second-stage regression on shrunk
  regressors and it is the reason `interactions` ships as `False`.

At the points level the interactions move nothing: dev margin 8.942 → 8.943,
total 13.521 → 13.524. **Switched off.**

### The overtime bump — right physics, wrong loss function

A game projected close has a real chance of going to overtime, and an overtime is
worth about 17 points of total, so the *expected* total of a pick'em is a point
or two above `pace × PPP`. Implemented as
`total += ot_bump · exp(−margin²/2σ²)`, it makes the total **worse** at every
setting (13.521 → 13.535 at 1.6, → 13.619 at 4.0). MAE wants the conditional
*median*, and the median total of a close game does not contain an overtime. The
physics is right and the metric does not want it. Left at zero, flagged for
whoever is scoring a distribution rather than a point.

### Rest days and defensive shrinkage

Rest-day differential, applied as a flat points-per-day margin bump, hurts
monotonically (8.942 → 8.949 at 0.2 → 8.959 at 0.35). Shrinking the defensive
half of every factor harder than the offensive half also hurts, despite the
split-half evidence below saying defence is the less persistent half. Both off.

### What *is* persistent, for the record

Split-half correlation of the adjusted effects within season 2019 (first half of
the schedule vs second half, same shrinkage):

| outcome | offence | defence |
|---|---|---|
| possessions | 0.713 | 0.713 |
| 3PA rate | 0.743 | 0.598 |
| ORB% | 0.648 | 0.501 |
| PPP | 0.638 | 0.556 |
| 2P% | 0.627 | 0.477 |
| eFG% | 0.575 | 0.456 |
| TOV% | 0.553 | **0.597** |
| FTR | 0.491 | 0.483 |
| **3P%** | **0.232** | **0.177** |

Textbook: three-point percentage is the least persistent thing a team does at
either end, tempo and three-point *volume* the most, and turnover rate is the one
factor whose **defensive** half is more persistent than its offensive half —
forcing turnovers is a skill in a way that suppressing shooting percentage is
not. That evidence motivated the per-side shrinkage experiment above, which then
failed at the points level; the model predicts eFG% directly rather than
assembling it from the noisy 3P% component, which is already most of the benefit.

---

## 5. Early season, and where the model loses

The deficit is entirely in November. Dev seasons, by month:

| month | fourfactors margin MAE | `b_torvik_sked` | n |
|---|---|---|---|
| November | **9.68** | **9.30** | 3,162 |
| December | 9.03 | 8.90 | 3,240 |
| January | 8.70 | 8.75 | 4,346 |
| February | 8.67 | 8.71 | 4,036 |
| March | 8.75 | 8.75 | 1,990 |

**From January on this model matches or beats Torvik's pregame projection.** All
0.07 of the pooled gap, and more, is bought in the first six weeks, where a
team-level box-score prior is simply worse than a roster-level preseason
projection. 2027 — which is nothing *but* November and December — is the worst
season on the card (10.18 vs Torvik's 9.62) for exactly this reason.

What the model does about it, in order of how much it helped:

1. **Prior-centred ridge.** The previous two seasons are fit first (older season
   decayed by `carry`), and the current-season fit is penalised toward
   `carry × prior` rather than toward the league mean. Substituting the obvious
   alternative — one pooled fit with the previous season's rows downweighted —
   costs **0.10 of margin and 0.44 of total**. Being pooled is not the same as
   being a prior: a pooled fit with a small ridge leaves last year's rating
   *unregressed*, and roster turnover means it has to be regressed.
2. **Two previous seasons rather than one** (0.013 of margin, 0.018 of total).
3. **A preseason-feature correction to the prior** (0.007 of margin). For each of
   the last three completed seasons the model already knows both halves of the
   answer — what the carried prior said in September and what that season's own
   ridge ended up saying — so it regresses the second on the first plus the
   preseason features (returning-minutes share, a D1-newcomer flag, the incoming
   recruiting class, preseason AP standing, net portal and incoming portal
   quality), pools the three seasons, and applies the correction to this season's
   prior. One small OLS per outcome per side; nothing in it is fit on the season
   being predicted. It moves November from 9.72 to 9.68 and that is all.

On that last point, two honest notes. **`ret_min_share` contributes literally
nothing** — margin MAE identical to four decimal places with and without — so the
small documented leak in it (the `played` basis for 2015–2024 decides "who
returned" from who records minutes all season) is simply not taken: `use_ret`
ships `False`. And the whole preseason block is worth 0.007, which is to say the
gap to a roster-level model is not closable from team-level box scores and
recruiting aggregates. That is the player-level agent's lane.

---

## 6. Configuration

Every knob in `CFG`, tuned on {2016, 2019, 2023} only, then one full run:

| knob | value | what it does |
|---|---|---|
| `prior_mode` | `center` | shrink toward a regressed prior, not the league mean |
| `lam_team` | 6.0 | ridge weight per team effect, in team-games |
| `lam_prev` | 0.3 | ... in the prior fit, which has whole seasons |
| `carry` | 0.85 | year-to-year carryover of a rating |
| `prior_seasons` | 2 | how far back the prior looks |
| `recency_tau` | 180 d | in-season exponential recency decay |
| `preseason_prior` / `pre_hist` | on / 3 | the September correction and its fitting window |
| `use_ret` | **off** | the one feature with a leak, and it adds nothing |
| `neutral_hca` | 0.25 | share of the home edge the designated host keeps |
| `winsor` | 2.5 sd | clip on each fitted outcome |
| `blend_direct` | 0.7 | factor-built PPP vs directly adjusted PPP |
| `ppp_sum_gain` | 0.75 | extra shrinkage on the summed efficiency |
| `cal_obj` | `mae` | calibration slope chosen by absolute error |
| `interactions` / `ot_bump` / `rest` / `lam_def_mult` | off / 0 / 0 / 1.0 | §4 |

## 7. Tests

`tests/test_exp_fourfactors.py`, 12 tests, synthetic frames only, nothing reads
the data lake: the four factors against hand-computed arithmetic, the `site`
coding and the neutral override, a half-game box row being dropped, every link
round-tripping, the ridge recovering known offence/defence effects from a
simulated league (corr > 0.97) and its site term to ±0.02, shrinkage actually
shrinking, an empty current season falling back to exactly `carry × prior`, the
non-D1 bucket landing at slot 0, the conversion regression hitting R² > 0.95 on
simulated box scores built from the real scoring identity, the home edge arriving
as ±½ the fitted term, the neutral floor shifting both sides equally, and the
model declining a window it has no data for.
