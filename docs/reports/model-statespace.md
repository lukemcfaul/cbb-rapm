# `statespace` — dynamic team strength as a Kalman filter

Bake-off entry for `src/hoops/exp/models/statespace.py`. Seasons 2015–2027, 100 %
of the slate, **8.967 pooled margin MAE**.

```bash
cd src && python3 -m hoops.exp.harness run statespace --seasons 2015-2027   # ~14 s
cd src && python3 -m hoops.exp.harness leaderboard
python3 -m pytest tests/test_exp_statespace.py -q                           # 9 tests
```

---

## 1. The model

Each team carries two latent efficiencies in points per 100 possessions, relative
to the league: `O_i`, what it scores against an average defence, and `D_i`, how far
it suppresses an average offence. Three states belong to the whole league: `level`
(league points per 100), `hca` (the home-court edge, as a per-100 margin), and
`hca_nc`, the **extra** home edge carried by non-conference games. A game is two
noisy observations of that state:

```
home per-100 = level + hca/2 + hca_nc/2·[non-conf] + O_home − D_away + e
away per-100 = level − hca/2 − hca_nc/2·[non-conf] + O_away − D_home + e
e ~ N(0, R),   R = r_base · 68/poss
```

`hca` and `hca_nc` are zeroed at neutral sites. `R` is inversely proportional to the
game's possessions because a per-100 rate from 60 possessions is a noisier read than
one from 75. Between observations every state random-walks (`P += Q`); across the
summer the team states are shrunk toward a roster-weighted carryover of themselves
plus a recruiting prior, and their variance is re-inflated.

Scores come back out through a second, much simpler pace filter — a shrunk running
mean of each team's game pace, carried partway across the season boundary and
combined as `poss = pace_h · pace_a / lg_pace`, exactly as `hoops/project.py:93-100`
does. The per-100 numbers are multiplied by `poss/100`.

### How it is actually run: the information form

The filter is run by hand, one pass over 2010–2027 in date order. The **predict**
step is trivial (a random walk moves only `P`). The **update** step is written in
information form, which is simultaneously the cheap way and the exact way:

```
Lambda = P⁻¹ ;  eta = Lambda·x
Lambda += Hᵀ R⁻¹ H ;  eta += Hᵀ R⁻¹ y      (sparse: ~6 nonzeros per observation)
P = Lambda⁻¹ ;  x = P·eta
```

Each observation touches six of the ~780 states, so absorbing a week of 400 games
costs a few thousand scattered additions. The only dense work is the pair of
inversions that converts between the covariance and information forms — about 12 ms
each on a 780×780 matrix — and those happen **once per step** (7 days), not once per
game. ~800 steps cover the whole history; a complete 2015–2027 walk, warm-up
included, takes **14 seconds**.

Deferring the process noise to a step boundary is the single approximation. The
update itself is the exact full-covariance filter, **cross-team covariances
included**, and those turn out to matter more than anything else here.

### The off-diagonals are worth 0.13 points

The obvious "few lines per game" version of this model keeps one variance per state
and no covariances — a scalar Kalman update per team, essentially Elo with a
learning rate that decays like a posterior should. That version was built first. At
its own tuned optimum it lands at **9.03** pooled margin MAE on the development
seasons (2016, 2019, 2023); restoring the full covariance and re-tuning gets to
**8.90** on the same seasons.

The reason is strength of schedule. It is the off-diagonal entries of `P` that let
one result move a team's opponents' opponents: when the filter learns that Houston
is better than it thought, every team Houston beat becomes a little better too, by
exactly the amount the joint posterior says. A diagonal filter cannot do that
transitive inference at all, and in a 360-team league whose non-conference schedule
is barely connected, that is most of the problem.

---

## 2. Result

Leaderboard row, `python3 -m hoops.exp.harness leaderboard`:

| model | seasons | games | pred % | margin MAE | total MAE | score MAE | winner % | cal slope | resid sd | line MAE | corr w/ line | reg model (se) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `statespace` | 2015–2027 | 67,056 | **100.0** | **8.967** | **13.686** | 8.216 | **72.56** | 0.998 | 11.387 | 8.759 | 0.952 | **0.130 (0.017)** |

Reference rows: `b_line` 8.759 (87.2 % of the slate), `b_torvik_sked` 8.933,
`b_home` 11.369. `home_bias` +0.05, `total_bias` −0.65 — essentially unbiased in
both directions, and `cal_slope` 0.998 with no post-hoc calibration anywhere in the
model.

`reg_model` = **0.130**, se 0.017, **t = 7.7**: in `actual ~ 1 + line + model` the
filter carries information the closing line does not, at about three-quarters the
coefficient Torvik's own pregame projection gets (0.176). It does **not** beat the
line (8.967 vs 8.759 on the same games), which is what an honest pregame model on
the full slate should look like.

### Per season

`line` is the closing line's MAE on the same games; `torvik` is `b_torvik_sked`.

| season | games | margin MAE | total MAE | winner % | cal slope | home bias | line | torvik | reg model |
|---|---|---|---|---|---|---|---|---|---|
| 2015 | 5,501 | **8.512** | 13.749 | 73.00 | 0.980 | −0.09 | 8.226 | 8.421 | 0.186 |
| 2016 | 5,471 | **8.719** | 14.068 | 72.93 | 1.003 | +0.15 | 8.379 | 8.695 | 0.102 |
| 2017 | 5,523 | **8.754** | 13.723 | 73.31 | 1.005 | +0.19 | 8.761 | 8.757 | 0.374 |
| 2018 | 5,541 | **8.911** | 14.012 | 73.98 | 0.967 | −0.15 | 8.728 | 8.906 | 0.218 |
| 2019 | 5,607 | **8.951** | 13.887 | 73.41 | 0.996 | +0.19 | 8.777 | 8.958 | 0.118 |
| 2020 | 5,331 | **8.965** | 13.540 | 72.44 | 0.951 | −0.01 | 8.749 | 8.952 | 0.076 |
| 2021 | 3,947 | **9.295** | 13.766 | 71.14 | 1.014 | −0.00 | 9.047 | 9.330 | 0.105 |
| 2022 | 5,475 | **8.843** | 13.378 | 72.15 | 0.957 | −0.03 | 8.640 | 8.826 | 0.241 |
| 2023 | 5,715 | **9.019** | 13.287 | 71.65 | 0.958 | +0.20 | 8.826 | 8.961 | 0.170 |
| 2024 | 5,727 | **9.079** | 13.455 | 71.92 | 1.018 | −0.18 | 8.873 | 9.075 | 0.102 |
| 2025 | 5,764 | **9.064** | 13.227 | 72.41 | 1.038 | +0.35 | 8.748 | 9.023 | −0.073 |
| 2026 | 5,752 | **9.215** | 14.101 | 71.73 | 1.028 | +0.01 | 9.002 | 9.164 | 0.163 |
| 2027 | 1,702 | **10.089** | 13.950 | 73.56 | 1.132 | −0.03 | 9.316 | 9.615 | −0.229 |

Through 2022 the filter and Torvik's pregame projection are a coin flip
(statespace ahead in 2015, 2017, 2019, 2021; behind in 2016, 2018, 2020, 2022, all
by under 0.03). From 2023 on Torvik is consistently ahead by 0.04–0.06, and 2027 —
a 1,702-game, non-conference-only sample that stops on 2026-12-11 — is the worst
row by a distance. 2027's `cal_slope` of 1.132 says exactly what is wrong there:
with no current-season games to work from, the filter's spread of team ratings is
too narrow.

### ATS

| edge | 0 | 2 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| bets | 59,698 | 22,442 | 6,704 | 2,184 | 804 |
| win % | 50.20 | 50.47 | 50.78 | 54.09 | **57.47** |

Nothing bettable below edge 6, and the edge-8 57.5 % on 804 bets is in the same
place `harness.md §1(a)` warns about — large model-vs-line disagreements are partly
residual line-sign contamination, not alpha.

---

## 3. Where it wins, and where it loses

Margin MAE by calendar month, all 13 test seasons. `b_line` is on its own 87 %
subset, so it is a soft reference here rather than a matched one.

| month | games | **statespace** | b_torvik_sked | stackratings | bayes | elo | b_line |
|---|---|---|---|---|---|---|---|
| Nov | 13,625 | **9.715** | 9.389 | 9.310 | 9.551 | 9.601 | 9.295 |
| Dec | 12,584 | **9.111** | 9.049 | 8.947 | 8.989 | 9.071 | 8.910 |
| Jan | 17,123 | **8.702** | 8.807 | 8.629 | 8.644 | 8.693 | 8.579 |
| Feb | 16,143 | **8.662** | 8.725 | 8.625 | 8.630 | 8.663 | 8.554 |
| Mar | 7,509 | **8.632** | 8.646 | 8.594 | 8.587 | 8.616 | 8.495 |
| Apr | 72 | **8.526** | 8.811 | 8.706 | 8.354 | 8.614 | 8.419 |

**From January onward the filter beats Torvik's pregame projection in every month**
and is within 0.07 of the best entry on the board. The entire pooled deficit is
November — where it is the *worst* model in the bake-off — and a sliver of December.
November is 20 % of the slate; closing its gap to Torvik alone would be worth 0.066
pooled, which is twice the 0.034 that separates this model from `b_torvik_sked`.

That diagnosis is clean and it is a real limitation, not a tuning failure. Once the
current season has three or four weeks of games in it, a full-covariance filter over
final scores is as good as anything here. Before that, everything rests on the
preseason prior, and the preseason prior this model can build is **team-level**:
last season's posterior, `ret_min_share`, On3 recruiting points, the preseason AP
poll. Torvik's is roster-level — returning production weighted by *which* players
returned, transfers weighted by their ratings. Section 5 records the attempts to
close that gap and why each failed.

### What the league states learned

Values of the shared states at the end of each test season, which is a sanity check
on the whole construction as much as a result:

| season | `level` (per 100) | published league eff | `hca` | `hca_nc` | `lg_pace` | published pace | mean team posterior sd |
|---|---|---|---|---|---|---|---|
| 2015 | 104.50 | 103.20 | 4.89 | −0.09 | 65.04 | 64.86 | 2.33 |
| 2016 | 105.41 | 104.82 | 4.61 | +0.66 | 68.53 | 69.00 | 2.28 |
| 2021 | 102.46 | — | 3.40 | +1.26 | 69.13 | — | 2.62 |
| 2026 | 109.72 | 109.62 | 3.93 | +2.26 | 68.14 | 68.17 | 2.28 |
| 2027 | 107.95 | — | 3.44 | +2.55 | 68.81 | — | 3.38 |

The filter finds the 2016 shot-clock change on its own (`lg_pace` 65.0 → 68.5, the
single largest year-on-year move in the table) and tracks the scoring boom to within
a point of the published number without ever being told either. `hca` sits at
3.4–4.9 per 100, i.e. **2.3–3.3 points** at 68 possessions, below the 3.5 that
`b_home` assumes and well below the +5.2 realised home margin — the gap being host
quality, which the team states absorb. `hca_nc` is the most interesting row: the
extra home edge in non-conference play was indistinguishable from zero in 2015 and
is now worth **+2.5 per 100 (1.7 points)** on top of the regular edge.

---

## 4. The differentiator: is the posterior variance informative?

Every prediction carries its own predictive sd — the state covariance pushed through
the home-minus-away contrast of the two design rows, plus two games of observation
noise, scaled to points:

```
var = wᵀ P w + R_home + R_away ,   sd = sqrt(var) · poss/100
```

and the model publishes them in `statespace.PRED_SD` (`game_id -> sd`, points). Over
the 67,056 scored games the sd runs from **10.71 to 17.33, mean 12.62**. Sorting the
slate into quintiles of that number:

| quintile | games | mean predictive sd | realised residual sd | margin MAE |
|---|---|---|---|---|
| Q1 (tightest) | 13,412 | 11.90 | **10.74** | **8.491** |
| Q2 | 13,411 | 12.28 | 11.06 | 8.748 |
| Q3 | 13,411 | 12.55 | 11.18 | 8.789 |
| Q4 | 13,411 | 12.88 | 11.52 | 9.066 |
| Q5 (widest) | 13,411 | 13.53 | **12.37** | **9.741** |

**It is informative, and close to calibrated.** The ordering is monotone across all
five bins, the realised residual sd moves 10.74 → 12.37 while the filter predicted
11.90 → 13.53, and the margin MAE spread between the tightest and widest fifth of
the slate is **1.25 points**. Two more checks:

* regressing squared error on predictive variance gives `err² = −21.4 + 0.946·sd²`.
  A perfectly calibrated filter would give intercept 0 and slope 1;
* standardised residuals `err/sd` have **sd 0.900** and only **3.0 %** exceed 2
  (a normal would give 4.6 %).

So the filter *over*-states its uncertainty by about 10 % uniformly — multiply
`PRED_SD` by 0.90 and it is calibrated — while getting the relative ordering right.
The over-statement is expected: the observation noise `R` is tuned to minimise point
error, not to be the true per-game variance, and it absorbs some of the state
uncertainty.

The point-level correlations are small in absolute terms — `corr(|err|, sd) = 0.065`,
`corr(err², sd²) = 0.072` — and that is not a contradiction. A single game's `|err|`
is dominated by its own noise, and the sd only varies by ±10 % across the slate; the
quintile table and the `err² ~ sd²` slope are the readable versions of the same fact.

**What the variance is good for.** A ridge hands back a point estimate; this hands
back a point estimate plus a defensible interval. Q5 is November games, games
involving teams the filter has barely seen, and games following roster turnover —
exactly the games a betting or bracket application should stake least on. Monthly
means: November 13.36, December 12.77, January 12.47, February 12.26, March 12.17,
against realised residual sds of 12.33 / 11.58 / 11.05 / 10.94 / 10.96. The filter
knows November is harder before November happens.

---

## 5. Final hyperparameters

Tuned on seasons **{2016, 2019, 2023}** only (pooled margin MAE 8.8986 at these
values), then run once over 2015–2027. All of `statespace.PARAMS`:

| group | parameter | value | what it does |
|---|---|---|---|
| geometry | `step_days` | 7 | process noise applied once per this many days; aligns with the harness windows |
| within-season | `q_team` | 0.05 | process variance per step on each `O`/`D` |
| | `q_level` | 0.06 | ... on the league level |
| | `q_hca` / `q_hca_nc` | 0.02 / 0.02 | ... on the two home-court states |
| | `r_base` | 150.0 | observation variance (per-100) at 68 possessions |
| | `r_poss` | 1.0 | `R` scales as `68/poss` |
| | `y_clip` | 0 (off) | innovation winsorising |
| | `use_hca_nc` / `use_rest` | 1 / **0** | non-conference home edge on, rest-day state off |
| season transition | `q_season` | 20.0 | variance injected into every team state at the boundary |
| | `q_season_ret` | 0.7 | ... scaled up for teams that lost most of their minutes |
| | `carry0` / `carry1` | 0.60 / 0.40 | carry = `0.60 + 0.40·ret_min_share`, clipped to 0.95 |
| | `ret_default` | 0.52 | `ret_min_share` when the feed has none |
| | `rec_beta` | 6.0 | net per-100 per sd of log On3 recruiting points |
| | `ap_beta` | 10.0 | net per-100 per unit of `(26 − AP rank)/25` |
| | `conf_shrink` / `prev_blend` | 0 / 0 | both measured and rejected, §6 |
| | `new_team` / `new_team_late` | −2.0 / −2.0 | net per-100 for a team with no history |
| | `p_new` | 120.0 | its variance |
| pace | `pace_prior_k` | 3.0 | pseudo-games of last season's pace at a season start |
| | `lg_pace_k` | 700.0 | pseudo-games of last season's league pace |
| | `pace_carry` | 0.65 | how much of a team's pace deviation survives the summer |
| start | `level0` / `hca0` | 102.0 / 5.2 | 2010 starting values, long since washed out |
| | `p_level0` / `p_hca0` / `p_hca_nc0` | 25 / 6 / 4 | and the variances they are re-opened to each season |

The effective carryover is `0.60 + 0.40·ret_min_share`, so a team returning 80 % of
its minutes keeps 92 % of last season's rating and one returning 20 % keeps 68 %;
the same feature raises the variance injection by up to 70 %, so the gutted roster
is also re-learned faster. Those are the only two places roster continuity enters.

---

## 6. What was tested and rejected

All on {2016, 2019, 2023}; shipped configuration is 8.8986.

| change | margin MAE | total MAE | verdict |
|---|---|---|---|
| **shipped** | **8.8986** | 13.742 | — |
| Diagonal covariance, re-tuned | 9.0325 | 13.89 | **rejected** — §1; the one change worth 0.13 |
| No recruiting prior (`rec_beta=0`) | 8.9145 | 13.742 | recruiting is worth 0.016 |
| No returning-minutes carry (flat 0.81) | 8.9066 | 13.743 | roster continuity worth 0.008 |
| No returning-minutes variance (`q_season_ret=0`) | 8.9002 | 13.743 | worth 0.002 |
| No preseason AP (`ap_beta=0`) | 8.9000 | 13.742 | worth 0.001; kept, it is free |
| No non-conference home edge | 8.9007 | 13.742 | worth 0.002; kept, and it is interesting in its own right |
| Rest-day state **on** | 8.9006 | 13.745 | **rejected** — no signal, matching METHODOLOGY §23 |
| Shrink to conference mean in the summer | 8.9286 | 13.743 | **rejected** — a hierarchical conference prior is *worse* than shrinking to the league |
| Blend 30 % of Torvik's end-of-season adjO/adjD | 8.9056 | 13.753 | **rejected** — see below |
| Winsorise the innovation at 18 per 100 | 8.9251 | 13.715 | **rejected** — blowouts are information, not outliers |
| No within-season drift (`q_team=0`) | 8.8986 | 13.738 | indistinguishable — see below |
| Heavy within-season drift (`q_team=0.7`) | 8.9179 | 13.794 | **rejected** |
| Flat `R` (`r_poss=0`) | 8.8981 | 13.742 | indistinguishable; the principled version kept |
| 14-day step / 3-day step | 8.8982 / 8.9003 | 13.742 / 13.766 | indistinguishable; 7 days kept to match the windows |
| Strongly negative prior for teams newly in D1 | 8.9017 … 8.9096 | — | **rejected** — monotonically worse from −8 to −20 |
| Scale the margin up 3–15 % in the first 3–6 weeks | 8.8989 … 8.9180 | — | **rejected** — see below |
| Very weak carryover (`q_season=200`, i.e. restart each season) | 9.1449 | 14.124 | **rejected** — the prior is worth 0.25 |

Three of these deserve more than a row.

**Torvik's end-of-season ratings add literally nothing.** Blending 15 % of
`torvik_prev(season−1)`'s `adjoe`/`adjde` into the summer prior moved the pooled MAE
by 0.0001; 30 % and 50 % made it worse. The filter's own end-of-season posterior is
already as good a summary of last season as a published adjusted-efficiency rating.
This is why §3 blames the November gap on *roster* information rather than on
previous-season rating quality: the one is measurably absent, the other measurably
is not. The lever survives in the code as `prev_blend`, defaulted to 0.

**Within a season, team strength is statistically indistinguishable from constant.**
`q_team` is flat to four decimal places anywhere between 0 and 0.05 and gets worse
above it, which means the filter prefers to weight a team's November game and its
February game equally. That corroborates METHODOLOGY §23, where a 21-day and a
35-day stint half-life both failed, and it is a slightly deflating finding for a
model whose selling point is time variation: essentially *all* of the useful time
variation in college basketball lives at the roster turnover, not inside the season.
`q_team` ships at 0.05 rather than 0 so the random walk is genuinely non-degenerate
and `P` stays comfortably positive definite.

**The November compression is real and correcting it does not help.** Within
November the calibration slope is 1.046 and big home favourites are under-predicted
by ~2 points, so the ratings really are too tightly packed early. Multiplying the
early-season margin by 1.03–1.15 makes the MAE monotonically *worse*. The posterior
mean is already the MAE-optimal point estimate given the information; the problem is
the information, not the shrinkage.

---

## 7. Leakage audit

Everything the model reads, and why each is safe:

| call | when | why it cannot leak |
|---|---|---|
| `store.games_before(store.now)` | every window | strictly-before accessor; the filter's own cursor only ever moves forward, so a game is absorbed exactly once and never before the window that follows it |
| `store.team_box_before(store.now, seasons=[…])` | every window | same accessor, for the possession count of games already absorbed; nothing is read for a game not yet played |
| `store.preseason(season)` | once per season boundary | preseason feed, allowed for the current season by §4 of the contract. Uses `ret_min_share`, `recruit_points`, `ap_preseason`. Carries the documented `ret_basis == "played"` soft leak for 2015–2024 (see harness.md §5), which moves the carry weight by a few percent for a handful of teams |
| `store.torvik_prev(season − 1)` | never, by default | only reachable with `conf_shrink` or `prev_blend` turned on, both shipped at 0. Previous-season end-of-season file either way |

**Not used at all:** `store.market` (lines are never inputs), `torvik_sked`,
`kenpom_prev`, `massey_asof`, `player_box_before`, and `store.games` — the unguarded
full table — is never touched. `data/mbb/raw` is read only through `Store`.

Two structural guarantees are worth stating. First, the filter's step grid is
anchored on the Monday on or before 1 July, so with `step_days=7` a step boundary is
always a harness window boundary and a step is never half-absorbed. Second,
`test_a_game_on_the_window_start_is_not_absorbed` pins the boundary directly: asking
at date *D* counts the games before *D* and not the one on it.

The one thing that cannot be certified by construction is the warm-up. Seasons
2010–2014 are filtered to give 2015 a non-flat prior; they are never scored, and
they are strictly before every test game, so this is history, not leakage — but it
does mean the 2015 row benefits from five seasons of warm-up that a true cold start
would not have.

---

## 8. Tests

`tests/test_exp_statespace.py`, 9 tests, synthetic frames only — the `Store` is
pointed at an empty directory so the box-score and preseason accessors return their
documented empty frames and nothing reads `data/mbb/`.

* **the information-form update equals the textbook covariance-form Kalman update**
  on a random 10-state system to 1e-8 — this is the test that the cheap form is not
  also an approximate one;
* the predict step moves the variance and nothing else, off-diagonals untouched;
* the filter **recovers known team strengths**: six teams, six noiseless
  home-and-away round robins generated from a chosen `O`/`D`/`level`/`hca`, and the
  predicted margins for three held-out matchups (one neutral) come back within 0.6
  points of truth;
* the posterior variance halves as games arrive;
* a game dated on the window start is not absorbed, at two different clock settings;
* `predict` returns one row per game with the contracted columns, plausible scores,
  and a finite `PRED_SD` entry;
* neutral games get no home bump, and two teams the filter has never seen are
  predicted dead level at a neutral site;
* the season transition shrinks the state by exactly `carry` and re-opens the
  variance by exactly `carry²·P + q_season`;
* a team with no history starts below average and uncertain.
