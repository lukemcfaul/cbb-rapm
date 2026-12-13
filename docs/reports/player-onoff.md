# Player on-off — what a team's margin does when he sits

**This report contains a foresight-mode model.** `onoff_fore` calls
`Foresight.dressed(game_id)`, which reads the box score of the game being
predicted, and is therefore **not out of sample** in the usual sense
(`docs/reports/foresight-infra.md` §1). Its leaderboard row is comparable only
with other foresight rows, never with `b_line` or `b_torvik_sked`. Its leak-free
twin `onoff_blind` is the honest half, and **the gap between the two is this
lane's deliverable.**

Built 2026-12-12 on the game spine of `harness.md` §1 and the availability
tables of `foresight-infra.md`. Code: `src/hoops/exp/players_onoff.py` (engine +
`OnOff` predictor), `src/hoops/exp/players_onoff_eval.py` (every number below),
`src/hoops/exp/models/onoff_blind.py`, `src/hoops/exp/models/onoff_fore.py`.
Tests: `tests/test_exp_onoff.py` (27, synthetic frames only).

```bash
cd src
python3 -m hoops.exp.players_onoff all        # base → panel → events → fit → ratings → eval
python3 -m hoops.exp.harness run onoff_blind  # 13 seasons, ~70 s
python3 -m hoops.exp.harness run onoff_fore   # 13 seasons, ~150 s
python3 -m pytest tests/test_exp_onoff.py -q
```

---

## 0. The answer, up front

Three numbers and one verdict.

**The foresight delta.** Identical model, identical baseline, identical ratings;
the only difference is whether it knows who dressed.

| | pooled 2015–2027 (67,056) | live era 2024–2027 (18,945) | games with an absence (30,060) | top-3 absence (7,672) |
|---|---|---|---|---|
| `onoff_blind` margin MAE | 9.0070 | 9.2399 | 8.9177 | 8.9625 |
| `onoff_fore` margin MAE | **8.9888** | **9.2245** | **8.8785** | **8.8585** |
| **foresight delta** | **+0.0182** | **+0.0154** | **+0.0392** | **+0.1040** |
| `reg_model` vs the close, blind | 0.1074 (t 6.89) | 0.0172 (t 0.63) | 0.1166 (t 4.69) | 0.1730 (t 3.70) |
| `reg_model` vs the close, foresight | **0.1374** (t 8.82) | 0.0331 (t 1.21) | **0.1971** (t 8.04) | **0.3334** (t 7.37) |

Perfect availability information is worth **+0.018 of pooled margin MAE and
+0.104 on the games where a top-3 minute-eater is actually out**, and it roughly
**doubles** what the model adds on top of the closing line on those games
(`reg_model` 0.173 → 0.333).

Measured the way the brief sets the bar — against the **closing line** on
affected games, the correction rescaled to the market in-sample exactly as
`foresight-infra.md` §4.4 does — this lane lands at **+0.0275 on the 6,671 lined
top-3-absence games** against the infra's scalar ceiling of **+0.034**, and
**+0.0356 on rank-1 absences**. So: the bar is matched, not cleared. Against a
team model instead of the market the same correction is worth **+0.107** on top-3
games and **+0.165** on rank-1 games (§4.5). As the infra predicted, this
channel pays in calibration and ATS, not in leaderboard MAE.

**Does pooled with/without identify *which* players matter, beyond minute
share? No.** Out of sample, the player-specific increment over a role-based
prior carries a coefficient of **0.51 ± 0.31 (t = 1.66)**, agrees with the sign
of the residual **50.4 %** of the time, and makes affected-game MAE **0.001
worse**. The rating correlates **0.95** with minute share (R² = 0.90). The one
piece of evidence that looked positive — a between-player variance component
τ² = 1.41 ± 0.61 that beats a role-permutation null at p < 0.017 — **dies on the
right null**: shuffling player identity *within team-season* produces a *larger*
τ² (2.22, p = 0.97). What looks like "this player matters" is the same team, the
same three weeks, one stale baseline. §4.

**What does work is the role prior**, which is the honest middle of the brief's
three suggestions: `impact = c + k·share + k₃·share·1{top 3} + kₚ·min(streak, 3)`
beats the scalar `k × min_share` rule by a coefficient of **0.97 ± 0.08
(t = 12.5)** and **+0.027 of MAE** on affected games (+0.043 on top-3 games).
Minute share is most of the signal, but it is not *linear through the origin* in
minute share, and a publicly-known absence costs ~0.4 points a game more than a
fresh one.

**ATS.** Flat-fading a top-3 absence went **52.90 % on 6,323 decided bets**
(z = +0.83, clustered 95 % CI [51.71, 54.15]) against the 52.381 % break-even —
the infra's 53.49 % rule, restricted to the 2015–2027 test seasons, where it
does *not* clear break-even with support. Sorting those bets by **estimated
impact** sharpens it to **54.37 % on 3,156 bets (z = +2.24, CI [52.57, 56.10],
+3.75 % ROI)** for the top half against 51.44 % for the bottom — the single most
useful thing the rating produces. But that sort is the dose-response of
minute share, not player identification: the high half's absences average 0.200
of team minutes against 0.156 (§5).

---

## 1. The frame

### 1.1 The blind baseline, stated plainly

Both twins ride **`TeamRidge`**, a cheap as-of team rating built in this module,
because the headline is the foresight delta and the delta needs a baseline that
is (a) the same on both sides and (b) self-consistent with the residuals the
ratings were fitted on.

> `margin ~ r[home] − r[away] + hca·host`, `total ~ t[home] + t[away] + c`, both
> ridge-penalised (λ = 0.5), fitted on the three most recent seasons of completed
> games strictly before the window start, each game weighted
> `0.5 ** (days_before / 130)`.

That is it — no box scores, no players, no market, no priors. Walk-forward over
2015–2027 it runs **9.0094 margin MAE**, between `b_torvik_sked` (8.933) and
`b_home` (11.369), with `reg_model` = 0.0975 (t 6.2) against the closing line.
The λ and half-life were picked on seasons 2016–2018 from a 24-cell grid and
then left alone; the rest of the pipeline never re-tunes them.

Two things to keep in mind when reading every number below:

* **it is a weak baseline on purpose.** A stale baseline flatters an absence
  correction, because part of what the correction fixes is the baseline's own
  slowness to notice a missing player. The 130-day half-life is short enough
  that the rating does re-learn a shorthanded team within a few weeks, which is
  why the ratings are *also* reported against the closing line (§4.5) — the one
  baseline nobody can accuse of being stale.
* **the live-era row is nearly dead.** `base_only`'s `reg_model` in 2024–2027 is
  0.0014 (t = 0.05): against a modern single-book close, this baseline adds
  nothing at all. That is `edges.md` §6's finding showing up again, and it caps
  how much any availability correction can show in the live era.

### 1.2 The absence definition — looser than the shipped catalog, deliberately

`absences.parquet` gives a player **2.46 absence events in his whole career**
(21,854 rows over 8,895 players). At a residual sd of 11 points, the standard
error of a two-event with/without mean is ±7.8 points. There is nothing there to
shrink *from*. So this lane re-derives the rotation panel with a looser bar:

| | shipped `absences.parquet` | this lane's `onoff_panel.parquet` |
|---|---|---|
| trailing window | 8 team games | **10** |
| minute-share floor | 0.10 (~20 mpg) | **0.06 (~12 mpg)** |
| appearances required | 3 | **2** |
| absence rows | 21,854 | **58,421** |
| after the spine / last-game filters | — | **53,242 events, 38,928 games, 14,669 players** |
| events per player | 2.46 | **3.63** (median 3, max 28) |

Non-spine games (vs non-D1) get panel rows but no events — they have no margin
residual — because a team's trailing rotation runs through its guarantee games
and the blind model reads "has he been missing games" off them.

One filter deserves naming: **each team's final game of the season is dropped**
from the fitting events. `foresight-infra.md` §4.2 measures that cut
(`season_over`) at −4.9 points, almost all of it postseason games a team lost
badly while shorthanded, which is reverse causation — you play a last game
*because* you lost it. The filter is implemented as "the team has a later game
in the panel", so it only ever removes rows and never becomes a feature.

### 1.3 The two twins

| | `onoff_blind` | `onoff_fore` |
|---|---|---|
| `MODEL_FORESIGHT` | False | **True** |
| who is out | **forecast**: expected-rotation players who had already been missing games when the window opened, each entered at his empirical probability of missing again | **observed**: expected-rotation players not in `dressed(game_id)` |
| source | `onoff_blind_out.parquet` (built from completed games strictly before each Monday) + `recurrence_rates` (fitted on strictly earlier seasons) | `Foresight.dressed` |
| games adjusted | 28,909 of 67,056 (43.1 %), mean \|adj\| 0.65 pts | 31,223 (46.6 %), mean \|adj\| 0.89 pts |

The blind twin is therefore **not** a no-availability model: it knows the public
half of the story (a player who missed the last three games is probably out
again) and only lacks tonight's scratch. The infra's §4.2 split says that is the
*harder* half to profit from — already-public absences are mispriced slightly
*worse* than fresh ones (−1.09 vs −0.95) — so this is the honest comparison, not
a straw man. `base_only` in the ladder below is the straw man, and the ladder
reports all three.

The recurrence rates, pooled over seasons before each test season:

| games missed up to the window start | P(misses the next one) | rotation player-games |
|---|---|---|
| 0 | 0.018–0.023 *(never used — the blind table only carries streaks ≥ 1)* | 1.30 M |
| 1 | 0.480–0.496 | 24,562 |
| 2 | 0.659–0.684 | 10,230 |
| 3 | 0.760–0.784 | 5,478 |
| 4+ | 0.834–0.852 | 5,310 |

(the range is across the 13 test seasons; each season sees only the rates fitted
on strictly earlier ones)

---

## 2. The rating engine

### 2.1 The model

For every game with at least one absence, with `x = −1` for a home absence and
`+1` for an away one,

```
margin_actual − margin_baseline  =  Σ_p x_p · impact_p  +  e,     sd(e) ≈ 11.1
impact_p  =  f(share_p, rank_p, streak_p)  +  δ_p,                δ_p ~ N(0, τ²)
```

`impact` is **points of margin the team loses by not having him**, positive =
worse without him. `f` is the pooled role prior, `δ` the player-specific
deviation, and the whole thing is estimated by weighted least squares for `f`
then ridge for `δ`, with the penalty set by empirical Bayes rather than by hand.

### 2.2 The role prior

Seven designs were compared on the pooled events (R² against the raw residual,
×10⁻⁴, so these are all small — 11 points of noise against a 1-point effect):

| design | R² ×10⁻⁴ |
|---|---|
| `share` alone, through the origin (**the scalar rule**) | 39.5 |
| `share + share·top3` | 53.8 |
| `share + share·top3 + share·deep` | 71.4 |
| `const + share` | 75.3 |
| `const + share + public` | 89.5 |
| **`const + share + share·top3 + min(streak,3)`** | **96.9** |
| `+ share·deep` as well | 98.8 |

The winner is the brief's suggestion (c) — hierarchical pooling by role — with
minute share itself as the role variable rather than a decile grid, which keeps
it to four parameters and lets every event inform every other. Fitted on all
53,242 events:

```
impact = −2.94 + 29.64·share − 1.35·share·1{rank ≤ 3} + 0.46·min(streak, 3)
```

which prices a 0.19-share star at **+2.6 points**, a 0.15-share starter at
**+1.4**, a 0.10-share rotation player at **≈0**, and a 0.07-share eighth man at
**−0.9** (his team is, very slightly, better without him). The `share·top3` term
is unstable — across the 270 as-of snapshots it ranges from +5.4 to −1.9, sign
included — so read the role structure as living in `share`, not in the rank
band. The other three coefficients are steady: `k_share` 17.4 to 33.8 (sd 4.2),
the per-player constant −3.18 to −1.71, and the public-absence term +0.29 to
+0.50.

The empirical cells behind it (cost in points, positive = worse without him,
cells with n ≥ 50):

| trailing share | role | n | cost vs baseline | cost vs closing line | se |
|---|---|---|---|---|---|
| 0.06–0.09 | 6+ | 23,124 | −0.30 | −0.47 | 0.07 |
| 0.06–0.09 | 4–5 | 1,097 | +0.05 | −0.23 | 0.33 |
| 0.09–0.12 | 6+ | 5,450 | +0.30 | +0.01 | 0.15 |
| 0.09–0.12 | 4–5 | 8,675 | +0.72 | +0.31 | 0.12 |
| 0.09–0.12 | top3 | 1,139 | +0.46 | −0.44 | 0.34 |
| 0.12–0.15 | 4–5 | 3,787 | +1.31 | +0.76 | 0.18 |
| 0.12–0.15 | top3 | 5,546 | +1.43 | +0.96 | 0.15 |
| 0.15–0.21 | 4–5 | 193 | +2.07 | +1.50 | 0.80 |
| 0.15–0.21 | top3 | 3,671 | **+1.82** | **+1.02** | 0.19 |

Both columns reproduce `foresight-infra.md` §4.2–4.3 on an independent rotation
definition: a big minute-eater's absence costs ~1.8 against a team model and
~1.0 against the market, and the market prices a little over half of it.

### 2.3 Shrinkage — and how brutal it has to be

The ridge penalty is `λ = σ²/τ²`, both estimated from the data by method of
moments on the per-player means (`E[ȳ_p²] = τ² + σ²/n_p`, over players with ≥ 2
events). Pooled, that gives

> **σ² = 124.2 (σ = 11.15), τ² = 1.41 ± 0.61 (τ = 1.19 points), λ = 88.1**

**A player needs 88 absence events to get half his raw with/without signal
through the shrinkage. The median player has 3.** So the shipped ratings are
97 % prior and 3 % player: mean shrinkage weight 0.033, maximum 0.226 (the
28-event record-holder).

One estimator note that matters, because it moved the answer. `eb_tau2`
deliberately **ignores the recency weights**: τ² is a small difference between
two large numbers (`mean(ȳ²) ≈ 41` against `σ²/n_p ≈ 40`), and a
recency-weighted σ², which runs ~4 % above the unweighted one, moves the
estimate by more than the estimate is worth — the first version of this module
had λ drifting from 36 in 2010 to 1,320 in 2027 purely from that. With both
terms measured on the same footing, λ across the 270 as-of snapshots has
mean 88.8, sd 20.3 and range 46–144, with no trend — which is what a
consistently estimated nuisance parameter should look like.

### 2.4 As-of protocol

The whole model is refitted at **every Monday of every test season** (270
snapshots): prior coefficients, variance components and deltas, from absence
events dated strictly before that Monday, with cross-season carryover decayed
at a 1,100-day half-life. A game is predicted from the snapshot fitted at its
own window start. 2015 is fitted on 15,292 events from 2010–2014; 2027 on
53,017.

`tests/test_exp_onoff.py` pins the as-of property directly: rewriting every
event on or after the cut date to nonsense leaves the fit bit-identical.

---

## 3. Blind versus foresight

### 3.1 The ablation ladder

All seven variants walk the same 13 seasons through the same harness protocol
and are scored on identical game sets (`base_only` is `TeamRidge` with the
availability channel switched off; the affected sets are defined by *actual*
availability so the comparison is like-for-like).

| variant | pooled MAE | live MAE | affected-any MAE | top-3 MAE | `reg_model` pooled | `reg_model` top-3 | ATS edge 4, top-3 |
|---|---|---|---|---|---|---|---|
| `base_only` | 9.0094 | 9.2458 | 8.9245 | 8.9831 | 0.0975 | 0.1345 | 49.48 % |
| `blind_scalar` | 9.0054 | 9.2402 | 8.9173 | 8.9683 | 0.1049 | 0.1577 | 50.82 % |
| `blind_role` | 9.0065 | 9.2406 | 8.9165 | 8.9624 | 0.1087 | 0.1735 | 50.68 % |
| **`blind`** | 9.0070 | 9.2399 | 8.9177 | 8.9625 | 0.1074 | 0.1730 | 50.81 % |
| `fore_scalar` | 8.9992 | 9.2355 | 8.9013 | 8.9031 | 0.1121 | 0.2561 | 52.92 % |
| `fore_role` | 8.9881 | 9.2239 | 8.8767 | 8.8606 | 0.1377 | 0.3280 | 53.09 % |
| **`fore`** | 8.9888 | 9.2245 | 8.8785 | 8.8585 | 0.1374 | 0.3334 | **53.51 %** |

Read down the two blocks and three things fall out:

1. **Foresight is worth six to nine times what the blind forecast is.** Blind
   buys +0.0024 of pooled MAE over `base_only`, foresight +0.0206 (8.6×); on
   top-3 games it is +0.021 against +0.125 (6×). Knowing *tonight's* scratch is
   almost all of the value and knowing *last week's* is a sliver of it — which is
   the other face of the infra's §4.2 result that already-public absences stay
   mispriced. The market does not fix its number when the news is old, but a
   leak-free model reading the same box scores cannot collect much of what is
   left either, because by then its own trailing rotation has already adjusted.
2. **The role prior beats the scalar rule, in both modes.** `fore_scalar` →
   `fore_role` is +0.011 pooled and **+0.043 on top-3 games**, and lifts
   `reg_model` on those games from 0.256 to 0.328.
3. **The player-specific delta does nothing.** `blind_role` → `blind` and
   `fore_role` → `fore` move pooled MAE by −0.0005 and −0.0007 (i.e. very
   slightly *worse*) and top-3 MAE by +0.000 and +0.002. §4 is the proper test.

### 3.2 Per season

| season | `onoff_blind` | `onoff_fore` | delta |
|---|---|---|---|
| 2015 | 8.5238 | 8.5115 | +0.0122 |
| 2016 | 8.7581 | 8.7466 | +0.0115 |
| 2017 | 8.8222 | 8.8079 | +0.0143 |
| 2018 | 8.9663 | 8.9499 | +0.0164 |
| 2019 | 8.9958 | 8.9861 | +0.0097 |
| 2020 | 9.0146 | 8.9917 | +0.0229 |
| 2021 | 9.3207 | 9.2816 | **+0.0391** |
| 2022 | 8.8949 | 8.8690 | +0.0259 |
| 2023 | 9.0510 | 9.0244 | +0.0266 |
| 2024 | 9.1128 | 9.1179 | **−0.0051** |
| 2025 | 9.0816 | 9.0548 | +0.0269 |
| 2026 | 9.2788 | 9.2630 | +0.0158 |
| 2027 | 10.0717 | 10.0277 | +0.0441 |

Positive in 12 of 13 seasons, and biggest in **2021** — the COVID season, where
`foresight-infra.md` §3 records the highest absence rate in the archive
(15.2 % of team-games). The delta tracks the absence rate, which is what a real
effect should do.

---

## 4. The central question

> *Out of sample, do player-specific impact estimates predict absence-game
> residuals better than the scalar `k × min_share` rule?*

Measured on **29,191 absence-affected games of 2015–2027**, with every estimate
taken from the snapshot fitted at that game's own window start.

### 4.1 The horse race

Univariate `resid ~ 1 + prediction`, where a coefficient of 1.0 means the
prediction is correctly scaled:

| prediction | coef | se | t |
|---|---|---|---|
| scalar `k × share` | 0.946 | 0.090 | 10.5 |
| role prior | 0.956 | 0.059 | 16.3 |
| role prior + player δ | 0.937 | 0.057 | 16.3 |

All three are calibrated — the model is not over- or under-claiming — and the
role prior is the sharper instrument (the same coefficient at two-thirds the
standard error). Nested, so each row asks "how much of *this increment* is
real":

| regression | increment coef | se | **t** |
|---|---|---|---|
| `resid ~ 1 + scalar + (role − scalar)` | **0.968** | 0.078 | **12.46** |
| `resid ~ 1 + role + (player − role)` | 0.512 | 0.309 | **1.66** |

**The role increment is overwhelming; the player increment is not significant.**
Taken at face value the player term is "half real", but its interval contains
zero and the MAE and direction tests below say the half is noise.

| MAE on the 29,191 affected games | |
|---|---|
| baseline (`TeamRidge`, no availability) | 8.9221 |
| + scalar rule | 8.9067 (**+0.0154**) |
| + role prior | **8.8799** (**+0.0422**) |
| + role prior + player δ | 8.8809 (**−0.0010** vs role) |

### 4.2 Direction agreement

Does the player-specific increment at least point the right way?

| \|player increment\| | n | sign agreement with the residual |
|---|---|---|
| > 0 | 21,925 | 50.37 % |
| > 0.05 | 17,070 | 50.45 % |
| > 0.10 | 12,913 | 50.38 % |
| > 0.25 | 5,272 | **49.94 %** |

A coin, and the biggest increments are the most coin-like.

### 4.3 The variance components, and the null that kills them

τ² is the quantity the brief is really asking about: *is there a between-player
spread of impact at all, beyond role?*

| | pooled 2010–2027 | 2019–2027 only |
|---|---|---|
| σ² (σ) | 124.2 (11.15) | 128.7 (11.34) |
| **τ² ± se** | **1.411 ± 0.608** | 1.577 ± 0.858 |
| τ in points | 1.19 | 1.26 |
| λ = σ²/τ² | 88.1 | 81.6 |
| players with ≥ 2 events | 10,225 | 5,552 |
| permutation null — identity shuffled **within role band** | mean 0.193, p95 0.835, **p = 0.000** | mean 0.238, **p = 0.000** |
| permutation null — identity shuffled **within team-season** | mean **2.215**, p95 3.060, **p = 0.967** | mean 2.772, **p = 0.933** |

This table is the most important one in the report, and it has to be read in
order.

* Against the **role** null — shuffle which player an absence belongs to inside
  a (share decile × role band) cell, 60 times — the real τ² of 1.41 is far
  outside the permuted distribution (p ≈ 0 of 60). Taken alone, that says
  *something* about repeated absences by the same athlete id is predictive, and
  the first draft of this report said exactly that.
* Against the **team-season** null — also shuffle inside (team, season), so the
  player↔team-spell link is destroyed too — the permuted τ² is **2.22, larger
  than the real one** (p = 0.97).

The second null is the right one, and it is decisive. A player's absence events
are concentrated in one team over a few weeks, and a team's baseline residuals
over a few weeks are positively correlated for reasons that have nothing to do
with him (the rating is stale, the schedule is clustered, the team is hurt in
general). Any "repeated-id" estimator picks that up. Once it is controlled for,
**there is no player-specific component left to find** — the real τ² is, if
anything, *below* what pure team-spell clustering would generate.

### 4.4 Verdict

**Player-specific with/without identification fails on every test that matters,
and the thing that looked like success was a team-spell confound.** The scalar
rule is beaten — comfortably — but by the *role prior*, not by player identity.
In the brief's terms: impact ≈ `f(min_share, role, how-public)` is real and
worth +0.042 of MAE on affected games; impact ≈ `f(...) + who-he-is` adds
nothing.

This is not a claim that stars are interchangeable. It is a claim about
**sample size**: with σ = 11.1 points, τ = 1.2 points and 3.6 absence events per
player, the signal-to-noise of an individual estimate is 1.2/(11.1/√3.6) = 0.21,
and no amount of cleverness in the shrinkage recovers a quantity that was never
observed often enough. Identifying *which* player matters is a job for the
box-impact and stint-RAPM lanes, which see him on the floor for 1,000
possessions instead of absent for three games.

### 4.5 The same ratings, measured against the closing line

The ratings are constructed against `TeamRidge`, which prices no availability at
all, so they are calibrated for an observer who knows nothing. Re-measured
against the market's own residual — the one baseline nobody can call stale, and
the construction `foresight-infra.md` §4.4 uses, so the scale factor is fitted
in-sample and every gain column below is an optimistic ceiling:

| cut | n | prediction | coef vs line | line MAE | line + scaled | **gain** |
|---|---|---|---|---|---|---|
| all absences | 26,136 | scalar | 0.334 | 8.7060 | 8.7047 | +0.0013 |
| all absences | 26,136 | **role** | 0.539 | 8.7060 | 8.6919 | **+0.0141** |
| top-3 out | 6,671 | scalar | 0.767 | 8.7748 | 8.7546 | +0.0202 |
| top-3 out | 6,671 | **role** | 0.506 | 8.7748 | 8.7473 | **+0.0275** |
| top-3 out | 6,671 | role + δ | 0.507 | 8.7748 | 8.7470 | +0.0279 |
| rank-1 out | 1,709 | scalar | 0.848 | 8.8028 | 8.7720 | +0.0308 |
| rank-1 out | 1,709 | **role** | 0.536 | 8.8028 | 8.7672 | **+0.0356** |
| rank-1 out | 1,709 | role + δ | 0.520 | 8.8028 | 8.7651 | +0.0377 |

`foresight-infra.md` §4.4's scalar ceiling is **+0.034** on 7,648 top-3 games.
This lane's role prior gets **+0.0275** on its own 6,671-game top-3 cut and
**+0.0356** on rank-1 absences, and beats its own scalar rule on both
(+0.0275 vs +0.0202; +0.0356 vs +0.0308). **The bar is matched, not cleared** —
and the δ column adds +0.0004 and +0.0021, which is nothing, again.

Against the `TeamRidge` baseline, on the identical game sets, the same correction
is worth three to five times as much: +0.0443 on all affected games, **+0.1067 on
top-3**, **+0.1654 on rank-1**. That ratio *is* the finding — the market already
knows most of what an absence is worth, and a model that does not know it is the
one with something to gain.

---

## 5. Star-out ATS

Graded to `edges.md` §1.2 arithmetic: flat unit at −110, break-even **52.381 %**,
pushes excluded from the win rate and included in the ROI denominator, and a
**date-clustered bootstrap** (2,000 resamples, dates as the cluster) because
every bet on one slate shares a day. `p` is the bootstrap probability that the
true rate beats break-even. All of these are **foresight-mode** bets: they need
tonight's scratch, which no bettor has.

The fade bet is the infra's §4.4 rule — bet *against* a team missing a top-3
rotation player when the other side is healthy. Nine pre-specified cuts, no
sweep.

| rule | bets | W–L–P | win % | clustered 95 % CI | p | ROI |
|---|---|---|---|---|---|---|
| infra rule, shipped catalog, 2015–2027 *(reference)* | 5,844 | 3,051–2,718–75 | 52.89 | [51.65, 54.17] | 0.79 | +0.95 % |
| **top-3 out, this lane's definition** | 6,406 | 3,345–2,978–83 | **52.90** | [51.71, 54.15] | 0.81 | +0.98 % |
| rank-1 out | 1,589 | 842–732–15 | 53.49 | [51.05, 56.00] | 0.81 | +2.11 % |
| **top-3 out, impact above the median** | 3,203 | 1,716–1,440–47 | **54.37** | **[52.57, 56.10]** | **0.988** | **+3.75 %** |
| top-3 out, impact below the median | 3,203 | 1,629–1,538–36 | 51.44 | [49.76, 53.22] | 0.15 | −1.78 % |
| top-3 out, top quartile by impact | 1,602 | 864–717–21 | 54.65 | [52.17, 57.16] | 0.96 | +4.27 % |
| rank-1 out, impact above the median | 794 | 432–353–9 | 55.03 | [51.48, 58.62] | 0.93 | +5.00 % |
| rank-1 out, top quartile by impact | 397 | 222–171–4 | 56.49 | [51.64, 61.44] | 0.95 | +7.76 % |
| top-3 out, **player δ > 0** | 2,282 | 1,224–1,028–30 | 54.35 | [52.20, 56.44] | 0.97 | +3.71 % |
| top-3 out, player δ ≤ 0 | 4,124 | 2,121–1,950–53 | 52.10 | [50.52, 53.74] | 0.36 | −0.53 % |

And the model-versus-line version on the affected games, which is the same
information read through the full model rather than through a fade rule:

| | edge 0 | edge 2 | edge 4 |
|---|---|---|---|
| `base_only` | 50.21 % (25,808) | 49.74 % (10,195) | 49.85 % (2,913) |
| `onoff_blind` | 50.17 % (25,808) | 50.20 % (10,350) | 50.91 % (2,974) |
| `onoff_fore` | **50.94 %** (25,808) | **51.47 %** (10,526) | **52.29 %** (3,008) |

**Honest reading of all of that.**

* The flat fade reproduces the infra almost exactly — 52.90 % here against
  52.89 % when the same rule is run on the shipped catalog over the same
  seasons — and on the 2015–2027 window **it does not clear break-even with
  statistical support**: p = 0.81 is "probably positive", and the CI contains
  52.381 %. The infra's 53.49 % used all 18 seasons.
* **Impact-sorting the fade is the one thing in this report that sharpens the
  bet.** 54.37 % against 51.44 % between the halves, z = +2.24, and the
  bootstrap puts 98.8 % of its mass above break-even. It is also the only cut
  here whose interval excludes break-even.
* **It is still not player identification.** The high half's absent minute share
  averages **0.200** against **0.156** for the low half; the sort is "fade
  *bigger* absences harder", which is the infra's §4.2 dose-response
  (−0.47 deep bench → −0.98 top-3 → −1.34 rank-1) applied one bet at a time.
* The `player δ > 0` row (54.35 %) looks like the δ working and **is not**: that
  subset's absences are bigger before δ is consulted (mean share 0.191 vs 0.171,
  mean role prior 1.72 vs 1.57), and §4.2's direction test — the clean version of
  the same question — puts the δ at 50.4 %. With 2,252 decided bets and a
  2.2-point gap this is also exactly the kind of one-cell result `edges.md` §4.4
  measures at 7.7 points of in-sample overstatement.
* Nothing here was selected by a sweep, so these are quoted with bootstrap
  p-values rather than a Bonferroni correction. But ten cuts is ten cuts. Treated
  as ten *independent* one-sided tests — an upper bound on the multiplicity,
  since these cuts overlap heavily — a best cell at p = 0.988 arises by chance in
  about **11 %** of such tables, so the impact-sorted fade is "interesting and
  unproven", not established. `edges.md` §4 is the template for what proving it
  would take, and nothing here has been through that machinery.

---

## 6. Reconciliation with the other lanes

`ratings_onoff.parquet`, latest row per player (14,669 players):

| | |
|---|---|
| corr(impact, trailing minute share) | **0.951** |
| R² of impact on minute share | **0.904** |
| corr(impact, trailing rank) | −0.862 |
| corr(player δ, minute share) | 0.005 |
| sd(impact) / sd(prior) / sd(δ) | 0.829 / 0.800 / 0.213 |
| δ's share of the impact sd | 25.7 % |
| mean / max shrinkage weight | 0.033 / 0.226 |
| mean / max absence events | 3.63 / 28 |

**The rating is minute share, with a 10 % correction for role and public-ness
and a 3 % correction for identity that does not survive validation.** Per the
brief's instruction: *if the correlation with minute share is ~1.0, say so
honestly* — it is 0.95, and the residual 0.05 is role structure (the non-linear
`const + 29.6·share` shape and the `min(streak,3)` term), not player identity.

For the lanes still to come:

* **box-impact** should expect this lane's rating to be ~collinear with any
  minutes-weighted box composite, and should *not* treat agreement with it as
  corroboration — both are mostly minutes.
* **stint-RAPM** is the lane that can actually answer "which player", because it
  observes a player across hundreds of stints rather than across three
  absences. If stint-RAPM and this lane disagree about a specific player,
  **stint-RAPM is right**: §4.3 shows this lane has no player-level resolution
  to disagree with.
* The useful thing this lane hands the others is not the per-player column but
  the **role prior and its calibration against the market**: a missing 0.15-share
  player costs 1.4 points against a team model and 1.0 against the close, and a
  correction aimed at a market price must be scaled by ~0.54.

---

## 7. Face validity

One retrospective yardstick for the whole table (a single fit on all 53,242
events, λ = 87.9), minimum three absence events, because the as-of `impact`
column in the parquet is fitted on a growing pool and ranking it would mostly
rank seasons.

### The 15 whose absence the model says hurt most

| player           | team                           |   season |   min share |   rank |   n events |   shrink wt |   prior |      δ |   impact |
|:-----------------|:-------------------------------|---------:|------------:|-------:|-----------:|------------:|--------:|-------:|---------:|
| Shamorie Ponds   | St. John's Red Storm           |     2019 |       0.175 |    1.5 |          4 |       0.006 |   2.014 | -0.008 |    2.006 |
| Jerrick Harding  | Weber State Wildcats           |     2020 |       0.172 |    1   |          3 |       0.007 |   1.931 |  0.075 |    2.006 |
| David Coit       | Northern Illinois Huskies      |     2024 |       0.175 |    1   |          5 |       0.025 |   2.005 | -0.017 |    1.988 |
| Tyson Acuff      | Eastern Michigan Eagles        |     2024 |       0.177 |    1   |          3 |       0.016 |   2.064 | -0.103 |    1.961 |
| Naji Marshall    | Xavier Musketeers              |     2020 |       0.173 |    1   |          3 |       0.006 |   1.951 | -0.007 |    1.944 |
| Zane Johnson     | Hawai'i Rainbow Warriors       |     2012 |       0.17  |    1   |          3 |       0.001 |   1.884 | -0.005 |    1.879 |
| TJ Shorts II     | UC Davis Aggies                |     2019 |       0.17  |    1   |          4 |       0.007 |   1.86  | -0.017 |    1.843 |
| Kendrick Perry   | Youngstown State Penguins      |     2013 |       0.161 |    3.5 |          4 |       0.002 |   1.822 |  0.004 |    1.826 |
| Tyler Harvey     | Eastern Washington Eagles      |     2015 |       0.168 |    1   |          3 |       0.002 |   1.826 | -0.008 |    1.817 |
| Dovydas Butka    | Campbell Fighting Camels       |     2026 |       0.153 |    4   |          3 |       0.027 |   1.602 |  0.208 |    1.811 |
| Kellan Grady     | Davidson Wildcats              |     2019 |       0.167 |    1   |          3 |       0.005 |   1.79  |  0.019 |    1.809 |
| Sam Mills        | La Salle Explorers             |     2013 |       0.168 |    1   |          3 |       0.001 |   1.804 | -0.011 |    1.793 |
| Hunter Dickinson | Kansas Jayhawks                |     2024 |       0.164 |    3   |          3 |       0.013 |   1.687 |  0.106 |    1.793 |
| Brian Sullivan   | Davidson Wildcats              |     2016 |       0.167 |    1   |          3 |       0.003 |   1.777 |  0.002 |    1.779 |
| A'lahn Sumler    | Charleston Southern Buccaneers |     2026 |       0.163 |    1   |          3 |       0.024 |   1.67  |  0.107 |    1.777 |

Fifteen big minute-eaters — every one of them a 0.15-to-0.18 minute-share
first or second option — which is exactly what a rating correlated 0.95 with
minute share must produce. The δ column is the player-specific part and never
reaches a quarter of a point in this table; the ordering is the minute-share
ordering with rounding noise on top. Several are names a reader will recognise
(Shamorie Ponds, Naji Marshall, Hunter Dickinson, Kellan Grady), which is face
validity for *the prior*, not for the lane's ability to tell them apart.

### Ghost stars — low-minutes players with outsized impact

| player             | team                             |   season |   min share |   rank |   n events |   shrink wt |   prior |     δ |   impact |
|:-------------------|:---------------------------------|---------:|------------:|-------:|-----------:|------------:|--------:|------:|---------:|
| Macaleab Rich      | Arkansas-Pine Bluff Golden Lions |     2027 |       0.07  |    8   |          6 |       0.054 |  -0.85  | 0.811 |   -0.039 |
| Jayden Stone       | Missouri Tigers                  |     2026 |       0.098 |    5.5 |         26 |       0.129 |  -0.041 | 0.673 |    0.632 |
| David Fuchs        | San Francisco Dons               |     2026 |       0.096 |    5   |         11 |       0.074 |  -0.093 | 0.605 |    0.512 |
| Tyrel Morgan       | Texas State Bobcats              |     2025 |       0.11  |    5   |         15 |       0.085 |   0.325 | 0.583 |    0.908 |
| Zion Richardson    | Cal State Fullerton Titans       |     2025 |       0.089 |    7   |          7 |       0.05  |  -0.288 | 0.564 |    0.277 |
| Faizon Fields      | Milwaukee Panthers               |     2026 |       0.08  |    6   |          9 |       0.073 |  -0.576 | 0.534 |   -0.043 |
| Michael Eley       | Hampton Pirates                  |     2026 |       0.092 |    6.5 |         14 |       0.085 |  -0.225 | 0.527 |    0.302 |
| Kahmare Holmes     | Wofford Terriers                 |     2026 |       0.109 |    5   |          7 |       0.058 |   0.291 | 0.526 |    0.817 |
| Orlando Horton Jr. | Prairie View A&M Panthers        |     2025 |       0.088 |    7   |         13 |       0.077 |  -0.329 | 0.519 |    0.19  |
| Will McClendon     | North Texas Mean Green           |     2026 |       0.104 |    6   |         11 |       0.081 |   0.138 | 0.519 |    0.656 |

**None of these survives the §4.3 test.** They are selected for having a large
positive δ, their shrinkage weights are 5–13 %, and the team-season permutation
says a δ of this size is what clustered residuals produce by themselves. The
list is included because the brief asks whether any ghost star survives
shrinkage, and the answer is: they survive *shrinkage*, and then die on the
*null*.

For balance, the same table sorted the other way — the players the model says
their teams were *better* without — runs to δ ≈ −0.6, is populated by the same
kind of 0.09–0.12-share rotation player, and has exactly the same claim to
being real, which is to say none.

---

## 8. Limits

1. **The foresight channel is an upper bound**, per `foresight-infra.md` §6.8.
   Real injury news is probabilistic, late and sometimes wrong; `onoff_fore`
   knows for certain that a player will log zero minutes. Every §0 and §5 number
   in foresight mode is unattainable.
2. **In-game injuries are invisible.** A player who went down two minutes in is
   `played = True` with 2 minutes and generates no event, so his game's residual
   sits in the noise term and dilutes every estimate.
3. **The baseline is weak and slow.** `TeamRidge` at 9.0094 is worse than
   `b_torvik_sked`; a stronger baseline would shrink the measured impacts
   (§4.5's 0.54 scale factor is the market's version of that statement). The
   lane's conclusions are about *relative* information content and should be
   robust to the baseline, but the absolute point values are not.
4. **The blind forecast only sees absences that were already in progress.** A
   player ruled out on the Thursday of a Monday-start window is invisible to
   `onoff_blind` even though a beat writer knew. The honest blind-vs-foresight
   gap for a real bettor sits somewhere between the two columns of §3.1, much
   closer to the blind one.
5. **Weekly rating resolution.** The snapshot is refitted on Mondays, and the
   `miss_before` streak the model uses is measured at the window start while the
   fitting events measure it at the game date — so a mid-week game can be
   predicted with a streak one or two games short.
6. **τ² is estimated, not known.** `± 0.61` on 1.41 is a wide interval, the
   method-of-moments estimator is a difference of large numbers (§2.3), and the
   permutation nulls are 60 and 30 draws. The *direction* of §4.3 is robust
   (the team-season null is 1.6× the real value, not 1.05×); the exact figures
   are not.
7. **Non-D1 games count toward the rotation** but produce no events, matching
   the infra's treatment. Guarantee-game minutes are real minutes.

---

## 9. Artefacts

| file | rows | what |
|---|---|---|
| `data/mbb/exp/onoff_base.parquet` | 94,224 | as-of `TeamRidge` prediction + residual for every game, 2010–2027 |
| `data/mbb/exp/onoff_panel.parquet` | 1,373,640 | the expected-rotation panel: one row per (team-game, rotation player), absent or not, with leak-free miss-streak counters |
| `data/mbb/exp/onoff_events.parquet` | 53,242 | the absence events joined to the baseline residual — the fitting table |
| `data/mbb/exp/onoff_snapshots.parquet` | 2.55 M | per-player δ at each of 270 Monday snapshots |
| `data/mbb/exp/onoff_prior.parquet` | 270 | as-of prior coefficients, σ², τ², λ per snapshot |
| `data/mbb/exp/onoff_blind_out.parquet` | 30,918 | the leak-free availability forecast per (Monday, team, player) |
| **`data/mbb/exp/ratings_onoff.parquet`** | **32,405** | **the deliverable**: per (season, player) as-of `prior`, `delta`, `impact`, `shrink`, `n_absence_games`, `n_eff`, `lam`, `tau2` |
| `data/mbb/exp/onoff_abl_*.parquet` | 67,056 each | the seven ablation walks of §3.1 |
| `data/mbb/exp/onoff_eval.json` | — | every number in this report |
| `data/mbb/exp/preds_onoff_blind.parquet` / `preds_onoff_fore.parquet` | 67,056 each | the two harness rows |

Total runtime of `players_onoff all` plus both harness runs is about 20 minutes,
of which 12 are the seven ablation walks of §3.1. Those are cached in
`onoff_abl_*.parquet` keyed only by variant name, so **`eval` must be given
`--force` after any refit of the snapshots** — `all` does that automatically.
Nothing in this lane writes outside `data/mbb/exp/`, and nothing modifies the
harness, the store, `foresight.py` or another agent's model.
