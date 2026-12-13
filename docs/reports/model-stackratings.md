# `stackratings` — the wisdom of the raters

Other people's ratings as features; the job is converting them into scores
optimally. 156 Massey systems, Torvik's pregame projection, previous-season
Torvik/KenPom, a preseason prior and an opponent-adjusted form rating, stacked by
a walk-forward ridge.

```bash
cd src && python3 -m hoops.exp.harness run stackratings      # 21 s, 13 seasons
cd src && python3 -m pytest ../tests/test_exp_stackratings.py -q   # 24 tests
```

Files: `src/hoops/exp/models/stackratings.py` (the model),
`src/hoops/exp/models/stackratings_helpers.py` (Massey archive, as-of ratings,
the accumulated normal equations), `tests/test_exp_stackratings.py`.

---

## 1. The leaderboard row

| model | seasons | games | pred % | **margin MAE** | **total MAE** | score MAE | **winner %** | cal slope | resid sd | line MAE | corr w/ line | reg model (se) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `stackratings` | 2015–2027 | 67,056 | **100.0** | **8.822** | **13.397** | 8.065 | **73.26** | 1.037 | 11.21 | 8.759 | 0.967 | **0.324 (0.021)** |

For reference, the same run's board:

| model | margin MAE | total MAE | winner % |
|---|---|---|---|
| `b_line` (closing line, 87 % of games) | **8.759** | 13.133 | 72.78 |
| **`stackratings`** | **8.822** | **13.397** | **73.26** |
| `b_rapm` † (2026–27, retrospective) | 8.928 | 13.497 | 75.70 |
| `b_torvik_sked` | 8.933 | 13.550 | 72.92 |
| `b_home` | 11.369 | 15.125 | 57.07 |

It is **second on the board, behind only the market**, and the best honestly
out-of-sample model — beating the Torvik pregame projection it is built on top of
by 0.111 points of margin MAE on the 66,966 games both predict, winning 52.1 % of
them head to head. It does **not** beat the closing line (8.822 vs 8.759), which
is the result a leakage-free model should produce. `reg_model` of **+0.324
(t = 15.6)** says it nevertheless carries information the market does not.

## 2. Per season

| season | n | margin | total | score | winner % | cal | home bias | line | `b_torvik_sked` | reg_model | ATS e4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2015 | 5,501 | 8.333 | 13.755 | 8.073 | 74.22 | 1.034 | +0.34 | 8.226 | 8.421 | +0.51 | 59.0 % |
| 2016 | 5,471 | 8.510 | 13.744 | 8.156 | 74.05 | 1.013 | +0.14 | 8.379 | 8.695 | +0.39 | 54.1 % |
| 2017 | 5,523 | 8.588 | 13.462 | 8.020 | 74.34 | 1.057 | +0.01 | 8.761 | 8.757 | +0.67 | 60.7 % |
| 2018 | 5,541 | 8.740 | 13.677 | 8.179 | 74.36 | 1.016 | +0.23 | 8.728 | 8.906 | +0.43 | 58.0 % |
| 2019 | 5,607 | 8.856 | 13.591 | 8.136 | 73.85 | 1.045 | −0.01 | 8.777 | 8.958 | +0.32 | 54.5 % |
| 2020 | 5,331 | 8.823 | 13.321 | 8.003 | 73.10 | 1.004 | +0.24 | 8.749 | 8.952 | +0.32 | 55.8 % |
| 2021 | 3,947 | 9.158 | 13.277 | 8.095 | 71.68 | 1.093 | −0.07 | 9.047 | 9.330 | +0.29 | 50.0 % |
| 2022 | 5,475 | 8.680 | 13.093 | 7.915 | 73.06 | 1.048 | −0.16 | 8.640 | 8.826 | +0.44 | 59.4 % |
| 2023 | 5,715 | 8.923 | 13.067 | 7.916 | 72.04 | 0.974 | +0.40 | 8.826 | 8.961 | +0.29 | 50.7 % |
| 2024 | 5,727 | 9.001 | 13.133 | 8.026 | 72.20 | 1.072 | −0.03 | 8.873 | 9.075 | +0.16 | 53.8 % |
| 2025 | 5,764 | 8.974 | 12.912 | 7.912 | 73.06 | 1.052 | +0.15 | 8.748 | 9.023 | −0.01 | 49.5 % |
| 2026 | 5,752 | 9.093 | 13.702 | 8.266 | 72.20 | 1.037 | −0.19 | 9.002 | 9.164 | +0.35 | 55.3 % |
| 2027 | 1,702 | 9.632 | 13.482 | 8.343 | 75.26 | 1.096 | −0.13 | 9.316 | 9.615 | −0.12 | 46.3 % |

It beats `b_torvik_sked` in **twelve of thirteen** seasons — the exception is the
partial 2027 (9.632 vs 9.615), where Massey is gone and the form rating is still
immature — and beats the closing line in one (2017, 8.588 vs 8.761, a season
where the line itself was unusually weak).
2027 is all non-conference and every model's number is inflated the same way; see
`harness.md` §7.

## 3. The two regimes — Massey's 2023 cliff

The weekly Massey archive ends permanently at season 2023. The model does not
switch architectures at the cliff: it carries regime *indicators* (`has_mas`,
`has_tor`) and their interactions with each core rating, so one set of normal
equations holds both regimes with different slopes.

| | games | **margin MAE** | total MAE | score MAE | winner % | cal | line MAE | `b_torvik_sked` | reg_model (se) |
|---|---|---|---|---|---|---|---|---|---|
| **Massey era 2015–2023** | 48,111 | **8.722** | 13.448 | 8.053 | 73.46 | 1.029 | 8.691 | 8.853 | +0.405 (0.025) |
| **Post-Massey 2024–2027** | 18,945 | **9.077** | 13.270 | 8.093 | 72.74 | 1.057 | 8.915 | 9.135 | +0.159 (0.037) |
| pooled 2015–2027 | 67,056 | **8.822** | 13.397 | 8.065 | 73.26 | 1.037 | 8.759 | 8.933 | +0.324 (0.021) |

**This is the honest accounting of the cliff.** The model gives back 0.355 points
of margin MAE from the Massey era to the post-Massey era, against a market that
only gives back 0.224 — so roughly **0.13 points of the model's edge was Massey**,
and the surviving edge over Torvik narrows from 0.131 to 0.058. The incremental
regression tells the same story more sharply: the model adds +0.405 on top of the
line while Massey is alive and only +0.159 once it is gone, and in 2025 and 2027
individually it adds nothing at all. Anyone reading the pooled 8.822 as the
model's *forward* accuracy is reading the wrong number — **9.08 is the live
figure**, and the two feature sets are:

| feature block | 2010–2014 | 2015–2023 | 2024–2027 |
|---|---|---|---|
| Massey 152-system composite + consensus | yes | yes | — |
| Torvik pregame `pre_home_pts`/`pre_away_pts` | — | yes | yes |
| previous-season Torvik AdjEM / AdjT (t−1, t−2) | yes | yes | yes |
| previous-season KenPom AdjEM | — | 2018+ | yes (no 2027) |
| current-season adjusted form, efficiency, tempo | yes | yes | yes |
| host-specific home edge, preseason AP / recruiting | yes | yes | yes |

The 2010–2014 block is **training-only** (outside `SEASONS`); it exists to give
the Massey system weights five extra seasons of support before the first test
season, and it is the reason the regime interactions are needed at all — those
rows have Massey but no Torvik, exactly the mirror image of 2024+.

ATS, for completeness (and not as a recommendation — see §7):

| | edge 0 | edge 2 | edge 4 | edge 6 | edge 8 |
|---|---|---|---|---|---|
| Massey era | 51.56 % (41,694) | 52.96 % | 55.71 % (2,313) | 62.32 % | 74.71 % (175) |
| post-Massey | 50.14 % (17,979) | 50.46 % | 52.01 % (1,494) | 53.46 % | 56.04 % (91) |
| pooled | 51.13 % (59,673) | 52.10 % | 54.24 % (3,807) | 58.53 % | 68.30 % (266) |

## 4. How the ratings become points

**The archive stores ranks, not ratings.** Every one of the 64–84 system columns
in `massey_composite_<season>.parquet` is an integer 1…~360 — `massey_consensus`,
which is all `Store.massey_asof` serves, is only the consensus column of the same
files. A rank difference is not a point difference, so each column is first
inverted through the normal quantile:

```
z = -Phi^-1((rank - 0.5) / N)        # N = teams in that week's snapshot
```

the strength a normally distributed league would need to sit at that rank: rank 1
of 351 → +3.0, the median → 0. That one transform **is** the per-system
calibration — it puts the 25-row AP poll and the 363-row computer ratings on one
scale, within the week, with no per-system parameters to fit.

**Missing systems are the normal case.** In a given week 16–50 of the 156 systems
have published. Each system therefore enters the design as its **deviation from
the consensus**

```
dz_s = (z_s,home - z_s,away) - (z_cons,home - z_cons,away)
```

and a system that did not publish that week gets `0`, which reads as "agrees with
the consensus" — the right default. The consensus differential is its own column.
The ridge thus learns *corrections to the crowd*, every coefficient is directly
readable, and the column set is **fixed** across the whole Massey era regardless
of who published, which is what makes a single accumulated design possible.

**The consensus is taken in strength space, not rank space.** Massey's own
`consensus_rank` is the rank of the mean rank, which throws away the top-end
spread the quantile transform just recovered. `z_mean`, the mean of the available
`z_s`, is the primary consensus column and measurably the better of the two
(solo MAE 8.930 vs 8.951, §5); `consensus_rank`'s own z is kept as a second
column and gets a small negative coefficient.

**Margin → score via a fitted total.** A second ridge predicts `total − lg_tot`,
where `lg_tot` is the trailing league mean total, from Torvik's pregame total,
adjusted offence/defence levels, rolling possessions-per-game
(`FGA − OREB + TO + 0.475·FTA`, because ESPN's `sc_poss` averages 9.4 and is gone
from the 2024+ schema) and the previous season's AdjT. Pinning the league level
as an *offset* rather than a fitted column is what stops the 2016 shot-clock
jump showing up as a +3.0 total bias. Then
`pred_home = (total + margin)/2`.

**Walk-forward on accumulated normal equations.** Refitting a 67k × 191 design at
each of ~270 windows would cost minutes. Instead each window's rows are folded
**once** into a per-season `X'X` / `X'y` block (`SeasonGram`) the moment their
games are complete, and a refit is a 191×191 solve. Rows enter the Gram only
after their game has been played *and* the clock has moved past it, so the fit at
window *k* has seen prior seasons in full plus the current season's completed
games, and nothing else. Seasons are recency-weighted with a 2.5-season half
life. Whole run: **21 s**.

## 5. Which systems carried the weight

Learned coefficients on `dz_s`, fitted as of the last window of 2023 (positive =
this system is right where the crowd is wrong, in points of margin per unit z):

| system | code | coef | solo margin MAE † | coverage |
|---|---|---|---|---|
| Dokter Entropy | `DOK` | **+1.94** | **8.868** | 48,005 |
| Pomeroy (KenPom) | `POM` | **+1.03** | **8.872** | 48,005 |
| Lefevre | `LEF` | +0.88 | 9.002 | 14,607 |
| ESPN BPI | `EBP` | +0.76 | 8.942 | 42,072 |
| Rhamey | `RME` | −0.72 | 9.410 | 3,980 |
| Massey MOV | `MAS` | −0.68 | 9.097 | 48,005 |
| T-Rank (Torvik) | `TRK` | −0.66 | 8.883 | 47,504 |
| Baron | `BAR` | −0.63 | 8.954 | 6,751 |
| B Wilson Empirical | `BWE` | −0.61 | 9.008 | 46,433 |
| EvanMiya | `EMK` | +0.50 | 8.998 | 12,223 |
| Kislanko ISOV | `KLK` | −0.49 | 9.020 | 8,688 |
| Whitlock | `WLK` | +0.49 | 8.815 | 36,576 |
| Pugh | `PGH` | −0.46 | 9.302 | 48,003 |

107 of the 152 systems end with |coef| > 0.05; the rest are shrunk to nothing.
The honest size of the whole per-system layer: setting `ALPHA_SYS` to infinity
(consensus only, no per-system corrections) costs **0.021** points of margin MAE
over the four development seasons (8.859 → 8.880). Real, measurable, and small — the consensus is most of the
Massey signal and the per-system weights are a garnish on it.

† **Solo MAE** is from a per-system audit: for every system, an *in-sample*
three-column OLS `margin ~ 1 + dz_s + home` fitted on every 2015–2023 game where
that system ranked both teams. It is deliberately optimistic (in-sample, one
system at a time) and is here to rank systems and to run the leakage check in §6.
The ordering is worth noting: the best individual systems (DOK 8.868, POM 8.872,
TRP 8.875, TRK 8.883, SAG 8.907) **beat the naive consensus** (`z_mean` 8.930,
`consensus_rank` 8.951), because averaging 50 systems' ranks dilutes the good ones
with the weak ones. That is exactly the gap the deviation coefficients recover,
and it is why `DOK` and `POM` get the two biggest positive weights.

Core (non-Massey) coefficients, same fit — read the Massey-era slope as
`base + …_mas + …_tor` and the post-2023 slope as `base + …_tor`:

| column | coef | | column | coef |
|---|---|---|---|---|
| `tor_m` (Torvik pregame margin / 10) | +4.56 | | `cur_net` (adjusted form / 10) | +6.10 |
| `tor_m_mas` | +0.16 | | `cur_mas` | −1.57 |
| `mz` (consensus z-diff) | +2.77 | | `cur_tor` | −3.79 |
| `mz_tor` | −0.37 | | `cur_mix` (form incl. last season) | +1.58 |
| `hca` (home court) | +3.33 | | `prev_em` (prev Torvik AdjEM / 10) | −0.64 |
| `hca_team` (host-specific edge) | +0.51 | | `prev_kp` (prev KenPom AdjEM / 10) | −0.14 |
| `ap_d` (preseason AP) | +0.53 | | `rest_d` (rest differential / 5) | −0.27 |

Two things to read off that table. Torvik's pregame margin keeps a slope of
**~0.47** on its own column and **~0.70** once `tor_early` is counted in November
— it is the single strongest column and the model is substantially "Torvik,
corrected". And current-season form nets out to **0.074 points of margin per point
of adjusted-margin rating** in the Massey era (6.10 − 1.57 − 3.79, over 10)
against **0.231** post-2023 (6.10 − 3.79); the mixed-season form rating behaves
the same way (0.069 vs 0.221). While Massey is alive, the crowd already knows
everything a season-to-date rating knows, and form only starts earning its keep
once the crowd is gone. The previous-season columns going slightly negative
is not a sign error — they are residual corrections sitting behind `tor_m`, `mz`
and `cur_net`, all of which already contain last season.

## 6. Line-derived systems: what was excluded, and the evidence

Three independent checks, because "a Massey system that *is* the line" would
quietly turn this model into `b_line` with extra steps.

**(a) Structural.** The archive stores **ranks**. A rank cannot encode a point
spread, and no amount of fitting recovers one from an integer ordering. Whatever
else is in those columns, the closing number is not.

**(b) Name / URL scan**, `stackratings_helpers.scan_systems`, over all 156 codes
in `massey_systems.parquet` for
`vegas|odds|spread|sportsbook|wager|handicap|pinnacle|bovada|draftking|fanduel|westgate|gambl|betting|bookmaker`:
**zero hits.** Massey's basketball composite, unlike his football one, carries no
"Vegas" column. (A naive pattern gets exactly one hit — `SGR` Singer, whose URL is
a Google *spreadsheet*. Hence the `spread(?!sheet)` in the pattern, and this
parenthesis so the adjudication is visible rather than silent.)

**(c) Empirical.** The solo audit of §5, run over **all 156 systems including the
excluded four**, on every 2015–2023 game each one covered:

* **not one system beats the closing line** on its own subset, even fitted
  in-sample. Best large-coverage system: `DOK` at 8.868 against a line MAE of
  8.691 on the same games; the single best number anywhere in the table is `MPI`
  at 8.342 on 2,798 games against a line MAE of 7.996.
* the **maximum correlation with the close is 0.955** (`LEF`), with the
  large-coverage systems clustered at 0.87–0.95. A market-derived rating would
  sit at 0.99+.

**Excluded anyway — four commercial handicapping services** (`stackratings_helpers.LINE_DERIVED`):

| code | system | why |
|---|---|---|
| `DUN` | Dunkel Index (dunkelindex.com) | paid handicapping service sold to bettors |
| `PIG` | Pigskin / powerratings.com | paid handicapping service |
| `SFX` | Stat Fox (statfox.com) | paid handicapping service |
| `PMC` | Prediction Machine (predictionmachine.com) | sells picks |

Nothing in check (c) incriminates them (`DUN` 9.005, `PIG` 9.014, `SFX` 8.975,
`PMC` below the 2,000-game audit floor) — they are dropped on the precautionary
grounds that a number sold to bettors has an obvious incentive to be anchored on
the market. The cost of dropping them is nil: 152 systems remain and the three
measurable ones are mid-table.

**Kept, deliberately:** `TMR` and `TRP` (TeamRankings). `harness.md` §1 already
adjudicates TeamRankings as a model projection rather than a price, and excludes
it from the *line* baseline for exactly that reason; treating it as a rating here
is the same judgment, not the opposite one. Also kept: `AP`, `USA`, `NET`, `RPI`,
`ESR` — polls and selection metrics, not prices.

## 7. Leakage

* Every input is a `Store` accessor at a date ≤ `store.now`. `store.market` is
  **never called**; the model has no access to a spread or a total at any point.
* The one file the store does not wrap is the per-system composite
  (`massey_composite_<season>.parquet` — `massey_asof` serves only the consensus
  file). It is read through `MasseyArchive`, which **re-implements the store's own
  clock guard**: `_guard` raises `AsOfError` for any date past `store.now`,
  snapshots are filtered to `as_of < date` strictly, and no season later than
  `store.season` is opened at all. Four unit tests pin that behaviour, including
  "asking on Jan 6 must see the week of Dec 30, not the week of Jan 6".
* Early in a season, before the current season has published a week, the snapshot
  falls back to the **previous** season's final week — a previous-season
  end-of-season file, the same latitude `torvik_prev` / `kenpom_prev` are given.
  The model is told it happened, via the `mas_stale` / `mz_stale` columns, rather
  than having stale ranks silently blended with fresh ones.
* `torvik_sked` is read for `pre_home_pts` / `pre_away_pts` only — the genuine
  pregame pair. The top-level `prediction` column, which beats the closing line
  in every season and is therefore postgame, is never touched.
* Training rows enter the normal equations only after the clock has passed their
  game date, and their outcomes come from `games_before(store.now)`. The design
  matrix for a row is built as of the Monday of the window containing it, whether
  that row is a prediction or a training example — so no training row ever saw
  more than the prediction for the same game would have.
* `preseason`'s `ret_min_share` is **not used**. The store documents it as mildly
  leaky for 2015–2024 (the `played` basis counts an October ACL tear as
  not-returning). The model takes `ap_preseason` and the recruiting columns,
  which are clean, and loses very little by it.
* **The ATS numbers at edge 6–8 are a data artefact, not an edge.** 74.7 % at
  edge 8 on 175 Massey-era bets is the residual ~0.3 % of sign-flipped CBBD
  spreads that `harness.md` §1(a) says cannot be removed without a second price
  source. Note that post-2023, where the lines are single-book and unrepaired,
  the same number falls to 56 %. Treat large model-vs-line disagreements as
  partly data error.

## 8. Negatives, and what the tuning actually bought

Developed on seasons **2016 / 2019 / 2023**, with 2026 run alongside as a
post-Massey sanity check (the feature set differs so much across the cliff that
tuning blind to it would have been tuning half a model). Then one full 2015–2027
run. Pooled margin MAE over those four seasons along the way: 8.874 (first working
version) → 8.861 (strength-space consensus, prior-anchored form) → 8.848 (totals
offset + regime interactions on the totals design, host home edge, mixed-season
form, Massey disagreement) → 8.847 (sign-preserving quadratics). Honest summary:
**the first version got ~90 % of it** and everything after was decimals.

What did not work, measured:

* **Rolling efficiency (points per 100 possessions) and previous-season KenPom
  both added nothing** — 8.7217 → 8.7217 on the Massey era and 9.0768 → 9.0773
  post-Massey, i.e. nil to four decimal places in one regime and marginally
  negative in the other. They are kept because the brief names both and
  because the possession table is needed for the totals model anyway, but the
  finding is that opponent-adjusted *margin* already contains whatever
  opponent-adjusted *efficiency* knows, and Torvik's AdjEM already contains
  KenPom's. Anyone pruning this model should prune these first.
* **Winsorising the training margin** at ±40 is worth 0.002 and at ±30 costs
  0.013 (it over-steepens: calibration slope goes to 1.086). Kept at 40.
* **Rescaling the fitted margin** to fix the persistent calibration slope of
  ~1.04 makes MAE *worse* (1.02 → +0.001, 1.04 → +0.004). The under-dispersion is
  the price of optimising a least-squares fit for an absolute-error metric and is
  left in place rather than cosmetically corrected.
* **Recency weighting** is worth 0.012 (flat 8.865 → 8.853 at a 2.5-season half
  life) and is flat between half lives of 1.5 and 3. Set to 2.5 as the least aggressive value in the
  flat region.
* **The per-system layer** is worth 0.021 (§5). Being able to say *which* systems
  matter is worth more than the 0.021.

Known weaknesses:

* **2027 adds nothing to the market** (`reg_model` −0.12, ATS at edge 4 of 46 %).
  It is 1,702 non-conference games with Massey gone and the current-season form
  rating still immature; this is the model at its thinnest.
* **2021** (9.158) is the worst season, as it is for every model — COVID
  schedules, 3,947 games, and a crowd of raters working from thin samples.
* **Totals are the weaker half.** 13.397 beats Torvik's 13.550 but sits well
  behind the line's 13.133, and the totals design has 15 columns against the
  margin design's 191. There is more left on the table there than in the margin.
* The host-specific home edge is estimated from three previous seasons only, so
  a programme that changes buildings mid-stream is mis-modelled for a season.

## 9. Hyper-parameters

All in `stackratings.py`, all tuned on {2016, 2019, 2023}:

| name | value | what |
|---|---|---|
| `ALPHA_CORE` | 2e-4 | ridge rate on the 39 core columns (flat 5e-5…1e-3) |
| `ALPHA_SYS` | 2e-2 | ridge rate on the 152 system deviations (flat 1e-2…3e-2) |
| `ALPHA_TOT` | 5e-4 | ridge rate on the totals design |
| `HALF_LIFE` | 2.5 | seasons; recency weighting of the per-season Gram blocks |
| `FORM_K` / `RAW_K` | 6 | pseudo-games anchoring the form ratings |
| `PRIOR_SCALE` | 0.85 | last season's AdjEM → this season's prior mean |
| `MIX_W` | 0.30 | weight on last season's games in the mixed form rating |
| `HCA_SEASONS` | 3 | seasons behind the host-specific home edge |
| `Y_CLIP` | 40 | winsorised training margin |
| `BACKFILL_FROM` | 2010 | first training-only season |

Penalties are applied as `n_eff × alpha`, so shrinkage is scale-free in the
sample size and the same numbers hold from the first window of 2015 to the last
of 2027.
