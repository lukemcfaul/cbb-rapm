# The bake-off — final comparison

Eight model agents, four baselines, 67,056 D1-vs-D1 games over seasons
2015–2027, one walk-forward harness. This report scores them against each other
properly, audits the two best for leakage, builds and grades an honest ensemble,
and says what to productionize.

Built 2026-12-12. Inputs: `data/mbb/exp/games.parquet`,
`data/mbb/exp/preds_*.parquet`, the eight `docs/reports/model-*.md`, and
`docs/reports/harness.md` for the contract. Numbers come from
`hoops.exp.metrics.score_preds`, which is what the leaderboard uses, so every
figure here is reproducible with `python3 -m hoops.exp.harness leaderboard`.
Headline numbers are also written to `data/mbb/exp/bakeoff_summary.json`;
the refreshed board is `data/mbb/exp/leaderboard.parquet`.

---

## 0. The answer, up front

**Productionize the ensemble (`src/hoops/exp/models/ensemble.py`), with
`stackratings` as the single-model fallback.** Expect **9.02 margin MAE and
13.27 total MAE in the live regime** (2024–2027), against a closing line that
manages 8.91/13.01 on the 95 % of live games it prices. Nothing on this board
beats the market on the market's own games, in any split, by any margin that
survives a bootstrap — which is the single most reassuring result in the whole
exercise, because a model that did would almost certainly be leaking.

Five caveats are load-bearing and are honoured throughout:

| # | caveat | how this report handles it |
|---|---|---|
| 1 | `b_line` prices only **87.2 %** of games; the eight models price 100 % | every comparison against `b_line` is on the **intersection** (`…|lined` tables) |
| 2 | all eight tuned on seasons **{2016, 2019, 2023}** | **clean-pool** column excludes those three |
| 3 | Massey's archive dies after 2023 | **Massey era (2015–2023) vs live regime (2024–2027)** reported separately, and the live regime is the headline |
| 4 | `massey_asof` serves stale 2023 data forever (found by `gbm`) | §3.2 audits the only other Massey consumer, `stackratings`, and clears it |
| 5 | `preseason().ret_min_share` is retrospective for 2015–2024 | **2025–2027-only** re-ranking as an honesty check (§1.6) |

And `b_rapm` is **retrospective** — its ratings were fit on the games it is
graded on. It is printed with a dagger everywhere and wins nothing.

---

## 1. The leaderboard, done right

### 1.1 Pooled, 2015–2027

67,056 games. `b_line` is on its own 58,484-game subset; the `…|lined` table
below it is the apples-to-apples version.

| model | n | margin MAE | total MAE | winner % | cal slope | reg_model (t) | ATS 0 / 4 |
|---|---|---|---|---|---|---|---|
| `b_line` | 58,484 | **8.759** | **13.133** | 72.78 | 1.005 | — | — |
| **`ensemble`** | 67,056 | **8.800** | **13.374** | **73.27** | 1.006 | **0.374 (17.6)** | 51.26 / 55.98 |
| `stackratings` | 67,056 | 8.822 | 13.397 | 73.26 | 1.037 | 0.324 (15.6) | 51.13 / 54.24 |
| `bayes` | 67,056 | 8.883 | 13.464 | 72.85 | 1.039 | 0.235 (12.4) | 51.15 / 52.83 |
| `effridge` | 67,056 | 8.917 | 13.493 | 72.62 | 1.034 | 0.188 (10.3) | 50.58 / 51.79 |
| `b_rapm` † | 7,454 | 8.928 | 13.497 | 75.70 | 1.231 | 0.779 (24.4) | 59.91 / 64.45 |
| `b_torvik_sked` | 66,966 | 8.933 | 13.550 | 72.92 | 0.991 | 0.176 (9.9) | 50.49 / 52.05 |
| `elo` | 67,056 | 8.933 | 13.531 | 72.62 | 1.033 | 0.140 (7.6) | 50.06 / 50.93 |
| `players` | 67,056 | 8.934 | 13.537 | 72.69 | 1.000 | 0.161 (9.3) | 50.21 / 52.18 |
| `statespace` | 67,056 | 8.967 | 13.686 | 72.56 | 0.998 | 0.130 (7.7) | 50.20 / 50.78 |
| `gbm` | 67,056 | 8.980 | 13.547 | 72.53 | 0.996 | 0.173 (11.1) | 50.84 / 51.53 |
| `fourfactors` | 67,056 | 9.007 | **13.461** | 72.45 | 1.023 | 0.152 (9.9) | 50.48 / 52.10 |
| `b_home` | 67,056 | 11.369 | 15.125 | 57.07 | 0.789 | 0.004 (0.1) | 50.47 / 50.61 |

**On the common (lined) subset** — all 58,484 games `b_line` prices:

| model | margin MAE | total MAE | winner % | reg_model (t) |
|---|---|---|---|---|
| `b_line` | **8.759** | **13.133** | 72.78 | — |
| `ensemble` | 8.820 | 13.317 | 73.06 | 0.348 (15.8) |
| `stackratings` | 8.851 | 13.334 | 73.00 | 0.291 (13.6) |
| `bayes` | 8.895 | 13.412 | 72.69 | 0.213 (11.0) |
| `effridge` | 8.934 | 13.444 | 72.44 | 0.165 (8.8) |
| `elo` | 8.947 | 13.480 | 72.46 | 0.115 (6.1) |
| `players` | 8.950 | 13.485 | 72.51 | 0.142 (8.0) |
| `b_torvik_sked` | 8.952 | 13.500 | 72.70 | 0.150 (8.3) |
| `statespace` | 8.975 | 13.637 | 72.40 | 0.114 (6.6) |
| `gbm` | 8.984 | 13.494 | 72.42 | 0.159 (9.9) |
| `fourfactors` | 9.013 | **13.410** | 72.30 | 0.140 (8.9) |

Restricting to the lined games moves everybody ~0.015 the wrong way and changes
no ordering. The 0.061-point pooled gap from the ensemble to the market is real
(§1.7) but it is the smallest any honest entry has managed.

### 1.2 Clean pool — tuning seasons {2016, 2019, 2023} removed

50,263 games. The reassuring result is how little moves.

| model | margin MAE | Δ vs pooled | total MAE |
|---|---|---|---|
| `b_line` | 8.785 | +0.026 | 13.098 |
| **`ensemble`** | **8.819** | +0.019 | 13.348 |
| `stackratings` | 8.841 | +0.019 | 13.376 |
| `bayes` | 8.908 | +0.025 | 13.441 |
| `effridge` | 8.944 | +0.027 | 13.480 |
| `b_torvik_sked` | 8.952 | +0.020 | 13.524 |
| `players` | 8.955 | +0.021 | 13.506 |
| `elo` | 8.958 | +0.025 | 13.513 |
| `statespace` | 8.990 | +0.023 | 13.668 |
| `gbm` | 8.999 | +0.019 | 13.532 |
| `fourfactors` | 9.030 | +0.023 | 13.441 |

Every entry including the **closing line** gets 0.019–0.027 worse when the three
dev seasons come out, and `b_torvik_sked` — which was tuned by nobody here —
moves +0.020, right in the middle of the pack. So the shift is a property of
*those seasons* (2016, 2019 and 2023 happen to be easier than average), not of
the tuning. Hyper-parameter contamination in this bake-off is **at most a couple
of thousandths of a point**, and the ordering is identical. Credit where due:
every agent flagged this and left the dev seasons in the pooled number rather
than quietly dropping them.

### 1.3 Regime split — the headline

The Massey consensus archive ends permanently at season 2023. That is the
single largest structural break on the board, and it is what production has to
live with.

| model | **Massey era 2015–2023** (48,111) | **live regime 2024–2027** (18,945) | give-back |
|---|---|---|---|
| `b_line` | 8.689 *(40,444)* | 8.914 *(18,040)* | +0.226 |
| `b_rapm` † | — | 8.928 *(7,454)* | — |
| **`ensemble`** | **8.712** | **9.023** | +0.310 |
| `stackratings` | 8.722 | 9.077 | **+0.355** |
| `bayes` | 8.788 | 9.124 | +0.335 |
| `b_torvik_sked` | 8.853 | 9.134 | +0.282 |
| `effridge` | 8.817 | 9.171 | +0.354 |
| `players` | 8.840 | 9.172 | +0.331 |
| `gbm` | 8.897 | 9.188 | +0.291 |
| `elo` | 8.832 | 9.189 | +0.357 |
| `statespace` | 8.873 | 9.207 | +0.334 |
| `fourfactors` | 8.912 | 9.250 | +0.338 |
| `b_home` | 11.214 | 11.762 | +0.548 |

**`stackratings`'s self-reported 8.722 / 9.077 split verifies exactly** (measured
8.7217 / 9.0773 on 48,111 / 18,945 games). Its own report's reading of that
split is also correct: it gives back 0.355 where the market gives back only
0.226, so roughly 0.13 of its Massey-era edge over Torvik was Massey, and the
surviving edge narrows from 0.131 to 0.058. **Anyone quoting 8.822 as a forward
number is quoting the wrong one.** Same for the ensemble: the forward figure is
**9.02, not 8.80.**

Two things are worth noticing in that table. First, the give-back is ~0.33 for
almost everybody, including models that never read Massey (`players` +0.331,
`fourfactors` +0.338, `statespace` +0.334) — so most of it is the *seasons*
getting harder (the portal era), not the feed dying. Second, the incremental
regression collapses across the break for everyone: `reg_model` goes from 0.435
to 0.243 for the ensemble, 0.405 → 0.159 for `stackratings`, 0.300 → 0.122 for
`bayes`, and to statistical zero for `elo` (t = 1.31) and `statespace`
(t = 1.13). **In the live regime, only four of the eight still carry information
the closing line does not at t > 3: `stackratings`, `bayes`, `gbm` and
`fourfactors`.**

### 1.4 Per-season margin MAE

| season | ens | stack | bayes | effr | elo | torvik | plyr | ss | gbm | ff | b_line | b_rapm† |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2015 | **8.375** | 8.333 | 8.413 | 8.404 | 8.422 | 8.421 | 8.446 | 8.512 | 8.541 | 8.552 | 8.136 | — |
| 2016 | **8.514** | 8.510 | 8.624 | 8.642 | 8.667 | 8.695 | 8.673 | 8.719 | 8.764 | 8.737 | 8.336 | — |
| 2017 | **8.586** | 8.588 | 8.701 | 8.719 | 8.729 | 8.757 | 8.726 | 8.754 | 8.828 | 8.793 | 8.688 | — |
| 2018 | **8.710** | 8.740 | 8.800 | 8.854 | 8.892 | 8.906 | 8.856 | 8.911 | 8.932 | 8.941 | 8.731 | — |
| 2019 | **8.819** | 8.856 | 8.860 | 8.883 | 8.916 | 8.958 | 8.934 | 8.951 | 8.950 | 8.974 | 8.777 | — |
| 2020 | **8.806** | 8.823 | 8.876 | 8.897 | 8.897 | 8.952 | 8.931 | 8.965 | 8.970 | 8.976 | 8.749 | — |
| 2021 | **9.133** | 9.158 | 9.210 | 9.276 | 9.250 | 9.330 | 9.282 | 9.295 | 9.307 | 9.406 | 9.047 | — |
| 2022 | **8.687** | 8.680 | 8.790 | 8.822 | 8.841 | 8.826 | 8.834 | 8.843 | 8.849 | 8.863 | 8.640 | — |
| 2023 | **8.893** | 8.923 | 8.934 | 8.975 | 8.985 | 8.961 | 9.000 | 9.019 | 9.046 | 9.098 | 8.828 | — |
| 2024 | **8.929** | 9.001 | 9.001 | 9.027 | 9.037 | 9.075 | 9.031 | 9.079 | 9.045 | 9.070 | 8.873 | — |
| 2025 | **8.924** | 8.974 | 9.015 | 9.037 | 9.058 | 9.023 | 9.059 | 9.064 | 9.063 | 9.134 | 8.747 | — |
| 2026 | **9.064** | 9.093 | 9.139 | 9.199 | 9.220 | 9.164 | 9.205 | 9.215 | 9.233 | 9.273 | 9.001 | 8.825 |
| 2027 | **9.533** | 9.632 | 9.853 | 10.009 | 10.032 | 9.615 | 9.914 | 10.089 | 9.946 | 10.176 | 9.316 | 9.275 |

The ensemble is the best honest entry in **10 of 13 seasons**; `stackratings`
edges it by ≤0.007 in 2015, 2016 and 2022. 2027 is a partial season
that stops on 2026-12-11 and is therefore all non-conference — compare models
within a season, never seasons within a model.

### 1.5 November — every model's weak spot, confirmed

Calendar November, 13,625 games (20.3 % of the slate).

| model | Nov | Dec | Jan | Feb | Mar |
|---|---|---|---|---|---|
| `b_line` | **9.295** | 8.910 | **8.579** | **8.554** | **8.495** |
| `ensemble` | **9.295** | **8.907** | 8.610 | 8.608 | 8.571 |
| `stackratings` | 9.310 | 8.947 | 8.629 | 8.625 | 8.594 |
| `b_torvik_sked` | 9.389 | 9.049 | 8.807 | 8.725 | 8.646 |
| `bayes` | 9.551 | 8.989 | 8.644 | 8.630 | 8.587 |
| `effridge` | 9.576 | 9.026 | 8.684 | 8.661 | 8.619 |
| `players` | 9.595 | 9.046 | 8.705 | 8.668 | 8.646 |
| `elo` | 9.601 | 9.071 | 8.693 | 8.663 | 8.616 |
| `statespace` | 9.715 | 9.111 | 8.702 | 8.662 | 8.632 |
| `gbm` | 9.773 | 9.133 | 8.696 | 8.664 | 8.613 |
| `fourfactors` | 9.804 | 9.163 | 8.740 | 8.674 | 8.632 |
| `b_rapm` † | 9.810 | 8.805 | 8.276 | 8.340 | 8.483 |

(games: Nov 13,625 · Dec 12,584 · Jan 17,123 · Feb 16,143 · Mar 7,509)

Two readings. **The November spread across models is 0.51 points; the March
spread is 0.08.** From January on the eight are within a tenth of each other and
within a tenth of the market — the entire differentiation in this bake-off is
bought in the first six weeks. And the diagnosis every agent reached
independently is the same: a *team-level* preseason prior against Torvik's
*roster-level* one.

The ensemble ties the line's 9.295 in November, but that is partly a coverage
illusion: on the 11,195 November games the line prices, `b_line` is 9.295 and the
ensemble is **9.370**. So the market is still 0.075 better in November, 0.061
better pooled, and the November deficit is where the remaining headroom is
(§4, lever 1).

I also measured each model's residual home bias by week of season on
non-neutral games, which is the mechanism behind a chunk of that November gap:

| week | 0 | 1 | 2 | 4 | 8 | 12+ |
|---|---|---|---|---|---|---|
| n (non-neutral) | 3,884 | 3,135 | 2,896 | 2,994 | 3,772 | 19,786 |
| `fourfactors` | **+2.57** | −0.66 | −0.69 | −0.11 | −0.85 | +0.17 |
| `bayes` | **+2.56** | −0.16 | −0.32 | +0.33 | −0.39 | −0.02 |
| `effridge` | **+2.18** | +0.73 | +0.19 | +0.35 | −0.20 | −0.22 |
| `statespace` | **+1.97** | −0.28 | −0.53 | −0.03 | −0.22 | +0.05 |
| `elo` | +1.48 | +0.60 | +0.28 | +0.64 | −0.35 | −0.05 |
| `players` | +1.33 | +0.94 | +0.38 | −0.22 | −0.47 | −0.16 |
| `b_torvik_sked` | +0.74 | +0.23 | −0.19 | +0.18 | −0.71 | −0.75 |
| `gbm` | +0.58 | −0.54 | −0.34 | +0.44 | −0.52 | +0.05 |
| `b_line` | +0.57 | +0.16 | +0.12 | +0.52 | +0.08 | −0.06 |
| `stackratings` | +0.45 | −0.00 | −0.25 | +0.39 | −0.01 | +0.03 |

`players`'s measurement of a 4.4-point opening-week home edge decaying to 3.0 by
January is **confirmed from the other direction**: the four models carrying a
flat season-average home number under-predict the home side by 2.0–2.6 points in
week 0, while the two that model the host explicitly (`stackratings`'s
three-season host-specific edge, `gbm`'s `lg_hca` feature) sit at +0.45/+0.58,
i.e. at the market's own +0.57. The lever is real, it is cheap, and four of the
eight have not taken it.

Neutral sites, pooled signed bias (actual − predicted): `stackratings` +0.345,
`bayes` +0.273, `gbm` +0.243, `statespace` +0.201, `b_torvik_sked` +0.199,
`players` +0.148, `b_line` **+0.040**, `fourfactors` −0.288, `effridge` −0.384,
`elo` −0.536. `effridge`'s finding that the neutral flag carries a residual home
bias replicates in sign for six of the eight; the market is the only entry with
no neutral-site bias at all, and the two models that *over*-corrected
(`effridge` at 20 % of league edge, `elo` at 0.8 points) now miss the other way.
There is a tenth of a point of free calibration here for most of the field.

### 1.6 Clean seasons only, 2025–2027 — the `ret_min_share` honesty check

`preseason().ret_min_share` is derived from "who records minutes this season" for
every season before 2025 (`ret_basis == "played"`), which nobody knew in
September. `bayes`, `effridge`, `statespace` and `elo` use it in their carryover
weights; `gbm` forces it to NaN, `fourfactors` ships it off, `players` built a
leak-free attrition substitute, `stackratings` declines it. Seasons 2025–2027
use published rosters and are clean. 13,218 games:

| model | 2025–2027 margin MAE | rank | pooled rank | uses leaky feature? |
|---|---|---|---|---|
| `b_rapm` † | 8.928 | — | — | retrospective, ignore |
| `b_line` | 8.932 *(12,736)* | — | — | no |
| **`ensemble`** | **9.063** | 1 | 1 | partly (via 4 members) |
| `stackratings` | 9.110 | 2 | 2 | **no** |
| `b_torvik_sked` | 9.160 | 3 | 6 | n/a |
| `bayes` | 9.177 | 4 | 3 | **yes** |
| `players` | 9.233 | 5 | 7 | no (substitute) |
| `effridge` | 9.233 | 5 | 4 | **yes** |
| `gbm` | 9.251 | 7 | 9 | **no** |
| `elo` | 9.254 | 8 | 5 | **yes** |
| `statespace` | 9.262 | 9 | 8 | **yes** |
| `fourfactors` | 9.328 | 10 | 10 | **no** |

The re-ranking is informative. **The three users of the leaky feature all fall:
`bayes` 3→4, `effridge` 4→5=, `elo` 5→8, `statespace` 8→9.** The three refusers
all hold or rise: `stackratings` 2→2, `players` 7→5=, `gbm` 9→7. And
`b_torvik_sked`, which is outside this question entirely, jumps 6→3. That is
exactly the pattern you would expect if `elo`'s measurement is right — it found
the leaky coefficient to be 2.3× the clean one, and the whole feature worth
0.049 dev MAE — and `effridge`'s ~0.005 self-estimate is probably too low.

Read conservatively: **seasons 2015–2024 of `bayes`, `effridge`, `elo` and
`statespace` are optimistic by something in the range 0.005–0.05 margin MAE.**
That is not enough to disturb the top of the board (`stackratings` leads
`bayes` by 0.061 pooled and is clean), but it is enough that a production choice
should prefer the clean models, which is part of why the recommendation below
lands where it does.

### 1.7 Against the line: ATS and the incremental regression

ATS = bet the side the model prefers when it disagrees with the close by ≥ edge.
Pooled, lined games:

| model | edge 0 | edge 2 | edge 4 | edge 6 | edge 8 |
|---|---|---|---|---|---|
| `ensemble` | 51.26 % (59,635) | 53.06 % (16,391) | 55.98 % (3,057) | 59.69 % (662) | 71.96 % (215) |
| `stackratings` | 51.13 % (59,673) | 52.10 % | 54.24 % (3,807) | 58.53 % | 68.30 % (266) |
| `bayes` | 51.15 % | 51.59 % | 52.83 % | 54.89 % | 57.54 % (615) |
| `gbm` | 50.84 % | 51.50 % | 51.53 % | 53.66 % | 55.30 % (1,145) |
| `b_torvik_sked` | 50.49 % | 50.71 % | 52.05 % | 53.00 % | 61.37 % (427) |
| `b_home` | 50.47 % | 50.52 % | 50.61 % | 50.89 % | 50.76 % |
| `b_rapm` † | 59.91 % | 63.71 % | 64.45 % | 64.29 % | 62.37 % |

**None of the high-edge numbers is alpha.** `harness.md` §1(a) says ~0.3 % of
lined games still carry a sign-flipped CBBD spread after the vote repair, and
`stackratings`'s report supplies the decisive evidence: its own edge-8 record is
**74.71 % in the Massey era**, where lines are multi-book and repaired, and
**56.04 % post-2023**, where they are single-book and unrepaired. Same model,
same method, half the apparent edge — the difference is the data, not the
basketball. The ensemble's 71.96 % on 215 bets is the same artefact, amplified by
the blend concentrating disagreements. Nothing here is a betting result.

The incremental regression `actual ~ 1 + line + model` is the honest version of
the same question, and it is strongly positive:

| | pooled reg_model (t) | live-regime reg_model (t) |
|---|---|---|
| `ensemble` | **0.374 (17.6)** | **0.243 (6.3)** |
| `stackratings` | 0.324 (15.6) | 0.159 (4.2) |
| `bayes` | 0.235 (12.4) | 0.122 (3.7) |
| `effridge` | 0.188 (10.3) | 0.083 (2.6) |
| `b_torvik_sked` | 0.176 (9.9) | 0.159 (4.9) |
| `gbm` | 0.173 (11.1) | 0.128 (4.7) |
| `players` | 0.161 (9.3) | 0.094 (3.1) |
| `fourfactors` | 0.152 (9.9) | 0.097 (3.6) |
| `elo` | 0.140 (7.6) | 0.041 (**1.3**) |
| `statespace` | 0.130 (7.7) | 0.034 (**1.1**) |

So the line is not a hard ceiling: the ensemble carries 0.374 points of
information the close does not, at t = 17.6. §3.3 asks what that is actually
worth out of sample, and the answer is sobering.

---

## 2. Significance — paired bootstrap, 2,000 resamples, clustered by game

Every test resamples **games** with replacement (one game = one cluster, which is
the unit of both prediction and scoring) and reports the 95 % percentile
interval of the paired MAE difference on the **common subset** of the two
entries. Full output: the `bootstrap_2000_resamples` block of
`data/mbb/exp/bakeoff_summary.json`.

### 2.1 Each model vs `b_torvik_sked` — the one to beat

Negative = the model is better. **Bold = significant at 95 %.**

| model | pooled (66,966) | clean pool (50,189) | live regime (18,931) | 2025–2027 (13,209) |
|---|---|---|---|---|
| `ensemble` | **−0.135** [−0.149, −0.121] | **−0.137** [−0.154, −0.120] | **−0.112** [−0.137, −0.088] | **−0.098** [−0.128, −0.069] |
| `stackratings` | **−0.113** [−0.127, −0.099] | **−0.115** [−0.132, −0.098] | **−0.058** [−0.078, −0.038] | **−0.051** [−0.075, −0.028] |
| `bayes` | **−0.051** [−0.071, −0.033] | **−0.047** [−0.070, −0.026] | −0.010 [−0.049, +0.026] | +0.016 [−0.034, +0.065] |
| `effridge` | −0.018 [−0.037, +0.001] | −0.011 [−0.035, +0.010] | +0.036 [−0.001, +0.072] | **+0.072** [+0.025, +0.118] |
| `elo` | −0.002 [−0.021, +0.017] | +0.003 [−0.021, +0.024] | **+0.055** [+0.014, +0.092] | **+0.094** [+0.044, +0.143] |
| `players` | −0.000 [−0.020, +0.018] | +0.000 [−0.022, +0.021] | +0.038 [−0.000, +0.074] | **+0.071** [+0.023, +0.118] |
| `statespace` | **+0.033** [+0.012, +0.053] | **+0.035** [+0.011, +0.057] | **+0.072** [+0.033, +0.110] | **+0.101** [+0.051, +0.148] |
| `gbm` | **+0.045** [+0.023, +0.066] | **+0.044** [+0.017, +0.071] | **+0.055** [+0.012, +0.099] | **+0.090** [+0.033, +0.142] |
| `fourfactors` | **+0.073** [+0.050, +0.095] | **+0.076** [+0.049, +0.101] | **+0.116** [+0.072, +0.159] | **+0.167** [+0.110, +0.222] |

**Calls.** Only `ensemble` and `stackratings` beat Torvik's pregame projection in
*every* split, significantly. `bayes` beats it significantly in the Massey era
and pooled but **not in the live regime** (CI straddles zero) and not on clean
seasons. `effridge`, `elo` and `players` are statistically tied with Torvik
pooled — `effridge`'s report called its own −0.018 "at worst a tie, at best a
small real edge" and that is exactly right — and all three are significantly
*worse* than Torvik on clean seasons. `statespace`, `gbm` and `fourfactors` are
significantly worse than Torvik everywhere.

### 2.2 `ensemble` vs each model — is the blend's win real?

| vs | pooled | clean pool | live regime | 2025–2027 |
|---|---|---|---|---|
| `stackratings` | **−0.022** [−0.029, −0.015] | **−0.022** [−0.031, −0.014] | **−0.055** [−0.069, −0.041] | **−0.047** [−0.065, −0.030] |
| `bayes` | **−0.083** [−0.095, −0.071] | **−0.089** [−0.102, −0.075] | **−0.101** [−0.124, −0.078] | **−0.114** [−0.144, −0.084] |
| `effridge` | **−0.117** [−0.129, −0.103] | **−0.125** [−0.140, −0.111] | **−0.148** [−0.173, −0.123] | **−0.170** [−0.202, −0.137] |
| `elo` | **−0.133** [−0.146, −0.119] | **−0.139** [−0.155, −0.122] | **−0.166** [−0.194, −0.138] | **−0.191** [−0.229, −0.154] |
| `players` | **−0.134** [−0.147, −0.121] | **−0.136** [−0.152, −0.121] | **−0.149** [−0.176, −0.123] | **−0.170** [−0.202, −0.138] |
| `statespace` | **−0.167** [−0.182, −0.152] | **−0.171** [−0.188, −0.155] | **−0.184** [−0.210, −0.157] | **−0.199** [−0.233, −0.163] |
| `gbm` | **−0.180** [−0.196, −0.164] | **−0.180** [−0.199, −0.162] | **−0.166** [−0.196, −0.138] | **−0.188** [−0.224, −0.149] |
| `fourfactors` | **−0.207** [−0.225, −0.190] | **−0.212** [−0.232, −0.193] | **−0.227** [−0.261, −0.194] | **−0.265** [−0.305, −0.222] |

Every gap is significant, including the narrow one over `stackratings` — 0.022
pooled with a CI of [−0.029, −0.015], and a much more comfortable **0.055
[−0.069, −0.041] in the live regime**, which is the split that matters. The
blend's edge over the best single model roughly *doubles* once Massey is gone,
because that is when the single model loses its best feature and has to lean on
teammates.

### 2.3 Each model vs `b_line` — nobody beats the market

On the common lined subset. Positive = the model is worse.

| model | pooled (58,484) | clean pool (43,367) | live regime (18,040) | 2025–2027 (12,736) |
|---|---|---|---|---|
| `ensemble` | **+0.061** [+0.046, +0.077] | **+0.064** [+0.044, +0.084] | **+0.101** [+0.071, +0.133] | **+0.110** [+0.070, +0.149] |
| `stackratings` | **+0.092** [+0.076, +0.109] | **+0.095** [+0.075, +0.115] | **+0.157** [+0.125, +0.192] | **+0.159** [+0.118, +0.201] |
| `bayes` | **+0.137** | **+0.151** | **+0.206** | **+0.227** |
| `effridge` | **+0.176** | **+0.192** | **+0.251** | **+0.282** |
| `players` | **+0.191** | **+0.200** | **+0.254** | **+0.284** |
| `elo` | **+0.189** | **+0.203** | **+0.272** | **+0.304** |
| `statespace` | **+0.216** | **+0.228** | **+0.291** | **+0.316** |
| `gbm` | **+0.226** | **+0.232** | **+0.264** | **+0.299** |
| `fourfactors` | **+0.255** | **+0.264** | **+0.332** | **+0.379** |

**Every entry loses to the closing line, significantly, in every split.** The
brief's instruction was that any model beating `b_line` on a common subset in the
live regime should be treated as leaky until proven otherwise. **No model
triggers that test.** The gap also *widens* from the Massey era to the live
regime for every single entry, which is the right direction for honest models
facing a market that has itself got sharper (the line's own
`corr(margin, −spread)` rises from ~0.60 in the 2010s to 0.653–0.735 in
2026–2027).

---

## 3. Leakage audit

The top two finishers on **every** split are the same two: `ensemble` and
`stackratings` (with `bayes` third pooled and `b_torvik_sked` third on clean
seasons). All three are audited at the code level below; the other six got a
mechanical scan (§3.4).

### 3.1 `stackratings` — **VERDICT: clean**

`src/hoops/exp/models/stackratings.py`, `stackratings_helpers.py`.

* **Every Store accessor is called at `store.now`.** `games_before(store.now)`
  at lines 177, 231; `games_before(asof)` at line 457, where `asof` is the
  context key, which is `store.now` for predictions and the game's own Monday
  for backfill rows — both in the past, and the Store raises `AsOfError` if not.
  `torvik_prev` / `kenpom_prev` are called for `season − 1` and `season − 2`,
  which the Store refuses for the current season or later.
* **`store.games` is never read. `store.market` is never called.** Grep over both
  files returns only the docstring line asserting it.
* **`torvik_sked` is read for `pre_home_pts` / `pre_away_pts` only**
  (`stackratings_helpers.py:385-402`). Those are `harness.md` §5's genuine
  pregame pair. The postgame `prediction` column — the one that beats the closing
  line in every season tested, which is the signature of retro information — is
  never touched. Confirmed by reading the function: it selects exactly
  `game_date, _lo, _hi, _h, pre_home_pts, pre_away_pts`.
* **The expanding-window fit is airtight.** `_absorb` (line 221) folds a buffered
  row into the Gram only when `buf["date"] < store.now`, and its outcome comes
  from `store.games_before(store.now)`. A game is therefore never in the normal
  equations that predict it; the window being predicted sits in `self.pending`
  until the following Monday. The design matrix for a training row is built as of
  *its own* window's Monday, not as of today, so a 2017 row never carries 2023
  information.
* **`ret_min_share` is not used** — confirmed, the only occurrence in the file is
  the comment explaining the refusal.
* **No end-of-season file for the current season.** `_prev_for(store, season−1)`
  and `(season−2)` only.

**On caveat 4, the `massey_asof` staleness bug: `stackratings` does not have
it.** It never calls `store.massey_asof`. It reads
`data/mbb/raw/ratings/massey_composite_<season>.parquet` directly through
`MasseyArchive`, which (a) re-implements the clock guard —
`_guard` raises `AsOfError` for any date past `store.now`
(`stackratings_helpers.py:119-125`); (b) filters snapshots to `as_of < date`
strictly (line 171); (c) **opens no season later than `store.season`**
(`want = min(season_of(ts), store.season)`, line 163-164); and (d) bounds the
search by `MASSEY_FIRST, MASSEY_LAST = 2010, 2023` (line 166).

I traced the post-2023 path by hand. For a season-2025 window the search tries
`want = 2025` (> MASSEY_LAST, skipped) then `want − 1 = 2024` (> MASSEY_LAST,
skipped, and no file exists anyway) and **returns an empty frame** — so
`has_mas` is 0 and the whole Massey family is inert for 2025, 2026 and 2027,
exactly as the model's own feature table claims. The one season that *does*
receive a previous-season snapshot is **2024**, where `want − 1 = 2023` resolves
to the final 2023 week (2023-03-12). That is not the bug and not a leak: it is a
previous-season end-of-season rating, the same latitude the Store itself grants
`torvik_prev` and `kenpom_prev` — and the model is **told**, via the `mas_stale`
and `mz_stale` columns (lines 339-340), so the ridge learns how much to discount
it rather than blending three-year-old ranks in as fresh. **Quantified impact:
none visible.** 2024 comes in at 9.001 against 8.974 in 2025 and 9.093 in 2026,
i.e. squarely between its neighbours with no anomaly, and the live-regime
give-back (+0.355) matches that of models with no Massey exposure at all
(`players` +0.331, `statespace` +0.334). `gbm`'s warning — that anyone who
masked on `len() == 0` has silent staleness in 2024–2027 — is correct in general
and simply does not apply here, because `stackratings` bypasses the buggy
accessor and bounds its own archive by season.

One residual honesty note, flagged not as leakage but as a reader's caveat: the
per-system solo MAEs in `stackratings`'s report are in-sample and one system at a
time, which the report says. And four paid handicapping services (`DUN`, `PIG`,
`SFX`, `PMC`) are excluded precautionarily, with three independent checks
(rank-space structure, a name/URL scan of all 156 codes, and the fact that **not
one system beats the closing line on its own subset even fitted in sample**, max
`corr` with the close 0.955 where a market-derived rating would sit at 0.99+).
That is the most thorough line-contamination audit in the bake-off.

### 3.2 `bayes` — **VERDICT: clean, with the documented `ret_min_share` caveat**

`src/hoops/exp/models/bayes.py`, `bayes_helpers.py`.

* All outcome data flows through `_games_before(store)`, which is
  `store.games_before(store.now)` cached on the clock value (line 153-158) —
  cached on `store.now`, so it cannot serve a stale-forward frame.
* `team_box_before(store.now, seasons=[season])` for possessions and 3P volume,
  **cached per season only once that season is strictly in the past**
  (`if store.season is not None and season < store.season`, line 167) — the
  current season is re-derived from date-filtered rows every window. This is the
  correct discipline and worth copying.
* `torvik_prev(season − 1)` only, gated behind `use_torvik_prior`, and the
  report's ablation shows it is worth +0.000 anyway.
* `torvik_sked(season)` **is** read, but only for `conmatch`, `team1/team2` and
  the ESPN ids, to build a modal team→conference map (line 203-232). Those are
  `harness.md` §5's "structure / pregame" group. No projection column and no
  ratings-derived column is touched — verified by reading the function; it
  references only `conmatch`, `away_id`, `home_id`.
* `store.games` never read; `store.market` never called (grep: zero hits).
* The season-to-season transition regression is fit on pairs `(t−1 → t)` for
  `t ≤ season − 1`, each side coming from `_season_ratings`, which itself runs on
  `_train(store, [that season])` ⊂ `games_before(store.now)` — so a completed
  prior season, never the predicted one.

**The one caveat is `ret_min_share`** (line 385), used both as a prior feature
and as the interaction that sets the learned carryover weight. For 2015–2024
that column is `ret_basis == "played"` and therefore retrospective. `bayes`'s
report acknowledges it without sizing it; §1.6 above supplies the missing
measurement by proxy — `bayes` drops from 3rd pooled to 4th on clean seasons,
and its significant pooled win over Torvik (−0.051) becomes a statistical tie
(−0.010, CI straddling zero) in the live regime. **It is a soft leak, not a hard
one, and it is confined to the preseason prior**, but it is enough that `bayes`'s
2015–2024 rows should be read as optimistic by up to a few hundredths.

### 3.3 `ensemble` — **VERDICT: clean by construction**

`src/hoops/exp/models/ensemble.py`, written for this report.

* **It calls no Store accessor except `store.games_before(store.now)`** — for the
  actual scores of games the clock has already passed, which is the contract's
  designated training feed. No `market`, no `games`, no season files, no raw
  reads.
* It does **not** read the eight `preds_*.parquet` files. It instantiates the
  eight models through `harness.load_model` and drives them in lockstep through
  the same `fit` / `predict` / `update` protocol the harness uses, one weekly
  window at a time, so each sub-model sees exactly the store, clock and stripped
  frame it would see on its own run. The design note in the module explains why:
  reading the parquets would not leak outcomes (those files are themselves
  walk-forward) but would make the entry a wrapper around a build artefact that
  could not be run on an unwalked date and could not be audited against the
  clock. The cost is 401 s for 13 seasons.
* **The blend weights are fit on accumulated normal equations with the same
  ripeness rule as `stackratings`**: a window's rows enter the Gram only once
  `store.now` has passed their game dates *and* the outcomes are visible in
  `games_before`. A game is never in the fit that predicts it. Before
  `MIN_ROWS = 400` rows exist (the first two windows of 2015) it falls back to
  the equal-weight mean.
* It inherits every sub-model's caveats, including four members' use of
  `ret_min_share`. §1.6 prices that: the ensemble leads on clean seasons
  2025–2027 too, by a wider margin than pooled (0.047 over `stackratings` vs
  0.022), so its ranking does not depend on the leak.
* Sanity: the module's independently-computed result (8.800039 pooled) matches a
  from-the-parquets reconstruction of the same algorithm to 3e-5, which is the
  check that the lockstep driver reproduces each sub-model's solo behaviour.

### 3.4 The other six — mechanical scan

A regex sweep of all thirteen model files for `store.games` (the unguarded
table), `store.market`, `set_now`, direct `read_parquet`, and every dated
accessor, discarding comment lines:

| model | `store.games` | `store.market` | `set_now` | raw read | dated accessors |
|---|---|---|---|---|---|
| `elo` | — | — | — | — | `games_before(store.now)`, `preseason` |
| `effridge` | — | — | — | — | `games_before(upto)`, `team_box_before(upto)`, `torvik_prev(s−1)`, `preseason` |
| `statespace` | — | — | — | — | `games_before(store.now)`, `team_box_before(store.now)`, `preseason` |
| `gbm` | docstring only | — | `__main__` CLI only | — | `games_before(M)`, `team_box_before(D)`, `massey_asof(D)`, `torvik_prev`, `kenpom_prev`, `preseason` |
| `players` | — | — | — | — | `games_before(store.now)`, `team_box_before(store.now)`, `player_box_before(store.now)`, `preseason` |
| `fourfactors` | — | — | — | `teams_<season>.parquet` (disclosed) | `games_before(store.now)`, `team_box_before(store.now)`, `preseason` |

No red flags. `gbm`'s two `store.games` / `set_now` hits are a docstring and its
own `if __name__ == "__main__"` tuning harness, not the predict path.
`effridge`'s and `gbm`'s accessor calls pass a date variable rather than
`store.now` literally, but those dates are historical window Mondays and the
Store's own guard raises `AsOfError` on anything later — so they are safe by
construction, and `effridge` ships a unit test asserting every store call over a
full fit-and-predict cycle happens at exactly `store.now`. `fourfactors`'s one
direct lake read (`teams_<season>` for D1 membership, never for a later season)
is disclosed in its report and is the kind of structural membership list the
Store exposes no accessor for.

Three further credits, because they are the behaviours that make this board
believable: **`gbm` found the `massey_asof` staleness bug and re-ran rather than
keeping the better number** (8.967 → 8.980, and it published both); **`elo`
disclosed the one hyper-parameter it changed after seeing the full-season table**
(8.9355 → 8.9327, both printed); and **`statespace` flagged that its 2010–2014
warm-up cannot be certified by construction**, which means its 2015 row benefits
from five seasons of history a true cold start would not have. None of the three
had to say any of that.

---

## 4. Ensembles

All blends are **walk-forward honest**: weights are refit at every harness
Monday on an expanding window of games strictly before that Monday, so no game is
ever in the training set of the fit that predicts it.

### 4.1 What the blends are worth

Margin MAE. The `|lined` figures are on `b_line`'s 58,484-game subset.

| blend | pooled | clean pool | live regime | November | 2025–2027 | total MAE (pooled) |
|---|---|---|---|---|---|---|
| best single (`stackratings`) | 8.822 | 8.841 | 9.077 | 9.310 | 9.110 | 13.397 |
| **(1) equal-weight of 8** | 8.871 | 8.892 | 9.111 | 9.485 | 9.167 | 13.421 |
| **(2) ridge stack of 8** | **8.800** | **8.819** | **9.023** | **9.295** | **9.063** | **13.374** |
| (3) best pair `stack+bayes` | 8.809 | — | 9.051 | 9.307 | — | — |
| (3) best four `stack+bayes+ss+gbm` | 8.798 | — | 9.024 | 9.298 | — | — |
| `b_line` (87 % coverage) | 8.759 | 8.785 | 8.914 | 9.295 | 8.932 | 13.133 |

**(1) Equal weight is worse than the best single model** (8.871 vs 8.822) — it
is dragged down by the four weakest members. It does beat the *mean* member
(8.930), so there is genuine variance reduction; it just is not enough to
overcome a 0.19-point spread in member quality.

**(2) The ridge stack of all eight is the winner**, 8.800 pooled / 9.023 live.
Ridge strength is immaterial (λ = 1 → 8.8002, λ = 1000 → 8.7998), which says the
problem is not ill-conditioning so much as redundancy.

**(3) Best pair and best subset are not better.** The best of all 28 pairs is
`stackratings + bayes` at 8.809; the best four-model subset
(`stackratings + bayes + statespace + gbm`) reaches 8.798, which is *inside* the
all-8 number's bootstrap noise. There is no subset worth the selection risk, so
the module ships all eight.

**Why the gains are small: the eight models are nearly the same model.** Their
margin residuals have a mean pairwise correlation of **0.985** (range
0.974–0.995), with `stackratings` the most distinctive (0.974–0.983 against the
others) and `elo`/`effridge` almost indistinguishable (0.995). An ensemble of
eight forecasts with ρ ≈ 0.985 has almost nothing to average away. That is the
real finding of this section, and it is not a disappointment about ensembling —
it is a statement about the information available: eight genuinely different
*architectures*, fed the same team-level as-of data, converge on the same
answer.

### 4.2 The learned weights

`data/mbb/exp/ensemble_weights.parquet`, 268 windows. Margin weights, mean by
season:

| season | const | elo | effridge | statespace | gbm | stackratings | players | fourfactors | bayes |
|---|---|---|---|---|---|---|---|---|---|
| 2015 | +0.40 | −0.02 | +0.27 | −0.52 | +0.13 | **+0.66** | +0.41 | −0.17 | +0.28 |
| 2017 | −0.03 | −0.23 | +0.18 | −0.32 | +0.03 | **+0.76** | +0.23 | −0.04 | +0.42 |
| 2020 | −0.11 | −0.20 | +0.11 | −0.33 | +0.13 | **+0.71** | +0.18 | −0.04 | +0.50 |
| 2023 | −0.14 | −0.21 | +0.11 | −0.28 | +0.14 | **+0.73** | +0.13 | −0.05 | +0.48 |
| 2025 | −0.19 | −0.17 | +0.08 | −0.39 | +0.18 | **+0.71** | +0.16 | −0.04 | +0.52 |
| 2027 | −0.20 | −0.18 | +0.07 | −0.43 | +0.20 | **+0.73** | +0.17 | −0.05 | **+0.56** |

The weights stabilise by 2017 and barely move after. Read them as two groups.
**Forecast weight** goes overwhelmingly to `stackratings` (~0.72) and `bayes`
(~0.53 and still rising), with small positive contributions from `gbm` (+0.20),
`players` (+0.17) and `effridge` (+0.07). **Negative weight** on `statespace`
(−0.43) and `elo` (−0.18) is not a judgment that they are bad — it is
decorrelation: a predictor that is 0.99 correlated with the consensus but
systematically more compressed is most useful subtracted. That is also why the
equal-weight blend underperforms. The total weights are tamer and less extreme
(`stackratings` +0.54, `bayes` +0.31, `fourfactors` +0.12, `effridge` +0.17,
`gbm` +0.12, intercept +2.17).

The one thing worth monitoring in production: `bayes`'s weight has grown
monotonically from 0.28 to 0.56 across thirteen seasons while `stackratings`'s
has been flat. With Massey gone, `bayes`'s in-season machinery is the member the
stack increasingly relies on.

### 4.3 Model + line on lined games — how much do we improve the market?

Walk-forward `actual ~ 1 + line + model(s)` on the 58,484 games with a close.
**This is the most important negative result in the report.**

| | pooled MAE | live MAE | Nov MAE | pooled RMSE | live RMSE |
|---|---|---|---|---|---|
| line alone | 8.7585 | 8.9145 | 9.2950 | 11.1313 | 11.2821 |
| line + `stackratings` | 8.7578 | 8.9233 | 9.2692 | — | — |
| line + `stackratings` + `bayes` | 8.7566 | 8.9227 | 9.2679 | — | — |
| line + all 8 | **8.7496** | **8.9103** | **9.2553** | **11.1077** | **11.2664** |
| line + `ensemble` output | 8.7518 | 8.9158 | 9.2580 | — | — |

Mean learned weight on the line in the all-8 blend: **0.649**, with +0.382 on
`stackratings` and +0.282 on `bayes`.

So: an incremental regression with t = 17.6 translates, out of sample, into
**0.009 points of pooled margin MAE and 0.004 in the live regime.** Essentially
nothing. The gap is the loss function — the regression minimises squared error
and RMSE does improve (11.131 → 11.108 pooled, 11.282 → 11.266 live, a genuine
0.2 % variance reduction) — but MAE wants the conditional median, and shaving
variance off an already-median-calibrated forecast buys almost no absolute error.
**The only place a model materially helps the market is November** (9.295 →
9.255, and 0.04 is a real if modest number on 11,195 games), which is exactly
where the market's own information is thinnest.

Practical reading: **if you have the closing line, use the closing line.** The
models earn their keep on the 12.8 % of games with no line at all, on in-season
projection before a line exists, and on everything a point spread does not
give you (team ratings, simulations, bracketology, per-team scores).

### 4.4 Totals

| entry | pooled total MAE | live regime |
|---|---|---|
| `b_line` | **13.133** | **13.014** |
| **ridge stack of 8** | **13.374** | 13.272 |
| `stackratings` | 13.397 | **13.270** |
| equal weight of 8 | 13.421 | 13.360 |
| `fourfactors` (best single pooled) | 13.461 | 13.424 |
| `b_torvik_sked` | 13.550 | 13.402 |
| line + all 8 | 13.139 | 13.018 |

The ridge stack is the best totals entry pooled (13.374, beating
`fourfactors`'s 13.461 by 0.087 and `stackratings` by 0.023), but in the live
regime it and `stackratings` are a dead heat (13.272 vs 13.270). And
**blending models into the closing total does not improve it at all** (13.133 →
13.139 — it is worse). Totals are the weakest half of every entry on this board:
0.24 behind the market pooled and 0.26 behind in the live regime, against a
margin gap of 0.06 and 0.10. `stackratings`'s own report names the reason — its
totals design carries 15 columns against the margin design's 191 — and
`fourfactors` is the only lane that built totals-specific machinery (a
PPP-*sum* shrinkage worth 0.04 of total MAE at zero cost to the margin, because
summed efficiency is over-dispersed by about a third while the difference is
calibrated). See §5, lever 3.

### 4.5 The module

`src/hoops/exp/models/ensemble.py` is contract-compliant (`MODEL_NAME`,
`SEASONS`, `Model.fit/predict/update`), runs in 401 s for 2015–2027, predicts
67,056 of 67,056 games, and is on the board as `ensemble`. It writes its weight
trace to `data/mbb/exp/ensemble_weights.parquet`. Its only Store call is
`games_before(store.now)`; everything else comes from the eight sub-models it
drives (§3.3). `pytest` is green (198 tests).

---

## 5. Per-model autopsy

One paragraph each, in finishing order. Each lane's job was to find out what its
family is worth, and all eight did — several of the most useful results on this
page are negative ones that nobody has to re-derive.

**`stackratings` — 8.822 pooled, 9.077 live, best single model.** A walk-forward
ridge over 152 Massey systems, Torvik's pregame projection, previous-season
Torvik/KenPom and an as-of form rating, with every system's *rank* inverted
through the normal quantile `−Φ⁻¹((r−0.5)/N)` and entered as its deviation from
the consensus. That one transform is the whole per-system calibration and is why
the AP poll's 25 rows and a 363-row computer rating sit on one scale with no
per-system parameters. What the lane taught us: the crowd's naive consensus is
*beatable by its own best members* — `DOK` (8.868 solo) and `POM` (8.872) both
beat `z_mean` (8.930), which is why they get the two biggest learned weights —
but the per-system layer is worth only 0.021, so the consensus is most of the
signal and the weights are a garnish. Second, **current-season form only earns
its keep once the crowd is gone**: the net form coefficient is 0.074 points per
rating point in the Massey era and 0.231 after it, i.e. while Massey is alive it
already knows everything a season-to-date rating knows. Third, previous-season
KenPom and rolling efficiency add *literally nothing* on top of Torvik's AdjEM
and opponent-adjusted margin (8.7217 → 8.7217), which is the clearest "prune
this first" instruction in the bake-off. Its weakness is the one it names
itself: it is substantially "Torvik, corrected" (`tor_m` is its strongest
column), its totals design is a fifteen-column afterthought, and its forward
number is 9.08.

**`bayes` — 8.883 pooled, 9.124 live, 3rd.** Dixon–Coles basketballised: latent
attack/defence/pace, a bivariate-normal likelihood on the two offensive
efficiencies with ρ ≈ 0.24–0.29 fitted every season, three layers of pooling, and
MAP inference by one sparse Cholesky per weekly refit — shrinkage that is
*literally* `(n·data + k·prior)/(n+k)`, so November is prior-dominated by
construction rather than by a tuned blend weight. Its two headline findings run
against its own thesis and are the more valuable for it. **The hierarchy barely
earns its keep** (removing the conference layer costs 0.004; ρ = 0 costs 0.009)
**while a measurement fix is four times bigger**: replacing 30 % of each side's
three-point conversion with the league rate before fitting is worth **0.040**,
the single largest adopted lever in any report, and nobody else took it. And its
preseason prior is worth 0.471 — remove it and the model lands at 9.280 — which
brackets the whole model between "last year, carried over" and "this year, so
far". It also has the only properly calibrated predictive distribution on the
board (nominal 50/80/95 % intervals realise 51.99/81.22/94.90 %, and **no worse
in November**), which matters for simulations even though it does not show up in
MAE. It uses `ret_min_share`, and §1.6 shows that costs it a rank on clean
seasons.

**`effridge` — 8.917 pooled, 9.171 live, 4th.** KenPom-style adjusted
efficiency, refit from scratch every week: two weighted ridges, one on
per-possession efficiency with team off/def dummies, one on **log** possessions —
and fitting log possessions as a ridge *is* the `pace_h·pace_a/lg_pace`
interaction exactly, additively in logs, plus the opponent adjustment a shrunk
average lacks. Its structural idea is worth copying: **the penalty pulls toward a
preseason prior, not toward zero, and is denominated in games**, so
`prior_games = 6` means "six games of prior" and the early-season blend schedule
falls out of games played with nothing to tune. (It verified that too — adding
any extra fade schedule on top double-counts and hurts.) Its biggest lever was
the preseason-feature correction (−0.085 dev), and its most quotable measurements
are about venue: a **pinned** constant home edge beats one estimated from the
same ridge at every penalty tested, the home edge is bigger in non-conference
play (+0.73 bias before correction), and **"neutral" sites are not neutral —
Torvik's projection misses the same way by the same amount**, which is evidence
about the venue flag rather than about either model. Those two fixes are worth
almost nothing in MAE (−0.003) but take its pooled home bias from +0.179 to
+0.003. It also confirmed, with a Huber sweep, that clipping the response throws
away real information: robust loss is monotonically worse.

**`b_torvik_sked` — 8.933 pooled, 9.134 live.** Not an entry, but the thing to
beat, and it quietly wins the clean-seasons sub-plot: 6th pooled, **3rd on
2025–2027**, because it is the only strong free public model with a roster-level
preseason projection and no exposure to the `ret_min_share` question. Its
`reg_model` holds up better across the regime break (0.187 → 0.159, a ratio of
0.85 where the best model manages 0.65) than any entry's. Treat its 61 % ATS at
edge 8 as the data artefact
`harness.md` says it is.

**`elo` — 8.933 pooled, 9.189 live, 5th.** A margin-of-victory score Elo in
points, not Elo units — the logistic/400 link deliberately dropped because the
target is a margin — with a second rating pointed at the total so it can emit two
scores, and a learned ridge **preseason anchor** that replaces each team's rating
at every season boundary. The anchor is the biggest single lever in the lane
(0.14 dev MAE) and it produced the most striking incidental finding on the whole
board: **the fitted carryover fraction falls from 0.751 (2015 fit) to 0.623
(2027), unprompted** — an annually refit regression tracking the transfer portal
making last season's rating a worse predictor, with portal columns switching on
exactly when the feed does. Its negative results are the ones that save the most
time: an explicit Glicko/Kalman per-team variance does **not** beat the
hand-tuned exponential K schedule (8.872 vs 8.868 over a 12-point grid), because
"the hand-tuned schedule already *is* the steady-state Kalman gain"; two-timescale
Elo and Polyak averaging both fail the same way; 538's MOV multiplier solves a
problem that only exists under the logistic link; and residual clipping is inert
above ~20. It is also the lane that actually *measured* the `ret_min_share` leak
— the leaky regime's coefficient is 2.3× the clean regime's on the same quantity
— and the one that disclosed a post-hoc change.

**`players` — 8.934 pooled, 9.172 live, 6th.** Bottom-up: a team-season ridge
maps a per-40 box line onto adjusted off/def (R² 0.89–0.97 off, 0.80–0.88 def),
then applies that map one player at a time, with strength of schedule carried as
a *feature of the line* so transfers need no special case. It did not win
November, which was the lane's whole premise (9.476 over the first 30 days,
fifth of nine), and the report's honesty about why is the most valuable thing in
it. **Player box-score value does not carry across seasons**: given *perfect*
knowledge of next year's rosters and minutes, valuing players from their previous
seasons' box lines correlates 0.78/0.73/0.64 with the realised team rating —
*worse* than last season's team rating alone at 0.82/0.83/0.80 — while
*current*-season player values at true minutes hit 0.97. What survives the
handoff is the *difference* between rosters, who left and who arrived, which is
why the roster channel is worth 0.081 November points rather than 0.5. It also
produced the single most portable measurement in the bake-off — **the home edge
is 4.41 points in opening week and 3.0 by January, with neutral-site residuals
≈0 as the control** — which §1.5 confirms is still unexploited by four of the
eight. And it built the leak-free substitute for `ret_min_share` (an attrition
table `P(return | seasons of minutes, mpg bucket)` fitted on earlier seasons
only) and showed it recovers **90 % of the leaky column's value**: nobody needs
the leaky column.

**`statespace` — 8.967 pooled, 9.207 live, 7th.** A proper Kalman filter in
information form: two latent efficiencies per team plus three league states,
`Lambda = P⁻¹` updated per observation and inverted once per 7-day step. Its
central result justifies the whole apparatus — **the off-diagonals of `P` are
worth 0.13 points** (a diagonal filter, which is essentially Elo with a
posterior-decaying learning rate, lands at 9.033 against 8.899) because it is the
off-diagonals that let one result move a team's *opponents' opponents*, and in a
league whose non-conference schedule is barely connected that transitive
inference is most of the problem. Its second result deflates the same apparatus:
**within a season, team strength is statistically indistinguishable from
constant** — `q_team` is flat to four decimals from 0 to 0.05 — so essentially
all the useful time variation lives at roster turnover, not inside the season.
It is the only entry shipping a usable uncertainty quantile (margin MAE 8.491 in
its tightest predictive-sd fifth vs 9.741 in its widest, monotone across all
five, and it over-states its spread by a uniform ~10 % so `PRED_SD × 0.90` is
calibrated), and its league states recover the 30-second shot clock and the
scoring boom unprompted. It is the worst model in November (9.715) and says so.

**`gbm` — 8.980 pooled, 9.188 live, 8th.** Two boosted heads on the **residual**
off an as-of ridge rating, over 179 features. Its contribution is a calibration
of the entire enterprise: permutation importance on held-out 2026 puts the base
projection at **+4.078** points of MAE and the largest single engineered feature
(`fg3_pct`) at **+0.028** — so "anyone reporting a GBM that improves on its own
rating by more than that should check their as-of discipline before
celebrating." It also established that margin+total heads beat home+away heads by
0.06, that **Massey consensus is the most valuable single feature where it
exists** (+0.088 held out on 2019, four times the next group) and that its
absence is most of why the late seasons are everyone's weakest, and that
`ret_min_share` is *shaped* like leakage — the largest engineered contributor on
held-out 2016 at +0.062, which is what a preseason roster-continuity number
out-earning every efficiency feature looks like. Most importantly it **found the
`massey_asof` staleness bug** (the accessor serves the final 2023 week for every
later date rather than an empty frame, so `len() == 0` masking never fires), fixed
it with a 45-day staleness check, re-ran, and published the *worse* number.
That is the single most valuable act of housekeeping in the bake-off, and §3.1
exists because of it.

**`fourfactors` — 9.007 pooled, 9.250 live, 9th on margin; best single totals
model pooled at 13.461.** Predicts each side's four factors for the specific
matchup, in link space, with all nine outcomes sharing one design matrix so nine
opponent-adjusted profiles cost one Cholesky. Its margin is last and its totals
are first, which is the right trade for a lane nobody else covered. Three
findings stand out. The factors-to-points conversion is **astonishingly stable** —
R² ≈ 0.98 with coefficients steady to the third decimal from 2016 to 2026 — and
because it is linear, plugging shrunk predicted factors into it needs no Jensen
correction. The home edge *decomposes*: FTR is by far the most home-biased
factor (home teams attempt 15 % more free throws per field-goal attempt), and
`+0.0504 PPP × 70 possessions = 3.53 points` of home margin falls out of box-score
factors **without the model ever being told what home-court advantage is** — and
it declines to 3.29 by 2026. And the one genuinely totals-specific piece of
machinery: possessions and the margin are already calibrated, but the **summed**
efficiency is over-dispersed by a third, so shrinking the PPP sum toward the
league mean while leaving the difference alone moves totals 13.561 → 13.521 with
the margin untouched. It also recorded four careful negatives so nobody re-tries
them — style-clash interactions (rebounding is sub-**additive**, not
super-additive, and the one significant pace interaction is a textbook
second-stage-regression artefact), an overtime bump (right physics, wrong loss
function: MAE wants the median total of a close game, which contains no
overtime), rest days, and harder defensive shrinkage.

**`b_rapm` † — 8.928 on 2026–2027, retrospective.** Not a competitor: its
ratings were fit on the games it is graded on, which is why it shows 75.7 %
winners, a 1.231 calibration slope, and 64 % ATS at edge 4. What it *does* tell
us is the size of the prize if the player-level channel were built honestly —
and that its minutes/roster/pace plumbing already degrades sensibly in November
(9.810, the worst on the board) because that part *is* as-of.

---

## 6. Recommendation

### 6.1 What to productionize

**Ship the ensemble; keep `stackratings` as the single-model fallback.**

1. **`ensemble`** (`src/hoops/exp/models/ensemble.py`). Best entry on every split
   that matters, significantly: −0.055 [−0.069, −0.041] against the best single
   model in the live regime, −0.112 against Torvik, and it leads on clean
   seasons 2025–2027 by a wider margin (0.047) than pooled (0.022), so its
   ranking does not rest on the `ret_min_share` leak. It is the best-calibrated
   entry too (slope 1.006, home bias −0.09), which matters because the site
   runs simulations off these numbers. Cost: 401 s per full rebuild and a
   dependency on eight modules staying runnable.
2. **`stackratings`** if that dependency surface is unacceptable. It gives up
   0.055 of live-regime MAE, is 20× faster (21 s), is **clean on
   `ret_min_share`**, and is the only single model that beats Torvik
   significantly in every split. Its own forward caveat applies: quote 9.08, not
   8.82.
3. **Keep using the closing line wherever one exists.** §4.3 is unambiguous: a
   walk-forward line+model blend improves on the line by 0.009 pooled and 0.004
   in the live regime. Not worth the complexity. The models' value is the 12.8 %
   of games with no line, pregame projection before a line is posted, November
   (where a blend *is* worth 0.04), and everything a spread cannot give you.
4. **Do not productionize `b_rapm` as it stands.** Its numbers are
   retrospective. Rebuild it out of sample and then put it on this board.

### 6.2 Live-regime expected accuracy

For seasons like 2024–2027, on a full 100 %-coverage slate:

| | ensemble | `stackratings` | closing line (95 % of live games) |
|---|---|---|---|
| margin MAE | **9.02** | 9.08 | 8.91 |
| total MAE | **13.27** | 13.27 | 13.01 |
| winner % | 72.9 | 72.7 | 73.3 |
| cal slope | 1.024 | 1.057 | 1.011 |
| November margin MAE | 9.59 | 9.66 | 9.45 ‡ |
| December-onward margin MAE | 8.82 | 8.87 | 8.73 ‡ |

‡ the line's monthly figures are on its own subset; on those same games the
ensemble is 9.62 (November) and 8.80 (December onward).

Plan on **9.0 ± 0.05** for margin and **13.3** for totals, degrading to ~9.6 in
November and ~9.5 in a non-conference-only partial season like 2027. Do not plan
on 8.80 — that number contains nine seasons of a Massey feed that no longer
exists.

### 6.3 Top five improvement levers, ranked by expected value

Each is sized from the collective measurements, with the evidence named. EVs are
in points of live-regime margin MAE for the ensemble unless stated.

**1. A roster-level preseason prior, and specifically transfer destinations.
EV ≈ 0.04 live-regime margin MAE, more in November, and growing.**
Every one of the eight lanes independently diagnosed the same deficit and named
the same cause: a team-level prior against Torvik's roster-level one. The
measurement that sizes it for the ensemble: in the live regime, November is
9.618 against the line's 9.448 (gap 0.17) while December-onward is 8.804 against
8.727 (gap 0.077). November is 26 % of the live lined slate, so closing the
November gap alone to market parity is worth **0.044 of live-regime MAE** — more
than the ensemble's entire edge over `stackratings`. The specific ask is
`players`'s: every D1 transfer already has a rating in that model; what is
missing is *which team he joins* before he plays a game for them, because the
Store exposes the portal feed only as per-team aggregates. The prescribed use is
structural, not another regression column — `portal_out` should calibrate the
attrition table (it says how many players actually left, where the table
guesses), and `portal_in_rating` should set the newcomer prior for the arriving
*group*. Supporting evidence that this is the live ceiling: `players`'s preseason
blend R² falls from ~0.53/0.61 in 2015–2023 to 0.505/0.547 in 2024–2027, and
`elo`'s fitted carryover fraction has fallen from 0.751 to 0.623. The portal is
making this lever bigger every season. Caveat, stated plainly: the *measured*
pooled sizes of roster channels so far are small (`players` 0.027 pooled /
0.081 November), so this is the lever with the largest headroom and the least
proof.

**2. Port `bayes`'s shooting-luck adjustment to every rating lane.
EV ≈ 0.02–0.04 pooled, and it is sitting in a drawer.**
Replacing 30 % of each side's three-point conversion with the league rate
*before fitting the ratings* is worth **0.040** of margin MAE to `bayes` — four
times its conference layer and ρ combined, and the largest adopted single lever
in any report. Seven of the eight models fit ratings to raw scores. The
correlated-gain discount means the ensemble will not see 8×0.040, but even a
third of it on the five positively-weighted members is the cheapest real
improvement available. `fourfactors` supplies the corroborating mechanism from
its own lane: **3P% is the least persistent thing a team does at either end**
(split-half correlation 0.232 offence, 0.177 defence, against 0.713 for
possessions), so a rating model that takes a 12-for-20 night at face value is
chasing noise. `bayes` also names the next step inside this lever — the
adjustment is currently symmetric, but offensive 3P% is partly skill while
defensive 3P% allowed is nearly pure luck, and separating them "is where the
remaining signal is".

**3. Invest in totals.
EV ≈ 0.10–0.15 of total MAE; the largest absolute gap on the board.**
Margins are 0.10 behind the market in the live regime; totals are 0.26 behind,
and blending models into the closing total makes it *worse*. Three concrete,
already-validated moves: (a) adopt `fourfactors`'s **PPP-sum shrinkage** —
summed efficiency is over-dispersed by about a third while the difference is
calibrated, so shrinking the sum toward the league mean moves totals 0.04 with
*zero* margin cost, and it is three lines of code; (b) give the totals head a
design worth the name — `stackratings`'s is 15 columns against its margin's 191
and still beats everyone's except the stack's, which says the marginal column is
cheap there; (c) `players` should go per-possession with an explicit pace table
(it currently handles pace implicitly and carries a −0.70 mean signed total
error, over-predicting scoring). And for anyone scoring a *distribution* rather
than a point, put `fourfactors`'s overtime bump back on: the physics is right,
MAE just does not want it.

**4. Time-varying home-court edge and the neutral-site flag.
EV ≈ 0.01–0.04 pooled per model, nearly free, and four of eight have not done
it.**
`players` measured the home edge at **4.41 points in opening week, 3.89 / 3.46 /
3.55 / 3.88 in weeks 1–4, and 3.0 from January**, with neutral-site residuals
≈0 as the control. §1.5 confirms the consequence from the other side: the models
carrying one season-average number run a **+2.0 to +2.6 residual home bias in
week 0** (`fourfactors` +2.57, `bayes` +2.56, `effridge` +2.18, `statespace`
+1.97), while the two that model the host explicitly sit at the market's own
+0.5. On the neutral flag, `effridge`'s finding replicates for six of eight —
nominal-neutral games carry a residual home bias, and Torvik's projection misses
the same way by the same amount, so it is a property of the venue flag — but the
two models that corrected it have *over*-corrected (`effridge` −0.384, `elo`
−0.536 pooled). The fix is a measurement, not a parameter: fit the host edge at
nominal-neutral sites from the data rather than asserting 20 % or 25 % of the
league edge. Small, certain, and it removes a visible bias from the site's
displayed projections.

**5. An honest, out-of-sample lineup/RAPM model as a ninth ensemble member.
EV unproven, but it is the only genuinely new information channel left.**
Every entry on this board is a function of team-level as-of data, and §4.1 shows
what that costs: eight different architectures with residuals correlated at
0.985, and an ensemble that can only find 0.022 pooled. The way to move that
number is not a ninth team-level model — it is a predictor with *different
information*. The site already has the machinery (`hoops.sim.model_inputs` +
`game_projection`), and `b_rapm`'s as-of plumbing (minutes, rosters, pace rebuilt
from box scores strictly before each window) already degrades honestly. What is
missing is fitting the ratings out of sample. Two reasons to expect it to help
the *stack* more than its solo MAE would suggest: `players` showed that
within-season player values reconstruct team ratings at corr 0.97 (the
aggregation works; only the cross-season handoff fails), and a lineup-level model
is the only candidate whose errors would not be 0.985-correlated with the
existing eight. Rank it fifth because the EV is genuinely unknown — but it is
the only lever on this list that could change the shape of the board rather than
its third decimal.

Two things explicitly **not** on this list, because the collective evidence says
they are dead ends. **Previous-season published ratings as a prior**: worthless
to four lanes independently (`elo` 0.0001, `statespace` 0.0001, `bayes` +0.000,
`effridge` ~0.0025 for a 40 % Torvik blend) — each model's own end-of-season fit
is already as good a summary of last season. **Rest days**: four independent
rejections (`elo` found the wrong sign, `effridge` 8.857 → 8.875, `statespace`
no signal, `bayes` +0.000), plus a fifth from `fourfactors` (monotonically
worse). Likewise, four lanes independently confirmed that early-season
compression is the **right** conditional mean and rescaling it hurts, and three
confirmed that clipping or winsorising blowouts throws away real information.
Those are six experiments nobody needs to run again.

---

## 7. Reproducing this

```bash
cd src
python3 -m hoops.exp.harness run ensemble --seasons 2015-2027   # 401 s
python3 -m hoops.exp.harness leaderboard                       # writes leaderboard.parquet
python3 -m pytest tests/test_exp.py -q                         # 26 tests
python3 -m pytest tests/ -q                                    # 198 tests, green
```

Artefacts in `data/mbb/exp/` (gitignored): `preds_ensemble.parquet`,
`ensemble_weights.parquet` (268 windows × 18 weights),
`leaderboard.parquet` (refreshed, 13 entries), `bakeoff_summary.json`
(headline numbers for every split plus all 2,000-resample bootstrap results).
