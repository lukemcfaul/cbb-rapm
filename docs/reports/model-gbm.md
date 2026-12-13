# `gbm` — gradient-boosted score projection

Bake-off entry for the **feature-engineering ML** lane. Two
`HistGradientBoostingRegressor` heads over 179 per-game features built entirely
from as-of team state, boosting the residual off an as-of ridge rating.

* code — `src/hoops/exp/models/gbm.py`, `src/hoops/exp/models/gbm_helpers.py`
* tests — `tests/test_exp_gbm.py` (12 tests, synthetic frames only)
* run — `cd src && python3 -m hoops.exp.harness run gbm` — **302 s** for 2015–2027

## Headline

| | margin MAE | total MAE | winner % | coverage |
|---|---|---|---|---|
| **`gbm`** | **8.980** | **13.547** | **72.53** | 100 % |
| `b_line` (closing line) | 8.759 | 13.133 | 72.78 | 87.2 % |
| `b_torvik_sked` | 8.933 | 13.550 | 72.92 | 99.9 % |
| `b_rapm` (retrospective) | 8.928 | 13.497 | 75.70 | 2026–27 only |
| `b_home` | 11.369 | 15.125 | 57.07 | 100 % |

It does **not** beat the closing line — which, per the brief's own rule of thumb,
is the result an honest pregame model should produce. It lands 0.047 behind
Torvik's pregame projection on margin and essentially level on total points, with
`reg_model = 0.173` (se 0.016, **t = 11.1**): it carries information the market
does not, on every one of 59,895 lined games.

---

## 1. The shape of the model

Three pieces, in order of how much they matter.

**(a) An as-of ridge rating.** At each weekly clock `D` the model fits

```
off_eff(team i vs team j, site s) = mu + o_i + d_j + s * h
```

by ridge over every team-game of the season so far, one row per team per game,
`s = +1` home / `−1` away / `0` neutral. The penalty is centred on
`PRIOR_W × (last season's rating)` rather than on zero, so a team two games into
November sits near where it finished last year and drifts toward its own form as
the season fills in; `mu` and `h` are unpenalised. `lam = 6` pseudo-team-games,
chosen so the spread of `adj_net` matches the spread of Torvik's adjEM
(sd 11.25 against 11.9 in February 2016) rather than by a sweep — λ = 28, the
first guess, produced an sd of 6.5 and was visibly over-shrunk. Non-D1
opponents — teams absent from `preseason(season)`'s D1 list — are pooled into one
`NON_D1` pseudo-team, so November guarantee games feed the fit instead of being
discarded or, worse, creating a one-game "team" rating that distorts everyone who
played it.

The projection that rating implies —

```
exp_poss       = pace_home * pace_away / lg_pace
home_eff       = lg_off + o_home + d_away + h     (h = 0 at a neutral site)
away_eff       = lg_off + o_away + d_home − h
base_home/away = eff * exp_poss / 100
```

— is a competent model on its own, around **8.5 margin MAE** on the dev weeks it
was spot-checked against, and is carried alongside the features as
`base_home` / `base_away`.

One bug worth recording because it is easy to make: the ridge fits `s * h` with
`s = ±1`, so the *margin* effect of home court is `2h`, not `h`. The first
version applied `h/2` to each side — a quarter of the real edge — and projected a
mean home margin of 2.4 points where the realised figure is 5.2.

**(b) The boosted residual.** The two heads predict `actual − base`, not
`actual`. This is the structural decision that pooling thirteen test seasons
rests on: league scoring moved several points per 100 possessions between 2015
and 2027, and a tree cannot extrapolate past the range it was trained on. A head
asked for an absolute score in 2027 from mostly pre-2022 training rows will
undershoot by construction; a head producing a *correction* to a rating fitted on
2027 games inherits the era for free. It is also why `base_margin` and
`base_total` are themselves features — the trees can scale the correction by how
large the base already is.

Heads are `margin` and `total`, not `home` and `away`; §4 has the measurement.

**(c) 179 features** - 71 per team, both sides, plus 17 home-minus-away
differences and 20 context columns.

| family | columns (per side) | source |
|---|---|---|
| ridge rating | `adj_off`, `adj_def`, `adj_net` | the fit above, as-of |
| recency ridge | `rec_off`, `rec_def`, `rec_net` | same fit, games exponentially down-weighted, 30-day half-life |
| SOS iteration | `sos_off`, `sos_def`, `sos_net` | 8 rounds of `adj_off_i = mean_j(off_ij − adj_def_j)`; no shrinkage, so a noisier and differently-wrong second opinion |
| season to date | `n_games`, `off_raw`, `def_raw`, `net_raw`, `pace`, `margin_pg`, `win_pct`, `off_sd`, `def_sd`, `margin_sd` | `team_box_before` |
| four factors | `efg`, `efg_d`, `tov_r`, `tov_r_d`, `orb_r`, `orb_r_d`, `ftr`, `ftr_d` | `team_box_before` |
| shot profile | `fg3_rate`, `fg3_pct`, `ft_pct` | `team_box_before` |
| trailing form | `off_l5/l10`, `def_l5/l10`, `net_l5/l10`, `margin_l5/l10`, `win_l10`, `pace_l10` | last 5 / 10 games |
| situational | `split_gap` (home margin − road margin), `home_share_l5`, `streak` (signed) | `team_box_before` |
| previous season | `prev_off`, `prev_def`, `prev_net`, `prev_pace` | the same ridge over all of season − 1 |
| Torvik prior | `tv_adjoe`, `tv_adjde`, `tv_adjem`, `tv_adjt`, `tv_barthag`, `tv_wab` | `torvik_prev(season − 1)` |
| KenPom prior | `kp_adjo`, `kp_adjd`, `kp_adjem`, `kp_adjt` | `kenpom_prev(season − 1)`, absent for 2015–17 and 2021 |
| preseason | `recruit_points`, `recruit_rank`, `recruit_avg`, `recruit_points_247`, `portal_in`, `portal_net`, `portal_in_rating`, `ap_rank` | `preseason(season)` |
| *(blanked)* | `ret_min_share`, `prev_min` | in the schema, forced to NaN by `STRICT_RETURNING` — §5 |
| Massey | `massey_rank`, `massey_mean`, `massey_sd`, `massey_n` | `massey_asof(D)`, dead after season 2023 |

Context, one column each: `neutral`, `conf_game`, `rest_home`, `rest_away`,
`rest_diff`, `home_g5` / `away_g5` / `home_g10` / `away_g10` / `g5_diff` (the
3-games-in-5 spot and its ten-day equivalent), `days_stale`, `season_prog`,
`days_in`, `lg_off`, `lg_pace`, `lg_hca`, `lg_n`, `exp_poss`, `base_margin`,
`base_total`.

Possessions are `FGA − OR + TO + 0.475 × FTA`, averaged over the two teams' box
rows for the game. Games missing one of the two rows are dropped: no possession
estimate to average, and no opponent defensive-rebound count for OR%.

Two things in the brief's feature list are deliberately **not** here.
`preseason`'s returning-minutes columns were dropped — §5. And the individual
Massey systems were not used: the store serves only the consensus, the per-system
columns live in `massey_composite_<season>.parquet`, which the store does not
expose, and `consensus_rank` / `massey_mean` / `massey_stdev` / `n_systems` are
already the cross-system summary of exactly those columns. Reading the lake
directly, with a hand-rolled as-of filter, for a feature that duplicates one the
store already serves — and which is dead for four of the thirteen test seasons
anyway — is the wrong trade in the lane that is being audited for leakage.

---

## 2. How the leakage law is honoured

The brief warns that this lane is the classic leak amplifier, so the discipline is
structural rather than a promise.

**One invariant.** A snapshot taken at date `D` is a pure function of data
strictly before `D`. Everything arrives through `store.team_box_before(D)`,
`store.games_before(D)`, `store.massey_asof(D)`, `store.torvik_prev`,
`store.kenpom_prev` and `store.preseason`. `store.games` is never read;
`data/mbb/raw` is never opened directly.

**One code path.** `_featurize` builds the rows for games being predicted *and*
the rows trained on. Both come from the snapshot at **the Monday on or before the
game's date**:

* a game in window `[M, M+7)` being predicted uses the snapshot at `M`;
* that same game, once completed, re-enters the training set featurised from the
  snapshot at the same `M`, rebuilt from the same accessors.

A training row therefore carries exactly the information its own prediction row
carried: 0–6 days stale, matched in distribution, with `days_stale` handed to the
model as a feature so the trees can discount the back end of the week. There is
no path by which a training row knows something its prediction twin did not. §6
verifies this cell by cell.

**One direction.** Training history accumulates by walking a weekly clock forward
from `BOOT_START` (2010-11-01 — season 2011 is the first with a previous season of
box scores on disk) to the window being predicted, emitting rows week by week.
The clock only moves forward, so the whole thirteen-season run costs one snapshot
per basketball week, about 400 in total, rather than one per window per season.

**Dead feeds degrade, they do not guess.** A tree trained on populated columns
sends a *missing* value at predict time to whichever child holds more samples — a
coin flip in a model's clothing. `_dead_feed_mask` therefore NaNs a feed's columns
in the **training** matrix as well whenever that feed is not live for the test
season, so the trees never split on it at all. 2024–2027 run without Massey;
2015–2017 and 2021 run without KenPom.

**No lines, ever.** `store.market` is not called. The strings `spread_close` and
`total_close` appear in `gbm.py` only inside the docstring that says so.

---

## 3. Per-season results

The one full walk-forward, 67,056 games, 100 % predicted. `line` is the closing
line's own MAE on the lined subset of the same games; `reg` is `reg_model`, what
the model adds on top of the close.

| season | games | margin MAE | total MAE | winner % | line MAE | cal slope | reg | home bias | total bias |
|---|---|---|---|---|---|---|---|---|---|
| 2015 | 5,501 | **8.541** | 13.637 | 72.68 | 8.226 | 1.001 | +0.234 | −0.31 | −0.12 |
| 2016 | 5,471 | 8.764 | 13.957 | 72.62 | 8.379 | 1.009 | +0.064 | +0.17 | +2.37 |
| 2017 | 5,523 | 8.828 | 13.653 | 73.64 | 8.761 | 1.021 | +0.302 | +0.04 | −0.30 |
| 2018 | 5,541 | 8.932 | 13.860 | **74.08** | 8.728 | 0.968 | +0.231 | +0.03 | −0.16 |
| 2019 | 5,607 | 8.950 | 13.712 | 73.18 | 8.777 | 0.986 | +0.169 | −0.09 | −1.08 |
| 2020 | 5,331 | 8.970 | 13.481 | 72.67 | 8.749 | 0.967 | +0.160 | +0.10 | −0.23 |
| 2021 | 3,947 | 9.307 | 13.725 | 70.99 | 9.047 | 1.019 | +0.127 | −0.25 | −1.21 |
| 2022 | 5,475 | 8.849 | 13.217 | 72.69 | 8.640 | 0.979 | +0.266 | −0.33 | −0.48 |
| 2023 | 5,715 | 9.046 | 13.130 | 71.34 | 8.826 | 0.963 | +0.177 | +0.21 | +0.88 |
| 2024 | 5,727 | 9.045 | 13.273 | 71.66 | 8.873 | 1.027 | +0.255 | −0.30 | +0.66 |
| 2025 | 5,764 | 9.063 | 13.120 | 72.24 | 8.748 | 0.993 | +0.028 | +0.24 | +0.15 |
| 2026 | 5,752 | 9.233 | 13.857 | 71.84 | 9.002 | 0.986 | +0.174 | −0.22 | +0.92 |
| 2027 | 1,702 | 9.946 | 13.612 | 73.91 | 9.316 | 1.054 | +0.006 | +0.42 | +1.28 |
| **pooled** | **67,056** | **8.980** | **13.547** | **72.53** | 8.759 | 0.996 | **+0.173** | −0.04 | +0.18 |

2027 stops on 2026-12-11 and is all non-conference, where every model's error is
inflated — compare within a season, not across them.

ATS, betting the side the model prefers when it disagrees with the close by at
least the edge:

| edge | 0 | 2 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| record | 50.84 % | 51.50 % | 51.53 % | 53.66 % | 55.30 % |
| bets | 59,697 | 24,581 | 8,231 | 2,956 | 1,145 |

The 55.3 % at edge 8 should be read with harness.md §1(a) in hand: roughly 0.3 %
of lined games still carry a sign-flipped spread, and large model-vs-line
disagreements are where that contamination concentrates. It is not 1,145 bets of
alpha.

### Where the error is

Calibration slope sits at 0.996 pooled and never leaves 0.96–1.05, so the model
is neither systematically shrunk nor over-extended. The home bias is −0.04 points
pooled. The weak spot is **total points**: 13.547 against the line's 13.133 and
Torvik's 13.550 — level with Torvik, 0.41 behind the market. 2016 (+2.37 total
bias) is the clearest failure: the shot clock went from 35 to 30 seconds for that
season and scoring jumped league-wide, so the base projection's pace term, built
from a previous season played under the old clock, was low all November. The
residual parameterisation is what keeps that at +2.37 instead of much worse, but
it does not know a rule change is coming.

---

## 4. Feature importance

Permutation importance on a **held-out season**: the model is fitted once at the
season's first window with refits frozen, so no game it is scored on is in its
training data; each feature group is then shuffled across the whole season three
times and the rise in margin MAE recorded, in points. Home and away columns of
the same feature are permuted **together** — shuffling one side while leaving the
mirror intact understates both.

Residual mode puts the ratings inside the offset, so the first table measures what
each feature adds *on top of the ridge projection*. The second table repeats the
exercise with `RESIDUAL = False`, where the trees have to carry the signal
themselves, which is the view that actually ranks the engineered features.

**Held-out 2026, residual heads** — base MAE 9.245, 90 feature groups, top 14:

| group | Δ margin MAE (sd) | group | Δ margin MAE (sd) |
|---|---|---|---|
| `base_projection` | **+4.078** (0.089) | `margin_sd` | +0.006 (0.002) |
| `fg3_pct` | +0.028 (0.005) | `tv_adjem` | +0.006 (0.006) |
| `ap_rank` | +0.020 (0.006) | `fg3_rate` | +0.005 (0.001) |
| `recruit_rank` | +0.017 (0.002) | `recruit_points` | +0.005 (0.001) |
| `portal_in_rating` | +0.013 (0.006) | `sos_net` | +0.004 (0.001) |
| `prev_net` | +0.012 (0.003) | `off_l5` | +0.004 (0.001) |
| `def_sd` | +0.007 (0.003) | `home_share_l5` | +0.004 (0.001) |
| `efg_d` | +0.007 (0.003) | `adj_def` | +0.003 (0.001) |

`massey_*`, `ret_min_share` and `prev_min` all return **exactly 0.000** here,
which is the masking of §2 and §5 working: permuting a column the trees were never
allowed to split on cannot move anything.

**Held-out 2026, absolute heads** — `RESIDUAL = False`, base MAE 9.225. This is
the view that ranks the engineered features, because the trees have to carry the
rating themselves:

| group | Δ margin MAE | group | Δ margin MAE |
|---|---|---|---|
| `base_projection` | **+2.446** | `margin_sd` | +0.010 |
| `rec_net` (recency ridge) | +0.051 | `tov_r_d` | +0.007 |
| `sos_net` | +0.048 | `recruit_avg` | +0.006 |
| `tv_adjem` | +0.034 | `portal_in_rating` | +0.005 |
| `prev_net` | +0.022 | `win_pct` | +0.005 |
| `ap_rank` | +0.021 | `split_gap` | +0.005 |
| `recruit_rank` | +0.017 | `def_sd` | +0.004 |
| `fg3_pct` | +0.016 | `neutral` | +0.004 |

**Held-out 2019, residual heads** — base MAE 8.967, the season where Massey is
live: `base_projection` +3.360, **`massey_rank` +0.088**, `ap_rank` +0.015,
`fg3_pct` +0.014, `efg_d` +0.012, `recruit_rank` +0.008, `fg3_rate` +0.005,
`recruit_points` +0.005, `adj_net` +0.005, `rec_net` +0.004, `lg_hca` +0.004,
`adj_def` +0.004, `ftr_d` +0.004, `tov_r` +0.003, `prev_def` +0.003.

The Massey consensus is by a distance the most valuable single feature in the
seasons where it exists (+0.088 in 2019, more than four times the next group) and
simply unavailable from 2024 on — which is most of why the model's late seasons
are its weakest. Nothing replaces it: the whole of the rest of the feature set is
worth tenths of what one weekly consensus of ~70 rating systems was worth.

The honest summary: **the rating does the work and the boosting adds a
correction worth roughly a tenth of a point.** Permuting the whole base costs
2.6–4.1 points of MAE; the largest single engineered contributor costs 0.06. That
is the real finding of this lane — on team-level pregame features, a
gradient-boosted correction on top of a well-shrunk opponent-adjusted rating is
worth something, but it is worth tenths, not points, and anyone reporting a GBM
that improves on its own rating by more than that should check their as-of
discipline before celebrating.

Two groups never appear because they were deliberately silenced: the
returning-minutes family (§5) and, from 2024 on, Massey.

---

## 5. What was tested and what shipped

Everything was graded on the three development seasons **2016, 2019, 2023**
(16,793 games) and nothing else. Pooled dev margin MAE, with the closing line's
own figure on the same games as the fixed reference (**8.692**).

The order matters: a mid-run refactor of the early-stopping search (per-head
rather than on the summed error of both heads, plus re-searching only when the
training set grows) shifted the baseline by about +0.02, so the two blocks below
are not directly comparable across the rule.

| # | lever | margin | total | verdict |
|---|---|---|---|---|
| A | heads on margin + total, absolute targets | 8.852 | 13.644 | first working version |
| C | …boosting the **residual** off the ridge projection | 8.862 | 13.598 | **adopted** (see below) |
| I | …+ recency ridge, `days_stale`, corrected home court, dead-feed masking | 8.877 | 13.599 | adopted |
| J | I with 63-leaf trees, `min_samples_leaf` 40 | 8.890 | 13.616 | rejected |
| K | I with season half-life 4 instead of 7 | 8.879 | 13.598 | no effect |
| L | I refitting every 28 days instead of 56 | 8.876 | 13.581 | **adopted** |
| M | I with **home / away** heads instead of margin + total | 8.937 | 13.603 | **rejected — the clearest result on the board** |
| N | I without the residual (absolute targets) | 8.867 | 13.636 | see below |
| *— early-stopping refactor —* | | | | |
| V | baseline after the refactor | 8.898 | 13.592 | reference for the rows below |
| O | no recency ridge | 8.898 | 13.622 | kept — neutral on margin, better on total, and it is the 4th-ranked feature in the absolute view |
| P | `loss="absolute_error"` on both heads | 8.888 | 13.611 | rejected, see below |
| Q | ridge λ = 10 | 8.898 | 13.592 | **invalid** — the patch never reached the function; see below |
| R | learning rate 0.03 | 8.898 | 13.607 | no effect |
| S | 15-leaf trees | 8.891 | 13.624 | rejected |
| T | `l2_regularization` 10 | 8.897 | 13.621 | rejected |
| U | **strict returning minutes** (family dropped) | 8.926 | 13.595 | **adopted** — see below |
| W | U + validation tail 0.15 | 8.914 | 13.595 | **adopted** |
| X | U + patience 4 | 8.926 | 13.606 | no effect (never bound) |
| Y | U + refit every 28 days | 8.920 | 13.569 | adopted |
| Z | U + tail 0.20, patience 4 | 8.916 | 13.603 | rejected |
| AA | U + tail 0.15 + refit 28 | **8.908** | 13.573 | the shipped configuration |
| AB | U + tail 0.25 | 8.911 | 13.621 | rejected |
| AC | AA + the Massey staleness fix | **8.922** | 13.565 | **shipped** — see §6 |
| AD | AC with ridge λ = 4 | 8.914 | 13.589 | 0.009 better, left on the table |
| AE | AC with ridge λ = 10 | 8.921 | 13.577 | flat |
| AF | AC with ridge λ = 16 | 8.944 | 13.570 | over-shrunk |

### The decisions worth defending

**Margin + total heads beat home + away by 0.06.** The largest single effect in
the table, and in the expected direction: a margin head gets to spend all its
capacity on the quantity being graded, while two score heads each have to model
the pace-and-era level as well, and their errors are strongly correlated so the
difference inherits both.

**The residual stayed even though it did not help the dev margin.** C is 0.010
*worse* than A on margin and 0.046 better on total, and N (no residual) is 0.010
better than I. All inside noise on 16.8k games. It shipped anyway, for a reason
the dev seasons cannot show: 2016, 2019 and 2023 are all *interior* seasons,
trained on neighbours sharing their scoring environment. The seasons where
absolute heads must fail are the edges — 2015, trained only on 2011–2014, and
2026–2027, where league offensive efficiency sits well above most of the training
mass. Choosing on three interior seasons and then running thirteen is choosing on
the easy cases. The one piece of corroboration available: 2015, the season with
the thinnest and most distant training set, came in at 8.541 — the model's best
season, and only 0.10 behind Torvik there.

**Strict returning minutes cost 0.028 and were dropped anyway.**
`preseason()`'s `ret_min_share` uses `ret_basis == "played"` for every season
before 2025 — "who returned" is decided from who records minutes in that season
*at all*, so a player who never suits up is counted as gone, which nobody knew in
September. harness.md §5 documents the leak and says a strict model may drop the
feature. Permutation importance on a held-out 2016 made `ret_min_share` the
single largest engineered contributor at **+0.062** points of margin MAE, against
+0.020 for the next one — a preseason roster-continuity number out-earning every
efficiency feature is the shape of a feature living off information it should not
have. Dropping it (U vs V) cost **+0.028** pooled dev MAE. That is the price of
the leakage law and it was paid: without it this report would claim about 8.95
pooled, and the claim would be contaminated.

**`absolute_error` loss was rejected despite matching the metric.** 8.888 against
the 8.898 baseline — a 0.010 gain, inside noise — for 122 s against 86 s, and it
pushed total bias from +0.69 to +1.39 because a median-fitting head on the total
drifts away from the mean the metric is scored against. Squared error with
early stopping kept.

**The λ sweep was botched once and is flat anyway.** The first attempt patched
`gbm_helpers.RIDGE_LAM`, but `lam` is a *default argument* of `ridge_offdef`, so
the patch never reached the function and the "λ = 10" run silently reproduced the
baseline to four decimal places — which is how it was caught. Re-run properly by
rebinding `__defaults__`, the curve is flat from 4 to 10 (8.914 / 8.922 / 8.921)
and rises at 16 (8.944). λ = 4 is 0.009 better than the shipped λ = 6, inside
noise, and was **not** adopted: the full run had already been made and the brief
allows one. Left on the table and recorded here rather than quietly re-run.

### Negatives, kept so they are not re-tried blindly

* **Wider or narrower trees both lose.** 63 leaves +0.013, 15 leaves +0.014
  against 31. The feature set is wide (179) and shallow interactions are all
  there is.
* **Learning rate, L2, season half-life, patience: all inert.** Four levers, none
  worth more than 0.003. The early-stopped iteration count absorbs them.
* **The one hyperparameter that mattered was the validation tail**, 0.08 → 0.15,
  worth 0.012 — because with 0.08 the tail is ~5k games and the iteration count it
  picks is noisy, not because 15 % is magic. 0.20 and 0.25 are no better.
* **Refitting more often is nearly free and nearly worthless.** Every 28 days
  instead of 56 buys 0.005 for 16 % more runtime. Adopted only because the budget
  allowed it.
* **The recency-weighted ridge correlates 0.991 with the plain one** in February
  and looked like dead weight; removing it was neutral on margin and worse on
  total, and the absolute-heads importance table puts `rec_net` fourth. Kept, but
  it is nothing like a 30-day-form breakthrough.
* **Antisymmetric augmentation was considered and not built.** Mirroring each
  training game (swap the sides, negate the margin) is only exact if the model
  also carries a "the listed home team is actually the visitor" sign, because the
  home-court term in the base has to flip with it. The extra feature and the
  doubled training matrix were not obviously worth it next to the measured size of
  the whole boosting correction.
* **Torvik's own current-season pregame projection (`torvik_sked`'s `pre_*`) was
  not used**, though the store serves it and labels it safe. The `results` blob it
  is parsed out of does not exist until the game has been played, so a live model
  would not have the number; and using the `b_torvik_sked` baseline's output as a
  feature would make this entry a wrapper around it rather than a model.

---

## 6. Self-audit

The brief asked for a hard audit on the grounds that a GBM is the classic leak
amplifier. Four checks, two of them mechanical, plus the bug the audit found.

**(a) Train/serve identity — passed.** Every game of season 2019 was featurised
twice, once as a prediction row at its window start and once as a training row
after the walk moved past it, and all 179 feature columns plus the two base-projection offsets compared
cell by cell, NaN-aware (5,607 x 181 = 1,014,867 cells):

```
[1] train/serve overlap: 5607 games of season 2019
[1] mismatching cells: 0 of 1014867
```

**(b) Future-insensitivity — passed.** Truncate the game table at 2019-01-14,
re-run the season, and compare predictions for games *before* the cut against the
untruncated run:

```
[2] games before the cut compared: 2700; max |delta| home 0 away 0
```

Bit-identical. If anything in the pipeline reached forward, these would diverge.
Scope: this exercises the `games_before` path — labels, rest, schedule density,
weekly batching. The `team_box_before` path is date-filtered inside the store and
is covered by `tests/test_exp.py`'s as-of boundary tests instead.

**(c) No market data — passed.**
`grep -n 'market|spread|total_close' src/hoops/exp/models/gbm*.py` matches only
the two docstring lines that state the model does not use them.

**(d) It does not beat the close.** 8.980 against 8.759, 0.22 adrift, with a
calibration slope of 0.996 and a `reg_model` of +0.173 (t = 11.1). That is the
profile of a model that is genuinely informative and genuinely not clairvoyant —
which, in this lane, is the result to want.

### The bug the audit found: `massey_asof` does not go empty

harness.md §4 and the `Store.massey_asof` docstring both state that after season
2023 the accessor "returns an **empty frame** with the same columns". **It does
not.** It returns *the latest dated week strictly before the date you ask for*,
and once the archive stops there is always such a week — so every date in
2024–2027 is served the final 2023 week:

```
2023-01-09  rows 363  as_of 2023-01-08   season 2023
2024-01-08  rows 363  as_of 2023-03-12   season 2023
2026-11-09  rows 363  as_of 2023-03-12   season 2023
```

Stale data is the opposite of a leak, but it is still a wrong value, and it meant
`_dead_feed_mask`'s emptiness check never fired for Massey: the first full run was
scored with three-year-old rankings presented as current for four of thirteen test
seasons. `massey_staleness()` now checks the served row's own `as_of`, the
snapshot drops the family past `MASSEY_STALE_DAYS = 45` — which also, correctly,
leaves Massey NaN in early November of *every* season, before anyone has published
a current-season composite — and `_dead_feed_mask` blanks the columns in the
training matrix for any season whose newest available week predates that season's
start. Two unit tests pin the behaviour.

**This is why there are two full runs**, against a brief that asked for one. The
first scored **8.967** pooled; the corrected one scores **8.980**. The fix is
worth +0.042 in 2024 (9.087 → 9.045) and costs a little in the Massey-live
seasons, where early-November rows lost a feature they used to have. The shipped
number is the corrected one: a model that feeds itself March-2023 rankings in
December 2026 is not 0.013 better, it is wrong and lucky. Both numbers are printed
here rather than only the flattering one.

Anyone else in the bake-off who read `massey_asof` as documented and masked on
`len() == 0` has the same silent staleness in their 2024–2027 features.

### Reproducing the audits

Both run out of the public surface of the module — no extra script is shipped.

```python
from hoops.exp import games as G, harness as Hn
from hoops.exp.store import Store
from hoops.exp.models import gbm

games = G.load(); games["date"] = games["date"].astype("datetime64[ns]")

# (a) train/serve identity: collect a season's served rows, walk one more window
# so those games re-enter training, compare X[ALL_COLS] for the shared game ids
m, X, y = gbm.collect_season(2019, games=games)     # freeze=True -> held out
store = Store(games); store.set_now(Hn.windows(games, 2020)[0][0], 2020)
m.keep_X = False; m._advance(store)                 # re-emits 2019 as training rows

# (b) future-insensitivity
full  = Hn.run("gbm", (2019,), games, verbose=False)
part  = Hn.run("gbm", (2019,), games[games["date"] < "2019-01-14"], verbose=False)
# compare pred_home/pred_away for game_ids dated before the cut -> must be identical

# feature importance, as in section 4
gbm.permutation_importance(season=2026, n_repeats=3)
```

---

## 7. Leaderboard row

```
model  seasons    games  pred%  margin  total   score  winner  cal    resid  line   corr   reg_model(se)
gbm    2015-2027  67,056 100.0  8.980   13.547  8.167  72.53   0.996  11.401 8.759  0.944  0.173 (0.016)
```

ATS 50.84 / 51.53 / 55.30 at edges 0 / 4 / 8. Runtime 302 s for the full
thirteen-season walk-forward, of which roughly a third is the 2011–2014
bootstrap that fills the training set before the first test season opens.
