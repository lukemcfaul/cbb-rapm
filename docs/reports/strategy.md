# Strategy — combining the model gap, reliability filters and absences

`edges.md` asked whether a model-vs-line disagreement is bettable and answered
no. This report asks the follow-up: **does the combination buy anything the
parts do not?** It composes a grammar of 11,278 strategies of the form

> bet when **[adjusted model gap vs the line] ≥ X**, subject to
> **[reliability filters]**, incorporating **[injury / absence information]**

grades them under `edges.md`'s protocol — expanding-window walk-forward
selection, date-clustered bootstraps, a White/Hansen reality check priced for
the family actually searched, the mirrored-line and neutral-orientation screens
always on, era and line-source stratification — and ships a pre-committed
rulebook.

Built 2026-12-12. Code: `src/hoops/exp/strategy.py` (imports
`hoops.exp.edges`; modifies nothing). Tests: `tests/test_exp_strategy.py` (32,
synthetic). Inputs: `data/mbb/exp/edges_panel.parquet`, `games.parquet`,
`absences.parquet`, `preds_{ensemble,bayes,stackratings,pbox_blind,pbox_fore,rapm_blind}.parquet`.
Artefacts: `strategy_{panel,diag,sweep,reality,walkforward,selected,bets,interactions}.parquet`
and `strategy_summary.json`.

```bash
cd src
python3 -m hoops.exp.strategy panel      #  2 s   67,056-game panel + availability
python3 -m hoops.exp.strategy diag       #  1 s   the |spread| reliability table
python3 -m hoops.exp.strategy sweep      # 37 s   11,278-config sweep + reality check
python3 -m hoops.exp.strategy select     # 11 s   the honest walk-forward path
python3 -m hoops.exp.strategy report     # 11 s   interactions, staking, the rulebook
python3 -m hoops.exp.strategy today --date 2026-12-05
python3 -m pytest tests/test_exp_strategy.py -q
```

> **FORESIGHT WARNING, and it governs the whole report.** Availability here is
> derived from the box score of the game being predicted (`absences.parquet`
> and `preds_pbox_fore.parquet`), which `foresight-infra.md` §1 defines as a
> deliberate leak. Every signal named `sca`, `adj`, `abs` or `agr` is therefore
> **not out of sample**, and no number attached to one is a live expectation
> without a real pregame injury desk. The config names carry the mark so no
> table can hide it; §4 reports the leak-free families separately and they are
> the honest answer to "what can you bet knowing only the line and the models".

---

## 0. The answers, up front

**1. The 15-point hypothesis is half right, and the half that is right is not
the half the user proposed.** The models *are* unreliable on big spreads — in
the live era their accuracy deficit against the line grows monotonically from
+0.07 points of MAE at |spread| 0–3 to **+0.21 at 15–20 and +0.27 at 20+**, their
incremental information collapses to **−0.11 (t = −0.76) at 15–20**, and they
miss big favourites low by **+1.82 points of bias at 20+** against the line's
+0.44. But **as a betting filter, on its own, the ceiling is worth nothing**:
pre-committed, bet the core-3 gap at ≥4 points and the win rate is 53.91 % with
no ceiling and 53.89 % at |spread| ≤ 15 pooled. The honest walk-forward path,
run twice over the identical leak-free grammar with and without a ceiling
available, goes **51.80 % (1,006 bets) with a ceiling and 52.38 % (1,231)
without**. Where the ceiling earns its keep is *in combination* (§5.3): added on
top of the direction-agreement gate it is worth **+3.8 points of win rate**, and
the walk-forward selector chooses `sprd12` in **eight seasons out of eight**.

**2. No leak-free strategy clears break-even honestly, which reproduces
`edges.md`.** The best honest leak-free family is **53.30 % on 1,242 bets,
[50.65, 55.85] date-clustered, +1.7 % ROI — and 52.01 % with −0.7 % ROI in the
live era.** The leak-free reality check does not survive in any segment
(p = 0.38 pooled, 0.83 live).

**3. Absence-adjusting the model gap does *not* rescue model-edge betting as a
point correction — but gating on absence *agreement* does, and that is the
report's finding.** Adding the availability adjustment to a model gap at matched
threshold and matched filters raises the in-sample win rate in 87.4 % of 2,452
matched config pairs, by a mean of **+0.70 points** — but honestly, the
`model_adj` family lands at 54.08 % pooled and **52.40 % in the live era**, no
better than raw. The adjustment moves the number and does not move the money.
What works is treating availability as a **gate**: require the availability
signal to fire at ≥ 0.5 points *and point the same way as the model gap*.

| honest family (half-life also chosen walk-forward) | bets | win % | clustered 95 % CI | ROI | live era 2024–27 |
|---|---|---|---|---|---|
| **agreement gate** | **466** | **61.90** | **[57.39, 66.09]** | **+18.0 %** | **61.96 % (163), +18.3 %** |
| combined grammar, any family | 1,038 | 57.81 | [54.82, 60.82] | +10.2 % | 56.48 % (301), +7.8 % |
| absence signal alone | 714 | 56.96 | [53.36, 60.48] | +8.7 % | 55.78 % (398), +6.5 % |
| model gap + scalar | 1,123 | 56.15 | [53.78, 59.81] | +7.1 % | 52.94 % (425), +1.1 % |
| model gap + scalar + 0.17·player | 1,110 | 54.08 | [52.22, 58.30] | +3.2 % | 52.40 % (479), +0.0 % |
| **leak-free, any family** | **1,242** | **53.30** | **[50.65, 55.85]** | **+1.7 %** | **52.01 % (423), −0.7 %** |
| leak-free, no |spread| ceiling | 1,231 | 52.38 | [49.53, 55.27] | −0.0 % | 50.38 % (520), −3.8 % |
| leak-free, |spread| ceiling | 1,006 | 51.80 | [48.76, 55.01] | −1.1 % | 51.37 % (255), −1.9 % |
| probability framing `Φ(gap/sd)` | 3,341 | 51.78 | [50.05, 53.53] | −1.1 % | 50.80 % (1,683), −3.0 % |

**4. The agreement gate is the first thing in this repo's betting work to
survive a multiple-testing-corrected test.** Its reality-check p-values are
**0.0010 pooled, 0.0035 in the live era and 0.0000 on the multi-book SBRO
tier** — it survives in every segment, which is exactly what `edges.md` §3.4's
pooled-only survivor did not do. The best configuration's z of 4.94 also clears
Bonferroni for 336 configs (4.36).

**5. It passes the acid test, which nothing in `edges.md` did.** On its own
473-bet subset the absence-adjusted model is **0.40 points of MAE *more*
accurate than the closing line** (8.258 vs 8.653), and the incremental
regression on that subset reads **`reg_model` = 0.709 (t = 5.31)** against
`reg_line` = 0.251 — the model is the *dominant* forecast there, where on the
full lined panel the same model is the junior partner (0.409 vs 0.623). This is
the opposite sign to every strategy in `edges.md` §7.2, where the best bet
subset showed the model +0.13 worse and the worst +3.23 worse.

**The rulebook (§8):** bet the side of
`(mean of ensemble/bayes/stackratings) + (−5.94 × net absent minute share) +
(0.170 × pbox player delta) − (−spread_close)` when that number is **≥ 3
points**, the **|spread| ≤ 12**, and the availability term alone is **≥ 0.5
points pointing the same way**. ~58 bets a season, honest 61.90 %
[57.39, 66.09], flat units. It needs an injury desk, and every caveat in §10
applies.

---

## 1. The frame

### 1.1 What is new relative to `edges.md`

`edges.md` swept 776 configurations over fourteen edge sources, three context
filters and ten thresholds, plus a residual learner. It did **not** have
availability information, it did not sweep a |spread| ceiling or a cold-start
gate, and it did not compose filters. This module adds exactly those four
things and nothing else. Everything procedural is imported:

| imported from `hoops.exp.edges` | what it does here |
|---|---|
| `grade`, `WIN_PROFIT`, `BREAKEVEN` | the -110 arithmetic; break-even 52.3810 % |
| `shrunk`, `decay_weights`, `MIN_SEL_BETS`, `SHRINK_K` | the walk-forward selection objective |
| `clopper_pearson`, `max_drawdown`, `metrics_from_tally` | exact intervals, drawdown, per-config metrics |
| `_cluster_ci`, `_reality_check`, `ledger_metrics` | date-clustered bootstrap and White/Hansen |
| `path_summary`, `honest_strata`, `meta_ledger` | pooling and stratifying an honest path |
| `flip_suspect`, `orient_suspect` | the two data screens, **unconditional here** |
| `load_panel` | the 67,056-game base panel, read as an artefact |
| `tally` | pinned against this module's sparse accumulator in the tests |

The only machinery written here is a sparse-indicator tally
(`tally_sides`), because a 11,278-config sweep needs the per-date matrices to be
one matrix product rather than 11,278 `np.add.at` calls;
`test_tally_sides_matches_edges_tally_exactly` asserts the two agree element for
element on a random synthetic panel, which is what licenses reusing every
downstream `edges.py` statistic.

### 1.2 The panel

67,056 D1-vs-D1 games, 2015–2027, of which **59,895 carry a closing spread** and
**251 are removed by the two screens** (0.42 %). Availability columns, joined
from `absences.parquet` with `season_over` rows dropped per `foresight-infra.md`
§4.2:

| column | meaning |
|---|---|
| `abs_share_{home,away}` | summed trailing minute share of that side's absent rotation players |
| `net_abs_share` | home share − away share; the regressor of `foresight-infra.md` §4.3 |
| `best_rank_{home,away}` | best trailing rank among the absent, 99 when nobody is out |
| `so3` | **one-sided top-3 absence** — one side is missing a top-3 minute-eater and the other is not. 6,509 games (9.71 %). This is `player-box.md` §6's population exactly. |
| `soany` | one-sided *rotation* absence (any rank). 12,829 games (19.13 %) |
| `so45` | one-sided rank-4/5 absence with no top-3 absence either side. 5,742 games |
| `short_side` | +1 when home is the shorthanded side, −1 when away, 0 otherwise |
| `player_delta` | `pbox_fore` margin − `pbox_blind` margin: the whole player-specific availability adjustment, in points of home margin |
| `scalar_adj` | `−5.94 × net_abs_share` |
| `gb_{home,away}`, `min_gb` | completed D1 games this season before this one — the cold-start gate |
| `resid_sd` | walk-forward sd of (actual − line) by |spread| bucket, for the probability framing |

### 1.3 The strategy grammar

A **signal** is always a signed number in points of home margin: positive means
"the home side is worth more than the market says". The bet is `sign(signal)`
when `|signal| ≥ X`. That one convention makes model gaps, the minute-share
scalar and the player-specific impact a single grammar.

| signal | definition | leak-free? |
|---|---|---|
| `raw:<src>` | `m_src − line_m`, src ∈ {ensemble, bayes, stackratings, cons3, rapm_blind} | **yes** |
| `sca:<src>` | `raw + (−5.94 × net_abs_share)` | no |
| `adj:<src>` | `sca + 0.170 × player_delta` — `player-box.md` §5's `line + scalar + 0.17·player`, never `line + player` | no |
| `abs:scalar` | `−5.94 × net_abs_share` alone | no |
| `abs:player` | `player_delta` alone — the 61 % star-out selector's impact signal, signed | no |
| `abs:combo` | `scalar + 0.170 × player_delta` | no |
| `prob:<src>` | `P(cover) = Φ(gap / resid_sd)`, threshold on the probability | `raw` variant yes |

`cons3` is the mean edge of the three models `bakeoff.md` ranked 1-2-3 pooled.
`rapm_blind` exists only for 2024–2027 (`player-stint.md` §1) and is in the
space so the month-gated RAPM hypothesis is priced; it never wins a selection.

**Filters**, each swept as a dimension and combined into 42 enumerated
conjunctions for model signals, 17 for absence signals and 17 for the
probability framing:

* |spread| ceilings `sprdlo` (≤6), `sprd9`, `sprd12`, `sprd15`, `sprd20`;
* season phase `nov`, `nonov`, `janon` (January onward);
* cold start `mg5`, `mg10` (both sides have ≥5 / ≥10 completed games);
* context `nonneutral`, `nonconf`, `lowtot`, `hitot`, `multibook`, `singlebook`;
* availability cuts `so3`, `soany`, `so45`;
* **direction consensus** `k` ∈ {2, 3} of the three core models agreeing with
  the bet side;
* **the agreement gate** `agr` ∈ {0.5, 1.0}: the availability signal
  `scalar + 0.17·player` must itself exceed that many points **and** point the
  same way as the model gap. Searched on two sources (`ensemble`, `cons3`) and
  twelve filter conjunctions, which is how its multiple-testing price stays
  payable.

**11,278 configurations** in total: **10,632** model-gap (3,544 each of `raw`,
`sca`, `adj`), **238** probability-framing and **408** absence-only; of the
model-gap configs, **1,152** carry the agreement gate. Every filter is part of the swept space,
not a post-hoc discovery, so both the reality check and the walk-forward
selector have to pay for them.

### 1.4 Staking

Flat one unit at -110 throughout, and a **Kelly-lite** alternative where the
stake is `clip(|signal|, X, 6) / mean(...)`, normalised so the mean stake is one
unit — the flat and staked ledgers therefore risk the same total and their ROIs
are comparable. ROI is profit ÷ **units staked**. §6.3 prices it.

---

## 2. The |spread| reliability diagnostic

This section exists because the user proposed a filter and the right order is to
establish *where* the models are unreliable before trusting it. The control that
makes the table readable is the line's own column: absolute error rises with the
spread for everybody, so only the **difference** is informative.

`model_minus_line` is ensemble MAE − closing-line MAE (positive = the model is
worse). `model_bias` is mean (actual − predicted), so positive means the model
projects the home side too low. `reg_model` is `actual ~ 1 + line + model`.
`ats4` is the win rate of betting the ensemble's disagreement at ≥4 points.
Screens on.

### 2.1 Pooled, 2015–2027

| |spread| | n | model MAE | line MAE | **model − line** | model bias | line bias | resid sd | `reg_model` (t) | ATS x≥4 |
|---|---|---|---|---|---|---|---|---|---|
| 0–3 | 12,235 | 8.788 | 8.753 | **+0.034** | −0.06 | +0.04 | 10.93 | 0.269 (4.84) | 54.74 % (464) |
| 3–6 | 15,585 | 8.789 | 8.697 | +0.092 | −0.16 | −0.08 | 11.00 | 0.153 (3.13) | 51.68 % (594) |
| 6–9 | 11,691 | 8.632 | 8.556 | +0.076 | −0.38 | −0.20 | 10.98 | 0.275 (4.89) | 55.06 % (405) |
| 9–12 | 7,410 | 8.522 | 8.446 | +0.075 | −0.12 | +0.13 | 10.86 | 0.260 (3.88) | 60.39 % (308) |
| 12–15 | 4,818 | 8.616 | 8.512 | +0.103 | −0.09 | +0.18 | 11.00 | 0.219 (2.65) | 56.88 % (218) |
| **15–20** | 4,145 | 9.174 | 9.083 | +0.091 | +0.17 | +0.50 | 11.53 | 0.222 (2.72) | 54.17 % (312) |
| **20+** | 3,760 | 9.969 | 9.860 | **+0.109** | **+1.31** | +0.57 | 12.32 | 0.192 (2.52) | 52.90 % (518) |

Pooled, the hypothesis is **not supported**. The accuracy deficit is flat at
0.03–0.11 across every bucket, `reg_model` is positive at t > 2.5 everywhere
including 20+, and the ATS column has no cliff. The one real pooled signal is
the **bias at 20+**: the models project big home favourites 1.31 points too low
where the line is 0.60 too low, i.e. **the models under-rate blowouts by about
0.7 points more than the market does**. That is a calibration fact, not a
reliability collapse.

### 2.2 By era — where the hypothesis becomes true

| |spread| | 2015–2019 `model−line` / `reg_model` (t) / ATS x≥4 | 2020–2023 | **2024–2027** |
|---|---|---|---|
| 0–3 | +0.004 / 0.410 (4.38) / 60.0 % | +0.025 / 0.331 (3.23) / 50.7 % | **+0.075 / 0.085 (0.91) / 53.1 %** |
| 3–6 | +0.097 / 0.244 (3.08) / 50.5 % | +0.065 / 0.200 (2.31) / 54.2 % | +0.118 / 0.005 (0.06) / 50.5 % |
| 6–9 | +0.031 / 0.456 (5.20) / 57.7 % | +0.119 / 0.117 (1.15) / 48.5 % | +0.084 / 0.210 (1.98) / **59.0 %** |
| 9–12 | +0.035 / 0.430 (4.02) / 64.7 % | +0.129 / 0.093 (0.78) / 62.1 % | +0.066 / 0.227 (1.83) / 53.6 % |
| 12–15 | +0.034 / 0.423 (3.23) / 59.1 % | +0.146 / 0.154 (1.04) / 55.2 % | +0.142 / 0.014 (0.09) / 55.6 % |
| **15–20** | +0.040 / 0.396 (3.10) / 61.2 % | +0.040 / 0.323 (2.15) / 53.9 % | **+0.213 / −0.114 (−0.76) / 46.0 %** |
| **20+** | −0.011 / 0.258 (1.81) / 55.6 % | −0.000 / 0.238 (1.61) / 57.1 % | **+0.269 / 0.080 (0.66) / 49.2 %** |

**In the live era the hypothesis is supported, and only there.** The deficit
grows monotonically above 12 points (+0.14 → +0.21 → +0.27), the incremental
information goes to zero and then negative, and betting the disagreement at 15–20
goes **46.0 % on 100 bets** and at 20+ **49.2 % on 250**. The live-era bias at
20+ is **+1.82 against the line's +0.44** — the models are a point and a half
short on blowouts and the market is not.

In 2020–2023 the hypothesis is *inverted*: the 15–20 bucket carries
`reg_model` 0.323 at t = 2.15 and the 20+ bucket is the era's most accurate
relative to the line (−0.000). So this is a **regime fact about 2024-onward, not
a structural property of the models.**

One caution on the table: `cal_slope` within a |spread| bucket (0.40 at 0–3 in
the live era, ~1.00 above 6) is attenuated by construction — conditioning on the
line truncates the predictor's variance to mostly noise — so it is reported in
`strategy_diag.parquet` but should not be read as "the models are badly
calibrated on pick'ems".

### 2.3 The filter, pre-committed

Bet the `cons3` raw gap at ≥4 points, screens on, with and without ceilings:

| segment | all |spread| | ≤15 | ≤12 | **>15 only** |
|---|---|---|---|---|
| pooled | 53.91 % (2,749) | 53.89 % (1,813) | 53.52 % (1,633) | 53.95 % (936) |
| 2015–2019 | 56.32 % (760) | 55.99 % (593) | 55.45 % (532) | 57.49 % (167) |
| 2020–2023 | 55.36 % (831) | 53.42 % (584) | 53.35 % (523) | **59.92 % (247)** |
| **2024–2027** | 51.30 % (1,158) | **52.36 % (636)** | 51.90 % (578) | **50.00 % (522)** |

Pooled, the ceiling is worth **−0.02 points of win rate**. In the live era it is
worth **+1.06**. In 2020–2023 it costs **4.6**. A filter whose sign flips by era
and whose pooled value is zero is not a filter you pre-commit to on its own —
§5.3 is where it earns a place.

---

## 3. The in-sample sweep — exploratory, and labelled as such

Everything in this section was chosen by looking at the answer. It is here
because §4's honest numbers only mean something next to it, and because the
reality check is what prices the search.

### 3.1 Top configurations, pooled, screens on, ≥300 bets

| rank | config | bets | W–L | win % | exact 95 % CI | clustered CI | ROI |
|---|---|---|---|---|---|---|---|
| 1 | `sca:ensemble:x2:sprd12:agr1` | 339 | 220–114 | **65.87** | [60.51, 70.94] | [60.58, 70.78] | +25.4 % |
| 2 | `adj:ensemble:x2:sprd12:agr1` | 433 | 281–147 | 65.65 | [60.94, 70.15] | [60.63, 70.10] | +25.0 % |
| 3 | `raw:ensemble:x1:sprd12:agr1` | 326 | 211–111 | 65.53 | [60.06, 70.71] | [59.98, 70.73] | +24.8 % |
| 4 | `raw:ensemble:x1:sprd15+soany:agr1` | 355 | 227–123 | 64.86 | [59.60, 69.86] | [59.30, 69.99] | +23.5 % |
| 5 | `raw:ensemble:x1:sprd15:agr1` | 370 | 236–129 | 64.66 | [59.51, 69.56] | [59.25, 69.55] | +23.1 % |
| 6 | `sca:ensemble:x2:sprd15:agr1` | 390 | 248–136 | 64.58 | [59.57, 69.37] | [59.56, 69.70] | +22.9 % |
| … | | | | | | | |
| **11** | **`adj:cons3:x3:sprd12:agr0.5`** — *the rule §8 settles on* | **473** | 299–168 | **64.03** | [59.49, 68.38] | [59.62, 68.25] | +21.9 % |
| 12 | `adj:ensemble:x2:sprd15:agr1` | 492 | 311–175 | 63.99 | [59.55, 68.27] | [59.36, 68.29] | +21.9 % |

Ranks 7–10 are `sca:ensemble:x2:sprd15+soany:agr1` (64.42 %, 377),
`sca:ensemble:x2:sprd15+mg5:agr1` (64.27 %, 353),
`adj:ensemble:x2:sprd15+soany:agr1` (64.18 %, 475) and
`sca:cons3:x2:sprd12:agr1` (64.15 %, 325). **Every one of the top twelve carries
the agreement gate**, and every one carries a |spread| ceiling of 12 or 15. The best **leak-free**
pooled configuration is `raw:stackratings:x6:sprd15+nov` at 59.74 % on 231 bets,
and the best **absence-only** is `abs:combo:x1.25:so3+singlebook` at 60.80 % on
324.

### 3.2 Live era 2024–2027

| config | bets | win % | ROI |
|---|---|---|---|
| `adj:ensemble:x1:sprd15+soany:agr1` | 336 | **63.69** | +21.6 % |
| `adj:ensemble:x1:sprd15+mg5:agr1` | 322 | 63.35 | +21.0 % |
| `adj:ensemble:x1:sprd12:agr1` | 313 | 62.94 | +20.2 % |
| `abs:combo:x1.25:so3+nonneutral` | 301 | 61.79 | +18.0 % |
| **best leak-free:** `raw:ensemble:x4:janon` | 232 | **57.33** | +9.5 % |

The live-era optimum shifts to a **lower model threshold with a harder gate**
(`x1` with `agr1` rather than `x3` with `agr0.5`) — the market has tightened on
the model gap and the gate is carrying more of the work.

### 3.3 Reality check — White/Hansen, date-clustered, 2,000 resamples

The statistic is `win% − 52.381 %` for every config with ≥200 decided bets;
dates are resampled, the sweep recomputed, each config centred on its observed
statistic, the maximum taken. `rc_p` is the share of resamples whose centred
maximum beats the observed maximum. **Run per searched family**, so the
multiple-testing price is paid at the granularity a reader would actually use.

| segment | family | configs | best config | win % (bets) | naive p<0.05 | expected | best z | Bonferroni z | **rc p** | survives |
|---|---|---|---|---|---|---|---|---|---|---|
| pooled | all | 8,065 | `sca:ensemble:x2:sprd12:agr1` | 65.87 (334) | 1,205 | 403.2 | 4.94 | 4.37 | **0.0050** | **yes** |
| pooled | **agreement gate** | 336 | `sca:ensemble:x2:sprd12:agr1` | 65.87 (334) | 334 | 16.8 | 4.94 | 3.62 | **0.0010** | **yes** |
| pooled | absence only | 330 | `abs:combo:x1.25:so3+singlebook` | 60.80 (324) | 150 | 16.5 | 3.04 | 3.61 | **0.0240** | **yes** |
| pooled | model + adj | 2,371 | `adj:stackratings:x5:soany:k3` | 59.49 (237) | 350 | 118.6 | 2.19 | 4.10 | 0.4615 | no |
| pooled | model raw | 2,416 | `raw:stackratings:x6:sprd15+nov` | 59.74 (231) | 99 | 120.8 | 2.24 | 4.10 | 0.3825 | no |
| pooled | **leak-free** | 2,535 | `raw:stackratings:x6:sprd15+nov` | 59.74 (231) | 102 | 126.8 | 2.24 | 4.11 | **0.3825** | **no** |
| **2024–2027** | agreement gate | 196 | `adj:cons3:x2:all:agr1` | 64.25 (221) | 82 | 9.8 | 3.53 | 3.48 | **0.0035** | **yes** |
| 2024–2027 | absence only | 253 | `abs:combo:x1.25:so3+mg5+sprd15` | 61.87 (257) | 78 | 12.7 | 3.05 | 3.54 | **0.0150** | **yes** |
| 2024–2027 | model + adj | 2,020 | `adj:bayes:x4:janon:k2` | 58.80 (301) | 27 | 101.0 | 2.23 | 4.06 | 0.5520 | no |
| **2024–2027** | **leak-free** | 2,153 | `raw:ensemble:x4:janon` | 57.33 (232) | **1** | 107.7 | 1.51 | 4.07 | **0.8325** | **no** |
| SBRO consensus | agreement gate | 260 | `adj:cons3:x3:sprd12:agr0.5` | 66.53 (239) | 239 | 13.0 | 4.38 | 3.55 | **0.0000** | **yes** |
| SBRO consensus | leak-free | 1,595 | `raw:stackratings:x6:sprd20` | 60.78 (204) | 290 | 79.8 | 2.40 | 4.00 | 0.1745 | no |

Read this next to `edges.md` §3.4, where the only survivor was the pooled spread
sweep at p = 0.048 and **neither of its halves** survived — the signature of a
contaminated subset. Here the agreement gate survives in **all three segments**,
clears Bonferroni pooled and in the live era, and its family has **334 of 336
configs** at naive p < 0.05 against 16.8 expected by chance. The leak-free family
has **one** config clearing naive p < 0.05 in the live era against 107.7
expected — the leak-free space is not merely unprofitable, it is *below* what
pure noise would produce, which is what a market that has fully absorbed a
signal looks like.

---

## 4. The honest path — walk-forward selection

### 4.1 Protocol

`edges.md` §4.1, unchanged. For each family and half-life h ∈ {1, 2, 3, 5, ∞} and
each evaluation season S from 2018:

1. score every config on seasons **strictly before** S, weighting season `s` by
   `0.5 ** ((S − 1 − s) / h)`;
2. the score is the shrunk win rate `(W + 250·0.52381) / (W + L + 250)`, so a
   config earns its rank with volume as well as rate;
3. configs with fewer than 150 weighted decided bets are not selectable;
4. grade the winner on S alone, which it has never been scored on.

The half-life is then itself chosen walk-forward from the per-half-life honest
paths of earlier seasons, which costs two seasons, so the fully honest path runs
**2020–2027** (eight seasons; 2027 stops on 2026-12-11).
`test_walk_forward_selection_cannot_see_the_future` plants a signal that is a
perfect predictor through 2022 and inverted afterwards and asserts the selector
rides it down — a look-ahead-free selector must.

### 4.2 The fully honest path

Date-clustered bootstrap, 2,000 resamples. `p` is the bootstrap probability that
the true win rate exceeds 52.381 %.

| family | stratum | bets | W–L–P | win % | exact CI | clustered CI | p | ROI | max DD |
|---|---|---|---|---|---|---|---|---|---|
| **agreement gate** | all | 466 | 286–176–4 | **61.90** | [57.30, 66.35] | [57.39, 66.09] | **1.0000** | **+18.0 %** | **7.3 u** |
| | 2020–2023 | 303 | 185–114–4 | 61.87 | [56.10, 67.40] | [56.38, 67.12] | 1.0000 | +17.9 % | 4.6 u |
| | **2024–2027** | 163 | 101–62–0 | **61.96** | [54.04, 69.44] | [54.54, 69.46] | **0.9930** | **+18.3 %** | 7.3 u |
| | tier `consensus_sbro` | 245 | 150–91–4 | 62.24 | [55.79, 68.38] | [56.31, 68.13] | 1.0000 | +18.5 % | 5.4 u |
| | tier `consensus_cbbd` | 58 | 35–23–0 | 60.34 | [46.64, 72.95] | [46.55, 73.44] | 0.8800 | +15.2 % | 4.2 u |
| combined grammar | all | 1,038 | 592–432–14 | 57.81 | [54.72, 60.86] | [54.82, 60.82] | 1.0000 | +10.2 % | 12.5 u |
| | 2024–2027 | 301 | 170–131–0 | 56.48 | [50.67, 62.16] | [51.17, 62.10] | 0.9295 | +7.8 % | 10.5 u |
| absence only | all | 714 | 405–306–3 | 56.96 | [53.23, 60.64] | [53.36, 60.48] | 0.9950 | +8.7 % | 14.5 u |
| | 2024–2027 | 398 | 222–176–0 | 55.78 | [50.75, 60.72] | [51.18, 60.26] | 0.9250 | +6.5 % | 11.5 u |
| model + scalar | all | 1,123 | 625–488–10 | 56.15 | [53.18, 59.10] | [53.78, 59.81] | 0.9980 | +7.1 % | 16.1 u |
| | 2024–2027 | 425 | 225–200–0 | 52.94 | [48.07, 57.77] | [48.03, 57.62] | 0.5575 | +1.1 % | 15.7 u |
| model + scalar + player | all | 1,110 | 596–506–8 | 54.08 | [51.09, 57.06] | [52.22, 58.30] | 0.9665 | +3.2 % | 19.5 u |
| | 2024–2027 | 479 | 251–228–0 | 52.40 | [47.82, 56.95] | [47.33, 56.32] | 0.4360 | +0.0 % | 19.5 u |
| **leak-free** | all | 1,242 | 655–574–13 | **53.30** | [50.46, 56.11] | [50.65, 55.85] | 0.7470 | +1.7 % | 22.8 u |
| | **2024–2027** | 423 | 220–203–0 | **52.01** | [47.13, 56.86] | [47.10, 56.75] | 0.4280 | **−0.7 %** | 22.8 u |
| | tier `single_book` | 429 | 222–207–0 | 51.75 | [46.91, 56.57] | [46.89, 56.46] | 0.4000 | −1.2 % | 22.8 u |
| leak-free, no ceiling | all | 1,231 | 639–581–11 | 52.38 | [49.53, 55.21] | [49.53, 55.27] | 0.5040 | −0.0 % | 36.5 u |
| | 2024–2027 | 520 | 262–258–0 | 50.38 | [46.00, 54.77] | [46.07, 54.79] | 0.1955 | −3.8 % | 36.5 u |
| leak-free, with ceiling | all | 1,006 | 517–481–8 | 51.80 | [48.65, 54.94] | [48.76, 55.01] | 0.3665 | −1.1 % | 27.3 u |
| | 2024–2027 | 255 | 131–124–0 | 51.37 | [45.06, 57.66] | [45.96, 57.77] | 0.3740 | −1.9 % | 23.8 u |
| probability framing | all | 3,341 | 1,714–1,596–31 | 51.78 | [50.06, 53.50] | [50.05, 53.53] | 0.2560 | −1.1 % | 86.5 u |

Three readings.

**The leak-free verdict reproduces `edges.md` and is slightly kinder to it.**
53.30 % pooled against `edges.md`'s 51.47 % single-model and 54.16 % residual
learner; 52.01 % live against its 47.00 % and 54.10 %. The composed filters buy
about 1.8 points of pooled win rate over a bare single-model threshold and still
do not clear break-even in the live era. There is no leak-free rulebook in here.

**The agreement gate is flat across eras and tiers**, 61.87 % / 61.96 % and
62.24 % / 60.34 % / 61.96 % — which is what a mechanism looks like, as against
`edges.md` §5.2's consensus family that was 54.95 % on SBRO and 50.00 %
afterwards. It is also the only family whose max drawdown is small (7.3 units
over 466 bets, against 22.8 for leak-free and 86.5 for the probability framing).

**The probability framing is a dud.** `Φ(gap / resid_sd)` is a monotone
re-parameterisation of the gap with a bucket-dependent threshold, and it buys
nothing: 51.78 % pooled, 50.80 % live, and an 86.5-unit drawdown because it bets
three times as often as anything else.

### 4.3 What the selector actually chose

The agreement-gate path, season by season — and note it picks a |spread| ceiling
of 12 in **eight seasons out of eight**:

| season | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 | 2027 |
|---|---|---|---|---|---|---|---|---|
| config | `adj:ensemble:x2:sprd12:agr0.5` | same | `adj:cons3:x3:sprd12:agr0.5` | same | same | same | same | `adj:ensemble:x2:sprd12:agr1` |
| bets | 98 | 102 | 52 | 51 | 49 | 46 | 60 | 8 |
| win % | 63.54 | 56.44 | **70.59** | 60.78 | 67.35 | 60.87 | **55.00** | 87.50 |

**All eight honest seasons clear break-even**, the weakest being 2026 at 55.0 %
on 60 bets. The selector converges on essentially one rule from 2022 on, so —
exactly as `player-box.md` §6 says of its own selector — the honest reading is
"a pre-committed rule of this shape would have gone 62 %", not "a live search
found it".

For contrast, the leak-free path wanders: `raw:ensemble:x3:nov` (2020, 52.5 %),
`raw:ensemble:x3:nonconf` (2021, 51.9 %), `raw:cons3:x4:nonconf:k3` (2022–23,
58.2 % then 53.1 %), `raw:ensemble:x4:nonconf:k3` (2024, 54.3 %),
`raw:ensemble:x4:hitot:k3` (2025, 51.5 %), `raw:stackratings:x6:sprd15+nov`
(2026–27, 42.9 % then 50.0 %). That is a selector with nothing stable to find.

### 4.4 Does the half-life matter?

The agreement-gate path with the half-life **fixed a priori**:

| half-life | bets | win % | exact 95 % CI | ROI |
|---|---|---|---|---|
| 1 | 1,114 | 57.74 | [54.76, 60.68] | +10.1 % |
| 2 | 1,057 | 57.84 | [54.77, 60.87] | +10.3 % |
| 3 | 975 | 58.20 | [55.00, 61.35] | +10.9 % |
| 5 | 875 | 58.79 | [55.41, 62.10] | +12.0 % |
| ∞ | 630 | **60.65** | [56.68, 64.51] | **+15.5 %** |
| *meta-selected (§4.2)* | *466* | *61.90* | *[57.30, 66.35]* | *+18.0 %* |

**All five fixed half-lives clear break-even by more than five points**, so the
result is not a half-life artefact — unlike `edges.md` §4.3, where only
half-life 1 reached significance and it did so by buying volume. The monotone
rate/volume trade-off here says the same thing from the other side: a longer
memory selects a tighter rule, and the tighter rule wins more often. The
meta-selector lands on ∞ every season, which is the tight end.

### 4.5 In-sample versus honest

| | best in-sample | honest selected | overstatement |
|---|---|---|---|
| agreement gate, pooled | 65.87 % (334) | 61.90 % (466) | **3.97 pts** |
| agreement gate, live era | 64.25 % (221) | 61.96 % (163) | 2.29 pts |
| leak-free, pooled | 59.74 % (231) | 53.30 % (1,242) | 6.44 pts |
| leak-free, live era | 57.33 % (232) | 52.01 % (423) | 5.32 pts |

`edges.md` §4.4 measured a 7.7-point pooled overstatement. The leak-free
families here reproduce that (6.4). **The agreement gate's is 4.0 pooled and 2.3
in the live era** — a search that overstates by half as much as the surrounding
space is the shape of a search that found something.

---

## 5. Interactions — the four questions the brief asked

### 5.1 Does the availability adjustment rescue model-edge betting?

**In sample, emphatically; honestly, no — not as a point correction.**

Pairing every `raw:<src>:xX:<filters>` config with the `sca:` and `adj:` configs
that differ *only* in the adjustment (matched threshold, matched filters,
near-matched volume), over 2,452 pairs with ≥200 decided bets each:

| | share of pairs where it beats `raw` | mean win-rate change |
|---|---|---|
| `+ scalar` (−5.94 × net share) | **83.6 %** | **+0.44 pts** |
| `+ scalar + 0.17·player` | **87.4 %** | **+0.70 pts** |

The biggest matched gains are all on one-sided-absence cuts — e.g.
`cons3:x3:sprd15+soany` goes 51.60 % (1,153 bets) raw → 54.62 % (963) with the
scalar → 56.98 % (960) with both, and `stackratings:x5:soany:k3` goes 54.49 % →
57.68 % → 59.49 %.

And yet the honest paths say:

| | pooled | live era |
|---|---|---|
| `model_raw` | 53.30 % (1,242) | 52.01 % (423) |
| `model_scalar` | 56.15 % (1,123) | 52.94 % (425) |
| `model_adj` | 54.08 % (1,110) | 52.40 % (479) |

Pooled, the scalar is worth +2.9 points and the scalar-plus-player +0.8. **In the
live era both are worth about one point and neither clears break-even.** The
reason is in §5.2: the adjustment is a *small* number added to a *noisy* one, and
adding 0.9 points to a gap whose own information content is 0.24 points does not
change which side of the number the result lands on often enough. The reality
check agrees — `model_adj` does not survive in any segment except the SBRO tier.

**So the honest answer to "does absence-adjustment rescue model-edge betting" is
no.** What rescues it is using the same information as a **gate** rather than as
an addend.

### 5.2 The agreement gate, and why the ceiling matters only in combination

The ablation, in sample, on the core-3 absence-adjusted gap:

| rule | pooled bets | pooled win % | 95 % CI | live bets | live win % |
|---|---|---|---|---|---|
| adjusted gap ≥ 3, no filters | 6,324 | 53.37 | [52.13, 54.60] | 2,531 | 51.52 |
| + |spread| ≤ 12 | 4,224 | 53.55 | [52.03, 55.06] | 1,531 | 52.19 |
| + agreement gate (≥0.5, same direction) | 661 | **60.21** | [56.37, 63.97] | 248 | 56.45 |
| + agreement gate, no ceiling, both sides ≥5 games | 553 | 59.49 | [55.27, 63.62] | 212 | 57.55 |
| + agreement gate + |spread| ≤ 15 | 528 | 62.69 | [58.41, 66.83] | 183 | 60.66 |
| **+ agreement gate + |spread| ≤ 12** | **467** | **64.03** | [59.49, 68.38] | **166** | **62.05** |

Read the two filters' marginal contributions:

* the **|spread| ceiling alone** is worth **+0.18 points** of win rate;
* the **agreement gate alone** is worth **+6.84**;
* the **ceiling on top of the gate** is worth another **+3.82**.

That is a genuine interaction, and it has a mechanism. The availability signal is
a one-point correction. One point of correction is a large fraction of a
near-pick'em number and a small fraction of a 20-point number, so the games where
an absence can actually flip the side of the spread are the small-spread games —
and those are also, per §2.2, the only games where the live-era models still
carry incremental information. The ceiling is not filtering out bad model
predictions; it is filtering *in* the games where the absence information is
decisive.

**So the user's hypothesis survives in this form: skip the big spreads — not
because the model gap is unreliable there (pooled it is not), but because the
absence correction cannot move a big number.** The walk-forward selector agrees
by revealed preference: `sprd12` in eight of eight seasons.

### 5.3 Does agreement concentrate wins?

Four disjoint populations per (model threshold, absence threshold), each graded
on the side that defines it:

| model thr | absence thr | cell | n | win % | 95 % CI |
|---|---|---|---|---|---|
| 2.0 | 0.5 | **both fire, agree** | 726 | **59.37** | [55.69, 62.96] |
| 2.0 | 0.5 | both fire, disagree (model side) | 2,216 | 50.59 | [48.48, 52.69] |
| 2.0 | 0.5 | both fire, disagree (absence side) | 2,216 | 49.41 | [47.31, 51.52] |
| 2.0 | 0.5 | model only | 12,437 | 52.43 | [51.55, 53.31] |
| 2.0 | 0.5 | absence only | 7,159 | 53.75 | [52.59, 54.91] |
| 2.0 | 1.0 | **both fire, agree** | 161 | **61.49** | [53.51, 69.04] |
| 2.0 | 1.0 | both fire, disagree (model side) | 887 | 49.61 | [46.26, 52.95] |
| 2.0 | 1.0 | model only | 14,331 | 52.57 | [51.75, 53.39] |
| 2.0 | 1.0 | absence only | 2,060 | 57.28 | [55.11, 59.43] |
| 3.0 | 1.0 | **both fire, agree** | 61 | **63.93** | [50.63, 75.84] |
| 3.0 | 1.0 | both fire, disagree (model side) | 486 | 48.97 | [44.44, 53.51] |

**Yes, and disagreement destroys the edge symmetrically.** Where both signals
fire and agree, 59–64 %; where both fire and disagree, 49–51 % whichever side you
take; where only one fires, 52–57 %. Two weak, near-independent signals — one
that knows nothing about availability and one that knows nothing about team
strength — concentrate into something strong when they concur, and cancel when
they do not. That is the cleanest statement of why the gate works.

### 5.4 Does the 61 % star-out selector survive volume expansion?

`player-box.md` §6 found 61.28 % on 359 honest bets by fading the shorthanded
side when the player-specific impact cleared a walk-forward threshold of ~3.0.
This reproduces the baseline and asks what happens when the population is
widened. `impact = −short_side × player_delta`; the fade bets `−short_side`.

| impact ≥ | `so3`: one-sided top-3 | `soany`: one-sided *any* rotation | `so45`: one-sided rank 4–5 |
|---|---|---|---|
| anything | 52.92 % (5,748) | 52.03 % (11,405) | 51.35 % (5,122) |
| 0.0 | 53.52 % (2,825) | 53.69 % (5,677) | 53.63 % (2,577) |
| 1.0 | 54.82 % (1,660) | 54.69 % (3,019) | 54.17 % (1,296) |
| 2.0 | 55.99 % (902) | 56.07 % (1,450) | 54.84 % (558) |
| **2.5** | 57.14 % (630) | **58.52 % (962)** | 58.07 % (353) |
| 3.0 | **58.92 % (443)** | 58.91 % (645) | 58.41 % (226) |
| 3.5 | 59.86 % (289) | 59.07 % (408) | 57.25 % (131) |
| 4.0 | 59.16 % (191) | 56.87 % (262) | 53.57 % (84) |
| 5.0 | 56.32 % (87) | 54.95 % (111) | 46.67 % (30) |

Live era (2024–2027) at impact ≥ 2.5: **`so3` 57.39 % (176), `soany` 60.54 %
(261), `so45` 56.00 % (145)**.

The flat `so3` fade here is 52.92 % against the published 53.49 %/53.47 %; the
gap is the panel (2015–2027 rather than 2010–2027), the `season_over` exclusion
and the two data screens. The threshold sweep reproduces the shape — monotone to
3.5 and then it turns over.

**Volume expands successfully in one direction and not the other.** Widening the
population from one-sided *top-3* absences to one-sided *any-rotation* absences
buys **53 % more bets at a 1.4-point higher rate** (58.52 % on 962 vs 57.14 % on
630) and is the better cell in the live era too. Widening by **lowering the
threshold** dilutes monotonically, exactly as it should. **Rank-4/5 absences
alone are the weak expansion**: respectable pooled (58.07 % at 2.5) but 56.0 % in
the live era and falling off a cliff above 3.0 (53.6 %, 44.4 %, 20.0 %). So the
honest expansion route is `soany`, not `so45` and not a looser threshold — which
is why `soany` appears in the live era's best in-sample configurations (§3.2).

---

## 6. Robustness

### 6.1 Are the two imported constants doing the work?

`−5.94` and `+0.170` are published in-sample numbers fitted on different samples
(`foresight-infra.md` used all team-games 2010–2027; `player-box.md` used the
6,049 affected lined games). Refitting both walk-forward on this panel — the
scalar as `cover ~ net_abs_share` on seasons strictly before S, the player weight
jointly on the affected games of those seasons:

| eval season | train games | scalar slope | joint scalar coef | joint player coef | affected |
|---|---|---|---|---|---|
| 2018 | 11,929 | −1.84 | 0.212 | 0.133 | 1,942 |
| 2020 | 21,504 | −4.22 | 0.657 | 0.111 | 3,686 |
| 2022 | 30,744 | −4.54 | 0.720 | 0.175 | 5,843 |
| 2024 | 41,852 | −5.37 | 0.870 | 0.185 | 8,629 |
| 2026 | 52,588 | −4.58 | 0.742 | 0.213 | 11,034 |
| 2027 | 58,311 | −4.49 | 0.717 | **0.248** | 12,331 |

**Two honest corrections to the imported constants.** First, on 2015–2027 the
slope settles at about **−4.5, not −5.94** — the joint coefficient of 0.72 says
the shipped adjustment over-corrects by roughly 30 %. The published figure is
fitted on 2010–2027 and the early seasons are steeper. Second, the player weight
is **stable and if anything larger than published** (0.18–0.25 against 0.170 from
2024 on), which is a mild vindication of `player-box.md` §5.

Does it matter? Grading the rulebook rule under four coefficient settings, in
sample, with the agreement gate held at the published constants so the two
questions do not confound:

| adjustment applied to the model gap | bets | win % | 95 % CI | live bets | live win % |
|---|---|---|---|---|---|
| published (−5.94, 0.170) | 467 | 64.03 | [59.49, 68.38] | 166 | 62.05 |
| walk-forward refit | 370 | 63.51 | [58.38, 68.43] | 142 | **63.38** |
| half strength | 275 | 60.36 | [54.31, 66.19] | 92 | 58.70 |
| scalar only, published | 424 | 62.03 | [57.22, 66.67] | 146 | 58.90 |
| **none — raw model gap, gate still on** | **161** | **64.60** | [56.68, 71.96] | 52 | 59.62 |

**No, the constants are not doing the work — the gate is.** The last row is the
decisive one: strip the adjustment out entirely and the rule still runs at
64.6 %, on a quarter the volume because an unadjusted gap clears 3 points less
often on these games. The in-sample sweep says the same thing from the other side
(§3.1): `raw:…:sprd12:agr1` 65.53 %, `sca:…` 65.87 %, `adj:…` 65.65 %, all within
a third of a point of each other. The adjustment buys **volume**, not rate.

### 6.2 The acid test

On each honest family's own bet subset, is the model actually more accurate than
the line it is betting against? `edges.md` §7.2's diagnostic, where positive means
the model is worse and a strategy at +1 or more "is selecting disagreement, and
will not hold".

| honest family | bets | model MAE | line MAE | **model − line** |
|---|---|---|---|---|
| **agreement gate** | 466 | 8.262 | 8.560 | **−0.298** |
| combined grammar | 1,038 | 8.484 | 8.527 | −0.043 |
| absence only | 714 | 8.653 | 8.684 | −0.031 |
| model + scalar + player | 1,110 | 8.649 | 8.418 | +0.231 |
| model + scalar | 1,123 | 9.332 | 8.952 | +0.380 |
| probability framing | 3,341 | 9.569 | 9.156 | +0.413 |
| leak-free | 1,242 | 9.896 | 9.378 | +0.518 |
| leak-free, no ceiling | 1,231 | 10.401 | 9.386 | +1.016 |

The ordering is *exactly* the honest-performance ordering, which is the second
time this diagnostic has earned its keep. And the sign flips: every
availability-aware family is on the right side of the line, every model-only
family is on the wrong side, and the leak-free family with no |spread| ceiling —
the worst honest performer — is the one betting against a line it misses by a
full extra point.

The same check on the rulebook rule's own 473 in-sample bets, pushed further:

```
model MAE 8.258   line MAE 8.653   model - line = -0.396
actual ~ 1 + line + model      reg_line 0.251      reg_model 0.709 (t = 5.31)
same regression on all 59,895 lined games:   reg_line 0.623   reg_model 0.409
```

On the games this rule bets, **the adjusted model is the dominant forecast and
the closing line is the junior partner** — the reverse of the relationship on the
full slate. That is the single most reassuring number in the report, and it is
the thing `edges.md` could not produce for any of its strategies.

### 6.3 Staking

Flat one unit versus Kelly-lite (`stake ∝ clip(|signal|, X, 6)`, mean-normalised
so both risk the same total):

| honest family | staking | bets | win % | profit | ROI | max DD | units/season |
|---|---|---|---|---|---|---|---|
| **agreement gate** | flat | 466 | 61.90 | 84.0 | +18.0 % | **7.3** | **10.5** |
| | kelly | 466 | 61.90 | **90.5** | **+19.4 %** | 9.9 | 11.3 |
| combined grammar | flat | 1,038 | 57.81 | 106.2 | +10.2 % | 12.5 | 13.3 |
| | kelly | 1,038 | 57.81 | 114.3 | +11.0 % | 19.0 | 14.3 |
| absence only | flat | 714 | 56.96 | 62.2 | +8.7 % | 14.5 | 7.8 |
| | kelly | 714 | 56.96 | **47.7** | **+6.7 %** | 16.4 | 6.0 |
| leak-free | flat | 1,242 | 53.30 | 21.5 | +1.7 % | 22.8 | 2.7 |
| | kelly | 1,242 | 53.30 | 25.3 | +2.0 % | 22.6 | 3.2 |

**Staking by edge size is a coin flip and it costs drawdown.** It helps the
agreement gate (+1.4 points of ROI) and hurts the absence-only family (−2.0), and
in every case where it helps the ROI it raises the maximum drawdown by a third or
more. On a 466-bet sample that difference is noise, and the risk increase is not.
**The rulebook therefore pre-commits to flat units** — if the edge really does
scale with the signal, that will show up in a paper-trading ledger and can be
revisited then.

### 6.4 Volume-matched baselines

The same number of bets drawn at random, without replacement, from each parent
pool the honest family lives inside:

| family | bets | parent pool | parent n | matched mean | sd | **z** |
|---|---|---|---|---|---|---|
| **agreement gate** | 466 | every lined game (bet the `cons3` side) | 58,863 | 50.98 % | 2.34 | **+4.67** |
| | 466 | flat fade of every one-sided top-3 absence | 5,742 | 50.59 % | 2.24 | **+5.04** |
| | 466 | flat fade of every one-sided rotation absence | 11,405 | 52.00 % | 2.29 | **+4.31** |
| combined grammar | 1,038 | every lined game | 58,863 | 50.93 % | 1.51 | +4.55 |
| absence only | 714 | one-sided rotation absence | 11,405 | 52.03 % | 1.80 | +2.73 |
| leak-free | 1,242 | every lined game | 58,863 | 50.90 % | 1.38 | +1.74 |

The agreement gate is **4.3 to 5.1 standard deviations above what the same number
of bets drawn from any of its three parent pools delivers** — i.e. it is not
simply betting fewer games, it is betting better ones.

---

## 7. Where the honest edge lives

Splits of the agreement-gate honest ledger (466 bets; the splits themselves are
descriptive, the bets are out of sample):

| split | | | |
|---|---|---|---|
| **month** | Nov 59.15 % (71) · Dec 60.71 % (114) · **Jan 66.23 % (151)** · Feb 63.83 % (95) · Mar 48.48 % (34) |
| **\|spread\|** | 0–3 62.66 % (160) · 3–6 62.70 % (126) · 6–9 57.01 % (109) · 9–12 65.15 % (66) |
| **bet side** | home 60.75 % (294) · away 63.91 % (172) |
| **venue** | non-neutral 62.86 % (415) · neutral 54.00 % (51) |
| **conference** | conference 64.75 % (298) · non-conference 56.89 % (168) |

**This is the opposite of `edges.md`'s November edge, and it should be.**
`edges.md` §6.1's finding was that 64 % of its honestly-selected bets landed in
November and that November's edge died in the live era. Here the edge is a
**January–February, conference-season** edge: 52.8 % of the volume and the two
best win rates land in January and February, and conference games beat
non-conference by 7.9 points. The mechanism explains it. An absence signal needs
a trailing rotation window to exist at all — in November `rotation_before`
returns an empty frame for the first three weeks (`foresight-infra.md` §5) and
`absences.parquet` has its lowest rate of the season — so the signal is simply
weaker early. It is also exactly the window where the market's own injury
information is best (non-conference games are nationally televised showcases).
The two reports' edges live in complementary parts of the calendar, which is
consistent with both being real and with neither being the other's artefact.

March at 48.5 % on 34 bets is the one cell below break-even. Postseason
availability is a different animal — `foresight-infra.md` §4.2 measures
`season_over` absences at −4.92 points and warns they are reverse-caused — and
34 bets says nothing either way. The rulebook does not exclude March; a paper
trade should watch it.

The side split (home 60.8 %, away 63.9 %) and the |spread| split are both flat
enough to rule out a one-sided bias dressed up as a strategy, which is the check
`edges.md` §6.2 ran and passed too. Neutral sites at 54.0 % on 51 bets are the
weakest venue cell, consistent with `edges.md` §2.2's finding that neutral-site
lines are the dirtiest data in the panel even after the orientation screen.

---

## 8. THE RULEBOOK

A one-page pre-committed specification for paper-trading 2026-27 live. Nothing
below was chosen after seeing a 2027 result.

### 8.1 The primary rule — `adj:cons3:x3:sprd12:agr0.5`

**Requires a pregame availability forecast. See §8.3.**

```
GIVEN, for one game, before tip-off:
  line_m        = -spread_close                       the market's implied home margin
  m_cons3       = mean(ensemble, bayes, stackratings) home-margin projections
  net_abs_share = (home absent trailing minute share) - (away absent share)
  player_delta  = pbox_fore home margin - pbox_blind home margin

COMPUTE
  avail  = (-5.94 * net_abs_share) + (0.170 * player_delta)       # points of home margin
  gap    = m_cons3 + avail - line_m                               # points of home margin

BET  sign(gap)   -- +1 = the home side, -1 = the away side --   IF AND ONLY IF
  (1) |gap|            >= 3.0 points
  (2) |line_m|         <= 12.0 points
  (3) |avail|          >= 0.5 points   AND   sign(avail) == sign(gap)
  (4) the game is lined, D1 vs D1, and passes edges.flip_suspect / orient_suspect
  (5) stake ONE FLAT UNIT at -110. No scaling, no parlays, no middles.

NEVER bet totals. NEVER bet when the game is unlined. NEVER override the sign.
```

| | |
|---|---|
| **expected volume** | **58 bets a season** (466 over 8 honest seasons; 41/season in the live era; 60 in 2026) |
| **honest expected win rate** | **61.90 %**, date-clustered 95 % CI **[57.39, 66.09]** |
| **live-era honest win rate** | 61.96 % on 163 bets, [54.54, 69.46] |
| **honest ROI at -110** | +18.0 % flat (+10.5 units a season) |
| **worst honest season** | 55.00 % (2026, 60 bets) — every one of eight is above break-even |
| **max drawdown** | 7.3 units over 466 bets |
| **reality-check p** | 0.0010 pooled / 0.0035 live era / 0.0000 SBRO tier, for the 336-config family |
| **acid test** | model 0.30–0.40 MAE **better** than the line on its own bet subset |
| **volume-matched z** | +4.3 to +5.1 sd above the matched-volume parent pools |

**The honest expectation to write down before trading is not 61.9 %.** Three
discounts apply and none of them is quantified by this backtest:

1. **The availability input is perfect foresight.** Real injury news is
   probabilistic, late and sometimes wrong (`foresight-infra.md` §6.8). A desk
   that gets 80 % of the relevant absences right pre-tip will fire condition (3)
   on fewer games and on some wrong ones.
2. **The usual decay.** Every family in `edges.md` decayed monotonically by era.
   This one has not yet — 61.87 % then 61.96 % — but four live seasons is four
   live seasons.
3. **Price risk.** -110 is assumed flat; real spread prices drift to -105/-115
   and the 2024+ rows are single-book (`edges.md` §5.1).

A defensible pre-commitment is therefore: **expect 56–62 %, treat anything below
52.4 % over 100+ bets as falsification, and stop at a 15-unit drawdown.** The
honest 95 % lower bound of 57.4 % is the optimistic end of that band, not the
centre.

### 8.2 The fallback rule — leak-free, and the honest verdict on it

If no injury information is available, **there is no rule.** The best honest
leak-free family is `raw:cons3:x4:nonconf:k3` and its relatives at **53.30 % on
1,242 bets pooled and 52.01 % in the live era, −0.7 % ROI**, with a reality-check
p of 0.83 in the live era and the model 0.52 MAE worse than the line on its own
bets. Do not trade it. `edges.md` §10's conclusion stands unamended: there is no
leak-free model-vs-line edge in this repo.

### 8.3 What `today` needs live

```bash
cd src
python3 -m hoops.exp.strategy today --date 2026-12-05
#   rulebook config: adj:cons3:x3:sprd12:agr0.5
#         date   game_id side  line_m  signal  stake_flat  stake_kelly
#   2026-12-05 401919211 HOME -2.5000  3.9083      1.0000       1.0000
#   1 qualifying bets on 2026-12-05
```

`python3 -m hoops.exp.strategy today --config <any config name>` grades any rule
in the grammar; with no `--date` it emits every qualifying bet in the panel (473
for the rulebook rule). Against a historical date it reads the stored panel; to
run it against a live slate four inputs are needed on the morning of the games:

| input | source today | what a live run needs |
|---|---|---|
| `spread_close` | `games.parquet` | tonight's number from the book you will actually bet, at the time you bet it |
| `m_{ensemble,bayes,stackratings}` | `preds_*.parquet` | a harness run with `store.now` set to the game date — these are already walk-forward and need no change |
| `net_abs_share` | `absences.parquet`, **derived from the box score (leak)** | a pregame injury report mapped to `foresight.rotation_before(team, date)` minute shares. `foresight.absent_share` is the accessor; the live substitute is "players the beat writers list as out, weighted by their trailing minute share" |
| `player_delta` | `preds_pbox_fore` − `preds_pbox_blind`, **both foresight** | `pbox` run twice on the same date, once with the projected-out list and once without. `players_box.py`'s `LINEUP_W` channel is exactly this |

The first two are already live-legal. The third and fourth are the whole
dependency, and they are the reason §8.1's expectation is a band rather than a
number. The screens (`flip_suspect`, `orient_suspect`) need only the line and the
model medians and are live-computable as they stand.

---

## 9. Reproducing

```bash
cd src
python3 -m hoops.exp.strategy panel      #  2 s
python3 -m hoops.exp.strategy diag       #  1 s   -> strategy_diag.parquet
python3 -m hoops.exp.strategy sweep      # 37 s   -> strategy_sweep/reality.parquet
python3 -m hoops.exp.strategy select     # 11 s   -> strategy_walkforward/selected/bets.parquet
python3 -m hoops.exp.strategy report     # 11 s   -> strategy_interactions.parquet, strategy_summary.json
python3 -m pytest tests/test_exp_strategy.py -q   # 32 passed
python3 -m pytest tests/ -q                       # 369 passed
```

**Total runtime 62 s** from a cleared `data/mbb/exp/strategy_*`, and every number
above reproduces exactly (`RNG_SEED = 20261213`; the bootstraps inherited from
`edges.py` keep their own seed). `strategy panel` reads
`edges_panel.parquet` and will build it via `edges.load_panel()` if it is
absent, which costs another ~3 s (it refits the five walk-forward re-stacks).
Nothing in this module writes outside `data/mbb/exp/strategy_*`; it
imports `edges.py`, `games.py` and `metrics.py` and modifies none of them.

---

## 10. Honest list of what could still be wrong

1. **The availability channel is perfect foresight and that is the single
   largest threat to the headline.** Every `sca`/`adj`/`abs`/`agr` number
   assumes you know before tip-off exactly who will log zero minutes. You do
   not. `foresight-infra.md` §6.8 states this plainly and every number in §3–§8
   inherits it. The leak-free columns are the only ones that need no injury
   desk, and they say 52.0 % in the live era.
2. **466 honest bets is a small sample and 163 of them are the live era.** The
   clustered interval [54.5, 69.5] on the live cell is 15 points wide. A
   61.96 % point estimate on 163 bets is compatible with a true 55 %.
3. **The selector converges on one rule from 2022 onward**, so the honest path
   is better described as "a pre-committed rule of this shape" than as a live
   search that found it. §4.4 shows all five fixed half-lives clear break-even,
   which is the right mitigation, but it is a mitigation and not a proof.
4. **The agreement gate was added to the grammar *after* §5.3's four-cell table
   showed it was the strongest cell.** It is then priced honestly — the reality
   check pays for all 336 of its configurations and the walk-forward selector
   had to rediscover it season by season — but the hypothesis was not generated
   blind, and a reader should discount accordingly. The four-cell table itself
   was not a tuned search: it is one pre-specified decomposition of two signals.
5. **The two imported constants are wrong by ~30 % on this panel** (§6.1): the
   walk-forward scalar is −4.5 against the published −5.94. §6.1 shows the
   result survives the refit and survives dropping the adjustment entirely, so
   this is a documentation problem rather than a results problem, but anyone
   reusing `−5.94` on 2015+ data should use ~−4.5.
6. **`so3`/`soany` are derived from `absences.parquet`, which counts absence
   *events as they bite*, not player-games missed** (`foresight-infra.md` §3).
   A player out for 15 games generates ~4 rows. The signal therefore fires on
   the first few games of an absence and fades, which is the right behaviour for
   a mispricing study and the wrong behaviour for anyone who wants to bet the
   whole stretch.
7. **The live era is four seasons on single-book closing lines that cannot be
   sign-checked** (`edges.md` §5.1), and 2027 stops on 2026-12-11 with 8
   rulebook bets. The 2026 honest season — 55.0 %, the weakest of the eight — is
   the most informative single data point about where this is heading.
8. **March is 48.5 % on 34 bets** and the rulebook does not exclude it. If a
   paper trade confirms a postseason hole, condition (2) should gain a
   "regular season only" clause.
9. **`model_minus_line` being negative is necessary, not sufficient.** It says
   the model is more accurate on the bet subset; it does not say the market is
   mispriced by more than the vig. The 0.709 incremental coefficient is the
   stronger statement and it is still one regression on 473 games.
10. **Totals are not studied here at all.** `edges.md` §9 closed that question
    and nothing in this grammar reopens it.
11. **Vig is flat -110 throughout**, pushes are excluded from win % and included
    in the ROI denominator, and no line-shopping, no closing-line value and no
    bet-sizing-against-limits is modelled. A 58-bet-a-season rule on small
    spreads is the easiest kind to actually get down, which is the one practical
    point in its favour.
