# Edges — betting the models against the closing line

Does a model-vs-market disagreement make money at -110? This report sweeps ~780
strategies across eight models, their ensemble, five recency-weighted re-stacks,
consensus filters, context filters and a residual learner; grades them
walk-forward so the strategy is never chosen with hindsight; and prices the
result against the 52.381 % break-even a standard -110 spread bet requires.

Built 2026-12-12. Code: `src/hoops/exp/edges.py`. Tests:
`tests/test_exp_edges.py` (26, synthetic). Inputs: `data/mbb/exp/games.parquet`,
the nine `preds_*.parquet` files of `docs/reports/bakeoff.md`, and
`docs/reports/harness.md` §1 for the sign convention. Artefacts in
`data/mbb/exp/`: `edges_panel.parquet`, `edges_rl.parquet`,
`edges_sweep.parquet`, `edges_reality.parquet`, `edges_walkforward.parquet`,
`edges_selected.parquet`, `edges_bets.parquet`, `edges_context.parquet`,
`edges_summary.json`.

```bash
cd src
python3 -m hoops.exp.edges panel     #  3 s   67,056-game edge panel + re-stacks
python3 -m hoops.exp.edges sweep     # 25 s   in-sample sweep + reality check (fits the learners)
python3 -m hoops.exp.edges select    #  7 s   the honest walk-forward path
python3 -m hoops.exp.edges report    # 20 s   context, strata, verdict numbers
python3 -m pytest tests/test_exp_edges.py -q
```

---

## 0. The answer, up front

**No walk-forward-selected strategy clears -110 break-even with statistical
support — overall or in the live era.** The best honest result is the residual
learner: **54.16 % on 2,053 decided bets (1,112–941–16), +3.38 % ROI**, with a
date-clustered 95 % interval of **[51.90 %, 56.45 %]** that contains break-even
(one-sided bootstrap p = 0.059). In the live 2024–2027 era it is **54.10 % on
915 decided bets, +3.28 % ROI, [51.04 %, 57.16 %], p = 0.141**. Positive,
plausible, and not significant.

Every other family is worse, and four of the five lose money in the live era:

| honest family (half-life also chosen walk-forward) | bets | win % | 95 % CI (date-clustered) | ROI | live era 2024–2027 |
|---|---|---|---|---|---|
| **residual learner** | 2,069 | **54.16** | [51.90, 56.45] | **+3.38 %** | **54.10 %, +3.28 %** |
| consensus filters | 1,356 | 53.29 | [50.59, 56.10] | +1.72 % | 50.25 %, −4.07 % |
| single-model threshold | 1,268 | 51.47 | [48.63, 54.11] | −1.71 % | **47.00 %, −10.28 %** |
| all spread strategies pooled | 1,079 | 52.72 | [49.70, 55.69] | +0.64 % | 48.63 %, −7.17 % |
| totals | 586 | 50.00 | [45.49, 54.29] | −4.50 % | **45.36 %, −13.41 %** |

Break-even is 52.381 %. The single clearest actionable finding is in §6:
**whatever edge existed was a November edge, and November is where it died.**
64 % of every honestly-selected bet lands in November, and betting the ensemble
at a 4-point November disagreement went **59.8 % in 2015–2019, 55.2 % in
2020–2023 and 49.8 % in 2024–2027** (609 bets, −5.0 % ROI). Every November lined
game, with no threshold at all, went 53.0 % → 52.2 % → 50.2 % across the same
three eras. The market has closed the one window where these models had
something to say.

Three findings are load-bearing for anyone reading the raw sweep numbers:

1. **Two data-integrity screens remove most of the apparent alpha** (§2). The
   best in-sample configuration goes from 77.9 % → 69.7 % → 61.8 % as the
   mirrored-line and neutral-site-orientation screens come on, and the count of
   configs clearing a naive p < 0.05 falls from 295 to 47.
2. **The in-sample-to-honest gap is 7–8 points of win rate** (§4). Best
   in-sample screened config 61.8 %; honest selected path 54.2 %.
3. **The brief's assumption about line provenance is wrong** (§5). 2026–2027 is
   **not** CBBD consensus — it is single-book Draft Kings. Only 2015–2022 (SBRO)
   and 2023 (CBBD `consensus`) are multi-book closes; everything from 2024 on is
   one book.

---

## 1. The frame

### 1.1 Sign convention, verified before anything else

`games.spread_close` is home-relative with negative = home favored, so the
market's implied home margin is `line_m = -spread_close`. Verified on the panel:
`corr(line_m, actual_margin) = +0.631`, the home side covers 49.26 % of the time
and 1.31 % of lined games push, and home favorites cover 49.06 %. Those are the
numbers `harness.md` §1's gate table predicts, so the orientation is right.

A bet on **+1** (the home side on a spread, the over on a total) wins when
`actual − market > 0`, loses when it is negative and pushes at exactly zero.

### 1.2 Betting arithmetic

One flat unit at **-110**: a win returns **+10/11** units of profit, a loss −1, a
push 0. Break-even win rate is **11/21 = 52.3810 %**. Pushes are excluded from
win % and included in the ROI denominator (the unit was staked). ROI is
profit ÷ bets. Max drawdown is the largest peak-to-trough fall of the
date-ordered cumulative unit curve. Every one of those rules is unit-tested
against hand-computed cases in `tests/test_exp_edges.py`.

### 1.3 The panel

67,056 D1-vs-D1 games, seasons 2015–2027, of which **59,895 carry a closing
spread** and 58,616 a closing total, spread over **1,736 distinct dates** (the
bootstrap cluster). Fourteen edge sources:

* the eight bake-off models (`elo`, `effridge`, `statespace`, `gbm`,
  `stackratings`, `players`, `fourfactors`, `bayes`);
* `ensemble`, the bake-off's weekly ridge stack;
* `restack_h1/h2/h3/h5/hinf`, five **recency-weighted re-stacks** fit here (§8).

### 1.4 The strategy space — 776 configurations

| family | configs | definition |
|---|---|---|
| single-model spread | 260 | bet the model's side when `abs(pred_margin − line_m) ≥ X`, X ∈ 1…10, for 14 sources + 3 context filters on 4 of them |
| consensus spread | 200 | side = sign of the subset's mean edge, gated on `k` of `n` members agreeing **and** mean edge ≥ X. Subsets `all8`, `core3` (stackratings/bayes/ensemble), `clean4` (no `ret_min_share` exposure), `live4` (the four with live-regime `reg_model` t > 3) |
| residual learner | 56 | 8 walk-forward P(home covers) models × 7 probability thresholds (§3.3) |
| single-model total | 260 | same threshold sweep against `total_close` |

Context filters (`neutral`, `nov`, `nonconf`) are **part of the swept space, not
a post-hoc discovery** — that is deliberate, so the multiple-testing accounting
and the walk-forward selector both have to pay for them.

---

## 2. Data integrity — where most of the "edge" went

This is the section that changes the answer, so it comes before the results.

### 2.1 Mirrored lines

`harness.md` §1(a) documents that CBBD ships sign-flipped spreads and that about
0.3 % of lined games still carry one after the provider-vote repair — and that
the single-provider seasons (2024, 2025, and the Draft Kings rows of 2026–2027)
**get no repair at all**, because there is no second provider to outvote.

`edges.flip_suspect` flags a stored line that sits within 3.0 points of the
negative of the eight models' median, is at least 5 points off a pick'em, and is
at least 8 points from that median. **91 of 59,895 lined games (0.15 %).** The
screen uses only the line and the models, so it is applicable live.

### 2.2 Neutral-site orientation

A second, larger artefact that the brief did not anticipate. At neutral sites
"nobody is the host and ESPN's home/away choice is arbitrary" (`harness.md` §5),
so a spread joined onto the wrong member of the pair is invisible to any
provider vote. The panel carries exactly that fingerprint:

| | lined games | line and models pick **opposite** winners | rate | line MAE on those | model-consensus MAE on those |
|---|---|---|---|---|---|
| **neutral sites** | 7,574 | 241 | **3.18 %** | **14.64** | 9.99 |
| non-neutral (control) | 52,321 | 299 | 0.57 % | **8.87** | 9.72 |

The control is the whole argument. On non-neutral games, a line that disagrees
with the models about who wins outright is a *genuine* disagreement — the line's
MAE stays at a normal 8.87 and the models are worse (9.72). At neutral sites the
same rule fires 5.6× as often and the "line" misses by **14.6 points a game**
while the models miss by 10.0. A number that wrong is not a price.

`edges.orient_suspect` flags those 241 rows. Together the two screens remove
**251 of 59,895 lined games (0.42 %)**.

### 2.3 What the screens are worth

Pooled, bet-the-`ensemble`-edge, by disagreement bucket:

| abs(edge) | n | win % | mirrored % | orientation-suspect % | line MAE | model MAE | win % after both screens |
|---|---|---|---|---|---|---|---|
| 0–2 | 43,504 | 50.56 | 0.00 | 0.03 | 8.66 | 8.69 | 50.56 |
| 2–4 | 13,334 | 52.39 | 0.02 | 0.23 | 8.83 | 8.97 | 52.37 |
| 4–6 | 2,395 | 54.96 | 0.17 | 1.92 | 9.38 | 9.67 | 54.65 |
| 6–8 | 447 | 53.74 | 2.01 | 9.62 | 9.51 | 10.53 | 52.79 |
| 8–10 | 93 | 62.37 | 8.60 | 21.51 | 11.75 | 11.03 | 56.34 |
| **10+** | **122** | **79.34** | **55.74** | **73.77** | **17.98** | **10.70** | **62.50** |

The `10+` row is the whole story of why a naive sweep "finds" alpha: 74 % of
those games carry a line the models can prove is broken, the "line" misses by 18
points, and the strategy wins 79 % of them. `bakeoff.md` §1.7 already flagged the
ensemble's 71.96 % at edge 8 as an artefact; this quantifies it and supplies a
screen.

Effect on the whole exercise, pooled spread sweep:

| screen | best in-sample config | best win % (bets) | configs clearing naive p<0.05 (of ~430) | expected by chance |
|---|---|---|---|---|
| 0 — none | `single:stackratings:x6:neutral` | **77.88 %** (217) | **295** | 23.0 |
| 1 — mirrors | `cons:clean4:k4:x6:neutral` | 69.71 % (208) | 150 | 22.1 |
| **2 — mirrors + orientation** | `cons:live4:k4:x5:neutral` | **61.84 %** (228) | **47** | 21.5 |

**Screen 2 is the default everywhere below.** It is also applied to the residual
learner's *training* set, not only to its bets: left in, the contaminated rows
teach the learner that a large disagreement is a free win.

---

## 3. The in-sample sweep — exploratory, and labelled as such

Everything in this section is **in-sample**: the configuration was chosen by
looking at the answer. It is here because it is what the user's question asks
literally ("if the models project a 4-point difference, does betting that beat
the market?"), and because §4's honest numbers only mean something next to it.

### 3.1 Single-model edge thresholds — the headline table

Win % (bets), pooled 2015–2027, screen 2. Break-even 52.38 %.

| source | x≥1 | x≥2 | x≥3 | x≥4 | x≥5 | x≥6 | x≥7 | x≥8 |
|---|---|---|---|---|---|---|---|---|
| `ensemble` | 51.58 (33,853) | 52.75 (16,152) | 53.33 (7,031) | **54.52** (2,849) | 54.16 (1,169) | 53.92 (503) | 54.11 (234) | 58.25 (103) |
| `restack_h3` | 51.47 (31,624) | 52.53 (15,096) | 52.88 (6,499) | 53.81 (2,650) | 54.16 (1,081) | 52.47 (450) | 55.45 (202) | 60.00 (95) |
| `stackratings` | 51.36 (35,971) | 51.81 (18,337) | 52.58 (8,414) | 52.90 (3,601) | 52.86 (1,559) | 53.65 (709) | 50.83 (304) | 56.86 (153) |
| `bayes` | 51.10 (36,087) | 51.31 (19,345) | 51.29 (9,623) | 51.85 (4,925) | 52.24 (2,569) | 52.11 (1,432) | 51.15 (837) | 51.35 (485) |
| `gbm` | 50.96 (39,886) | 51.27 (24,332) | 51.51 (14,048) | 50.92 (8,000) | 51.88 (4,642) | 52.14 (2,762) | 51.77 (1,662) | 52.53 (1,001) |
| `fourfactors` | 50.57 (40,458) | 50.60 (25,229) | 51.05 (15,024) | 51.55 (8,969) | 52.27 (5,428) | 52.50 (3,295) | 52.02 (2,021) | 52.78 (1,247) |
| `players` | 50.39 (38,357) | 50.49 (22,057) | 50.43 (11,742) | 51.34 (6,090) | 51.42 (3,163) | 52.32 (1,696) | 52.75 (899) | 52.41 (519) |
| `effridge` | 50.32 (37,500) | 50.51 (20,724) | 50.40 (10,679) | 50.80 (5,454) | 51.66 (2,855) | 50.71 (1,564) | 51.22 (872) | 50.30 (510) |
| `statespace` | 50.03 (38,520) | 50.21 (22,191) | 49.95 (12,075) | 49.94 (6,464) | 50.60 (3,552) | 51.96 (1,983) | 51.63 (1,145) | 53.51 (662) |
| `elo` | 50.18 (37,323) | 50.10 (20,683) | 49.78 (10,603) | 49.93 (5,395) | 50.09 (2,826) | 49.64 (1,527) | 49.10 (846) | 50.21 (485)

The direct answer to the literal question, pooled: **yes, barely — the ensemble
at a 4-point disagreement went 54.52 % on 2,849 bets (+4.1 % ROI).** Now the
same table on the live era:

| source | x≥1 | x≥2 | x≥3 | x≥4 | x≥5 | x≥6 | x≥7 |
|---|---|---|---|---|---|---|---|
| `ensemble` | 50.62 (10,686) | 51.63 (5,328) | 51.19 (2,434) | 51.83 (986) | 50.98 (410) | 49.74 (195) | 52.27 (88) |
| `restack_h3` | 50.70 (10,749) | 51.14 (5,375) | 50.84 (2,435) | 52.40 (1,019) | 51.27 (433) | 50.77 (195) | 53.49 (86) |
| `stackratings` | 50.04 (11,428) | 50.25 (6,237) | 50.19 (3,110) | 51.24 (1,448) | 50.23 (651) | 50.31 (326) | 45.07 (142) |
| `bayes` | 50.57 (11,589) | 50.61 (6,722) | 50.63 (3,636) | 50.97 (2,011) | 51.04 (1,150) | 50.35 (717) | 47.82 (458) |
| `gbm` | 51.34 (12,526) | 51.42 (8,044) | 51.59 (4,904) | 49.78 (2,933) | 50.53 (1,785) | 49.86 (1,109) | 49.04 (679) |
| `fourfactors` | 50.06 (12,658) | 50.34 (8,371) | 50.69 (5,332) | 50.59 (3,368) | 52.00 (2,171) | 52.25 (1,376) | 50.34 (894) |
| `elo` | 50.09 (12,052) | 49.90 (7,409) | 49.70 (4,207) | 49.20 (2,425) | 49.62 (1,433) | 48.85 (866) | 47.73 (528) |
| `statespace` | 49.53 (12,051) | 49.69 (7,358) | 48.73 (4,289) | 48.77 (2,475) | 49.33 (1,492) | 49.11 (898) | 47.98 (569) |

**Nothing with meaningful volume clears 52.38 % in the live era, in sample.** The
best single-model cell with ≥1,000 bets is `restack_h3` at x≥4, 52.40 %, which is
0.02 points above break-even.

### 3.2 Totals

Pooled, the best totals cells are `stackratings` at x≥7 (53.53 %, 1,997 bets) and
x≥10 (55.40 %, 495). In the live era **every single cell of the totals table is
below 50 %** — the models' totals are not merely uninformative against the
closing total, they are mildly anti-informative, which matches `bakeoff.md` §4.4
("blending models into the closing total makes it *worse*").

### 3.3 The residual learner

P(home covers the spread) from the disagreement pattern, fit walk-forward: train
on every lined, non-push, unscreened game of seasons **strictly before** the
evaluation season, predict that season. Features: the eight signed per-model
edges, their mean, |mean|, sd and agreement count; the signed and absolute line;
the total level; days into season; neutral; conference game; and three
line-source tier dummies. Sample weights are the season-decay weights of §8.
Two learners — standardised logistic regression (`C = 0.1`, all five half-lives)
and `HistGradientBoostingClassifier` (depth 3, 200 trees, half-lives 2/5/∞).
Season index is deliberately **not** a feature; recency enters only through the
weights, so the model is never asked to extrapolate a trend off the end of its
training range. Predictions exist for 2017–2027 (51,943 games; 2015 and 2016
have too little history).

Bet the home side at `p ≥ t`, the away side at `p ≤ 1 − t`, t swept over
0.52…0.60. In sample, pooled, `rl_logit_h5:p0.60` goes 56.84 % on 621 decided
bets; in the live era `rl_logit_h1:p0.58` goes 57.11 % on 408.

### 3.4 Reality check — White/Hansen, date-clustered, 2,000 resamples

The statistic is `win% − 52.381 %` for every config with ≥200 decided bets.
Dates are resampled with replacement, the whole sweep is recomputed, each config
is centred on its observed statistic, and the maximum across configs is taken.
`rc_p_value` is the share of resamples whose centred maximum beats the observed
maximum — i.e. the probability that a sweep this size produces a winner this
good when nothing works.

| segment | book | configs | best config | win % (bets) | naive p<0.05 | expected | RC p | survives? |
|---|---|---|---|---|---|---|---|---|
| pooled | spread | 430 | `cons:live4:k4:x5:neutral` | 61.84 (228) | 47 | 21.5 | **0.048** | **yes, marginally** |
| pooled | total | 252 | `single:restack_h2:x10` | 55.59 (331) | 0 | 12.6 | 0.600 | no |
| **2024–2027** | spread | 364 | `rl:rl_logit_h1:p0.58` | 57.11 (408) | 6 | 18.2 | **0.633** | **no** |
| 2024–2027 | total | 219 | `single:stackratings:x9` | 52.09 (215) | 0 | 11.0 | 1.000 | no |
| SBRO consensus | spread | 347 | `cons:clean4:k4:x6:nov` | 60.34 (295) | 102 | 17.4 | 0.127 | no |
| SBRO consensus | total | 238 | `single:stackratings:x7:neutral` | 58.57 (210) | 6 | 11.9 | 0.172 | no |

Read that table carefully. The pooled spread sweep survives at p = 0.048 — and
**neither of its two major sub-segments does.** A result that holds on the union
but on neither half is the signature of a small contaminated subset, not of a
stable edge. The Bonferroni z for 430 configs is 3.68 and the best config's z is
2.86, so it does not clear Bonferroni either. The live era, which is the only
segment that bears on the future, is nowhere close (p = 0.633).

---

## 4. The honest path — walk-forward selection

### 4.1 Protocol

For each family and each half-life, and for each evaluation season S from 2018:

1. score every config on seasons **strictly before S**, weighting season `s` by
   `0.5 ** ((S − 1 − s) / halflife)`;
2. the score is the **shrunk** win rate `(W + 250·0.52381) / (W + L + 250)` —
   raw win rate would hand the pick to whichever config managed 60 % on 40 bets,
   so a config has to earn its rank with volume as well as rate;
3. configs with fewer than 150 weighted decided bets are not selectable;
4. grade the winner on S alone, which it has never been scored on.

Then the **half-life itself is chosen walk-forward**: at season S, take the
half-life whose honest path over seasons < S has the best shrunk record. That
meta-selection needs two honest seasons to exist, so the fully honest path runs
2020–2027. `tests/test_exp_edges.py` contains a synthetic panel where one model
is a perfect predictor through 2019 and inverts afterwards; the selector keeps
the broken model into 2020 and gets destroyed, which is what a look-ahead-free
selector must do.

### 4.2 The fully honest path

Date-clustered bootstrap, 2,000 resamples. `p` is the bootstrap probability that
the true win rate exceeds break-even.

| family | stratum | bets | W–L–P | win % | exact 95 % CI | clustered 95 % CI | p | ROI | max DD |
|---|---|---|---|---|---|---|---|---|---|
| **residual learner** | all | 2,069 | 1,112–941–16 | **54.16** | [51.98, 56.34] | [51.90, 56.45] | 0.941 | **+3.38 %** | 23.3 u |
| | 2020–2023 | 1,154 | 617–521–16 | 54.22 | [51.27, 57.14] | [51.10, 57.34] | 0.877 | +3.46 % | 19.8 u |
| | **2024–2027** | 915 | 495–420–0 | **54.10** | [50.81, 57.36] | [51.04, 57.16] | 0.859 | +3.28 % | 23.3 u |
| consensus | all | 1,356 | 712–624–20 | 53.29 | [50.58, 56.00] | [50.59, 56.10] | 0.736 | +1.72 % | 34.2 u |
| | 2024–2027 | 398 | 200–198–0 | 50.25 | [45.23, 55.27] | [45.21, 55.15] | 0.199 | −4.07 % | 34.2 u |
| single-model | all | 1,268 | 646–609–13 | 51.47 | [48.67, 54.27] | [48.63, 54.11] | 0.245 | −1.71 % | 64.6 u |
| | 2024–2027 | 466 | 219–247–0 | **47.00** | [42.39, 51.64] | [42.89, 51.45] | 0.011 | −10.28 % | 64.6 u |
| totals | all | 586 | 290–290–6 | 50.00 | [45.85, 54.15] | [45.49, 54.29] | 0.143 | −4.50 % | 32.4 u |
| | 2024–2027 | 183 | 83–100–0 | **45.36** | [38.00, 52.87] | [39.52, 51.98] | 0.016 | −13.41 % | 27.8 u |

**Verdict: the residual learner is the only family that stays above break-even
overall and in the live era, and its 95 % interval contains break-even in both.**
Converted to a one-sided test: p = 0.059 pooled, p = 0.141 live. That is
"promising and unproven", not "profitable".

The per-season ledger (`edges_selected.parquet`) shows why nobody should bet it
yet — the residual learner's honest seasons are 45.6 %, 46.7 %, 75.0 % (n = 8),
54.9 %, 54.1 %, 52.4 %, 52.7 %, 59.4 %. Three of eight below break-even, and
half the volume lands in one season (2023).

### 4.3 Does the half-life matter?

Barely, for the win rate — a lot, for whether the result is significant. The
residual-learner path with the half-life **fixed a priori**:

| half-life | bets | win % | clustered 95 % CI | p | ROI |
|---|---|---|---|---|---|
| **1** | 2,756 | 54.46 | **[52.59, 56.43]** | **0.986** | +3.92 % |
| 2 | 2,064 | 53.41 | [51.34, 55.42] | 0.826 | +1.94 % |
| 3 | 1,254 | 54.19 | [51.54, 57.06] | 0.917 | +3.42 % |
| 5 | 996 | 54.48 | [51.36, 57.62] | 0.909 | +3.95 % |
| ∞ | 883 | 54.32 | [51.02, 57.53] | 0.875 | +3.63 % |
| *meta-selected (§4.2)* | *2,069* | *54.16* | *[51.90, 56.45]* | *0.941* | *+3.38 %* |

All six land in a 1.05-point band around 54 %, so the **win rate is insensitive
to the half-life**; what changes is the bet count, and with it the power. Only
half-life 1 clears break-even at 95 % (lower bound 52.59 %), and it does so by
placing nearly three times as many bets as half-life ∞ rather than by winning a
higher share of them — a shorter memory selects looser probability thresholds,
which buys volume. The meta-selected path sits right in the middle of the band,
so in this study **the walk-forward half-life selection costs almost nothing**
(0.3 points against the average of the five fixed paths), which is the opposite
of what §4.4's in-sample-to-honest gap does.

The honest reading is therefore: a single pre-committed choice of half-life = 1
would have produced a statistically significant 54.46 % over ten seasons, and
that is exactly the kind of claim this report's machinery exists to distrust —
it is one cell of a 5-cell table, and the other four do not clear. Treat the
meta-selected 54.16 % as the number.

### 4.4 In-sample versus honest

| | best in-sample (screen 2) | honest selected |
|---|---|---|
| pooled spread | 61.84 % (228 bets) | 54.16 % (2,053) |
| live era spread | 57.11 % (408) | 54.10 % (915) |
| pooled totals | 55.59 % (331) | 50.00 % (580) |

**The sweep overstates by 7.7 points pooled and 3.0 in the live era.** Anyone
quoting a sweep cell as an expected win rate is quoting a number that is about
15 % relative too high — and that is *after* both data screens; before them the
pooled overstatement is 23.7 points.

---

## 5. Era and line-source stratification

### 5.1 What the line actually is, per season

The brief's premise needs correcting. Counted off `line_source`:

| seasons | source | tier | multi-book? |
|---|---|---|---|
| 2015–2022 | `sbro` (3.9–5.5 k/season) | `consensus_sbro` | **yes** — real sportsbook closes, 0.117 % mirrored |
| 2023 | `cbbd:consensus` (5,598) | `consensus_cbbd` | **yes** |
| 2024–2025 | `cbbd:ESPN BET` (5,304 / 5,432) | `single_book` | **no** — no provider vote, no sign repair |
| 2026 | `cbbd:Draft Kings` (4,483) + `ESPN BET` (1,256) | `single_book` | **no** |
| 2027 | `cbbd:Draft Kings` (1,584) | `single_book` | **no** |

So **there is no CBBD consensus after 2023.** The brief's "2026–2027 CBBD
consensus is the most trustworthy recent segment" is not what the data holds:
2026–2027 is single-book Draft Kings, and the most trustworthy recent segment is
**2023**, the last multi-book season. This matters two ways — the residual
orientation/mirror contamination cannot be repaired by vote in any season from
2024 on (§2), and a single book's closing number is a softer target than a
consensus, so a live-era edge is *more* likely to be a soft-line artefact, not
less.

### 5.2 The honest path by line-source tier

| family | `consensus_sbro` | `consensus_cbbd` (2023) | `single_book` (2024–2027) |
|---|---|---|---|
| residual learner | 52.50 % (80) | 54.28 % (1,052) | **54.18 % (921), p = 0.874** |
| consensus | 54.95 % (734) | 53.95 % (218) | 50.00 % (404) |
| single-model | 53.74 % (571) | 54.95 % (226) | 47.13 % (471) |
| totals | 50.85 % (299) | 55.77 % (104) | 45.36 % (183) |

Reassuring in one direction: the residual learner's live-era result is **not**
concentrated in a soft-line tier relative to its own history — it is roughly
flat at 54 % across `consensus_cbbd` and `single_book`. Unreassuring in the
other: both of those are the *same four or five seasons*, and the one family
whose edge is confined to the multi-book SBRO era (consensus filters, 54.95 % on
734 bets there and 50.00 % on 404 after) looks exactly like a strategy that was
feeding on the pre-2024 line quality. Note also that the residual learner's
`consensus_sbro` cell is only 80 bets, so its flatness across tiers is really a
statement about 2023-onward alone.

### 5.3 Reading the eras

The pattern across all families is monotone and bleak: whatever worked,
worked best in 2015–2019, was halved by 2020–2023, and is gone by 2024–2027
except for the residual learner. That is consistent with `harness.md`'s own
measurement that the market has got sharper — `corr(margin, −spread)` rises from
~0.60 in the 2010s to 0.653–0.735 in 2026–2027 — and with `bakeoff.md` §1.3's
finding that every model's incremental information collapses across the break.

---

## 6. Where the (non-)edge lives

### 6.1 November, and the death of November

**64 % of every honestly-selected bet lands in calendar November** — the
selector, scoring on past seasons only, keeps choosing November-filtered or
early-season configurations, which is the bake-off's §1.5 finding (the models'
entire differentiation is bought in the first six weeks, where the market's own
information is thinnest) showing up as revealed preference.

The honest path's own month split is too thin to say much — across all four
honest families, November is 52.4 % on 3,398 bets, December 52.7 % on 1,031,
January 53.7 % on 337 and March 58.0 % on 316; the residual learner at half-life
5 has November 55.8 %, December 47.6 %, January 61.6 %. Those swings are noise.

The era split, on the full lined panel with thousands of games per cell, is not
noise, and it is the finding:

**Bet the `ensemble` at a 4-point disagreement, screen 2:**

| | 2015–2019 | 2020–2023 | 2024–2027 |
|---|---|---|---|
| **November** | **59.82 %** (438), +14.2 % ROI | 55.23 % (440), +5.4 % | **49.75 %** (609), **−5.0 %** |
| not November | 55.82 % (541), +6.6 % | 52.90 % (414), +1.0 % | 55.17 % (377), +5.3 % |

And at a 3-point disagreement, where the samples are bigger:

| | 2015–2019 | 2020–2023 | 2024–2027 |
|---|---|---|---|
| **November** | **58.72 %** (826) | 54.48 % (837) | **50.60 %** (1,166) |
| not November | 55.83 % (1,594) | 49.96 % (1,253) | 51.74 % (1,268) |

November's edge decays monotonically and crosses below break-even in the live
era. Every November lined game, no threshold at all: **53.02 % → 52.16 % →
50.18 %** across the three eras (3,342 / 3,432 / 4,637 games). **The market has
closed the November gap**, which is the one gap the whole bake-off said these
models had. The live-era non-November cell (55.17 % on 377) runs the other way
and is the only thing propping up the pooled live number; it is 377 bets with a
95 % interval of [50.0, 60.3] and it contradicts the mechanism, so treat it as
noise until it repeats.

### 6.2 The other splits

From `edges_context.parquet`, for the strategies the honest path actually chose:

Splits of `ensemble` at `x ≥ 4` (2,819 decided bets, 54.52 % overall, screen 2):

* **Neutral sites** looked like the richest vein — **61.1 % on 543 neutral bets**
  before the orientation screen, against 54.0 % non-neutral — and §2.2 shows what
  that was. After screen 2 it falls to **57.41 % on 425** and keeps falling by
  era (64.8 % → 62.9 % → 54.4 %), and the neutral-site closing line is *more*
  accurate than the ensemble in every era (8.49 / 9.01 / 8.88 against 8.54 /
  9.11 / 8.98). There is no neutral-site edge; there was a neutral-site data
  error with a tail this screen does not fully reach.
* **Non-conference** beats conference (**55.20 %** on 2,040 vs **52.76 %** on
  779), which is the November effect wearing a different hat — 81 % of the
  surviving high-edge bets are pre-conference.
* **Favourite vs dog** barely matters (home-fav 54.84 %, home-dog 53.54 %), and
  neither does **bet side** (home 54.66 %, away 54.34 %) — so the result is not a
  one-sided bias dressed up as a strategy. Good.
* **Line size** is flat (≤4: 54.16 %, 4–10: 54.48 %, >10: 54.78 %).
* **Total level** is flat (below median 54.16 %, above 54.70 %).
* **Edge size** rises then collapses: see §2.3 — everything above 8 points is
  data quality, not information.

---

## 7. Is there information at all? Two checks that disagree with the betting sims

### 7.1 The incremental regression

`actual ~ 1 + line + model`, the cleanest "does the model carry anything the
market does not" statistic, per era:

| source | 2015–2019 (21,504) | 2020–2023 (20,348) | 2024–2027 (18,043) |
|---|---|---|---|
| `ensemble` | **0.487 (t 14.2)** | **0.371 (9.8)** | **0.243 (6.3)** |
| `restack_h3` | 0.495 (12.7) | 0.368 (9.8) | 0.244 (6.4) |
| `stackratings` | 0.463 (13.9) | 0.331 (8.7) | 0.159 (4.2) |
| `bayes` | 0.346 (10.4) | 0.252 (7.6) | 0.122 (3.7) |
| `gbm` | 0.202 (7.5) | 0.190 (7.0) | 0.128 (4.7) |
| `fourfactors` | 0.213 (7.9) | 0.154 (5.8) | 0.097 (3.6) |
| `players` | 0.231 (7.6) | 0.169 (5.6) | 0.094 (3.1) |
| `effridge` | 0.292 (9.0) | 0.203 (6.4) | 0.083 (2.6) |
| `elo` | 0.230 (7.0) | 0.170 (5.2) | 0.041 (**1.3**) |
| `statespace` | 0.202 (6.9) | 0.160 (5.5) | 0.034 (**1.1**) |

**The information is real and it is still there in the live era** — the ensemble
carries 0.243 points of home margin the closing line does not, at t = 6.3, on
18,043 games. Note the decay: 0.487 → 0.371 → 0.243, which is the same shape as
the November betting decay and the same shape `bakeoff.md` §1.7 found.

So the models know something, and betting that something does not clear the
vig. Both statements are true at once, and the reason is that **0.24 points of
conditional-mean information is far less than the 0.5-point edge a -110 bet
needs.** A rough calibration: with a residual sd of ~11.2 and a half-point of
true edge, the win-rate lift over 50 % is about `Φ(0.5/11.2) − 0.5 ≈ 1.8` points,
i.e. 51.8 % — below 52.381 %. An edge of 0.243 points buys ~0.9 points of win
rate, i.e. **50.9 %.** The market's price is wider than the models' remaining
information. The incremental regression and the betting sim are not in conflict;
the regression measures the signal and the sim measures signal minus vig.

### 7.2 The no-vig honesty check

For each strategy, on its *own* bet subset: is the model actually more accurate
than the line? `model_mae − line_mae`, positive = the model is worse.

| config | bets | model MAE | line MAE | model − line |
|---|---|---|---|---|
| `rl:rl_gbdt_hinf:p0.56` | 2,208 | 9.151 | 9.018 | **+0.13** |
| `rl:rl_logit_h2:p0.56` | 3,599 | 9.379 | 9.232 | +0.15 |
| `cons:live4:k4:x5:neutral` | 230 | 9.300 | 9.133 | +0.17 |
| `rl:rl_logit_hinf:p0.60` | 762 | 9.496 | 9.329 | +0.17 |
| `single:ensemble:x4:neutral` | 429 | 9.128 | 8.943 | +0.19 |
| `single:ensemble:x4:nonconf` | 2,061 | 9.885 | 9.425 | +0.46 |
| `cons:clean4:k4:x6:nov` | 836 | 10.945 | 9.428 | +1.52 |
| `single:statespace:x8` | 662 | 12.179 | 9.749 | **+2.43** |
| `total:single:stackratings:x7` | 1,997 | 14.926 | 13.229 | +1.70 |
| `total:single:restack_h2:x10` | 333 | 16.034 | 12.800 | **+3.23** |

**On every bet subset the model is less accurate than the line it is betting
against.** That is disagreement selection, exactly as the brief predicted:
conditioning on "the model disagrees a lot" selects games where the model is
unusually far from the truth, because the model is noisier than the market.

It is not formally contradictory — ATS cares only about which *side* of the
number the result lands on, and a forecast can be directionally right while
being wide — but it is a warning, and it ranks the strategies in exactly the
right order. The residual learner's bets are the only ones where the gap is
small (+0.13 to +0.17); the high-threshold single-model and totals strategies,
where the gap is +1.5 to +3.2, are the ones whose honest records are negative.
**Read the gap as a diagnostic: a strategy whose bet subset shows the model 1+
points worse than the line is selecting disagreement, and will not hold.**

---

## 8. Recency weighting — what it bought

The brief required recency weighting throughout. It is applied in four places:
the re-stack fit, the residual learner's sample weights, the walk-forward
selection score, and the "what performs best" ranking (which uses a 3-season
half-life anchored on the last graded season, reported as `recency_win_pct`).

### 8.1 The recency-weighted re-stack

Five walk-forward ridge stacks of the eight models, fit on all games of seasons
< S with `0.5 ** ((S−1−s)/h)` weights, applied to S. Margin MAE, seasons
2016–2027 (61,555 games; 2015 has no history):

| source | pooled margin MAE | live-era (2024–2027) |
|---|---|---|
| `ensemble` (bake-off's weekly stack) | 8.8380 | 9.0227 |
| `restack_h1` | 8.8399 | 9.0222 |
| `restack_h2` | 8.8387 | **9.0216** |
| `restack_h3` | **8.8386** | 9.0220 |
| `restack_h5` | **8.8385** | 9.0225 |
| `restack_hinf` | 8.8387 | 9.0236 |
| closing line | 8.797 | 8.914 |

**Recency weighting the blend is worth about 0.002 of margin MAE — nothing.** A
half-life of 3–5 seasons is nominally best and a half-life of 1 is nominally
worst, and the whole spread is 0.0014 points. That is the expected result given
`bakeoff.md` §4.2's finding that the learned weights stabilise by 2017 and barely
move afterwards: there is no drift for a decay to track. The re-stacks also
match the ensemble's edge quality almost exactly (`reg_model` 0.244 vs 0.243 in
the live era), so the simpler artefact is fine to keep using.

### 8.2 Recency weighting in the selection score

§4.3 prices this one too, and the answer is again "not much": the five fixed
half-lives land in a 1.05-point band (53.41–54.46 %) and the meta-selected path
sits inside it. What the half-life changes is **volume**, not hit rate — a
1-season memory selects looser probability thresholds and places 2,756 bets
where a flat memory places 883, which is why only half-life 1 reaches
significance. So recency weighting the *selection* buys statistical power rather
than edge, and the user requirement is satisfied at a measured cost of roughly
zero.

### 8.3 Ranking with recency

Every honest-path table in `edges_summary.json` carries both the flat win rate
and `recency_win_pct` (3-season half-life, anchored on the last graded season).
They agree on the ordering in every family, which is itself worth noting: the
residual learner leads on both (54.16 % flat, **54.53 % recency-weighted**) and
totals trail on both (50.00 % flat, 48.88 % recency-weighted). Weighting recent
seasons more, as the brief requires, therefore does not change which strategy
"performs best" — it just makes the totals verdict slightly harsher and the
residual-learner verdict slightly kinder.

---

## 9. Totals

Short section because the answer is short. Pooled, the best in-sample totals
configuration is 55.59 % on 331 bets with a reality-check p of 0.600 — i.e. it is
exactly what the best of 252 coin-flipping configurations looks like. In the
live era **no totals configuration in the sweep exceeds 52.09 %**, the honest
selected path goes 45.36 % (183 bets, −13.4 % ROI), and the no-vig check shows
the models 1.7–3.2 points of MAE worse than the closing total on the games they
would bet.

The mechanism is in `bakeoff.md` §4.4: totals are the weakest half of every
model on the board (0.26 behind the market in the live regime against 0.10 for
margins) and adding models to the closing total makes it worse. There is no
totals edge here and the search was not close.

---

## 10. Verdict and what to do

**Does any walk-forward-selected strategy clear -110 break-even with statistical
support?** No.

* **Overall:** the best honest family, the residual learner, goes **54.16 % on
  2,053 decided bets (+3.38 % ROI, 23.3-unit max drawdown)** with a
  date-clustered 95 % interval of **[51.90, 56.45]** — break-even is inside it
  (one-sided p = 0.059).
* **Live era (2024–2027):** **54.10 % on 915 bets (+3.28 % ROI)**, interval
  **[51.04, 57.16]**, one-sided p = 0.141.
* Everything else — single-model thresholds, consensus filters, totals — is at
  or below break-even on the honest path, and **losing in the live era**
  (47.00 %, 50.25 % and 45.36 % respectively).
* The in-sample sweep's best screened configuration is 61.84 %, it does not
  clear Bonferroni, and it survives the reality check only in the pooled segment
  and in neither of that segment's halves.

**Best configurations with their honest numbers**, for the record:

| rank | strategy | honest win % | bets | ROI | live-era win % |
|---|---|---|---|---|---|
| 1 | residual learner, logistic, p ≥ 0.56–0.60, half-life selected | 54.16 | 2,069 | +3.38 % | 54.10 |
| 2 | consensus filters (`clean4`/`core3`, k = n, x 4–6, November/non-conf) | 53.29 | 1,356 | +1.72 % | 50.25 |
| 3 | single-model threshold (`ensemble` x ≥ 4, non-conference) | 51.47 | 1,268 | −1.71 % | 47.00 |
| 4 | totals (`stackratings` x ≥ 5–7) | 50.00 | 586 | −4.50 % | 45.36 |

**The single clearest actionable finding:** the models' edge against the market
was a November edge, and November has closed. 64 % of every honestly-selected
bet lands in November; bet-the-ensemble-at-4-points went 59.8 % in November
2015–2019, 55.2 % in 2020–2023 and **49.8 % in 2024–2027**; and every November
lined game, unfiltered, went 53.0 % → 52.2 % → 50.2 % across the same three
eras. The incremental regression tells the same story from the other side
(`reg_model` 0.487 → 0.371 → 0.243) and §7.1 shows why it cannot be bet: 0.24
points of conditional-mean information buys roughly 0.9 points of win rate over
a coin flip, and -110 asks for 2.4.

Practical consequences:

1. **Do not productionize a betting strategy from this study.** The honest
   numbers are positive but not significant, the sample is 900–2,000 bets, and
   the live-era result sits on single-book closing lines that cannot be
   sign-checked.
2. **Do productionize the two screens.** `flip_suspect` and `orient_suspect` are
   pregame-computable, cost 0.42 % of lined games, and remove a 78 %-win-rate
   mirage that would otherwise contaminate any market-facing display. Anything
   on the site that shows a model-vs-line disagreement should suppress these
   rows — especially since 2024-onward lines get no provider-vote repair.
3. **If a market-facing "edge board" is wanted anyway, the residual learner is
   the right shape for it**: it is the only family whose bet subset shows the
   model within 0.2 points of the line's own accuracy, it is the only one
   positive in the live era, and it degrades gracefully (its worst honest season
   is 45.6 %, against −28.9 % ROI seasons for the single-model family). Display
   it as a probability, not as a recommendation.
4. **The one measurement worth repeating in a year** is §6.1's November table.
   If the live-era November cell recovers above 53 % on 2028–2029 data, the
   market's November gap has reopened and this study should be re-run. If it
   stays at 50 %, the question is closed.

### Honest list of what could still be wrong

* **251 screened rows are a judgment call.** The mirror screen is a direct
  implementation of `harness.md` §1(a). The orientation screen is new here, and
  it conditions on model-vs-line disagreement, which is the thing being tested.
  Its justification is the non-neutral control (§2.2) — the same rule at
  non-neutral sites flags 0.57 % of games and the *line* wins those — but a
  reader who rejects the screen should read the screen-1 column of §2.3 and the
  69.71 % figure instead, and then explain the 14.6-point line MAE.
* **The live era is four seasons, one of them partial.** 2027 stops on
  2026-12-11 and is all non-conference, so it over-weights exactly the November
  regime whose edge is dying.
* **The residual learner's volume is lumpy** — 1,040 of 2,069 honest bets come
  from season 2023 alone, because the meta-selector picked half-life 1 and a
  loose 0.56 threshold that season.
* **Totals coverage in 2015 is 50.7 %** (`harness.md` §6), so the totals sweep's
  early seasons are a biased half-slate.
* **No in-game or opening-line data.** Everything here is closing numbers, which
  is the hardest target; a study of opening-to-close movement might find
  something this one cannot see.
* **Vig is assumed flat at -110.** Real spread prices drift to -105/-115 and the
  2024+ single-book rows are exactly where that drift is largest, so the live-era
  ROI figures carry an unmodelled ±1 % of price risk.

---

## 11. Reproducing

```bash
cd src
python3 -m hoops.exp.edges panel
python3 -m hoops.exp.edges sweep --reps 2000
python3 -m hoops.exp.edges select
python3 -m hoops.exp.edges report
python3 -m pytest tests/test_exp_edges.py -q      # 26 tests
python3 -m pytest tests/ -q                       # 224 tests, green
```

Total runtime **54 s** from a cleared `data/mbb/exp/edges_*`, and the numbers in
this report reproduce exactly (every bootstrap is seeded at `RNG_SEED =
20261212`). `edges_panel.parquet` is the costliest artefact to rebuild (it refits five walk-forward re-stacks); `--rebuild` forces it and the
residual learners. Nothing in this module touches the harness, the store, the
models or any other report — it reads `games.parquet` and the `preds_*.parquet`
files and writes only `edges_*`.
