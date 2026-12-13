# `elo` — margin-of-victory score Elo with a learned preseason anchor

**Code:** `src/hoops/exp/models/elo.py` (harness adapter + chosen constants),
`src/hoops/exp/models/elo_helpers.py` (engine, anchor regression, walk driver),
`tests/test_exp_elo.py` (10 tests, synthetic frames only).

```bash
cd src && python3 -m hoops.exp.harness run elo        # 6 s for 2015-2027
cd src && python3 -m hoops.exp.harness leaderboard
```

---

## 1. The result in one line

**Margin MAE 8.933 over 2015–2027, 100 % of the slate.** That is a dead heat with
Torvik's pregame projection (8.9335 vs 8.9327 — 0.0008 points apart on 67,056
games, which is noise), a better total (13.531 vs 13.550) and a worse winner
percentage (72.62 vs 72.92). The closing line is still 0.17 points ahead at
8.759.

The honest summary: **a pure score Elo, which sees nothing but final scores, dates
and a handful of preseason columns, matches a strong public team-rating model on
margin error.** It does not beat it. Where it loses is November, and the reason is
structural rather than a tuning failure (§6).

| model | seasons | games | pred % | margin MAE | total MAE | score MAE | winner % | cal slope | resid sd | line MAE | corr w/ line | reg model (se) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `b_line` | 2015–2027 | 58,484 | 87.2 | **8.759** | **13.133** | 7.941 | **72.78** | 1.005 | 11.13 | 8.759 | 1.000 | — |
| `b_torvik_sked` | 2015–2027 | 66,966 | 99.9 | **8.933** | **13.550** | 8.158 | **72.92** | 0.991 | 11.33 | 8.759 | 0.957 | 0.176 (0.018) |
| **`elo`** | **2015–2027** | **67,056** | **100.0** | **8.933** | **13.531** | **8.148** | **72.62** | **1.033** | **11.35** | **8.759** | **0.957** | **0.140 (0.018)** |
| `b_home` | 2015–2027 | 67,056 | 100.0 | 11.369 | 15.125 | 9.542 | 57.07 | 0.789 | 14.39 | 8.759 | 0.089 | 0.004 (0.039) |

`reg_model` 0.140 with a standard error of 0.018 (t = 7.6) says the model carries
information the closing line does not, at about four fifths of the weight Torvik's
projection carries.

ATS, for completeness — it is not a betting model and the numbers say so:

| edge | 0 | 2 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| bets | 59,649 | 20,934 | 5,629 | 1,720 | 622 |
| win % | 50.06 | 50.38 | 50.93 | 52.55 | 56.01 |

Per-season (seasons **2016, 2019 and 2023 are the tuning seasons** and are
therefore optimistic; they are left in the pooled number and flagged here):

| season | games | margin MAE | total MAE | score MAE | winner % | cal slope | line MAE | home bias |
|---|---|---|---|---|---|---|---|---|
| 2015 | 5,501 | 8.422 | 13.544 | 8.014 | 73.26 | 1.025 | 8.226 | +0.04 |
| 2016 † | 5,471 | 8.667 | 13.935 | 8.269 | 72.84 | 1.035 | 8.379 | +0.10 |
| 2017 | 5,523 | 8.729 | 13.643 | 8.124 | 73.49 | 1.050 | 8.761 | −0.00 |
| 2018 | 5,541 | 8.892 | 13.831 | 8.272 | 73.98 | 0.999 | 8.728 | +0.09 |
| 2019 † | 5,607 | 8.916 | 13.640 | 8.171 | 73.48 | 1.022 | 8.777 | +0.00 |
| 2020 | 5,331 | 8.897 | 13.417 | 8.055 | 72.59 | 0.991 | 8.749 | +0.08 |
| 2021 | 3,947 | 9.250 | 13.490 | 8.201 | 71.07 | 1.047 | 9.047 | −0.52 |
| 2022 | 5,475 | 8.841 | 13.236 | 8.014 | 72.11 | 0.995 | 8.640 | −0.07 |
| 2023 † | 5,715 | 8.985 | 13.197 | 7.996 | 71.85 | 0.989 | 8.826 | +0.31 |
| 2024 | 5,727 | 9.037 | 13.329 | 8.121 | 71.99 | 1.048 | 8.873 | −0.14 |
| 2025 | 5,764 | 9.058 | 13.090 | 8.020 | 72.15 | 1.058 | 8.748 | +0.32 |
| 2026 | 5,752 | 9.220 | 13.898 | 8.375 | 71.85 | 1.073 | 9.002 | −0.15 |
| 2027 | 1,702 | 10.032 | 13.943 | 8.646 | 74.15 | 1.152 | 9.316 | +0.49 |

† tuning season.

Against Torvik, season by season (negative = Elo better): 2015 +0.00, 2016 −0.03,
2017 −0.03, 2018 −0.01, 2019 −0.04, 2020 −0.05, 2021 −0.08, 2022 +0.02,
2023 +0.02, 2024 −0.04, 2025 +0.04, 2026 +0.07, **2027 +0.44**. Eight of thirteen
seasons go to the Elo; 2027 alone costs it the pooled tie-break.

---

## 2. What the model is

Two ratings per team, both in **points**, both maintained by one online
gradient-descent step per game, in date order:

```
pred_margin = shrink · (net_home − net_away) + home_edge
pred_total  = lbar + shrink_tot · (lvl_home + lvl_away + goff − lbar)
pred_home   = (pred_total + pred_margin) / 2
pred_away   = (pred_total − pred_margin) / 2
```

`net` is the margin-of-victory Elo. It is written in points rather than Elo units
on purpose: the logistic link and the 400-point scale exist to turn a rating gap
into a *win probability*, and the thing being scored here is a *margin*, so the
link is a detour that costs a parameter and buys nothing. In points, the Elo
update is exactly one SGD step on squared margin error:

```
net_home += K_home · clip(actual_margin − pred_margin)
net_away −= K_away · clip(actual_margin − pred_margin)
```

`lvl` is the same machinery pointed at the total, which is what lets the model
emit two scores rather than a spread. `net` and `lvl` together span the same
space as an offence/defence pair; parameterising them as (margin, total) rather
than (offence, defence) just means the two learning rates can be tuned
independently, which they need to be (`k_net` 0.045, `k_lvl` 0.05, and the total
wants a 0.88 calibration the margin does not).

Beyond the textbook:

* **Residual clipping** at ±28 points — the 538 MOV multiplier's job, done
  directly in margin space.
* **Glicko-style early widening**: `K × (1 + 1.6·e^(−games_played/6))`, per team,
  so a team's first game moves it 2.6× as far as its twentieth.
* **Home court**: a 3.3-point league edge, a ridge-ish per-team deviation learned
  online (sd 0.19 points after 17 seasons), +1.2 extra decaying over a team's
  first games, and +0.8 for the nominal home side at "neutral" sites.
* **A fast league scoring offset** (`goff`, one number fed by every game) so a
  rule change moves the totals in a week instead of a month.
* **The preseason anchor**, which is the piece that matters most — next section.

**Leakage.** The model reads exactly two things: `store.games_before(store.now)`,
which the harness guarantees is strictly before the window start, and
`store.preseason(season)`, which the store allows for the current season because
it is preseason information. A persistent cursor means every game is folded in
exactly once, in date order, in the first window after it was played.
`store.market` is never called. Seasons 2010–2014 are burn-in: the engine walks
them for ratings and anchor training without predicting them.

The engine, the anchor fit and the walk driver live in `elo_helpers.py`, and
`walk()` replays a games table in exactly the harness's window order — so the
tuning grid and the scored model are the same code. A 13-season harness run is
**6 seconds**; a tuning evaluation on the three dev seasons is 0.6 s, which is
what made a 140-point random search affordable.

---

## 3. The preseason anchor (the one lever that is worth a lot)

At every season boundary each team's `net` is **replaced** by the prediction of a
ridge regression refit on completed seasons only:

```
end_of_season_net(team, S)  ~  1
                             + net at the end of S−1          (raw points)
                             + net at the end of S−2          (raw points)
                             + "no previous season" dummies
                             + z(log recruit_points)          On3
                             + z(log recruit_points_247)      247, top-50 only
                             + z(ret_min_share)               ESPN player_box
                             + z(ret_min_share) · [roster basis]
                             + z(portal_in_rating)            CBBD
                             + z(portal_net)
                             + z(preseason AP credit)         ESPN rankings
```

Older season-pairs are down-weighted with an 8-season half-life. By the first
test season the fit has four completed pairs of burn-in to train on; by 2027 it
has sixteen.

Letting the regression learn the carryover fraction instead of setting it by hand
is worth **0.14 margin MAE** on the dev seasons — by far the largest single
effect found (anchor_w 0.0 → 1.0: 8.994 → 8.858). And the coefficients are
interesting in their own right:

| fit for season | prev net | prev-2 net | new-team | On3 | 247 | ret_min | ret_min · roster | portal rating | portal net | AP |
|---|---|---|---|---|---|---|---|---|---|---|
| 2015 | **0.751** | 0.051 | −4.30 | 0.53 | 0.63 | 1.79 | — | — | — | 0.59 |
| 2019 | **0.693** | 0.100 | −3.38 | 0.61 | 0.82 | 1.85 | — | — | — | 0.52 |
| 2023 | **0.655** | 0.139 | −3.30 | 0.65 | 0.63 | 1.69 | — | −0.07 | 0.13 | 0.55 |
| 2026 | **0.637** | 0.152 | −3.54 | 0.70 | 0.61 | 1.65 | −0.77 | 0.28 | 0.41 | 0.51 |
| 2027 | **0.623** | 0.160 | −3.53 | 0.73 | 0.64 | 1.66 | −0.93 | 0.36 | 0.34 | 0.55 |

The carryover fraction falls from 0.75 to 0.62 across the sample. Nobody told it
to: the transfer portal made last season's rating a worse predictor of this one,
and a regression refit every year tracks that on its own. The portal columns also
appear exactly when the feed does (2022) and grow.

### 3.1 A measurement of the store's documented `ret_basis` leak

`Store.preseason()` warns that `ret_min_share` is derived from a published roster
for 2025–2027 (`ret_basis == "roster"`, clean) and from "who records minutes in
the season at all" before that (`ret_basis == "played"`, a small leak). **This
model puts a number on that leak.**

* Turning `ret_min_share` off entirely costs **0.049 margin MAE** on the dev
  seasons (8.858 → 8.907). All three dev seasons are `played`-basis.
* Given a separate ridge-shrunk coefficient, the roster regime lands at
  1.66 − 0.93 = **0.73 points per sd**, against **1.66** for the `played` regime.

So the leaky version of the feature is measured as **2.3× as predictive as the
clean one**, on the same underlying quantity. Most of the extra is the leak.
Consequences, stated plainly:

1. **Seasons 2015–2024 of this model's scorecard are optimistic**, by something
   under 0.05 margin MAE, from a leak the harness sanctions. So is every other
   model's, if it uses `preseason()`.
2. Seasons **2025–2027 are clean** on this axis — and they are the three worst
   seasons in the table.
3. Splitting the coefficient is itself a leakage fix, not a tuning choice: it is
   *exactly* dev-neutral (the dev seasons are all `played`, so the roster column
   is identically zero in all of their training rows and the predictions do not
   move by a float).

The feature is kept, because the store sanctions it and dropping it would be
pretending the problem is solved rather than disclosed.

---

## 4. Chosen hyperparameters

Tuned on seasons **{2016, 2019, 2023}** only — 16,793 games — by one-at-a-time
sweeps followed by a 140-point random search over the twelve margin parameters
jointly.

| group | parameter | value | note |
|---|---|---|---|
| margin rating | `k_net` | 0.045 | flat optimum over 0.038–0.052 |
| | `clip_m` | 28.0 | near-inert (§5) |
| | `early_boost` / `early_tau` | 1.6 / 6.0 | Glicko-style widening |
| | `shrink` | 0.95 | output calibration |
| home court | `hca0` | 3.3 | matches METHODOLOGY §18's independent 3.0–3.4 |
| | `k_hca` | 0.0005 | deliberately slower than optimal (§5) |
| | `k_hcadev` | 0.005 | per-team deviation, sd 0.19 pts |
| | `hca_carry` | 0.5 | of the deviation, across the offseason |
| | `hca_neutral` | 0.8 | the nominal home side still wins at "neutral" sites |
| | `hca_boost` / `hca_tau` | 1.2 / 4.0 | extra edge in a team's first games |
| total | `k_lvl` | 0.05 | |
| | `clip_t` | 60.0 | |
| | `carry_lvl` | 0.65 | |
| | `shrink_tot` | 0.88 | |
| | `k_goff` | 0.004 | fast league scoring offset |
| anchor | `anchor_w` | 1.0 | pure regression anchor |
| | `ridge` | 5.0 | |
| | `use_prev2` | True | two seasons back, worth 0.003 |
| | `train_halflife` | 8.0 | seasons |
| | `new_net` | −5.0 | a never-seen team starts below average |

Two of these are **not** the dev-optimal value, and both choices are deliberate:

* `k_hca = 0.0005` instead of 0. A frozen 3.3-point home edge was 0.0016 better
  on the dev seasons, but 2021 was played in empty arenas and none of the dev
  seasons is 2021. A slow drift costs almost nothing and does not assume the
  home edge is a constant of nature. (It drifts to 3.225 by the end of 2027.)
* `train_halflife = 8.0`. Dev-neutral (8.8583 → 8.8585, i.e. 0.0002), adopted on
  the prior argument that the portal is a regime change and a fit pooling fifteen
  equally-weighted seasons will lag it. **This is the one change made after
  seeing the full-season table**, and it is therefore a second look at the test
  seasons; the pre-change run scored 8.9355 and the post-change run 8.9327. Both
  numbers are in this report so the reader can discount as they like.

Nothing else was changed after the full run.

---

## 5. What did not work

Everything here was measured on {2016, 2019, 2023} and **rejected**. Most of it is
in the code behind a parameter, defaulted off, so it can be re-measured rather
than re-argued.

| lever | dev margin MAE | verdict |
|---|---|---|
| *(reference: chosen configuration)* | **8.858** | — |
| **MOV residual clipping**: 10 / 14 / 18 / 22 / **28** / 40 / none | 8.948 / 8.903 / 8.887 / 8.881 / **8.880** / 8.880 / 8.880 | **inert above ~20.** Clipping is the 538 MOV multiplier's whole purpose, and in margin space it does nothing: the residual is already a signed error, so a 40-point win against a 25-point projection is a 15-point residual, not a 40-point one. The multiplier is solving a problem that only exists under the logistic link. Kept at 28 as a cheap guard against a 60-point outlier. |
| **Autocorrelation guard** `K/(1+g·\|pred\|)`, g = 0.005…0.04 | 8.881 → 8.898 | no gain; best g is 0.005, worth 0.0012, inside noise. Same reason as above. |
| **Glicko/Kalman per-team variance** replacing the K schedule (`mode="kf"`, gain = v_i/(v_i+v_j+σ²), process noise per game, variance re-inflated at the season boundary), 12-point grid over q and v₀ | best 8.872 vs 8.868 sgd | **no gain.** The hand-tuned exponential K schedule already *is* the steady-state Kalman gain; making the variance explicit buys nothing once `early_boost` is fitted. This is the lane's headline idea and it does not pay. |
| **Two-timescale Elo** — blend a slow and a fast rating, 5 K values × 11 weights | best 8.875 vs 8.875 solo | no gain at any pair. The optimal weight on the second timescale is 0.0–0.1. |
| **Polyak averaging** of the rating path (EMA of the rating, blended into the prediction — a gamma memory kernel instead of an exponential one), 3 rates × 3 weights | 8.858 → 8.860–8.885 | no gain, monotonically worse in the blend weight. Taken with the row above: the single exponential kernel is not merely adequate, it is optimal within the families tried. |
| **Pace interaction on the margin**, `margin ∝ (pred_total/league)^β`, β = 0.5 / 1.0 / 1.5 | 8.874 / 8.877 / 8.884 vs 8.874 | no gain. Fast games do not have proportionally bigger margins, or at least not by enough to beat the noise in the pace estimate. |
| **Log-additive (multiplicative) totals** — `total = exp(lvl_h + lvl_a)` | total MAE 13.678 vs 13.654 | no gain. Totals are additive in the two sides' scoring levels, not multiplicative. |
| **Games against non-D1 opponents**, folded in through one shared pseudo-opponent that learns its own rating (420–550 games a season, ~25 % of November's slate) | 8.881 vs 8.858 (total 13.552 vs 13.585) | **actively hurts the margin.** The idea is right — in November a team may have played three D1 games and two guarantee games — but non-D1 opponents range from Division II to decent low-majors, and one shared rating turns that spread into noise. Helps the total slightly; not worth 0.023 of margin. Implementation kept (`walk(extra=…)`, `SENTINEL`). |
| **Rest days**, `rest_home − rest_away` clipped to ±5 | corr with residual −0.012, slope −0.08 pts/day (wrong sign) | no signal, matching METHODOLOGY §23's independent rejection on the RAPM model. Not implemented. |
| **Expanding the anchor's spread** (`anchor_scale` 0.9 / 1.1 / 1.2 / 1.35) | 8.901 / 8.892 / 8.992 / 9.478 | **rejected, and instructive.** November under-predicts big home margins (bias +1.75 on games projected at 15+), which looks like the anchor over-shrinking. It is not fixable this way: the anchor is trained on ratings that were themselves rescaled, so the scale factor compounds across seventeen rollovers and the rating variance explodes. |
| **Early-season output expansion** (`shr_boost`, decaying in games played — the non-compounding version of the above) | 8.872–8.886 vs 8.874 | no gain. The compression really is the right conditional mean; the November bias is not an over-shrinkage artefact. |
| **Pull toward the anchor** each game, 0.002–0.02 | 8.880 best vs 8.882 | 0.002, inside noise. Left at 0. |
| **Torvik `adjoe − adjde` from the previous season** as an extra anchor feature (legal: an end-of-season file for an earlier season) | 8.8754 vs 8.8753 | **exactly no gain.** The model's own end-of-season Elo is already as informative about next season as Torvik's AdjEM. Pleasing, and it means the model needs no third-party rating anywhere. |
| **Anchor target = rating after 8 / 14 games** instead of end-of-season | 8.871 / 8.867 vs 8.868 | no gain. The anchor is used for November games, so the early-season rating is the matched target; it is also a noisier one, and the two cancel. |
| **Online home-court advantage**, `k_hca` 0.003 (the natural value) vs 0 | 8.864 vs 8.857 | **a frozen 3.3 beats learning it.** 3.3 is independently corroborated by METHODOLOGY §18 (3.0–3.4 from four seasons of final scores), so there is little to learn and the online estimate mostly adds noise. Shipped at 0.0005 anyway, for 2021. |
| **140-point random search** over `k_net`, `early_boost`, `early_tau`, `clip_m`, `shrink`, `hca0`, `hca_boost`, `hca_tau`, `k_hcadev`, `hca_carry`, `hca_neutral`, `ridge` | best 8.8551 vs 8.8585 chosen | **0.0034, and the top fourteen configurations are scattered across the whole box** (`k_net` 0.032–0.048, `early_tau` 3.7–10.3, `shrink` 0.92–0.98). That is a flat plateau, not a peak: the chosen point is at the optimum and the residual 0.003 is sampling noise. Not adopted — it would be fitting 16,793 games of noise. |

---

## 6. Where the model actually loses: November

Error by month on the dev seasons, against the closing line on the same games:

| month | games | Elo | line | gap | Elo bias |
|---|---|---|---|---|---|
| Nov | 3,162 | 9.508 | 9.171 | **+0.34** | +0.93 |
| Dec | 3,240 | 8.945 | 8.818 | +0.13 | +0.02 |
| Jan | 4,346 | 8.620 | 8.460 | +0.16 | −0.11 |
| Feb | 4,036 | 8.672 | 8.534 | +0.14 | +0.16 |
| Mar | 1,990 | 8.726 | 8.593 | +0.13 | +0.01 |

From December onward the model is 0.13–0.16 behind the market, which is a normal
distance for a good model. In November it is 0.34 behind, and the gap has been
widening: November-only, versus Torvik, 2024 +0.07, 2025 +0.25, 2026 +0.41,
2027 +0.54.

That explains 2027 completely. The 2027 sample stops on 2026-12-09, so it is
*entirely* November and early December — the regime where the model is weakest,
and where a projection built on player-level preseason information (which Torvik
has and this model does not) is worth the most. It is not a bug and it is not
fixable inside this lane: a score Elo has nothing to go on in November but last
year's scores and eight preseason columns.

Two November diagnostics did lead to shipped fixes, both small:

* **Non-neutral games had a +1.02 bias in November** against +0.12 overall →
  `hca_boost`, an extra 1.2 points of home edge decaying over a team's first four
  games. Worth 0.004.
* **"Neutral"-site games had a +0.69 bias all season** → `hca_neutral = 0.8`.
  ESPN's neutral flag covers multi-team events and conference tournaments where
  the nominal home side often is not truly neutral. Worth 0.002.

The third diagnostic — the +1.75 bias on November games projected at 15+ — is the
anchor's regression to the mean, and §5 records two failed attempts to undo it.

---

## 7. Reproducing

```bash
cd src
python3 -m hoops.exp.harness run elo            # writes data/mbb/exp/preds_elo.parquet
python3 -m hoops.exp.harness leaderboard
python3 -m pytest ../tests/test_exp_elo.py -q   # 10 tests, no data lake
```

`PARAMS` in `models/elo.py` is the full configuration; every rejected lever above
is a parameter in `elo_helpers.DEFAULTS`, defaulted off, so a re-measurement is a
one-line change. `elo_helpers.walk(games, params, test_seasons, preseason)`
reproduces a harness run without the harness, in 0.6 s per three seasons, which
is how the sweeps in §5 were run.
