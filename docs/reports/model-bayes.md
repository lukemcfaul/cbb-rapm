# `bayes` — a hierarchical Bayesian scoring model

Dixon–Coles lineage, basketballised: latent **attack**, **defence** and **pace** per
team, a bivariate normal likelihood on the two offensive efficiencies of a game, and
three layers of pooling (team → conference → season-to-season). MAP inference by one
sparse normal solve per weekly refit — normal likelihood times normal priors is a
structured ridge, so there is no optimiser loop and nothing to warm-start.

```bash
cd src && python3 -m hoops.exp.harness run bayes          # 17 s, 13 seasons
cd src && BAYES_DIAG=1 python3 -m hoops.exp.harness run bayes   # + predictive SDs
```

Files: `src/hoops/exp/models/bayes.py`, `src/hoops/exp/models/bayes_helpers.py`,
`tests/test_exp_bayes.py` (17 tests, synthetic frames only).

---

## 1. Headline

**Pooled margin MAE 8.883** over 2015–2027, 67,056 games, **100 % of the slate**.

| | margin MAE | total MAE | winner % | `reg_model` (se) |
|---|---|---|---|---|
| closing line (`b_line`, 87.2 % of games) | **8.759** | 13.133 | 72.78 | — |
| **`bayes`** | **8.883** | **13.464** | 72.85 | **0.235 (0.019)** |
| `b_torvik_sked` | 8.933 | 13.550 | 72.92 | 0.176 (0.018) |
| `b_home` | 11.369 | 15.125 | 57.07 | 0.004 (0.039) |

It beats the Torvik pregame baseline on margin (−0.050) and on totals (−0.086) at
higher coverage, and its `reg_model` of 0.235 (t = 12.4) is a third larger than
Torvik's — i.e. conditional on the closing line it adds more information than
Torvik does. It does not beat the closing line, which is the correct outcome for an
honest pregame model and the reason to believe there is no leak.

Leaderboard row:

```
 model   seasons   n_games  pred%  margin_mae  margin_rmse  total_mae  score_mae  winner%  cal_slope  resid_sd  n_lined  line_mae  corr_line  reg_model  reg_se  ats0  ats4  ats8
 bayes  2015-2027    67056  100.0       8.883       11.292     13.464      8.108   72.847      1.039    11.291    59895     8.759      0.960      0.235   0.019 51.15 52.83 57.54
```

ATS, betting the side it prefers when it disagrees with the close:
51.15 % at edge 0 (59,656), 51.59 % at 2, 52.83 % at 4, 54.89 % at 6, 57.54 % at
edge 8 (615 bets). The edge-8 number lives in the same residual line
contamination `harness.md` §1(a) warns about; treat it as data error, not alpha.

### Per season

| season | n | `bayes` margin | total | winner % | `b_torvik_sked` | closing line |
|---|---|---|---|---|---|---|
| 2015 | 5,501 | **8.413** | 13.510 | 73.35 | 8.421 | 8.226 |
| 2016 | 5,471 | **8.624** | 13.860 | 73.22 | 8.695 | 8.379 |
| 2017 | 5,523 | **8.701** | 13.573 | 73.17 | 8.757 | 8.761 |
| 2018 | 5,541 | **8.800** | 13.744 | 74.03 | 8.906 | 8.728 |
| 2019 | 5,607 | **8.860** | 13.629 | 73.66 | 8.958 | 8.777 |
| 2020 | 5,331 | **8.876** | 13.374 | 73.19 | 8.952 | 8.749 |
| 2021 | 3,947 | **9.210** | 13.442 | 71.35 | 9.330 | 9.047 |
| 2022 | 5,475 | **8.790** | 13.124 | 72.18 | 8.826 | 8.640 |
| 2023 | 5,715 | **8.934** | 13.120 | 71.78 | 8.961 | 8.826 |
| 2024 | 5,727 | **9.001** | 13.251 | 72.25 | 9.075 | 8.873 |
| 2025 | 5,764 | **9.015** | 13.045 | 73.14 | 9.023 | 8.748 |
| 2026 | 5,752 | **9.139** | 13.822 | 71.99 | 9.164 | 9.002 |
| 2027 | 1,702 | 9.853 | 13.733 | 74.44 | **9.615** | 9.316 |
| **pooled** | **67,056** | **8.883** | **13.464** | **72.85** | 8.933 | 8.759 |

Twelve of thirteen seasons go to `bayes`. The one loss is 2027, and it is the
*predictable* loss: 2027 stops on 2026-12-11, so it is nothing but the first seven
weeks — exactly the regime where this model is weakest (§4). On 2015–2026 the
pooled numbers are 8.858 vs Torvik's 8.915.

---

## 2. The model

For a game at `p` possessions (box-score estimate, shared by both teams), with
`H = 1` at a hosted game and `0` at a neutral site:

```
y_h = 100·home_score/p = mu + h·H + att_h − def_a + e_h
y_a = 100·away_score/p = mu − h·H + att_a − def_h + e_a
p                      = pi + pace_h + pace_a + e_p
(e_h, e_a) ~ N(0, sigma²·[[1, rho], [rho, 1]])
```

and the projection is `p̂ · ŷ / 100`. Possessions are
`FGA − OREB + TO + 0.475·FTA`, averaged over the two team-box rows.

**Pooling, layer by layer.**

1. *Within season.* `att_i ~ N(prior_i + ca_c, tau²)`, with the prior precision
   expressed as `k = sigma²/tau²` in **pseudo-games**. A team's rating is literally
   `(n·data + k·prior)/(n + k)` — November is prior-dominated by construction, not
   by a hand-tuned blend weight. (Test `test_shrinkage_is_n_over_n_plus_k` pins
   that identity.)
2. *Conference.* `ca_c ~ N(0, nu²)` lets a whole conference drift off its priors
   together, so a low-data team inherits from its peers.
3. *Season to season.* The prior mean is a **regression fit on past season pairs
   only**, so the carryover weight is learned rather than asserted:

   ```
   att_t ~ 1 + att_{t−1} + def_{t−1} + att_{t−2} + ret_share
                + att_{t−1}×ret_share + recruit_z + ap + portal
   ```

   For 2023 the fitted attack row is

   | term | coef (pts/100) |
   |---|---|
   | `att_prev` | 0.474 |
   | `att_prev × (ret_share − 0.5)` | 0.344 |
   | `att_prev2` | 0.149 |
   | `ret_share − 0.5` | 7.148 |
   | `recruit_z` | 0.899 |
   | `ap` *(1.0 = preseason #1)* | 2.254 |
   | `portal_in_rating` z | −0.057 |

   Read the first three rows together: a team returning **all** its minutes carries
   `0.474 + 0.344·(+0.5) + 0.149 ≈ 0.80` of last year's attack forward; a team
   returning **none** carries `0.474 − 0.344·(0.5) + 0.149 ≈ 0.45`. That is
   `Store.preseason`'s returning-minutes share acting as the carryover weight,
   exactly as the brief asked, with the weight estimated from history. Recruiting
   and preseason AP act as mean shifts; the portal rating is null for attack and
   barely positive for defence, which is unsurprising given it only exists from
   2022.

**Inference.** Writing the home rows as `X1` and the away rows as `X2`, the
precision is block-diagonal with one `w_g·R⁻¹` block per game, so

```
X'ΩX = a·(X1'X1 + X2'X2) + b·(X1'X2 + X2'X1),   a = w/(1−rho²), b = −rho·w/(1−rho²)
```

which is built sparsely and solved by one Cholesky of an ≈ 880 × 880 dense matrix
(2 + 2·|teams| + 2·|conferences| parameters). Pace is a second, smaller solve of
the same shape. **17 seconds for all thirteen seasons, 270 windows** — the brief
budgeted 45 minutes. Warm starting is moot: there is no iteration.

**Fitted structure** (end-of-season fits, which is where the parameters are best
determined):

| season | `mu` | full home edge `2h` /100 | `pi` | `rho` | sd(att) | sd(def) | sd(pace) |
|---|---|---|---|---|---|---|---|
| 2015 | 102.1 | 4.77 | 65.6 | 0.288 | 6.71 | 6.13 | 2.27 |
| 2016 | 103.7 | 4.52 | 69.8 | 0.274 | 6.79 | 5.95 | 2.39 |
| 2019 | 103.1 | 4.24 | 69.7 | 0.286 | 6.51 | 6.06 | 2.32 |
| 2020 | 100.8 | 4.60 | 69.7 | 0.256 | 6.21 | 6.06 | 2.24 |
| **2021** | 101.3 | **2.98** | 69.9 | 0.236 | 6.75 | 5.87 | 2.16 |
| 2022 | 101.9 | 3.81 | 68.7 | 0.273 | 6.33 | 5.96 | 2.09 |

Two things fall out of the table without being asked for. The 65.6 → 69.8
possession jump between 2015 and 2016 is the 30-second shot clock. And **2021's
home-court edge collapses to 2.98 per 100 against a 4.0–4.8 norm** — COVID
crowd-free arenas, measured rather than assumed, which is also why 2021 is the one
season where the `pi0`/`h0` carry-forward priors are actively wrong.

---

## 3. Did the structure earn its keep?

Ablations, all on the development seasons {2016, 2019, 2023} (16,793 games, base
**8.8083**). Negatives are reported as found.

| variant | margin MAE | Δ | verdict |
|---|---|---|---|
| **full model** | **8.8083** | — | |
| `rho = 0` (independent home/away residuals) | 8.8175 | +0.009 | **ρ is real, payoff small** |
| no conference layer (`k_ca = k_cd = k_cp = ∞`) | 8.8127 | +0.004 | **barely earns its keep** |
| no 3P luck adjustment (`luck = ft_luck = 0`) | 8.8484 | +0.040 | biggest single win |
| no FT luck adjustment | 8.8119 | +0.004 | marginal |
| one transition pair instead of nine | 8.8251 | +0.017 | history helps |
| **no preseason prior at all** (shrink to league mean, retuned `k`) | 9.2795 | **+0.471** | the model's spine |
| no in-season learning (`k_att → ∞`, prior all year) | 9.3729 | +0.565 | sanity floor |
| previous season's games in the in-season fit (`prev_w = 0.15`) | 8.8215 | +0.013 | double-counts the prior |
| separate conference / non-conference home edge | 8.8138 | +0.006 | no |
| rest covariates (back-to-back + centred rest days) | 8.8085 | +0.000 | no |
| winsorise the training margin at 50 /100 | 8.8129 | +0.005 | no |
| separate non-conference pace & scoring level | 8.8088 | +0.000 | null on margin, −0.016 on totals |
| last season's `torvik_prev` adjoe/adjde in the prior design | 8.8559 † | +0.000 | **no** — model stays self-contained |
| GLS weights ∝ possessions | 8.8627 † | +0.002 | no |

† measured at an earlier tuning stage against that stage's base; the sign is what
matters.

**The bivariate ρ.** It is estimated, not assumed, and it is unambiguously nonzero:
**0.24–0.29** on luck-adjusted efficiency, 0.22–0.27 on raw, every season, which is
the shared game flow you would expect (a fast, loose, foul-heavy game inflates both
teams' per-possession scoring). Structurally it is a GLS re-weighting: positive ρ
down-weights the *sum* channel (precision `1/(1+rho)`) relative to the *difference*
channel (`1/(1−rho)`), so the fit automatically leans on margin information. It is
also what makes the predictive SD of the margin honest — `2σ²(1−ρ)` rather than
`2σ²` is a 24 % variance difference. But as a point-estimate improvement it is worth
**0.009 MAE**. Real, nonzero, cheap, and small. Kept.

**The conference layer.** Worth **0.004**, and the tuned optimum is a *weak* layer
(`k_ca = 40`, i.e. a conference needs ~40 pseudo-games of collective evidence before
it moves). The honest reading is that it is nearly redundant: the season-to-season
transition already gives every team a conference-appropriate prior, and a brand-new
D1 program gets its conference's mean prior directly. The conference offset only has
work left to do when a whole conference collectively over- or under-performs its
priors, which is a small effect. It is kept because it is free and because it is the
right fallback for an unmapped team, not because it moves the number.

**What did move the number** was not a hierarchy at all: replacing 30 % of each
side's three-point conversion with the league rate before fitting (`luck = 0.3`).
A hot shooting night is mostly variance; a rating fit on raw points chases it. That
single change is worth 0.040 — four times the conference layer and ρ combined. It
costs a small compression of the rating spread, corrected by `margin_scale = 1.04`
(worth a further 0.005).

---

## 4. Early season, and where the model actually loses

November (13,625 games) and December-onward, pooled over 2015–2027:

| | n | `bayes` | `b_torvik_sked` | closing line |
|---|---|---|---|---|
| **November** | 13,625 | 9.551 | **9.389** | 9.284 |
| **December onward** | 53,431 | **8.713** | 8.816 | 8.630 |

By week of season:

| week | n | `bayes` | Torvik | Δ |
|---|---|---|---|---|
| 0 | 4,221 | 9.988 | **9.620** | **+0.368** |
| 1 | 4,244 | 9.271 | 9.222 | +0.049 |
| 2 | 4,214 | 9.174 | 9.137 | +0.037 |
| 3 | 3,799 | 9.462 | 9.427 | +0.035 |
| 4 | 3,156 | **9.002** | 9.021 | −0.020 |
| 5 | 2,959 | **8.876** | 8.951 | −0.074 |
| 6 | 2,602 | **8.914** | 8.920 | −0.005 |
| 7 | 2,684 | **8.871** | 9.039 | −0.167 |
| 8+ | 39,177 | **8.624** | 8.743 | −0.119 |

The whole deficit is **week 0** — the window with literally zero in-season games,
where the prediction is the preseason prior and nothing else. From week 4 the model
is ahead, and from week 7 it is ahead by a consistent 0.12–0.17. Week 0 is 6.3 % of
the slate, so closing that gap entirely would be worth about 0.023 pooled.

That is a clean statement of what this model is and is not. Its in-season machinery
is better than Torvik's; its *preseason* ratings are worse, because Torvik's are
built from player projections and these are built from team-level carryover —
returning *minutes*, not returning *production*. The Store exposes `ret_min` and
`prev_min` but not which players they belong to, so a production-weighted carryover
would mean reconstructing rosters outside the Store's accessors. That is the obvious
next lever and it is in the player-model lane, not this one.

Also tried for week 0 and rejected: a separate non-conference home-court edge
(the +0.80 week-0/1 home bias of an earlier build turned out not to be a
conference/non-conference HCA difference — it survives the split, and the split
costs 0.006 elsewhere); non-conference pace and scoring levels (null on margin);
non-D1 opponents as a pooled pseudo-team in the training feed (≈ 200 extra games by
day 14 against 676 D1 games — roughly 14 % more early data, judged not worth the
heterogeneity it would inject, and not implemented).

---

## 5. Predictive uncertainty — is the SD calibrated?

With `BAYES_DIAG=1` the model writes a per-game predictive SD to
`data/mbb/exp/bayes_diag.parquet`. The SD is the Laplace one:

```
Var(margin) ≈ (p̂/100)² · σ²_raw · ( margin_scale² · c'A⁻¹c  +  2(1 − rho_raw) )
```

where `c` is the five- or six-term margin contrast (`2h`, ±att, ±def),
`A⁻¹` the posterior covariance from the same Cholesky, and `σ²_raw`/`rho_raw` the
previous season's residual variance and correlation measured against **raw**
(un-luck-adjusted) scores — the intervals have to cover what actually happens, not
the adjusted target the ratings were fit to.

Empirical coverage, 65,354 games, 2015–2026 (2027 is excluded only because the
diagnostic file is flushed at each season boundary):

| nominal | all games | November | December onward |
|---|---|---|---|
| 50 % | **51.99 %** | 52.88 % | 51.78 % |
| 80 % | **81.22 %** | 81.43 % | 81.18 % |
| 95 % | **94.90 %** | 95.21 % | 94.82 % |

Mean predictive SD 11.39 against a realised residual SD of 11.26; `sd(z) = 0.990`.
The intervals are **calibrated to within a point of nominal at every level and in
both halves of the season** — very slightly conservative at 50 %, essentially exact
at 80 % and 95 %, and *no worse in November*, which is the part that matters: the
model widens its intervals early (the `c'A⁻¹c` term is largest when a team has
played nobody) by about the right amount.

The one visible imperfection is the spread of the SDs: binning by predicted SD, the
lowest bin realises `sd(z) ≈ 1.01` and the highest `≈ 0.93`, so the model slightly
over-states how much *more* uncertain its most uncertain games are. Fixing it would
mean shrinking the parameter-variance term, which would cost nothing and gain
nothing at the levels above; left alone.

---

## 6. Leakage posture

Every input comes through a `Store` accessor and the clock:

* `games_before(store.now)` — the only outcome feed, cached per clock value.
* `team_box_before(store.now, seasons=[s])` — possessions and three-point volume.
  Cached per season **only once that season is strictly in the past**; the current
  season is re-derived every window from date-filtered rows.
* `torvik_sked(season)` — read for `conmatch`, `team1/team2` and the ESPN ids only,
  to build the team → conference map (modal label over the season's schedule, 100 %
  coverage, 32–34 conferences). This is the `harness.md` §5 "structure / pregame"
  group; **no projection or ratings-derived column of that file is touched**,
  neither the postgame `prediction` nor the pregame `pre_*`.
* `preseason(season)` — `ret_min_share`, `recruit_points`, `ap_preseason`,
  `portal_in_rating`. This carries the documented `ret_basis == "played"` leak for
  2015–2024 (a player who never played is counted as not returning). It is used, as
  the harness blesses, and it only ever moves a preseason feature.
* `store.games` is never read; `store.market` is never called — **the line is not an
  input anywhere**, which is consistent with the model landing 0.124 *behind* the
  close rather than in front of it.
* `torvik_prev` / `kenpom_prev` are **not used**. `torvik_prev` was tested as a
  prior feature (allowed — it is a previous-season end-of-season file) and did not
  help, so the model is self-contained: its own previous-season fits are the only
  carryover.

Predictions are deterministic and identical with and without `BAYES_DIAG`
(verified: same per-column sums on 2016).

Development and tuning used **{2016, 2019, 2023}** only; the 2015–2027 table above
is a single run against the final hyperparameters.

---

## 7. Final hyperparameters

```python
# shrinkage, in pseudo-games (k = sigma^2 / tau^2)
k_att = k_def = 8.0        k_ca = k_cd = 40.0
k_pace = 4.0               k_cp = 30.0
# intercepts, shrunk to last season's fitted value
k_mu = 40.0   k_h = 60.0   k_pi = 40.0
# likelihood
rho          = estimated per season (fit_rho=True) -> 0.24-0.29
half_life    = 130 days (in-season decay; the response is flat from 80 to 220)
luck = 0.30, ft_luck = 0.30         # share of 3P / FT conversion replaced by the league rate
margin_scale = 1.04, total_scale = 1.0
# end-of-season "true talent" fits (the carryover feature)
eos_k_att = eos_k_def = 4.0   eos_k_ca = 8.0   eos_k_pace = 6.0   eos_k_cp = 12.0
eos_half_life = 0             # no decay: March form did not beat whole-season form
# season-to-season transition regression
trans_pairs = 9   trans_ridge = 1.0
# off by default, each tested and rejected in section 3
hca = "one"   rest = False   nc_level = False   prev_w = 0.0
margin_cap = 0.0   poss_weight = 0.0   use_torvik_prior = False
```

`MIN_SEASON = 2011` bounds how far back the previous-season fits reach, so the 2015
test season gets four pairs and 2019 onward gets the full nine.

---

## 8. What would be worth trying next

1. **Production-weighted carryover.** The single named weakness (§4). Returning
   minutes is a quantity; returning *points created* is the quantity that matters,
   and week 0 is the only place this model loses.
2. **Shooting-luck asymmetry.** The 3P adjustment currently applies one weight to
   both sides of a game because a single score enters both the shooter's attack
   equation and the defender's defence equation. Offensive 3P% is partly skill;
   defensive 3P% allowed is almost pure luck. Separating them needs a design where
   attack and defence appear in different equations — a real structural change, and
   the 0.040 the symmetric version already buys suggests it is where the remaining
   signal is.
3. **A team-specific home-court edge** with heavy shrinkage. Altitude is real
   (Wyoming, Air Force, New Mexico, Utah State) and the 2021 collapse in the table
   above shows the parameter is well enough determined to carry a hierarchy.
