# On-court lineup impact — honest walk-forward RAPM, 2024–2027

What a player-impact model is worth when its ratings have **not** seen the games
they are graded on. `b_rapm` is the same estimator with the clock removed; this
report measures the difference.

> **`rapm_fore` sets `MODEL_FORESIGHT = True`.** It reads the box score of the
> game it is predicting to learn who dressed, so it is **not out of sample** and
> its leaderboard row is comparable only with other foresight-mode rows — never
> with `b_line` or `b_torvik_sked`. `rapm_blind` is the leak-free twin and every
> headline below is its number.

Built 2026-12-12, **revised the same day** when
`cbbd/substitutions_2025.parquet` landed and replaced a 27 %-coverage season with
a complete one (§1.2 — it moved the pooled number by 0.35 and changed the
ensemble verdict). Module `src/hoops/exp/players_stint.py`, models
`src/hoops/exp/models/rapm_blind.py` and `rapm_fore.py`, tests
`tests/test_exp_rapm.py` (36, synthetic frames only), artefacts in
`data/mbb/exp/` (gitignored).

```bash
cd src
python3 -m hoops.exp.players_stint build      # stints_exp_<season>.parquet      8 s
python3 -m hoops.exp.players_stint fits       # the prior chain                  8 s
python3 -m hoops.exp.harness run rapm_blind --seasons 2024-2027   #            40 s
python3 -m hoops.exp.harness run rapm_fore  --seasons 2024-2027   #            41 s
python3 -m hoops.exp.players_stint ratings    # ratings_stint.parquet           36 s
python3 -m hoops.exp.players_stint analyze    # player_stint_summary.json       44 s
python3 -m pytest tests/test_exp_rapm.py -q
```

**Seasons 2024–2027 only, and the restriction is the data's.** CBBD's
`/substitutions` endpoint begins at season 2024 and ESPN's play-by-play carries
no substitution events before 2025-02-12, so for 2015–2023 there is no lineup
design matrix to fit — not a thin one, none. Every comparison is therefore
against the bake-off's **live-regime** column (2024–2027), which
`docs/reports/bakeoff.md` §6.2 says production should plan on anyway.

---

## 0. The headline, first

| | pooled 2024–27 | 2025–27 | 2026–27 |
|---|---|---|---|
| **`rapm_blind`** margin MAE | **9.539** (18,748 games, 99.0 % of the slate) | 9.472 | 9.655 |
| `rapm_fore` margin MAE | 9.588 | 9.524 | 9.709 |
| closing line, same games | 8.902 | 8.914 | 9.066 |
| **`b_rapm`** (retrospective), same 7,405 games | — | — | **8.902** |

Four findings, each measured below:

1. **Retrospective inflation is 0.75 points of margin MAE** (9.655 → 8.902 on an
   identical 7,405-game set), 3.8 points of winner accuracy, and — the one that
   matters for anyone reading `b_rapm`'s ATS row — **13.7 points of ATS win rate
   at edge 4** (64.77 % → 51.10 %). Its `reg_model` of 0.801 at t = 24.8 becomes
   0.124 at t = 4.0: real, but six times smaller. §3.1.
2. **Foresight makes it worse, significantly**: +0.049 [+0.032, +0.065] pooled
   and **+0.136 [+0.045, +0.219]** on the games a top-3 player actually missed. A
   one-number minute-share scalar *gains* 0.062 [0.020, 0.103] on those same
   games. The player-specific channel delivers **41 %** of the correction the data
   demands and buys it with 1.5 points of noise per affected game. §5.
3. **Decorrelation is real but it is paid for in accuracy.** Error correlation
   with the bake-off eight is **0.937–0.952** against their own **0.985** mean
   pairwise — at the 0.95 bar rather than comfortably under it, and the reason is
   instructive: the earlier, worse version of this model correlated 0.904–0.923.
   **Decorrelation was largely a function of being bad in November.** The ridge
   stack now gains +0.018 held out on 2027 (weight 0.078) against +0.008 before.
   §6.
4. **The cleanliness screen is dropped**, on measurement: it costs
   +0.116 [+0.070, +0.160] of margin MAE on 2024 and nothing either way on 2025
   (+0.007 [−0.009, +0.023]). `SCREEN = False`. §4.

And the structural fact behind all of it: **the deficit is November.** The model
trails the closing line by **1.48** points in November (25.2 % of the slate) and
by **0.34** from December onward. Over January–March 2026 it posts 8.926 against
the line's 8.759 and `bayes`'s 8.804 — level with Torvik's own pregame
projection.

---

## 1. Where the stints come from

One row per constant-10-man segment, `data/mbb/exp/stints_exp_<season>.parquet`,
date-sorted and restricted to the 94,224-game D1-vs-D1 spine of `harness.md` §1.

| season | source | segments | spine games | coverage | five-man **both** sides |
|---|---|---|---|---|---|
| 2024 | `cbbd/substitutions_2024.parquet`, intersected here | 192,866 | 5,718 / 5,727 | 99.8 % | 86.66 % of seconds |
| 2025 | `cbbd/substitutions_2025.parquet`, same code path | 193,900 | **5,750 / 5,764** | **99.8 %** | **97.96 %** |
| 2026 | `processed/stints_2026.parquet` (repo pbp reconstruction) | 283,906 | 5,727 / 5,752 | 99.6 % | 100 % |
| 2027 | `processed/stints_2027.parquet` | 89,484 | 1,691 / 1,702 | 99.4 % | 100 % |

### 1.1 Building a CBBD season out of intervals

Each CBBD substitution row is a complete on-court interval, so intersecting the
two teams' intervals at the union of their endpoints gives exact constant-lineup
segments. Three things the feed does not contain are supplied by
`build_stints_cbbd`:

* **ids.** CBBD game ids are its own: 5,721 of 5,727 (2024) and 5,755 of 5,764
  (2025) spine games join on (date ± 1 day, unordered ESPN pair) — the same key
  and the same counts `docs/reports/cbbd.md` reports. CBBD athlete ids are also
  its own, and `crosswalk/players.parquet` carries only the 68-row
  `cbbd_athlete` sample, so the map is rebuilt with the crosswalk's own key
  (`hoops.crosswalk.normalize_player` on (ESPN team, name)):

  | route | 2024 share of court-seconds | 2025 |
  |---|---|---|
  | exact normalized name inside the team | 98.30 % | **99.21 %** |
  | last name + closest season minutes | 1.50 % | 0.73 % |
  | unresolved → synthetic negative id | 0.19 % | **0.06 %** |

  Zero collisions in either season (no two CBBD athletes map to one ESPN athlete
  on a team). The unresolved keep a lineup slot under a negative id, are fitted
  into the shared non-D1 column, and are never published.

* **points.** `subIn_/subOut_teamPoints` are readings of the running score; a
  monotone step function through them (`_step_value`) gives each segment's points
  as a score delta. It telescopes exactly, so **99.18 % (2024) / 99.60 % (2025)**
  of games reconcile to the ESPN final score on the nose; the residual is
  CBBD-vs-ESPN final-score disagreement, which `cbbd.md` measures independently.

* **possessions.** The feed has none. Each team's ESPN box-score possession count
  (`hoops.project.team_possessions`) is split across its segments in proportion
  to elapsed seconds. Since the O/D response is `100 × pts / poss` weighted by
  `poss`, that is equivalent to weighting by seconds and scaling by the team's
  game pace.

### 1.2 Season 2025, rebuilt from CBBD — the coverage hole is **RESOLVED**

The first version of this report called season 2025 "the single biggest data fact
in this report": `lineup_qa_2025.json` recorded 4,550 of 6,136 games with
`no_subs`, because ESPN's play-by-play carries no substitution events for the
2024-25 season until **2025-02-12**. The season was predicted almost entirely
from the 2024 prior, 2026's prior was built on a quarter-season fit, and the
recommended fix was ~366 CBBD API calls.

Those calls were spent. `substitutions_2025.parquet` (430,190 intervals, 6,281
games, 364/364 teams) runs through the same `build_stints_cbbd` path and replaces
**1,574 games with 5,750**. The 2025 feed is also markedly *cleaner* than 2024's:

| | 2024 | **2025** |
|---|---|---|
| per-team-side court-seconds at exactly five | 92.96 % | **98.97 %** |
| — at four | 3.71 % | 0.69 % |
| — at six | 2.90 % | 0.32 % |
| five on five on **both** sides at once | 86.66 % | **97.96 %** |
| games clean on both sides | 3,456 / 5,718 (60.4 %) | **5,090 / 5,750 (88.5 %)** |
| score reconciles exactly | 99.18 % | 99.60 % |

Independently reproduced here from the raw intervals, and it agrees with
`cbbd.md`'s own 2025 audit (98.94 % exactly-5, 88.51 % clean both sides).

**What it bought.** The rebuild and the screen decision of §4 are separable, and
both are reported:

| metric | before (ESPN 27 % feed, screen on) | CBBD 2025, screen on | **shipped** (CBBD, screen off) |
|---|---|---|---|
| **pooled 2024–27 margin MAE** | 9.929 | 9.580 | **9.539** |
| 2024 | 9.806 | 9.806 | 9.690 |
| **2025** | **10.072** | 9.250 | **9.232** |
| 2026 | 9.687 | 9.415 | **9.411** |
| 2027 | 10.690 | 10.481 | **10.487** |
| `rapm_fore` pooled | 9.981 | 9.621 | 9.588 |
| corr with closing line | 0.801 | 0.874 | **0.881** |
| `reg_model` (t) | 0.049 (2.86) | 0.055 (2.80) | **0.061 (3.06)** |
| November gap vs line | 1.97 | 1.51 | **1.48** |
| December-onward gap | 0.70 | 0.39 | **0.34** |
| inflation vs `b_rapm` | +1.012 | +0.754 | **+0.753** |

So **−0.349 of the pooled 0.390 is the 2025 rebuild and −0.041 is the screen**.

Two things worth noticing. **2024 is untouched by the rebuild** (9.806 both
times, to three decimals) — the right control, since nothing about 2024's inputs
changed. And **2026 improved by 0.276 without a single new 2026 stint**: its
prior *is* the 2025 fit, so a better 2025 propagates forward. The coordinator's
brief expected only 2025 to move; the prior chain is why three seasons did.

---

## 2. The estimator

### 2.1 The design and the fit

`mbbrapm.rapm.build_od_system`'s model, vectorised so it can be built once a
season instead of once a week:

```
100 * pts / poss  ~  intercept + sum(O over the five on offence)
                               + sum(D over the five on defence)
                               + [offence is at home] * hca
```

two rows per segment (each side's offence), weight `poss`, columns
`[O block | D block | hca | intercept]`. The non-D1 column of the production
builder is kept. Fitting is a matrix-free conjugate gradient on the normal
equations — `X'(w·(Xv)) + λv` — so nothing the size of `X'X` is formed and each
week warm-starts from the previous week's solution. A full-season 2026 solve
(567,812 rows × 9,962 columns, 6.5 M non-zeros) takes **0.24 s**; a warm-started
weekly refit takes **0.03 s**. The whole 4-season walk-forward is 40 s.

### 2.2 How the clock is enforced

The design is built over the **whole season** and the as-of fit is taken by
zeroing the sample weight of every row whose game is dated on or after the window
start. Two consequences, both pinned by tests:

* a zero-weight row contributes nothing to `X'WX` or `X'Wy`, so the fit is
  *identical* to one built from the prefix alone
  (`test_future_rows_cannot_change_an_as_of_fit` asserts agreement to 1e-4 on a
  synthetic season);
* the column index therefore contains players who have not appeared yet, and a
  column with no positive-weight row has `A[:, j] = λ·e_j` and `b[j] = 0`, so its
  coefficient is **exactly** 0 and its rating is **exactly** its prior
  (`test_a_player_with_no_as_of_rows_gets_exactly_his_prior`). No information
  from the future can reach a prediction through it.

Everything else is as-of in the ordinary way: stints from games before the clock,
minutes from `foresight.rotation_before`, pace and league scoring level from
`store.team_box_before`, and the ridge penalty cross-validated (game-grouped,
3-fold) **on the as-of rows only**, re-chosen each time the weighted-row count
passes 4 k / 16 k / 64 k / 256 k. A November fit wants four times the penalty a
March one does, and freezing one value for the season costs real accuracy.

The previous-season ratings used as the prior are a full-season fit of season
`S−1`, which finishes in April before season `S` tips off in November; the engine
raises if that is ever not true.

### 2.3 The prior chain, and the November problem

`hoops.prior.prior_vectors` verbatim: ridge shrinks toward
`DECAY × last season's rating` for returning players and toward
`hoops.boxprior`'s box-score estimate for players with no rating. `DECAY = 1.5`
is **inherited** from `hoops.prior.DECAY["mbb"]`, not re-tuned here. Two
departures from production, both forced by walking forward:

**(a) Each previous-season rating is pre-shrunk by its own reliability,
`minutes / (minutes + 400)`.** Production's flat 1.5 assumes a full season behind
every rating. This mattered enormously when 2025 was a quarter-season (without it
the 2026 ratings correlated 0.838 with the published ones and the leaderboard
filled with 750-minute players; with it, 0.954). With 2025 now complete it
matters much less, but it is kept: it is the right shape for any season whose
feed is partial, and 2027's prior is still a *mid*-season fit by the time the
2027 windows run.

**(b) Players with no design column at all get exactly their prior**, not zero.
This was worth 0.08 of pooled MAE when 2025 was thin; with full coverage it is
near-free insurance.

**What does not work: blending the box-score estimate into returning players'
priors.** The obvious answer to "it is November and the stint sample is three
games" is to mix in this season's box line. At `BOX_BLEND = 0.4` pooled MAE went
**9.93 → 10.11** on the pre-rebuild data and the incremental regression halved
(0.049 → 0.023, t 2.87 → 1.37). Three box-score lines do not beat last season's
RAPM. The shipped value is **0.0** — production's choice, the box prior for
newcomers only — and this is a fifth independent rejection of a box-score channel
to set beside the four in `bakeoff.md` §6.3.

So November remains the binding constraint, and it is where the whole deficit
lives:

| season | Nov | Dec | Jan | Feb | Mar |
|---|---|---|---|---|---|
| 2024 | **11.60** / 9.18 | 9.70 / 8.87 | 9.07 / 8.56 | 9.16 / 9.02 | 9.00 / 8.79 |
| 2025 | **10.42** / 9.26 | 9.28 / 8.76 | 9.01 / 8.57 | **8.76** / 8.39 | 8.78 / 8.58 |
| 2026 | **10.76** / 9.68 | 9.48 / 9.02 | 9.03 / 8.81 | 8.85 / 8.72 | 8.83 / 8.73 |
| 2027 | **10.74** / 9.52 | 9.67 / 8.71 | — | — | — |

(model / closing line, margin MAE.) Pooled over lined games: **November 10.90 vs
9.42 (gap 1.48, n = 4,500); December onward 9.07 vs 8.73 (gap 0.34,
n = 13,350).** 2024 has no previous season at all, so its November is close to
the flat-prediction floor by construction; the other three rest on a cross-season
player carryover worth roughly a third of what the market knows.

Against the rest of the board on the one window where this lane has everything it
can have — January to March 2026, full stint feed and a season of data behind the
fit:

| model | Jan–Mar 2026 MAE | | model | MAE |
|---|---|---|---|---|
| `b_line` | 8.759 | | `fourfactors` | 8.856 |
| `bayes` | 8.804 | | `gbm` | 8.874 |
| `ensemble` | 8.818 | | `players` | 8.887 |
| `stackratings` | 8.826 | | `onoff_blind` | 8.902 |
| `elo` | 8.830 | | **`rapm_blind`** | **8.926** |
| `effridge` | 8.846 | | `b_torvik_sked` | 8.926 |
| `statespace` | 8.854 | | | |

Still last of the honest entries, but by 0.04 rather than by 0.68, and level with
Torvik's own pregame projection. **The model is not structurally weak; it is
cold-start weak.** `bakeoff.md`'s lever #1 — a roster-level preseason prior — is
this lane's lever too, and at a 1.48-point November gap over a quarter of the
slate it is worth ~0.37 of pooled MAE here, an order of magnitude more than the
0.044 it is worth to the ensemble.

### 2.4 The projection, and two corrections it needs

Scoring is `hoops.project`'s arithmetic — the site's own — with the as-of ratings
in place of the published ones, and `hca` taken from the same fit's home-offence
coefficient (so the home edge narrows through the season on its own, which is
`bakeoff.md` lever #4 for free).

**Centring.** `Σ ORAPM_i · min_i / 40` over a rotation does not average to zero
across teams — minutes go to the better players — so an uncentred sum biases every
projected total upward. The two sides' O and D are centred on the window's own
mean before being added to the league scoring level. This is a pure
re-parameterisation of the *margin* (the same constant leaves both sides) and it
removed a −4.7-point total bias.

**Calibration from the model's own misses.** Ridge shrinks every player toward
his prior, so the gap between a good team and a bad one comes out too small, and
the effect is far worse in November than in March. `Calibrator` fixes it as-of:
every window's *raw* margin is remembered, and at the next window the games that
have since finished give a genuine out-of-sample regression
`actual ~ a₀ + a_neutral·[neutral] + k · raw`, with the total handled by an
additive offset. The stored margin is always the uncalibrated one, so the slope
cannot feed back on itself; each coefficient is shrunk toward "no correction" with
300 pseudo-games; and the correction is held **per maturity bucket**, so a
November fit is rescaled by what previous Novembers taught rather than by a
season-long average. Pooled effect on the pre-rebuild data: 10.07 → 9.93 margin
MAE, `cal_slope` 1.075 → 0.980, `corr_with_line` 0.774 → 0.801. The shipped
model's residual bias is +0.03 of home margin and −1.15 of total.

---

## 3. Where it lands, and what `b_rapm` was really measuring

Live regime, every model scored on seasons 2024–2027 (`harness leaderboard`
scores each model on its own seasons, so these are recomputed on the common era):

| model | games | **margin MAE** | total MAE | winner % | cal slope | reg_model (t) |
|---|---|---|---|---|---|---|
| `b_line` | 18,040 | **8.914** | 13.014 | 73.28 | 1.010 | — |
| `b_rapm` † | 7,454 | **8.928** | 13.497 | 75.70 | 1.231 | 0.779 (24.4) |
| `ensemble` | 18,945 | 9.023 | 13.272 | 72.95 | 1.024 | 0.243 (6.3) |
| `stackratings` | 18,945 | 9.077 | 13.270 | 72.74 | 1.057 | 0.159 (4.2) |
| `bayes` | 18,945 | 9.124 | 13.405 | 72.64 | 1.080 | 0.122 (3.7) |
| `b_torvik_sked` | 18,931 | 9.135 | 13.402 | 72.63 | 1.034 | 0.159 (4.9) |
| `players` | 18,945 | 9.172 | 13.474 | 72.25 | 1.041 | 0.094 (3.1) |
| `onoff_fore` ‡ | 18,945 | 9.224 | 13.532 | 72.09 | 1.002 | 0.033 (1.2) |
| `fourfactors` | 18,945 | 9.250 | 13.424 | 72.09 | 1.060 | 0.097 (3.6) |
| **`rapm_blind`** | 18,748 | **9.539** | 13.707 | 71.44 | 0.983 | **0.061 (3.06)** |
| **`rapm_fore`** † | 18,748 | **9.588** | 13.705 | 71.62 | 0.982 | 0.058 (2.97) |
| `b_home` | 18,945 | 11.762 | 14.918 | 56.94 | 1.002 | −0.072 (−1.0) |

† retrospective / foresight — not out of sample. ‡ the sibling on-off lane.

**`rapm_blind` is last among honest models**, but the gap to the pack is now
**0.29** (to `fourfactors`) rather than 0.68, and 0.64 to the closing line. It is
the best-calibrated honest row on the board (`cal_slope` 0.983, home bias +0.03),
and its `reg_model` of 0.061 at **t = 3.06** says it carries information the
closing line does not — at higher significance than `elo` (t = 1.3) or
`statespace` (t = 1.1), both of which still beat it on MAE.

Per season, against the market on the same games:

| season | games | `rapm_blind` | `rapm_fore` | closing line | cal slope | corr w/ line | reg_model (t) |
|---|---|---|---|---|---|---|---|
| 2024 | 5,723 | 9.690 | 9.734 | 8.874 | 0.999 | 0.815 | 0.031 (0.88) |
| 2025 | 5,620 | **9.232** | 9.280 | 8.705 | 0.941 | 0.911 | 0.017 (0.41) |
| 2026 | 5,730 | 9.411 | 9.454 | 8.997 | 0.983 | 0.899 | **0.186 (5.04)** |
| 2027 | 1,675 | 10.487 | 10.581 | 9.317 | 1.087 | 0.874 | 0.004 (0.07) |

2025 is now the **best** season — it has a full CBBD feed *and* a full previous
season behind it, the only one of the four that does. 2026's `reg_model` of 0.186
(t = 5.04) is larger than `stackratings`'s live-regime 0.159 and `ensemble`'s
0.243 is the only honest entry above it; on that season the model is genuinely
adding to the market. 2027 stops on 2026-12-09, so it is all non-conference and
all cold-start; compare models within a season, never seasons within a model.

### 3.1 The retrospective inflation, measured

Same 7,405 games (2026–2027), same minutes machinery, same pace table, same
projection arithmetic. The *only* difference is whether the player ratings saw
the games being graded.

| | `b_rapm` (full-season fit) | **`rapm_blind`** (as-of fit) | inflation |
|---|---|---|---|
| margin MAE | 8.902 | 9.655 | **+0.753** |
| — November (2,499) | 9.751 | 10.750 | **+0.999** |
| — December on (4,906) | 8.470 | 9.097 | **+0.627** |
| winner % | 75.71 | 71.94 | +3.77 |
| cal slope | 1.231 | **1.010** | — |
| corr with line | 0.893 | 0.895 | — |
| `reg_model` (t) | **0.801 (24.8)** | 0.124 (4.0) | **6.5×** |
| ATS, edge 0 | 60.00 % (7,242) | 50.54 % (7,236) | — |
| ATS, edge 4 | **64.77 %** (2,038) | **51.10 %** (2,092) | **−13.7 pts** |

Read the `reg_model` row first. `b_rapm`'s 0.80 at t = 24.8 would, if it were
real, be the largest incremental signal ever measured on this board — three times
`ensemble`'s. Fitted honestly, the same estimator's incremental coefficient is
**0.124 at t = 4.0**: still real and still respectable (it is `bayes`'s
live-regime figure), but **six and a half times smaller**. Five sixths of
`b_rapm`'s apparent edge over the market is the ratings having read the box
score, and its 64.8 % ATS at edge 4 is the same artefact — honest, the model
picks 51.1 %.

`harness.md` §7 already labels `b_rapm` retrospective and tells the reader not to
treat 8.93 as a target. This is the size of the warning: **0.75 points of MAE,
3.8 points of winner accuracy, and essentially the entire ATS record.** Note the
inflation shrank from +1.01 to +0.75 when season 2025 was rebuilt — part of what
looked like "the cost of honesty" was really the cost of a broken feed.

---

## 4. Lineup quality — the cleanliness screen, measured twice, and dropped

Each CBBD season walked forward twice, identical in every other respect, every
other season held at the shipped setting. "Screen on" keeps only segments the
feed puts at exactly five players on **both** sides; "screen off" regresses every
segment as the feed reports it, so in a four-man segment four players split the
credit five of them earned.

| | kept | on | off | **paired Δ (date-clustered 95 %)** |
|---|---|---|---|---|
| **2024** | 86.66 % of seconds | 9.806 | **9.690** | **+0.116 [+0.070, +0.160]** |
| **2025** | 97.96 % of seconds | 9.292 | **9.285** | +0.007 [−0.009, +0.023] |

2024's screen also leaves the fit visibly under-dispersed (`cal_slope` 0.940
against 0.999) — the signature of having thrown away a seventh of the evidence.
2025's is a non-event in both directions.

The difference between the two seasons is the selection effect `cbbd.md` flags.
Share of court-seconds the screen keeps, by conference:

| 2024 — worst | kept | | 2024 — best | kept | | 2025 — worst | kept | | 2025 — best | kept |
|---|---|---|---|---|---|---|---|---|---|
| SWAC | **60.9 %** | | Big Sky | 97.9 % | | NEC | 89.7 % | | Mtn West | 99.5 % |
| Southland | 75.2 % | | Big West | 96.9 % | | SWAC | 94.4 % | | OVC | 99.4 % |
| **ACC** | **77.8 %** | | MVC | 96.2 % | | ACC | 95.6 % | | CUSA | 99.3 % |
| Metro | 79.1 % | | OVC | 95.5 % | | Big West | 95.7 % | | ASUN | 99.3 % |
| A-10 | 80.2 % | | Summit | 94.5 % | | Horizon | 95.9 % | | American | 99.3 % |

2024's retention spans **60.9 %–97.9 %**; 2025's spans 89.7 %–99.5 %. A rating
system that keeps 98 % of the Big Sky and 61 % of the SWAC is not measuring the
two leagues on the same scale, and because RAPM is a *connected* regression —
every cross-conference game is an edge in the graph tying the scales together —
starving one league's games degrades everybody's ratings, not just that league's.
The 4-and-6-man contamination is real (per team-side, 3.71 % of 2024 seconds at
four and 2.90 % at six) but it is random-ish noise that ridge absorbs, while the
screen is *structured* missingness.

**Decision: `SCREEN = False`.** It is significantly harmful in the season where it
bites and free in the season where it does not, so there is no season in which
screening helps. This reverses the recipe in the brief and in `cbbd.md`
§"Verdict: usable, with filtering" — the filtering is not necessary, and on the
2024 feed it is actively expensive. The flag survives (`Engine(screen=...)`
accepts a bool or a set of seasons) so the measurement can be re-run on any
future feed.

---

## 5. Does a player-specific absence adjustment beat the scalar? No.

The four ways to use availability information, all built on the same as-of
ratings and the same trailing rotation. Margin MAE; the scalar rows use the
`−5.94 × net absent minute share` slope of `foresight-infra.md` §4.3:

| cut | n | `rapm_blind` | **+ scalar** | `rapm_fore` | `rapm_fore` + scalar | line | line + scalar |
|---|---|---|---|---|---|---|---|
| all games | 18,748 | 9.539 | **9.531** | 9.588 | 9.587 | 8.902 | 8.899 |
| **top-3 out, one side only** | 1,976 | 9.016 | **8.954** | 9.152 | 9.142 | 8.427 | 8.398 |
| any rotation absence | 2,075 | 9.053 | **8.993** | 9.186 | 9.177 | 8.477 | 8.446 |
| no top-3 absence | 16,772 | **9.600** | 9.599 | 9.639 | 9.639 | 8.958 | 8.958 |

Paired, date-clustered bootstraps (2,000 resamples):

| comparison | Δ MAE | 95 % CI | verdict |
|---|---|---|---|
| `rapm_fore` − `rapm_blind`, affected | **+0.136** | [+0.045, +0.219] | foresight is **worse** |
| `+ scalar` − `rapm_blind`, affected | **−0.062** | [−0.103, −0.020] | the scalar **works** |
| `rapm_fore` − `rapm_blind`, all games | +0.049 | [+0.032, +0.065] | worse pooled too |
| `+ scalar` − `rapm_blind`, all games | −0.008 | [−0.014, −0.002] | works pooled too |

The scalar's +0.062 on affected games clears `foresight-infra.md`'s own bar
(+0.034 for a linear minute-share correction on the closing line) by nearly a
factor of two — RAPM leaves more absence-shaped error on the table than the market
does, so there is more for the scalar to pick up.

### 5.1 Why the player-specific channel fails, in one table

Regressions on net absent minute share, over the 4,255 games where it is
non-zero:

| quantity | slope per unit of net share |
|---|---|
| correction **needed** (actual − `rapm_blind`) | **−6.68** |
| correction **delivered** (`rapm_fore` − `rapm_blind`) | **−2.73** |
| correlation of the delivered move with net share | **−0.213** |
| mean \|move\|, affected games | 1.52 pts |
| mean \|move\|, unaffected games | 0.63 pts |
| for reference, needed vs the closing line | −3.84 |

The better 2025 feed sharpened this channel — it delivered 22 % of the needed
correction before the rebuild and **41 %** now — but the direction of the verdict
did not move. The mechanism is arithmetic, not a bug. `allocate_minutes`
redistributes an absent player's minutes **in proportion to the rest of the
trailing rotation**, so a missing 30-minute starter is replaced by more minutes
for the players already on the floor — on average players of similar measured
quality — and ridge has compressed the within-team spread that would make the
swap cost anything. Meanwhile the *real* cost of an absence is a player who was
not in the rotation at all playing 15 minutes, plus foul trouble, fatigue and
role disruption. The scalar is fitted to the realised average of all of that; the
reallocation models only the part that is smallest.

Worse, the channel is noisy where it should be silent: it moves predictions by
0.63 points on games with **no** top-3 absence (a tenth man resting still
triggers a reallocation) and correlates only −0.213 with the quantity it is
supposed to track. Movement without direction is variance, and the paired CI
prices it at +0.136.

**A design choice worth recording, with its real measurement.** The first version
also topped the rotation up with every player who dressed but was not in the
trailing window, at 5 minutes each. Measured both ways it was a wash — 0.04 of
pooled MAE one way, 0.01 on the affected games the other, no clear sign. The
shipped version does *not* top up, on the conceptual ground rather than the
empirical one: how many players appear is itself an outcome, since a team winning
by 35 empties its bench, so reading the dressed list as a rotation would let the
final margin leak in through squad depth.

### 5.2 ATS on the star-out games

Lined affected games, 2024–2027, 1,885 bets, date-clustered bootstrap (2,000
resamples), `p` = bootstrap probability of clearing the −110 break-even of
52.381 %, per `edges.md` §4.

| rule | bets | win % | clustered 95 % CI | p |
|---|---|---|---|---|
| **flat fade the shorthanded side** | 1,885 | **52.94** | [50.64, 55.26] | 0.684 |
| `rapm_blind` + scalar picks the side | 1,885 | 50.82 | [48.45, 53.24] | 0.089 |
| `rapm_fore` + scalar | 1,885 | 50.66 | [48.32, 52.98] | 0.073 |
| `rapm_blind` picks the side | 1,885 | 50.24 | [48.06, 52.34] | 0.022 |
| `rapm_fore` picks the side | 1,885 | 49.81 | [47.42, 52.22] | 0.019 |

The flat fade reproduces `foresight-infra.md`'s 53.49 % at 52.94 % on this
four-season subset and is the best of the five — **no version of the model beats
it**, and the player-specific one is again the worst. Nothing here clears
break-even at 95 %; the flat fade's interval contains it.

Full-slate ATS, for completeness (same bootstrap):

| edge | `rapm_blind` | bets | `rapm_fore` | bets |
|---|---|---|---|---|
| 0 | 50.13 % [49.35, 50.94] | 17,850 | 49.95 % | 17,850 |
| 2 | 50.50 % [49.42, 51.52] | 9,818 | 50.60 % | 10,252 |
| 4 | 50.54 % [48.92, 52.11] | 4,761 | 51.00 % | 5,116 |
| 6 | 50.43 % [48.43, 52.68] | 2,427 | 51.55 % | 2,607 |
| 8 | 50.96 % [48.01, 54.10] | 1,297 | 50.56 % | 1,422 |

No edge, at any threshold, in either mode — and note the bet counts have **halved**
since the rebuild (4,761 at edge 4 against 6,871 before), because a more accurate
model disagrees with the market less often. Compare `b_rapm`'s 64.8 % at edge 4
and see §3.1.

**Verdict: the scalar wins.** A single number — net absent minute share times
−5.94 — beats a full player-level reallocation on MAE (significantly), on ATS,
and on simplicity. The identity of the missing player is worth less than the size
of the hole he leaves, at least at the shrinkage level a walk-forward RAPM can
support. `foresight-infra.md` §4.4 hoped a player-level model would extract "what
a minute-share scalar cannot"; on this evidence it does not.

---

## 6. Lever #5 — is it a decorrelated ninth ensemble member?

Margin-residual correlations on the 17,834 games of 2024–2027 that every model
priced.

| `rapm_blind` vs | ρ now | ρ before the rebuild | | | ρ now |
|---|---|---|---|---|---|
| `statespace` | **0.952** | 0.920 | | `b_torvik_sked` | 0.935 |
| `effridge` | 0.951 | 0.918 | | `onoff_blind` | 0.934 |
| `players` | 0.949 | 0.916 | | `onoff_fore` | 0.933 |
| `fourfactors` | 0.947 | 0.923 | | `b_line` | 0.924 |
| `bayes` | 0.946 | 0.919 | | | |
| `elo` | 0.942 | 0.912 | | **bake-off eight, mean pairwise** | **0.9852** |
| `stackratings` | 0.942 | 0.907 | | *(range)* | *0.973 – 0.993* |
| `gbm` | 0.937 | 0.904 | | | |

**The honest answer has changed, and the change is the finding.** Against the
eight the correlations are now **0.937–0.952**, straddling the 0.95 bar rather
than sitting comfortably under it, and two members (`statespace` 0.952,
`effridge` 0.951) are above it. The eight's own mean is unchanged at 0.9852
(range 0.973–0.993, reproducing `bakeoff.md` §4.1's 0.985 / 0.974–0.995 exactly).
Restricting to December onward — where the model has a season of data behind it —
every correlation rises to **0.960–0.975**.

**Decorrelation was largely a function of being bad in November.** The earlier
version of this model, with the broken 2025 feed, correlated 0.904–0.923 with the
eight *and* posted 9.93. Fixing the feed bought 0.39 of MAE and spent most of the
decorrelation. That is not a coincidence or a disappointment: a model's residual
is its signal error plus its noise, and reducing the noise leaves the shared
signal error, which is what everybody else's residual is mostly made of too. **Any
future improvement to this lane should be expected to cost decorrelation at the
same rate.**

**The stack, both ways.** Ridge stack of the eight versus the same eight plus
`rapm_blind`:

| stack | in-sample MAE | held out on 2027 | weight on `rapm_blind` |
|---|---|---|---|
| eight | 8.9917 | 9.4742 | — |
| eight + `rapm_blind` | **8.9912** | **9.4558** | 0.078 |
| eight, December onward | 8.7912 | **8.7072** | — |
| eight + `rapm_blind`, Dec on | **8.7893** | 8.7235 | 0.135 |

Pooled, adding it gains +0.0005 in-sample and **+0.018 held out on 2027** (up
from +0.008 before the rebuild), at a fitted weight of 0.078 — the weight more
than halved the distance to a real contribution. December-onward it gains
+0.002 in-sample but *loses* 0.016 on the held-out season, which is 1,675 games
and well inside its own noise. Three seasons is too short for `edges.md` §4.1's
walk-forward selection protocol, so train-on-2024-26 / test-on-2027 is the only
honest split available, and it is a weak one that disagrees with itself across
subsets.

**Verdict on lever #5: decorrelated, affordable, and marginally useful — with the
caveat that the first of those three is eroding.** Three numbers carry it:

1. the MAE gap to the weakest incumbent is **0.29**, not 0.68 — a weight of 0.078
   is now something the stack is willing to pay;
2. on 2026 alone the model's incremental coefficient over the closing line is
   **0.186 at t = 5.04**, larger than `stackratings`'s live-regime 0.159, so in a
   season where it has everything it needs it is adding real information;
3. but the error correlation has climbed to the 0.95 bar, and the held-out stack
   gains disagree in sign between the pooled and December-onward splits.

The recommendation is therefore **include it, at a small weight, and re-measure**
— not "this changes the shape of the board". What would make it change the shape,
in order of size:

1. **A roster-level preseason prior** (lever #1). November is 25.2 % of the slate
   and runs 1.48 points behind the market; December onward runs 0.34 behind.
   Closing even half the November gap takes the pooled number to ~9.35.
2. **CBBD substitutions for 2026 and 2027.** Those two seasons are still on the
   repo's pbp reconstruction, which is clean but drops the games the pbp cannot
   reconstruct; the 2025 experience says the CBBD route is both wider and
   cleaner. ~366 calls each, and the 2027 refresh is already on `cbbd.md`'s plan.
3. **Multi-season stint design with recency weighting** rather than compressing
   last season into a per-player prior mean — `hoops.recency` already does this
   for production. Untested here; it attacks November directly.

---

## 7. Face validity

`data/mbb/exp/ratings_stint.parquet` — 342,179 rows, one per (season, as-of
Monday, player) with `orapm`, `drapm`, `rapm`, stint minutes to date, the fit's
row count and the penalty in force. Players carried purely by their prior (no
stint minutes yet) are excluded. Season 2025 now carries 22 weekly snapshots
against the 8 it had before the rebuild.

### 7.1 Against the published full-season ratings

Final weekly snapshot versus `data/mbb/processed/ratings_<season>_prior.parquet`,
players with 200+ production minutes:

| season | n | corr(net) | corr(O) | corr(D) | sd as-of | sd production |
|---|---|---|---|---|---|---|
| 2026 | 3,464 | 0.852 | 0.820 | 0.800 | 3.39 | 3.37 |
| 2027 | 1,786 | 0.883 | 0.859 | 0.849 | 3.82 | 4.59 |

**These correlations went *down* with the rebuild** (0.975 / 0.917 before), and
that is the expected direction, not a regression. The published 2026 ratings are
anchored on production's own 2025 fit, which is still the 1,574-game ESPN
reconstruction; this engine's 2026 prior is now a 5,750-game CBBD fit. The two
models no longer share a prior, so they no longer agree as closely — and the one
with 3.7× the previous-season evidence behind it is this one. Spread still
matches (3.39 vs 3.37 in 2026), so the disagreement is in the ordering of
individual players, not in the scale. A reader who wants the published ratings
reproduced should read `b_rapm`; a reader who wants the best as-of estimate
should read this.

### 7.2 Top 25 by as-of RAPM

**2026** (snapshot 2026-04-06, per 100 possessions):

| # | player | RAPM | O | D | min | | # | player | RAPM | O | D | min |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Joseph Tugler | 17.16 | 6.59 | 10.57 | 873 | | 14 | Joshua Jefferson | 13.37 | 8.14 | 5.22 | 1083 |
| 2 | Yaxel Lendeborg | 17.15 | 10.60 | 6.55 | 1168 | | 15 | Jaxon Kohler | 12.91 | 6.50 | 6.41 | 966 |
| 3 | Ja'Kobi Gillespie | 16.81 | 13.16 | 3.65 | 1283 | | 16 | Thomas Haugh | 12.87 | 8.44 | 4.44 | 1129 |
| 4 | Jaden Bradley | 16.62 | 8.05 | 8.57 | 1190 | | 17 | Elliot Cadeau | 12.49 | 6.26 | 6.23 | 1058 |
| 5 | Robbie Avila | 15.82 | 10.22 | 5.59 | 903 | | 18 | Braden Smith | 12.49 | 10.27 | 2.22 | 1345 |
| 6 | John Blackwell | 15.36 | 9.20 | 6.16 | 1148 | | 19 | Jasper Floyd | 12.28 | 2.76 | 9.52 | 951 |
| 7 | Alex Karaban | 14.97 | 9.29 | 5.68 | 1329 | | 20 | Milan Momcilovic | 12.19 | 5.06 | 7.13 | 1130 |
| 8 | Bruce Thornton | 14.92 | 7.89 | 7.03 | 1188 | | 21 | Dillon Mitchell | 11.69 | 3.00 | 8.69 | 1039 |
| 9 | Cameron Boozer | 14.72 | 9.08 | 5.64 | 1270 | | 22 | Baba Miller | 11.68 | 5.92 | 5.76 | 990 |
| 10 | Devin McGlockton | 14.45 | 5.47 | 8.98 | 913 | | 23 | Javohn Garcia | 11.43 | 7.05 | 4.38 | 842 |
| 11 | Henri Veesaar | 14.43 | 6.75 | 7.67 | 973 | | 24 | Richie Saunders | 11.15 | 10.04 | 1.11 | 758 |
| 12 | Pryce Sandfort | 13.57 | 9.32 | 4.24 | 1176 | | 25 | Flory Bidunga | 11.11 | 3.15 | 7.96 | 1101 |
| 13 | Bennett Stirtz | 13.46 | 7.63 | 5.83 | 1388 | | | | | | | |

**2027** (snapshot 2026-12-07 — six weeks of data, so read it as "who the model
likes so far", not as a season leaderboard):

| # | player | RAPM | O | D | min | | # | player | RAPM | O | D | min |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Joseph Tugler | 21.43 | 9.01 | 12.42 | 265 | | 14 | Donovan Dent | 13.22 | 7.50 | 5.72 | 348 |
| 2 | Pryce Sandfort | 17.70 | 13.25 | 4.46 | 284 | | 15 | Tyler Tanner | 13.05 | 8.01 | 5.04 | 283 |
| 3 | John Blackwell | 16.92 | 8.98 | 7.94 | 255 | | 16 | Quinn Ellis | 12.38 | 5.71 | 6.67 | 326 |
| 4 | Robbie Avila | 15.79 | 11.26 | 4.53 | 91 | | 17 | Tamin Lipsey | 12.31 | 2.83 | 9.48 | 268 |
| 5 | Jeremy Fears Jr. | 15.29 | 8.30 | 6.99 | 263 | | 18 | Tomislav Ivisic | 12.28 | 6.92 | 5.36 | 190 |
| 6 | Adam Clark | 14.70 | 4.37 | 10.33 | 249 | | 19 | Quentin Coleman | 12.24 | 9.15 | 3.09 | 218 |
| 7 | Eric Dailey Jr. | 14.67 | 9.06 | 5.61 | 284 | | 20 | Donovan Atwell | 12.13 | 6.74 | 5.40 | 210 |
| 8 | Dallin Hall | 14.58 | 8.42 | 6.17 | 287 | | 21 | Dedan Thomas Jr. | 12.06 | 6.36 | 5.69 | 314 |
| 9 | Flory Bidunga | 13.70 | 5.05 | 8.66 | 284 | | 22 | Silas Demary Jr. | 11.78 | 7.72 | 4.06 | 244 |
| 10 | Jaxon Kohler | 13.48 | 7.67 | 5.81 | 204 | | 23 | Anthony Robinson II | 11.70 | 6.39 | 5.31 | 226 |
| 11 | Motiejus Krivas | 13.48 | 5.64 | 7.83 | 283 | | 24 | Trey Kaufman-Renn | 11.67 | 7.47 | 4.21 | 249 |
| 12 | Thomas Haugh | 13.44 | 9.83 | 3.61 | 338 | | 25 | Thijs De Ridder | 11.62 | 6.55 | 5.06 | 284 |
| 13 | Mason Falslev | 13.33 | 10.44 | 2.89 | 275 | | | | | | | |

Seven of the 2026 top 25 reappear in the 2027 list — Tugler, Sandfort, Blackwell,
Avila, Bidunga, Kohler and Haugh — which is about the persistence a 300-minute
sample against a 1,200-minute one should show. Tugler leads both,
and his +12.4 defensive rating on six weeks of 2027 is the most extreme number
the engine produces — a reminder that the per-player extremes are less shrunk
than the published ratings and should be read with the minutes column.

---

## 8. Known limits

1. **November has no model.** 2024's November has no previous season at all; the
   other three rest on a cross-season player carryover worth about a third of
   what the market knows. 25.2 % of the slate at a 1.48-point deficit; pooled
   numbers are dominated by it. This is the lane's lever #1.
2. **2026 and 2027 are still on the pbp reconstruction.** The 2025 experience
   says the CBBD route is both wider (5,750 vs 1,574 games) and cleaner (98.97 %
   vs the pbp QA's hard filter). ~366 calls each would put all four seasons on one
   footing; `cbbd.md` already plans the 2027 post-season refresh.
3. **CBBD possessions are allocated, not counted** — the substitution feed has no
   possession data, so each team's box-score total is split across its segments
   by elapsed seconds (§1.1). Pace within a game is not uniform; the error is
   second-order for a possession-weighted ridge but it is there.
4. **The 2024 athlete map leaves 0.19 % of court-seconds unresolved** (2025:
   0.06 %), pooled into the shared non-D1 column.
5. **The calibration layer is a correction, not a cure.** It fixes scale and bias
   from the model's own record; it cannot add signal, and on a cold fit there is
   not much signal to scale.
6. **`DECAY`, `PRIOR_RELIABILITY_MIN` and `CAL_PSEUDO` are pre-committed, not
   tuned** — 1.5 inherited from production, 400 minutes and 300 games picked a
   priori. `BOX_BLEND` and the cleanliness screen *were* evaluated both ways, and
   both results are reported with paired intervals rather than folded silently
   into the headline.
7. **The ensemble test is in-sample plus one held-out season**, and the two
   disagree in sign between the pooled and December-onward subsets. Three seasons
   cannot support `edges.md`'s walk-forward selection protocol; +0.018 on 2027 is
   not an expected gain.
8. **Per-player extremes are under-shrunk relative to the published ratings**
   (§7.2). Team-level projections are calibrated (`cal_slope` 0.983); individual
   coefficients at the top of the list are not meant to be read as point
   estimates.
9. **Foresight is an upper bound.** `dressed` is perfect, costless knowledge of
   who played. Even so, it loses to a scalar — which makes the negative result
   stronger, not weaker.
