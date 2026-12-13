# `players` — bottom-up roster composition

A team is not a rating, it is a roster. This model builds every team's strength
from the people projected to be on the floor —

```
team offence = Σ over players of (projected minutes / 200) × player offence
team defence = likewise
```

— and then lets the season's completed games pull that projection toward what the
team has actually done.

Module: `src/hoops/exp/models/players.py` (+ `players_helpers.py`).
Tests: `tests/test_exp_players.py` (12, synthetic frames only).
Run: `cd src && python3 -m hoops.exp.harness run players`. **52 seconds** for
2015–2027, 67,056 / 67,056 games predicted.

---

## 1. Headline

| | margin MAE | total MAE | winner % | cal slope | reg_model (se) |
|---|---|---|---|---|---|
| **`players`, 2015–2027, 100 % coverage** | **8.934** | **13.537** | 72.69 | 1.000 | 0.161 (0.017) |
| `b_torvik_sked` | 8.933 | 13.550 | 72.92 | 0.991 | 0.176 (0.018) |
| `b_line` (87 % coverage) | 8.759 | 13.133 | 72.78 | 1.005 | — |

**Pooled, it is a dead heat with Torvik** — on the 66,966 games both price, both
average 8.9325, and `players` is the better prediction on 50.2 % of them.
`reg_model` = 0.161 (t = 9.3) says it carries information the closing line does
not. It does not beat the line, and nothing here looks like leakage: the model
reads nothing but `games_before`, `player_box_before`, `team_box_before` and
`preseason`, all clocked at `store.now`.

**The lane's win condition — best in November — is not met.** Over the first 30
days of each season `players` is **9.476**, fifth of the nine full-slate models
and 0.16 behind Torvik (9.317). §5 is the honest post-mortem, and §4 is the part
of it worth other agents' time.

---

## 2. How it works

### 2.1 A player value, in team points per game

A ridge (`LinMap`) is fitted at **team-season** level, mapping a per-40 box line —
`pts, fg2m, fg2a, fg3m, fg3a, ftm, fta, orb, drb, ast, stl, blk, tov, pf, mpg,
start, sos_o, sos_d` — onto that team's adjusted offence and defence, which come
from a score ridge over its completed games. Team R² is **0.89–0.97 (offence)**
and **0.80–0.88 (defence)**; box scores explain offence almost completely and
defence only partly, which is the usual shape.

The map is then applied to one player at a time. That is legitimate because a
team's per-40 line *is* the minutes-weighted mean of its players' per-40 lines
(`test_team_line_is_the_minutes_weighted_mean_of_player_lines`), so with a linear
map the minutes-weighted mean of a roster's player values reproduces the team
value exactly. A player's value reads "the rating a team of five of him would
have".

Two details matter:

* **Strength of opposition is a feature of the line** (`sos_o`, `sos_d`:
  minutes-weighted mean of the offence/defence effects of the opponents he
  actually faced, with non-D1 opponents scored at a fixed −8). So production
  piled up in a one-bid league is discounted *at the player level*, and a
  transfer carries the discount of the league he earned his stats in rather than
  the one he is joining. This is the lane's transfer mechanism and it needs no
  special case: a transfer simply has box history, so he is not a newcomer.
* **A share `ADJ` = 0.45 of the team-season residual** — the part of a team's
  rating its own box score cannot explain — is distributed to its players,
  BPM-style. Removing it entirely (`ADJ = 0`) changes nothing measurable
  (§3), which is itself a finding: at team level the box map is accurate enough
  that the residual is small.

### 2.2 Between-season carry

A player's value is a precision-weighted blend across every season he has
box-score minutes for: weight = minutes × `DECAY`^(seasons back) (0.55), plus
`W_VET` = 250 pseudo-minutes of league average. A player with **no D1 minutes at
all** — a true freshman, a JUCO, an overseas arrival — instead gets `W_NEW` = 420
pseudo-minutes of a **recruiting prior**.

**The documented choice on recruiting.** The Store exposes On3/247 recruiting at
*team* level only (`recruit_points`, `recruit_rank`, `recruit_avg`,
`recruit_points_247`); there is no player-level accessor. So the prior is a ridge
on preseason team features — On3 points/rank/average, 247 points, preseason AP,
`portal_in_rating`, and last season's offence and defence — fitted against the
minutes-weighted value that teams' first-year players actually went on to post.
Every newcomer on a team therefore starts at the same number, spread by minutes,
and they are only told apart once their own minutes and box lines separate them.
Missing recruiting is imputed low (zero points, rank 400) with a `has_rec` flag,
per the harness's note that an absent team signed nobody ranked.

`preseason()`'s `ret_min_share` is **deliberately not used**. For every season
before 2025 the Store derives it from who records minutes in the season being
predicted, which nobody knew in September; §4.2 shows the honest replacement
recovers about 90 % of its value.

### 2.3 Minutes

Season-to-date minutes per **team game** (so a missed game counts as a zero, not
as an absence from the average), weighted `RECENT_W` = 0.65 toward the last
`RECENT` = 10 team games so emerging rotations are picked up, then water-filled to
200 team minutes by `hoops.project.allocate_minutes` (imported, not copied). A
player with zero minutes in his team's last `OUT_GAMES` = 3 games, once the team
has played four, is passed to `allocate_minutes` as `out` and his minutes
redistribute. No injury feed is read; this is the whole availability heuristic.

### 2.4 The preseason roster

Nobody's roster is known in week one, and reading "who records minutes this
season" would be reading the future. So the November roster is *projected*: each
of last season's players is kept with probability
**P(return | seasons of D1 minutes so far, minutes-per-game bucket)** from an
attrition table fitted on earlier seasons only, his minutes water-filled, and the
minutes the survivors do not cover handed to unknown newcomers at the team's
recruiting prior. The seniority signal is strong and clean — a player with four
seasons of minutes returns 5–13 % of the time, one with a single season
52–74 % — and nothing in the lake says who is actually a senior.

That projection carries `W_PRE` = 2 games of weight and fades as the real roster
appears.

### 2.5 The games get the last word

The prior is assembled per team as

```
roster  = (g · in-season roster + W_PRE · preseason roster) / (g + W_PRE)
prior   = blend( roster − last season's roster at its own minutes,   # the change
                 projected returning-minutes share,
                 last season's offence/defence, the season before's,
                 recruiting / AP / portal rating )
prior  := (1−μ)·prior + μ·(team's own current-season box line through the box map),
          μ = g / (g + W_BOX)
```

and then a score ridge over the season's completed games is run **with `prior` as
each team's prior mean**, penalty `LAM` = 8 on the deviation. Week one is pure
roster composition; by March the games dominate and the roster projection is a
prior the data overwrote long ago. Scores come out as
`level ± hca(week)/2 + off_home − def_away`.

The blend is itself a fitted ridge (`BLEND_FEATS`), trained on the four previous
seasons' team-seasons, which is what makes the roster projection a *calibrated*
input rather than a hand-weighted guess. Its R² against the season's realised
rating is 0.51–0.54 (offence) and 0.55–0.61 (defence) — and notice it **falls**
in 2024–2027, the portal era (§5.3).

### 2.6 Two things the harness's game table leaves on the floor

* **Guarantee games.** `games.parquet` is D1-vs-D1 only, so a team that opened
  with three buy games looks, in week three, like it has played nothing.
  `team_box_before` has those rows. They are added to the ridge with every non-D1
  opponent collapsed onto **one shared pseudo-team** (id −99) whose own offence
  and defence the ridge estimates from the many hundreds of such games, at weight
  `W_GUAR` = 0.3. Crude — a D2 school and a transitioning program are not the same
  opponent — but better than discarding the games in the month a team has fewest.
* **The home edge is not flat across the season.** See §4.1.

---

## 3. Ablation, on the development seasons {2016, 2019, 2023}

All tuning was done here; the 2015–2027 run below was made once, afterwards.

| variant | pooled MAE | November MAE |
|---|---|---|
| full model | **8.871** | **9.410** |
| − roster channel (`do`, `dd`, `ret` zeroed) | 8.898 (+0.027) | 9.491 (**+0.081**) |
| − guarantee games (`W_GUAR = 0`) | 8.871 (−0.001) | 9.422 (+0.012) |
| − current-season team-box anchor (`W_BOX = 0`) | 8.867 (−0.005) | 9.422 (+0.012) |
| − player share of the team residual (`ADJ = 0`) | 8.872 (+0.001) | 9.413 (+0.003) |
| − all three channels | 8.912 (+0.040) | 9.531 (**+0.121**) |

**The roster channel is worth 0.081 points of November MAE and 0.027 pooled.** It
is real and it is small. The week-of-season home edge (§4.1) is not in this table
because it is not switchable; measured separately (on 2016) it removed a **+2.38-point** opening-week home bias
and a +1.43 bias in week 1, for 0.011 of dev pooled MAE and 0.027 of dev November
MAE. Over the full run +1.25 of opening-week bias still survives.

Knobs that turned out to be inert across their plausible range (≤0.01 either way
on both metrics): `W_VET` 80–600, `DECAY` 0.3–0.8, `RECENT_W` 0.0–1.0, `SOS_LAM`
4–30, `BLEND_ALPHA` 1–15, `PRIOR_SCALE` 1.0–1.3, `LOOKBACK` 2–4. `LAM` has a flat
optimum at 6–10 and `PREV_LAM` — the penalty on a *completed* season's own ratings
— matters much more than it looks. The first working version used 25 for it and
75 in-season; at those values a full season's team effects come out with a third
of their true spread (net-rating sd 2.2 against a true 9.2) and the home
coefficient absorbs the difference (5.1 points against a true 3.3). Pooled MAE was
**9.72**. Dropping both penalties by an order of magnitude was worth 0.9 points —
more than everything else in this document combined.

---

## 4. Three findings that are not about this model

### 4.1 The home edge is 4.4 points in opening week and 3.0 by January

Measured as the mean residual of non-neutral games against **end-of-season**
ratings, so it is the home edge itself and not rating error, pooled over
2011–2026:

| week of season | 0 | 1 | 2 | 3 | 4 | 5–7 | 8 | 9 | 10 | 11 | 12+ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| realised home edge | **4.41** | 3.89 | 3.46 | 3.55 | 3.88 | ~3.54 | 3.11 | 2.87 | 3.01 | 3.01 | 3.12 |
| n | 4,519 | 3,911 | 3,529 | 3,993 | 3,518 | — | 5,090 | 5,229 | 5,216 | 5,240 | 26,553 |

Neutral-site residuals are ≈0 across the board, which is the control that says
this is a home effect and not a seasonal scoring artefact. Opening week's figure
also decays across the sample — 4.10 in 2015, 3.59 in 2027 — the familiar
long-run HCA decline.

**Any model carrying one season-average home number is systematically short on
every November home favourite.** Before this correction `players` ran a +2.38
home bias in week 0 of 2016 and +1.43 in week 1; the correction cut dev pooled MAE
by 0.011 and dev November MAE by 0.027, and it should be worth the same or more
to any other rating model carrying a flat home number.

### 4.2 Projected returning minutes is the preseason feature that pays

Regressing a team's realised season rating on what was knowable in September
(in-sample, dev seasons, R²):

| features | 2016 | 2019 | 2023 |
|---|---|---|---|
| last season's rating | 0.678 | 0.692 | 0.645 |
| + the season before | 0.707 | 0.701 | 0.651 |
| + the one before that | 0.708 | 0.704 | 0.661 |
| + Torvik `adjoe`/`adjde`/`barthag` (prev season) | 0.711 | 0.704 | 0.664 |
| **+ returning-minutes share** | **0.756** | **0.748** | **0.711** |
| + recruiting points / preseason AP | 0.768 | 0.758 | 0.721 |

Returning minutes is worth **+0.045 R²**, five times what a second prior season
is worth and fifteen times what Torvik's possession-adjusted end-of-season
ratings add on top of a plain score ridge. The row above uses the Store's
`ret_min_share`, which leaks slightly for every season before 2025; this model's
honest replacement — the attrition table of §2.4, which uses no current-season
information at all — is worth +0.040 R² on top of last season's rating in 2016,
where the leaky column is worth +0.044 against that same baseline. **About 90 % of
the feature survives being made leak-free**; nobody needs the leaky column.

The ceiling of that last row, R² ≈ 0.72–0.77 (corr ≈ 0.85–0.88), is roughly the
information ceiling of *team-level* preseason data. This model's fitted blend
reaches corr 0.858 in 2016 — close enough that the remaining November gap is
unlikely to be recovered from these columns.

### 4.3 Player box-score value does **not** carry across seasons

This is the lane's central negative result and it is worth stating precisely.
Take each team's actual end-of-season roster and its actual minutes — perfect
minutes knowledge — and value the players using only their **previous** seasons'
box lines. Correlate the resulting team rating with the season's realised rating:

| | 2016 | 2019 | 2023 |
|---|---|---|---|
| prior-season player values @ true minutes | 0.777 | 0.727 | 0.639 |
| **last season's team rating, nothing else** | **0.823** | **0.831** | **0.803** |
| current-season player values @ true minutes | 0.970 | 0.968 | 0.969 |
| the two combined, R² | 0.692 | 0.695 | 0.652 |
| last season's team rating alone, R² | 0.677 | 0.691 | 0.644 |

The third row says the aggregation machinery is sound: *within* a season, five
players' box lines reconstruct their team's adjusted rating at corr 0.97. The
first two rows say the handoff between seasons is where it fails — carrying
player values forward, even with the roster and minutes handed to you for free,
is **worse** than ignoring the players entirely and using last year's team
number, and adds only +0.008 to +0.015 R² on top of it.

So the bottom-up premise does not break at the arithmetic. It breaks because a
player's box line is a noisy year-to-year signal, and because the thing it mostly
re-derives — the team he played for — is better measured directly. What survives
is the *difference* between rosters: who leaves and who arrives (§4.2). That is
why this model's roster channel is worth 0.08 November points rather than 0.5.

---

## 5. Results, and where it loses

### 5.1 Per season, 2015–2027

| season | n | margin MAE | total MAE | winner % | Torvik | line | Nov n | **Nov MAE** | Nov Torvik | Nov line |
|---|---|---|---|---|---|---|---|---|---|---|
| 2015 | 5,501 | 8.446 | 13.536 | 73.13 | 8.421 | 8.136 | 1,393 | 8.871 | 8.657 | 8.722 |
| 2016 | 5,471 | **8.673** | 13.986 | 73.22 | 8.695 | 8.336 | 1,368 | 9.144 | 8.775 | 8.477 |
| 2017 | 5,523 | **8.726** | 13.602 | 73.15 | 8.757 | 8.688 | 1,486 | 9.202 | 9.096 | 8.899 |
| 2018 | 5,541 | **8.856** | 13.860 | 74.34 | 8.906 | 8.731 | 1,491 | 9.089 | 8.954 | 9.192 |
| 2019 | 5,607 | **8.934** | 13.737 | 73.30 | 8.958 | 8.777 | 1,343 | 9.532 | 9.431 | 9.226 |
| 2020 | 5,331 | **8.931** | 13.386 | 72.91 | 8.952 | 8.749 | 1,319 | **9.513** | 9.535 | 9.183 |
| 2021 | 3,947 | **9.282** | 13.575 | 71.32 | 9.330 | 9.047 | 974 | **9.616** | 9.762 | 9.287 |
| 2022 | 5,475 | 8.834 | 13.196 | 72.13 | 8.826 | 8.640 | 1,422 | 9.483 | 9.325 | 9.189 |
| 2023 | 5,715 | 9.000 | 13.185 | 71.90 | 8.961 | 8.828 | 1,426 | 9.551 | 9.375 | 9.321 |
| 2024 | 5,727 | **9.031** | 13.295 | 71.89 | 9.075 | 8.873 | 1,345 | 9.372 | 9.331 | 9.116 |
| 2025 | 5,764 | 9.059 | 13.093 | 72.52 | 9.023 | 8.747 | 1,321 | 9.793 | 9.573 | 9.334 |
| 2026 | 5,752 | 9.205 | 13.950 | 71.77 | 9.164 | 9.001 | 1,307 | 10.015 | 9.782 | 9.647 |
| 2027 | 1,702 | 9.914 | 13.760 | 74.15 | 9.615 | 9.316 | 1,303 | 10.181 | 9.769 | 9.513 |
| **all** | **67,056** | **8.934** | **13.537** | **72.69** | 8.933 | 8.759 | **17,498** | **9.476** | 9.317 | 9.222 |

Bold = beats `b_torvik_sked` that season. Seven of thirteen seasons pooled; two
of thirteen in November.

### 5.2 The November table — the lane's actual scoreboard

First 30 days of each season, 2015–2027, every model on the board:

| model | Nov n | **Nov margin MAE** | Nov total MAE | Nov winner % | first 14 days |
|---|---|---|---|---|---|
| `b_line` (81 % of November games) | 14,206 | 9.222 | 13.324 | 76.66 | 9.230 |
| `stackratings` | 17,498 | **9.230** | 13.782 | 77.31 | 9.309 |
| `b_torvik_sked` | 17,450 | **9.317** | 13.810 | 77.22 | 9.420 |
| `bayes` | 17,498 | 9.434 | 13.961 | 76.48 | 9.629 |
| `effridge` | 17,498 | 9.452 | 14.084 | 76.24 | 9.633 |
| **`players`** | 17,498 | **9.476** | 13.991 | 76.13 | 9.674 |
| `elo` | 17,498 | 9.485 | 14.066 | 76.07 | 9.640 |
| `statespace` | 17,498 | 9.594 | 14.095 | 75.99 | 9.805 |
| `fourfactors` | 17,498 | 9.690 | 14.010 | 75.70 | 9.951 |
| `b_rapm` † | 2,610 | 9.793 | 13.869 | 79.81 | 10.694 |
| `b_home` | 17,498 | 13.033 | 15.343 | 59.66 | 13.858 |

Fifth of nine full-slate models. The lane was built on the bet that a roster
model would own November, and it does not.

### 5.3 Where the error actually is

By week of season, 2015–2027, all three on the same 67,056 games:

| week | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9+ |
|---|---|---|---|---|---|---|---|---|---|---|
| n | 4,204 | 4,237 | 4,198 | 3,793 | 3,152 | 2,956 | 2,592 | 2,678 | 3,792 | 35,364 |
| `players` | 9.955 | 9.386 | 9.241 | 9.491 | 9.013 | 8.974 | 8.976 | **8.896** | **8.802** | **8.663** |
| `b_torvik_sked` | 9.620 | 9.222 | 9.137 | 9.427 | 9.021 | 8.951 | 8.920 | 9.039 | 8.867 | 8.729 |
| `stackratings` | 9.523 | 9.080 | 9.076 | 9.343 | 8.960 | 8.801 | 8.870 | 8.824 | 8.691 | 8.616 |
| residual home bias | **+1.25** | +0.77 | +0.18 | −0.02 | −0.18 | −0.13 | −0.06 | −0.04 | −0.46 | −0.25 |

The shape is unambiguous: **from week 7 on `players` is the better model than
Torvik, and in weeks 0–3 it is worse by 0.06–0.34.** The same split appears by
game type — conference games 8.695 vs Torvik's 8.762, non-conference 9.312 vs
9.206 — and by venue: neutral sites 9.02 vs 8.944, home/away 8.920 vs 8.931.
Everything this model is bad at is "early, unfamiliar, no games yet".

### 5.4 Negatives, in full

1. **November, the thing the lane existed to win.** 9.476 vs Torvik's 9.317 and
   `stackratings`' 9.230; 0.25 behind in the first 14 days. Fifth of nine.
2. **A +1.25 residual home bias in opening week** that survives the
   week-of-season home edge correction. It is under-dispersion in the preseason
   prior on mismatch games — opening week is big programs hosting the weakest
   teams in D1 — and scaling the prior's spread (`PRIOR_SCALE` up to 1.3) made
   both metrics worse, so the fix is a better prior, not a wider one.
3. **Totals are the worst part of the model and biased.** 13.537 total MAE
   against Torvik's 13.550 is a tie, but the mean signed total error is **−0.70**
   (and −1.0 to −1.7 in 2017–2019, 2026, 2027): it over-predicts scoring. Pace is
   handled only implicitly, by fitting offence and defence in points per game
   rather than per possession. A per-possession ridge with an explicit pace table
   is the obvious next thing and was not attempted.
4. **2027 is its weakest season relative to the field** — 9.914 against Torvik's
   9.615 — because the 2027 sample stops on 2026-12-11 and is therefore *entirely*
   weeks 0–6, i.e. entirely the regime this model is worst in. Not a bug: the
   per-season fits, coverage, blend R² and home-edge tables were all checked
   season by season and 2027 looks normal on every one.
5. **The portal era is visibly harder for it.** The preseason blend's R² falls
   from ~0.53/0.61 (2015–2023) to 0.505/0.547 (2024–2027), and the November gap to
   Torvik is widest in 2025 (+0.22), 2026 (+0.23) and 2027 (+0.41). §6 says why.
6. **ATS is nothing.** 50.21 % at edge 0 on 59,678 bets; the 57.43 % at edge 8 is
   on 654 bets and sits exactly where the harness says residual line-sign
   contamination lives. Treat it as a data artefact.
7. **Non-D1 opponents are one pseudo-team.** A D2 school and a transitioning D1
   program differ by twenty points and are scored identically. The `W_GUAR` = 0.3
   weight is an admission of that.
8. **Defence is box-only.** The map explains team defence at R² 0.80–0.88 against
   0.89–0.97 for offence, and prior-season player *defensive* value carries worst
   of all (corr 0.54 in 2016 against 0.71 for the team's own prior defence). The
   fitted blend knows this and leans on last season's team defence; the players
   contribute most of their value on the offensive side.

---

## 6. The one thing that would move it, and why it is not here

**Transfer destinations.** Every D1 transfer already has a rating in this model —
he has box history, with the strength-of-opposition discount of the league he
earned it in. What is missing is *which team he joins* before he plays his first
game for them. The Store exposes the CBBD portal feed only in aggregate —
`portal_in`, `portal_out`, `portal_net`, `portal_in_rating`, per team, 2022+ —
so in week one a 2026 roster is projected as "last season's survivors, plus N
generic newcomers at the team's recruiting prior", and a 15-points-per-40 guard
arriving from the Mountain West is valued like a freshman. In an era where a team
can turn over half its minutes through the portal, that is the dominant error,
and it lines up exactly with where the model loses most (negative 5).

Adding `portal_in` / `portal_out` as linear blend features was tried and made the
dev seasons slightly *worse* (pooled 8.871 → 8.878, November 9.419 → 9.427) —
only one of the three dev seasons has portal data at all, so the coefficient is
fitted on a single season — and it was dropped on that evidence. The right use is
structural, not linear: `portal_out` should **calibrate the attrition table**
(it says how many players actually left, where the table only guesses), and
`portal_in_rating` should set the newcomer prior for the arriving *group* rather
than feeding a regression. Neither can be validated on a dev set containing one
portal season, so neither was built.

Two smaller unexplored items: per-possession offence/defence with an explicit
pace table (negative 3), and conference-level pooling of the in-season ridge's
team deviations, for which `torvik_sked(season)`'s pregame `conf` column is
available and was never used.

---

## 7. Leaderboard row

```
model     seasons    n_games  pred %  margin_mae  margin_rmse  total_mae  score_mae  winner_pct  cal_slope  resid_sd  n_lined  line_mae  corr_line  reg_model (se)   ats0   ats4   ats8
players   2015-2027   67,056   100.0       8.934       11.343     13.537      8.144      72.693      1.000    11.343   59,895     8.759      0.955   0.161 (0.017)  50.21  52.18  57.43
```

November (first 30 days of each season, 2015–2027): **9.476** on 17,498 games,
against `b_torvik_sked`'s 9.317 and `b_line`'s 9.222 (on its 14,206).

---

## 8. Reproducing

```bash
cd src
python3 -m hoops.exp.harness run players --seasons 2015-2027   # 52 s
python3 -m hoops.exp.harness leaderboard
python3 -m pytest ../tests/test_exp_players.py -q              # 12 passed
```

Tuned on {2016, 2019, 2023} only; the 2015–2027 run was made once, after tuning
stopped, and the numbers in §1, §5 and §7 are from that run. Every knob is a
class attribute on `Model` and can be overridden by keyword for ablation
(`Model(W_GUAR=0)`), which is how §3 was produced.
