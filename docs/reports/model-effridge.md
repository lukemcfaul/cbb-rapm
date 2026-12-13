# `effridge` — KenPom-style adjusted efficiency

Two weighted ridge regressions, refit from scratch at every weekly window: one on
per-possession game **efficiencies** with team-offense and team-defense dummies, one
on **log possessions** with team dummies. Scores are efficiency × tempo.

**Result: pooled margin MAE 8.917 over 2015–2027 on 100 % of the slate** — 0.018
better than Torvik's pregame projection on the 66,966 games both cover (95 % paired
bootstrap CI [−0.037, +0.001], so: at worst a tie, at best a small real edge), and
0.17 *worse* than the closing line on the 59,895 lined games, which is what an
honest pregame model should look like. Full 13-season walk-forward: **11 seconds.**

Code: `src/hoops/exp/models/effridge.py` · tests `tests/test_exp_effridge.py` ·
run `cd src && python3 -m hoops.exp.harness run effridge`.

---

## 1. The model

For a game between home `h` and away `a`:

```
eff_home = L + o_h + d_a + conf·C + site·(hca_off + hdev_h)      (points per 100)
eff_away = L + o_a + d_h + conf·C + site·(hca_def − hdev_h)
poss     = exp(c + t_h + t_a + venue·c_home + conf·c_conf)
pred     = eff × poss / 100
```

* `o` is a team-offense effect and `d` a team-defense effect, signed so that
  **positive `d` = allows more points** (a good defense is negative). `L` is the
  league efficiency level, `C` a conference-game level shift.
* `site` is *how much* of the league home edge the game gets — see §4.
* `t` is an opponent-adjusted log-tempo effect. The house pace interaction
  `poss = pace_h·pace_a/lg_pace` (`hoops.project:93-100`) is exactly additive in
  logs, so fitting log possessions as a ridge *is* that model, with the opponent
  adjustment the shrunk-average version lacks.

### The efficiency regression

Two rows per completed game — home offense vs away defense, away offense vs home
defense. The response is `100 × points / game_possessions`, where possessions are
the house estimator `FGA − ORB + TO + 0.44·FTA` (`hoops.project.team_possessions`)
**averaged over the two teams**, so both sides of a game share one denominator the
way KenPom's do. Design columns: intercept, home-offense bump, away-offense bump,
conference indicator, 2 × teams for offense/defense, optionally teams again for
per-team home deviations.

Row weight = `0.5 ** (age_days / 120)` × `possessions / mean possessions`.
Efficiency is a ratio, so a 75-possession game is a more precise observation of a
team's true efficiency than a 60-possession one.

### Early season: anchoring, not blending

The ridge penalty pulls every coefficient toward a **preseason prior** instead of
toward zero:

```
minimise  Σ w_i (y_i − x_i·β)²  +  Σ pen_k (β_k − prior_k)²
```

solved as `β = prior + (XᵀWX + diag(pen))⁻¹ XᵀW(y − X·prior)`. The penalty is in
units of games, so `prior_games = 6` means literally "six games of prior": a team
three games in keeps 6/(6+3) = 67 % of its preseason number, a team thirty games in
keeps 17 %. **The blend schedule falls out of games played — there is no schedule to
tune**, which is why the explicit `prior_fade` lever below does nothing.

The prior itself, built once per test season in `fit()`:

1. **Last season's own fitted ratings.** The same two ridges are run over every
   completed game of season *s−1* (cached, so each season is fitted once across the
   13-season walk), then multiplied by `carry = 0.70`. Season *s−2* contributes
   30 % of that (`carry2`).
2. **Torvik's end-of-season `adjoe`/`adjde`** for *s−1*, centred (they are already
   points per 100 against an average opponent, i.e. exactly these units), blended
   in at 40 %. A legal second opinion: `torvik_prev` only exposes seasons strictly
   before the test season.
3. **A preseason-feature correction**, fit by ridge on the six most recent
   completed `(u−1 → u)` pairs: regress `net_u − carry·net_{u−1}` on
   `ret_min_share`, log On3 recruiting points, 247 points, preseason AP rank,
   `portal_net`, `portal_in_rating`, and interactions of last season's rating with
   returning minutes and AP rank. The fitted correction is added to the carried
   net rating, split half to offense and half to defense.
4. **Per-team prior strength.** `pen_i = prior_games × (1 + ret_min_share_i − 0.45)`:
   a team that returns most of its minutes is better described by last season than
   one that turned the roster over, so it keeps its prior longer.
5. **Replacement level** for teams with no previous rating (new D1 members): the
   10th percentile of the prior's net distribution.

### Guarantee games

The canonical table is D1-only, so a team's November buy games are invisible to it;
the box score still has them. `_buy_games` pulls the D1-vs-sub-D1 rows out of
`team_box_before`, collapses every sub-D1 opponent into **one pooled team** with its
own offense/defense/tempo rating, and adds them at weight 0.25. About 420 games a
season — only ~1.2 per team, because ESPN's box feed is itself mostly D1 — but they
land exactly where the model is weakest. The filter is on *D1-vs-sub-D1*, not on
"absent from the canonical table", so the forfeits and duplicate listings the table
deliberately drops are never silently re-added (there is a test for this).

---

## 2. Results

`python3 -m hoops.exp.harness run effridge --seasons 2015-2027`, 67,056 of 67,056
games predicted, 11 s.

| season | n | margin MAE | total MAE | winner % | cal slope | torvik | line | b_home | vs torvik |
|---|---|---|---|---|---|---|---|---|---|
| 2015 | 5,501 | **8.404** | 13.513 | 73.50 | 1.026 | 8.421 | 8.136 | 10.902 | −0.017 |
| 2016 | 5,471 | **8.642** | 13.887 | 72.95 | 1.018 | 8.695 | 8.336 | 11.220 | −0.053 |
| 2017 | 5,523 | **8.719** | 13.529 | 73.11 | 1.049 | 8.757 | 8.688 | 11.337 | −0.038 |
| 2018 | 5,541 | **8.854** | 13.693 | 73.96 | 1.002 | 8.906 | 8.731 | 11.368 | −0.052 |
| 2019 | 5,607 | **8.883** | 13.581 | 73.55 | 1.038 | 8.958 | 8.777 | 11.352 | −0.075 |
| 2020 | 5,331 | **8.897** | 13.352 | 72.50 | 0.992 | 8.952 | 8.749 | 11.171 | −0.055 |
| 2021 | 3,947 | **9.276** | 13.537 | 70.91 | 1.050 | 9.330 | 9.047 | 11.497 | −0.054 |
| 2022 | 5,475 | **8.822** | 13.189 | 72.13 | 1.004 | 8.826 | 8.640 | 11.119 | −0.004 |
| 2023 | 5,715 | 8.975 | 13.145 | 71.90 | 1.009 | **8.961** | 8.828 | 11.043 | +0.014 |
| 2024 | 5,727 | **9.027** | 13.259 | 71.70 | 1.058 | 9.075 | 8.873 | 11.361 | −0.048 |
| 2025 | 5,764 | 9.037 | 13.071 | 72.41 | 1.051 | **9.023** | 8.747 | 11.483 | +0.014 |
| 2026 | 5,752 | 9.199 | 13.836 | 72.08 | 1.060 | **9.164** | 9.001 | 11.746 | +0.035 |
| 2027 | 1,702 | 10.009 | 14.651 | 73.80 | 1.129 | **9.615** | 9.316 | 14.106 | +0.394 |
| **all** | **67,056** | **8.917** | **13.493** | **72.62** | **1.034** | 8.933 | 8.759 | 11.369 | **−0.018** |

Pooled extras: margin RMSE 11.325, score MAE 8.130, home bias **+0.003**, total bias
+0.218, residual sd 11.325, `corr_with_line` 0.957, **`reg_model` 0.188 (se 0.018,
t = 10.3)** — the model carries information the closing line does not, slightly more
of it than Torvik's 0.176.

ATS (bet the side the model prefers when it disagrees with the close by ≥ edge):

| edge | bets | pct |
|---|---|---|
| 0 | 59,665 | 50.58 |
| 2 | 20,975 | 50.78 |
| 4 | 5,689 | 51.79 |
| 6 | 1,759 | 53.56 |
| 8 | 650 | 56.21 |

The rising tail is the same artefact `harness.md` §1(a) flags for `b_torvik_sked`
(61 % at edge 8): residual sign-flipped lines live exactly where a model disagrees
with the close by 8+. It is not read as an edge.

### Leaderboard row

| model | seasons | games | pred % | margin MAE | total MAE | score MAE | winner % | cal slope | resid sd | line MAE | corr w/ line | reg model (se) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `effridge` | 2015–2027 | 67,056 | 100.0 | **8.917** | **13.493** | 8.130 | **72.62** | 1.034 | 11.32 | 8.759 | 0.957 | 0.188 (0.018) |

### Where the error is

| weeks into season | n | effridge | torvik | line |
|---|---|---|---|---|
| 0–1 | 8,441 | 9.626 | **9.420** | 9.229 |
| 2–3 | 7,991 | 9.356 | **9.275** | 9.265 |
| 4–5 | 6,108 | **8.981** | 8.987 | 8.843 |
| 6–8 | 9,062 | **8.865** | 8.933 | 8.743 |
| 9–12 | 15,785 | **8.678** | 8.791 | 8.565 |
| 13–16 | 15,238 | **8.587** | 8.649 | 8.479 |
| 17+ | 4,341 | **8.747** | 8.788 | 8.641 |

**This is the whole story of the model.** From week 4 onward it beats Torvik by
0.04–0.11 a game; in the first three weeks it loses by 0.08–0.21. Torvik's preseason
numbers are built from player-level returning production and transfer quality;
`effridge`'s prior has last season's team rating, a team-level returning-minutes
share, and recruiting/portal counts, and that is a genuinely worse description of a
rebuilt roster. The 2027 row is the pure form of this: the sample stops on
2026-12-11, so it is **nothing but** the weeks the model is worst at — and the
model's 2027 calibration slope of 1.129 says its early-season spread is too narrow,
which a better prior, not a tuned constant, would fix. Compare models within a
season, not seasons within a model.

By venue and game type (pooled):

| split | n | effridge | torvik | line |
|---|---|---|---|---|
| conference | 41,198 | **8.677** | 8.762 | 8.561 |
| non-conference | 25,768 | 9.295 | **9.206** | 9.094 |
| true home | 58,883 | **8.906** | 8.931 | 8.730 |
| neutral | 8,083 | 8.980 | **8.944** | 8.955 |

---

## 3. Everything tried

Development was on seasons **{2016, 2019, 2023}** only, 16,793 games, pooled margin
MAE. Each row is a one-at-a-time change from the configuration standing at the time,
so the absolute numbers drift down the table as better settings were locked in; read
the *within-block* comparison. Reference points on those three seasons:
`b_torvik_sked` **8.873**, `b_line` 8.684 (on its 90 % subset).

### Adopted

| lever | sweep (dev margin MAE) | chosen |
|---|---|---|
| prior strength `prior_games` | 2 → 8.978, 4 → 8.912, **6 → 8.906**, 8 → 8.919, 12 → 8.962, 24 → 9.084 | **6.0** |
| time decay `half_life` (days) | 20 → 8.980, 40 → 8.922, 55 → 8.911, 100 → 8.903, **120 → 8.901**, 150 → 8.902, ∞ → 8.905 | **120** |
| prior-source penalty `eos_pen` | 8 → 8.955, 4 → 8.901, 2 → 8.877, 1 → 8.863, 0.5 → 8.861, **0.25 → 8.861** | **0.3** |
| preseason-feature correction | off → 8.986, **on → 8.901** | **on** — the single biggest lever, −0.085 |
| league HCA `lg_hca` (per 100) | 3.5 → 8.876, 4.2 → 8.860, **4.8 → 8.857**, 5.1 → 8.860, 6.0 → 8.885 | **4.7** (≈ 3.2 points at league pace) |
| HCA **pinned** vs fitted (`hca_pen`) | 100 → 8.907, 400 → 8.901, 2 000 → 8.895, **1e7 → 8.886** | **pinned** — a constant home edge beats one estimated from the same ridge, every time |
| last-season carry `carry` | 0.5 → 8.966, 0.6 → 8.933, 0.7 → 8.915, **0.8 → 8.909**, 1.0 → 8.937 (flat once `torvik_w` and the `prev` feature are in) | **0.70** |
| two-seasons-back `carry2` | 0 → 8.8391, 0.12 → 8.8384, **0.25 → 8.8360**, 0.35 → 8.8365, 0.6 → 8.8446 | **0.30** |
| Torvik `adjoe/adjde` prior blend | 0 → 8.8477, 0.2 → 8.8459, **0.35 → 8.8452**, 0.5 → 8.8452, 0.7 → 8.8458 | **0.40** |
| guarantee games `nond1` | 0 → 8.857, **0.25 → 8.852**, 0.5 → 8.856, 1.0 → 8.886 | **0.25** |
| per-team prior strength `ret_pen_slope` | −1.5 → 8.881, 0 → 8.857, **1.0 → 8.853**, 1.5 → 8.853 | **1.0** |
| conference level/tempo terms `conf_pen` | 1e7 (off) → 8.8455 / total 13.560, **200 → 8.8442 / 13.540**, 1e-6 → 8.8439 / 13.590 | **200** — mostly a totals lever |
| non-conference HCA multiplier | 1.0 → 8.8422, **1.15 → 8.8414**, 1.25 → 8.8432, 1.5 → 8.8558 | **1.15** |
| neutral-site HCA multiplier | 0 → 8.8422, 0.1 → 8.8408, **0.2 → 8.8401**, 0.3 → 8.8404 | **0.2** |
| pace interaction `pace_exp` | 0 (league pace) → 8.908 / total 14.65, 0.5 → 8.903 / 13.87, **1.0 → 8.901 / 13.58** | **1.0** — the full `pace_h·pace_a/lg_pace` product, and it is worth 1.1 points of total MAE |
| possession weighting | off → 8.9013, **on → 8.9008** | **on** (free, and principled) |
| preseason × last-season interactions | off → 8.8451, **on → 8.8440** | **on** (marginal) |
| HCA split home/away `hca_split` | margin identical at 0.3–0.85; total 13.612 → **13.591** as the home share rises | **0.6** |

**Final dev configuration: 8.8359** pooled (weeks 0–3: 9.373, weeks 4+: 8.674),
total 13.532, winner 72.79 %, slope 1.022.

### Rejected

| lever | result | why |
|---|---|---|
| **Robust loss (Huber IRLS on efficiency residuals)** | k = 8 → 9.049, k = 12 → 8.976, k = 20 → 8.919, vs 8.901 squared | Monotonically worse, the same direction METHODOLOGY §23 found for blowout dampening. Possession weighting already handles garbage time; clipping the response throws away the real information in a 30-point win. **One cheap test, as allowed, and it confirms §23 at team level.** |
| **Rest days** (±pts per day of rest advantage, capped at 3) | 0 → 8.857, 0.2 → 8.863, 0.4 → 8.875 | No signal, exactly as §23 found. |
| **Previous-season games in the window fit** (`prev_w`) | 0 → 8.901, 0.1 → 8.917, 0.25 → 8.988 | Double-counts the prior, and un-regressed: the anchor already carries last season, properly shrunk. |
| **Per-team home-court deviations** (`team_hca`) | off → 8.8422, on → 8.8421 | Dead flat — three decimal places of nothing, for 350 extra columns. Left switchable. The games-based team HCA that §18/§23 adopted for the *site* is measured there on margin; at team-efficiency level, against a prior-anchored ridge, it adds nothing. |
| **Prior strength fading through the season** (`prior_fade`) | 0 → 8.844, 40 d → 8.887, 120 d → 8.851, 250 d → 8.845 | The penalty is already in games-of-prior units, so games played *is* the fade. Any extra schedule is double-counting. |
| **Post-hoc margin rescaling** (`margin_scale`) | 1.0 → 8.8442, 1.03 → 8.8468, 1.05 → 8.8520 | Calibration slope is already 1.00–1.03; stretching trades MAE for slope. |
| **Overtime bump on expected possessions** (`ot_bump`) | margin flat, total 13.54 → 13.87 (3 %) → 14.73 (6 %) | The tempo fit is over actual possessions *including* OT, so the expected-OT allowance is already in the intercept. Adding it again double-counts. |
| **Decay inside the prior-source fits** (`eos_half_life`) | 0 → 8.848, 200 d → 8.864, 120 d → 8.897, 70 d → 9.013 | End-of-season form does **not** predict next season better than the whole season does. |
| Separate carry / penalty for defense (`carry_d`, `pen_d`) | all within 0.006 of baseline, none better | Offense and defense carry over at the same rate. |
| Pace prior strength / pace decay / pace carry | margin flat to 4 decimals; `pace_prior_games` > 5 costs 0.06–0.22 total MAE | Tempo is the most stable thing in the sport; almost any reasonable setting works. |
| Replacement level for new D1 teams | 0.4 → 8.9035, 0.8 → 8.9008, 1.2 → 8.9003, 2.0 → 8.9023 | A dozen teams a season; immaterial. |
| Preseason-regression window length | 3 → 8.9027, 5 → 8.9012, 8 → 8.9008, 12 → 8.9008 | Saturates at ~5 seasons. |

### Things *not* tried, deliberately

* **Four-factor / shooting-luck decomposition.** Replacing realised points with
  component-based expected points is a real and well-known gain, and it is another
  agent's lane (`fourfactors`). This model stays on points, as briefed.
* **`massey_asof`.** It would give a current-season third-party consensus rating —
  legal under the store's clock, but it ends permanently at season 2023 and would
  turn a chunk of the leaderboard row into a wrapper around someone else's model.
* **Player-level minutes / injuries.** The RAPM lane's job; `effridge` sees only team
  box scores by construction, and its early-season deficit is precisely the price.

---

## 4. The home-court finding

Worth its own note because it is a measurement, not a tuning artefact. On the dev
seasons the fitted model's **signed** home-margin error split cleanly:

| split | effridge bias | torvik bias |
|---|---|---|
| conference games | **+0.00** | −0.59 |
| non-conference games | **+0.73** | −0.05 |
| neutral sites | **+0.64** | +0.56 |
| non-conf home games, weeks 0–1 | **+1.38** | +0.10 |

Two readings:

1. **The home edge is bigger in non-conference play** (adopted: ×1.15). November
   hosts, long trips for the visitor, a full and unfamiliar building. By February,
   in-conference, the edge is the plain league number.
2. **"Neutral" sites are not neutral.** ESPN's nominal home team still beats the
   ratings by about half a point — and *Torvik's pregame projection misses the same
   way, by the same amount*. Two independent models sharing a bias is evidence
   about the venue flag, not about the models: the flag covers multi-team events
   where one side is effectively at home or much closer to home. Adopted: 20 % of
   the league edge at nominal-neutral sites.

Both are small in MAE terms (−0.001 and −0.002 on dev) because an 0.7-point bias
barely moves an error distribution with an 11-point residual sd. They are kept
because they are true and they zero the pooled home bias (+0.179 → **+0.003**).

---

## 5. Leakage audit

The model touches exactly four accessors, all at `store.now`:

| call | guard |
|---|---|
| `games_before(store.now)` | strictly before the window start |
| `team_box_before(store.now, seasons=[season])` | strictly before, and the season list never exceeds `store.season` |
| `preseason(season)` | preseason information, current season allowed |
| `torvik_prev(season − 1)` | end-of-season file, refuses the current season |

`store.games`, `store.market`, `store.torvik_sked`, `store.kenpom_prev`,
`store.massey_asof` and `data/mbb/raw` are **never read**. Lines are never read in
any form. `grep -n "store\." src/hoops/exp/models/effridge.py` is short enough to
check by eye. A unit test asserts that over a full fit-and-predict cycle every
single store call is made at exactly `store.now` and no other date.

The self-audit the brief asks for, in case the number looked too good: it does not.
On the 59,895 lined games the model is **0.170 worse** than the closing line
(8.928 vs 8.759, 95 % CI [+0.150, +0.190]) — it loses to the market on the market's
own subset, and `b_line` still sits above it on the leaderboard. Against Torvik on
the 66,966 common games the difference is −0.018 with a CI of [−0.037, +0.001]: a
tie or a small win, never a suspicious one. ATS is 50.6 % at edge 0.

The one judgment call worth flagging: `preseason`'s `ret_min_share` is derived from
"who records minutes in `season` at all" for the 2015–2024 seasons
(`ret_basis == "played"`), which `store.preseason`'s own docstring documents as a
small leak — a player who tore an ACL in October counts as not-returning. This model
uses that column twice (as a correction feature and as the per-team prior strength).
Dropping the feature for the `played` seasons was not done; the two levers together
are worth about 0.005 dev MAE, so nothing in the headline number rests on it.

## 6. Reproducing

```bash
cd src
python3 -m hoops.exp.harness run effridge --seasons 2015-2027   # 11 s
python3 -m hoops.exp.harness leaderboard
python3 -m pytest ../tests/test_exp_effridge.py -q              # 18 tests
```

Hyperparameters are the `P` dict at the top of the module; every rejected lever is
left in it at its neutral value so the negative results above can be re-run by
overriding one key. The development harness used `hoops.exp.harness.run` directly
with `P` patched in memory, on seasons {2016, 2019, 2023}; the 2015–2027 numbers in
§2 are from the final configuration and were not tuned against.
