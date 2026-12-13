# The bake-off harness — contract for model agents

Everything a model needs to be scored: the game table, the as-of store, the
scorer, the runner, and the four baselines you have to beat. Read §2–§4 before
writing a line of model code; §6 and §7 are the numbers you are shooting at.

Built 2026-12-12 against `data/mbb/raw/` as audited in `docs/reports/qa-catalog.md`.
Package: `src/hoops/exp/`. Everything it writes lands in `data/mbb/exp/` (gitignored).

```bash
cd src
python3 -m hoops.exp.games build                    # once; 94,224 games, ~40 s, no network
python3 -m hoops.exp.games coverage                 # per-season line coverage + sign checks
python3 -m hoops.exp.harness run <model> [--seasons 2015-2027]
python3 -m hoops.exp.harness leaderboard
```

---

## 1. The game table — `hoops.exp.games`

One row per **D1-vs-D1 completed game**, seasons 2010–2027, cached to
`data/mbb/exp/games.parquet`. **94,224 games.** Season N = the (N−1)–N season.

| column | type | meaning |
|---|---|---|
| `game_id` | int64 | ESPN event id — the join key for every other source |
| `date` | datetime64[ns] | game date, **timezone-naive** (ESPN `game_date`, Eastern) |
| `season` | int64 | 2010–2027 |
| `home_id` / `away_id` | int64 | ESPN team ids |
| `home_score` / `away_score` | int64 | final score |
| `neutral` | bool | neutral site (ESPN `neutral_site`) |
| `conf_game` | bool | conference game (ESPN `conference_competition`) |
| `rest_home` / `rest_away` | float64 | days since that team's previous game, **capped at 10**, NaN on its first game of the season |
| `spread_close` | float64 | closing spread, **home-relative, negative = home favored**. Implied home margin is `-spread_close` |
| `total_close` | float64 | closing over/under |
| `line_source` | object | `sbro`, `cbbd:<provider>`, or `<spread src>+<total src>` when the two came from different files; None when the game has no line |

Rows removed, and why (all of it from `qa-catalog.md`):

* not `status_type_completed` — in the ESPN schedule `0–0` means *not played*;
* `home_display_name`/`away_display_name` == `"TBD"` — 76 bracket placeholders in 2027;
* `0–0` explicitly, as a second guard;
* `2–0` / `0–2` **forfeits** — 14 COVID and program-suspension no-contests with no
  box score. A two-point forfeit margin is not a basketball outcome and would be
  an outlier for every model. *(This is one step beyond the brief, which only
  asked for the 0–0 cancellations; it is 14 rows out of 94,224.)*
* deduped on `(date, unordered team pair)` keeping the higher ESPN id — the ~15
  legacy-id/modern-id double listings of qa-catalog §6.3;
* both teams must be in `teams_<season>.parquet` (the D1 set).

`rest_home`/`rest_away` are computed from **every** completed game of the season,
including games against non-D1 opponents, and only then restricted to the
D1-vs-D1 rows — so a team whose last game was a guarantee game gets the right
number.

### Lines

SBRO (`lines/sbro_<season>.parquet`, real sportsbook closes, 2010–2022) is
primary, joined on exact date plus both ESPN team ids. CBBD
(`cbbd/lines_<season>.parquet`) fills every game SBRO misses and carries
2023–2027 alone; its `startDate` is **UTC**, so the join accepts the ESPN date
being the UTC date or one day earlier.

Only **market** providers are used, best first:
`consensus`, `ESPN BET`, `Draft Kings`, `Bovada`.
`teamrankings` and `numberfire` are **excluded as lines** — they are model
projections, not prices, and using them would quietly turn the "line" baseline
into a third-party-model baseline. They are used for one thing only: refereeing
the sign (below).

ESPN pbp's `home_team_spread` is **never read**. It is a hard-coded 2.5
placeholder for every game of 2024–2026 and its sign is inverted (qa-catalog §6.1).

### Two findings worth knowing

**(a) CBBD ships sign-flipped spreads, ~1–2 % of `consensus` rows.**
Example: 2014-11-27 Illinois vs Indiana State is `consensus +11.5` where
`teamrankings` and `numberfire` both say `−11.5`; Illinois won by 26. Across
2013–2023 the rate is 0.6–1.9 % of `consensus` rows and 0.8 % of 2023 `ESPN BET`
rows. A sign-flipped line is worse than a missing one: it poisons every model's
ATS record and makes a merely-good model look like it beats the market. Before
the repair the Torvik pregame baseline went **70 % against the closing line** on
the 610 games where the two disagreed by 8+ points, and the "line" was missing by
**14.2 points a game** on exactly those games.

`games._cbbd_sign_repair` fixes it by vote. A row is *mirrored* when its spread
is within 2.0 of the negative of the mean of the game's other providers and at
least 3.0 points off a pick'em. Then:

* **≥3 providers** — the mirrored row is outvoted, flip its sign;
* **exactly 2** — each sees the other as mirrored and there is no way to tell
  which is wrong, so **both are dropped** (spread → NaN);
* **1** — nothing to compare against, left alone. This is why 2024 and 2025
  (single-book ESPN BET seasons) get no repair.

Effect: 2013 `corr(margin, −spread)` 0.592 → 0.600, 2020 0.600 → 0.612, 2021
0.612 → 0.622, 2023 0.584 → 0.595; the 8+-disagreement artefact falls from 70 %
to 61 % on 427 games, with the line's MAE on them dropping from 14.2 to 12.4.
**Residual contamination is about 0.3 % of lined games** and cannot be removed
without a second price source for 2024–2025 and for SBRO. Treat large
model-vs-line disagreements (|edge| ≥ 8) as partly data error, not pure alpha.

**(b) SBRO's signs are clean.** Cross-checked against CBBD on 42,786 jointly
covered games, 2013–2022: **0.117 %** mirrored (50 rows). No repair applied.

### Verification gates, all passing

| check | expected | actual |
|---|---|---|
| `corr(home_margin, −spread_close)` | ≈ +0.6 | **+0.58 … +0.74** per season (0.735 in the short 2027 sample) |
| favourites cover | ≈ 50 % | **47.7 – 50.9 %** per season |
| closing-line margin MAE | 8–9 | **8.14 – 9.32** per season |
| total games | 90–100 k | **94,224** |

---

## 2. The model contract

Create `src/hoops/exp/models/<name>.py`:

```python
MODEL_NAME = "my_model"            # required; the label in the leaderboard
SEASONS = range(2015, 2028)        # optional; restrict the test seasons

def predict(store, games):         # plain function: stateless
    return pd.DataFrame({"game_id":   games["game_id"],
                         "pred_home": ...,
                         "pred_away": ...})
```

or, to keep state across windows:

```python
class Model:
    def fit(self, store):          # optional: once per test season, clock at week 1
        ...
    def predict(self, store, games):   # required
        ...
    def update(self, store, games):    # optional: after each window, same stripped frame
        ...
```

Rules:

* Return **projected scores**, not a margin, so total-points and per-team error
  are scorable. `game_id, pred_home, pred_away`; extra columns are ignored.
* Returning **fewer** rows than you were given is allowed and honest — the
  leaderboard prints `pred_pct`. Rows for games outside the window are dropped.
* Return `None` or an empty frame to skip a window.
* You do **not** need `update()`. The results of window *k* become visible in
  window *k+1* through `store.games_before(store.now)`; `update()` exists only
  for models that would rather push state forward than re-derive it.
* `games["season"]` is constant within a call, so `games["season"].iloc[0]` is safe.

### What `predict` receives

`games` carries exactly `hoops.exp.games.PREGAME_COLS`:

```
game_id, date, season, home_id, away_id, neutral, conf_game, rest_home, rest_away
```

Scores, closing spread and total are **stripped**. The close is real pregame
information, so you may ask for it — but only for the frame you were handed, via
`store.market(games)`.

---

## 3. Leakage rules

The harness sets `store.now` to the **window start** (a Monday, midnight) before
every call, and `store.season` to the test season.

1. Date accessors return rows **strictly before** the date you pass, and raise
   `hoops.exp.store.AsOfError` if that date is **later than `store.now`**. Asking
   for exactly `store.now` is the normal call and means "everything that had
   happened when the window opened".
2. `torvik_prev(season)` and `kenpom_prev(season)` expose **end-of-season** files
   and refuse `season >= store.season`.
3. `torvik_sked(season)` and `preseason(season)` expose pregame / preseason
   information and allow the current season, refusing later ones.
4. `store.games` is the **whole** table, deliberately unguarded because the
   harness itself needs it. Reading it instead of `store.games_before(...)` is
   cheating and nothing but this sentence stops you.
5. `store.market(games)` serves lines for exactly the game ids you pass in. Pass
   the frame you were given; do not reconstruct a look-ahead query.

---

## 4. Store accessor inventory

```python
Store(games=None, raw_dir=RAW, now=None, season=None)
```

`store.games` (full table) · `store.crosswalk` (lazy) · `store.now` · `store.season`.

| signature | returns |
|---|---|
| `games_before(date) -> DataFrame` | completed games strictly before `date`, all seasons, all canonical columns (scores and lines included — these games are finished). **The main training feed.** |
| `market(games) -> DataFrame` | `game_id, spread_close, total_close, line_source`, one row per input `game_id`, NaN where the game has no line |
| `team_box_before(date, seasons=None, columns=None) -> DataFrame` | ESPN `team_box_<season>` rows with `game_date < date`. `seasons` defaults to the season containing `date`; pass a list (e.g. `[s-1, s]`) for more. `columns` is forwarded to the parquet reader — these files are 80 columns wide, ask for what you need. Cached per (season, columns). |
| `player_box_before(date, seasons=None, columns=None) -> DataFrame` | same for `player_box_<season>` (3.07 M rows total, so `columns` matters) |
| `massey_asof(date) -> DataFrame` | Massey consensus from the **latest dated week strictly before** `date`, one row per team, `massey_consensus.parquet` columns plus `espn_team_id`. The archive is weekly-dated and **ends permanently at season 2023** — after that this returns an **empty frame with the same columns**. Check `len()`. |
| `torvik_prev(season) -> DataFrame` | Torvik **end-of-season** `team_results_<season>` (adjoe/adjde/barthag/wab/adjt) left-joined to `four_factors_<season>` (the `fffinal` file) on team name, plus `espn_team_id`. 87 columns, 100 % mapped. Raises for the current season or later. |
| `kenpom_prev(season) -> DataFrame` | KenPom AdjEM/AdjO/AdjD/AdjT for a previous season plus `espn_team_id`. **Unofficial** third-party scrape, `unofficial=True`, pre-tournament snapshots, **no 2020 and no 2027** (empty frame). Raises for the current season or later. |
| `torvik_sked(season) -> DataFrame` | Torvik `super_sked`, oriented onto ESPN ids, with the pregame projection split out. See §5. Allows the current season. |
| `preseason(season) -> DataFrame` | one row per D1 team of `season`, 15 fixed columns of preseason information. See §5. Allows the current season. |
| `team_map(source, by="source_name") -> dict` | `{source key -> espn_team_id}` for one crosswalk source, cached. `by="source_id"` for CBBD / On3. |
| `set_now(now, season=None)` | the harness's method. Models must not call it. |
| `season_of(date)` *(module function)* | season N for a date — July onward belongs to `year + 1` |

---

## 5. The two accessors with sharp edges

### `torvik_sked(season)` — the `prediction` column is POSTGAME

super_sked carries **two** projections per game and it is easy to take the wrong
one.

| group | leak status | columns |
|---|---|---|
| structure | pregame | `muid, date, game_date, season, conf, conmatch, matchup, venue, team1, team2, home_id, away_id` |
| **pregame projection** | **safe** | `pre_home_pts, pre_away_pts, pre_margin, pre_total, pre_pred` |
| ratings-derived | **POSTGAME** | `prediction, tpro, ttq, t1oe … t2adjd, t1py, t2py, t1qual, t2qual, t1rk, t2rk, gamevalue, mismatch, blowout, t1elite, t2elite, t1fun, t2fun` |
| outcomes | **POSTGAME** | `gp, result, t1pts, t2pts, winner, loser, tempo, possessions, overtimes, t1ppp, t2ppp, gameppp, t1gs, t2gs, gamestats, results` |

The measurement behind that table, on the ESPN spine:

| season | `prediction` column | `results` blob fields 3–4 | closing line |
|---|---|---|---|
| 2016 | **8.02** MAE, 76.4 % | 8.70 MAE, 73.6 % | 8.34 MAE, 73.5 % |
| 2019 | **8.27**, 76.1 % | 8.95, 73.4 % | 8.76, 73.1 % |
| 2023 | **8.29**, 75.5 % | 8.97, 71.9 % | — |
| 2027 | **8.45**, 79.0 % | 9.61, 74.8 % | — |

The top-level `prediction` **beats the closing line in every season tested**,
including the in-progress 2027 — the signature of postgame information, not of a
good model. It is the retro projection from current / end-of-season ratings.
The genuine pregame projection is field 2 (string) and fields 3–4 (numeric
team1/team2 points) of the `;`-joined `results` blob, and runs a shade *worse*
than the market, which is what an honest pregame model looks like.
`pre_home_pts` / `pre_away_pts` are those numeric fields.

**`docs/reports/torvik.md` labels these the other way round.** The measurement
above is the reason this module does not. Do not "fix" it back.

Availability: the `results` blob is **empty for 2010–2014** and populated for
2015–2027 — which is exactly where the test seasons start. For a game not yet
played there is no `results` blob at all, so a live-season model has no Torvik
pregame number for future games.

Orientation: `matchup` reads "team1 **at** team2", so team2 hosts; `venue == "1"`
means neutral, where nobody does and ESPN's home/away choice is arbitrary. Join
on (date, unordered ESPN pair) and orient onto ESPN's home, as
`models/b_torvik_sked.py` does.

### `preseason(season)` — and one documented judgment call

One row per D1 team of `season`; always these 15 columns, whatever the season
(the portal feed starts at 2022, 247 team rankings at 2012, so earlier seasons
get NaN columns rather than missing ones).

| column | source | note |
|---|---|---|
| `espn_team_id` | `teams_<season>` | the key |
| `recruit_points`, `recruit_rank`, `recruit_avg` | On3 `on3_team_rankings_<season-1>` | `class_year` is the **entry** year, so the class of 2026 plays season 2027. Coverage 54–75 % of D1; an absent team signed nobody ranked — **impute low, not null** |
| `recruit_points_247`, `recruit_rank_247` | 247 `team_rankings_<season-1>` | independent second opinion, **top 50 only** (~14 % of D1) |
| `prev_min`, `ret_min`, `ret_min_share`, `ret_basis` | ESPN `player_box` | last season's team minutes, how many of them belong to players on this season's team, the ratio, and which basis was used |
| `portal_in`, `portal_out`, `portal_net`, `portal_in_rating` | CBBD `portal_<season-1>` | transfer counts and the mean 247 composite rating of the incoming group. **Seasons 2022+ only** (97.8 % of D1 in 2027) |
| `ap_preseason` | ESPN API `rankings` | preseason AP rank (week 1, `season_type = 2`). NaN = unranked, 25 teams per season |

**The judgment call on `ret_min_share`.** "Who returned" is decided from this
season's published roster where one exists (`rosters_<season>`, 2025–2027 only,
`ret_basis == "roster"`) and otherwise from "who records minutes in `season` at
all" (`ret_basis == "played"`). Rosters are genuinely known preseason, so the
first route is clean. The second leaks a little: a player who tore an ACL in
October and never played is counted as not-returning, which nobody knew in
September. The leak is small, it only ever moves a *preseason* feature, and the
alternative — no returning-minutes feature at all for 2015–2024 — is worse.
`ret_basis` tells you which route a row took, so a model that wants to be strict
can drop the feature for the `played` seasons.

---

## 6. Per-season line coverage

`spread` / `total` are the share of that season's D1-vs-D1 games carrying a
closing number; `sbro` / `cbbd` which file the spread came from.

| season | games | spread % | total % | sbro % | cbbd % | corr(margin, −spread) | fav cover % | line MAE |
|---|---|---|---|---|---|---|---|---|
| 2010 | 5,391 | 66.4 | 61.1 | 66.4 | 0.0 | 0.646 | 49.6 | 8.14 |
| 2011 | 5,389 | 67.8 | 66.1 | 67.8 | 0.0 | 0.615 | 49.4 | 8.24 |
| 2012 | 5,409 | 67.3 | 67.1 | 67.3 | 0.0 | 0.621 | 49.1 | 8.25 |
| 2013 | 5,469 | 73.3 | 52.6 | 69.4 | 3.9 | 0.600 | 48.9 | 8.49 |
| 2014 | 5,510 | 70.5 | 61.1 | 68.3 | 2.3 | 0.610 | 50.9 | 8.27 |
| 2015 | 5,501 | 72.6 | **50.7** | 70.2 | 2.3 | 0.620 | 48.9 | 8.23 |
| 2016 | 5,471 | 72.4 | 70.5 | 70.5 | 1.9 | 0.631 | 50.8 | 8.38 |
| 2017 | 5,523 | 72.0 | 70.4 | 70.4 | 1.6 | 0.603 | 49.6 | 8.76 |
| 2018 | 5,541 | 72.1 | 72.5 | 71.0 | 1.8 | 0.612 | 50.8 | 8.73 |
| 2019 | 5,607 | 99.5 | 99.6 | 97.4 | 2.2 | 0.625 | 50.3 | 8.78 |
| 2020 | 5,331 | 99.7 | 99.9 | 97.5 | 2.4 | 0.612 | 49.9 | 8.75 |
| 2021 | 3,947 | 99.5 | 99.5 | 97.9 | 1.5 | 0.622 | 50.4 | 9.05 |
| 2022 | 5,475 | 99.0 | 99.8 | 97.9 | 1.9 | 0.626 | 48.2 | 8.64 |
| 2023 | 5,715 | 99.5 | 99.9 | 0.0 | 99.9 | 0.595 | 49.9 | 8.83 |
| 2024 | 5,727 | 92.6 | 92.6 | 0.0 | 92.6 | 0.629 | 50.8 | 8.87 |
| 2025 | 5,764 | 94.2 | 94.2 | 0.0 | 94.2 | 0.653 | 49.8 | 8.75 |
| 2026 | 5,752 | 99.5 | 99.9 | 0.0 | 99.9 | 0.653 | 47.8 | 9.00 |
| 2027 | 1,702 | 93.1 | 93.1 | 0.0 | 93.1 | 0.735 | 47.8 | 9.32 |
| **all** | **94,224** | **83.5** | **82.4** | | | | | |

**2010–2018 comes in at 66–73 %, not the ≥90 % the brief expected.** The reason
is structural, not a join failure: SBRO's early workbooks carry only ~4,000 games
a season (they widen to ~5,500 from 2019), and CBBD's `consensus` covers very
nearly the *same* games — for 2015 the two union to 3,992 of 5,501 while
individually joining 3,864 and 3,745. The small-conference games simply were not
priced. The only remaining fill for those seasons would be ESPN pbp's
`home_team_spread` **where `game_spread_available` is True** (it is real for
2010–2021, placeholder from 2022), which the brief rules out and this build does
not touch. 2013–2015 also have genuine source-side holes in SBRO's
*totals* (down to 50.7 % in 2015), which is why the `b_line` baseline covers only
half of 2015.

---

## 7. The baseline leaderboard

`python3 -m hoops.exp.harness leaderboard`, scored on each model's own test
seasons. Margin/total/score errors in points; `pred_pct` is the share of those
seasons' games the model predicted at all; `line MAE` is the closing line's own
error **on each model's scored subset**, so it is the apples-to-apples reference
for that row.

| model | seasons | games | pred % | **margin MAE** | **total MAE** | score MAE | **winner %** | cal slope | resid sd | line MAE | corr w/ line | reg model (se) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `b_line` | 2015–2027 | 58,484 | 87.2 | **8.759** | **13.133** | 7.941 | **72.78** | 1.005 | 11.13 | 8.759 | 1.000 | — |
| `b_rapm` † | 2026–2027 | 7,454 | 100.0 | **8.928** | **13.497** | 8.148 | **75.70** | 1.231 | 11.40 | 9.070 | 0.891 | 0.779 (0.032) |
| `b_torvik_sked` | 2015–2027 | 66,966 | 99.9 | **8.933** | **13.550** | 8.158 | **72.92** | 0.991 | 11.33 | 8.759 | 0.957 | 0.176 (0.018) |
| `b_home` | 2015–2027 | 67,056 | 100.0 | **11.369** | **15.125** | 9.542 | **57.07** | 0.789 | 14.39 | 8.759 | 0.089 | 0.004 (0.039) |

† `b_rapm` is **retrospective, not out of sample** — see below. Do not read it as
a target.

ATS records (bet the side the model prefers when it disagrees with the close by
≥ edge):

| model | edge 0 | edge 2 | edge 4 | edge 6 | edge 8 |
|---|---|---|---|---|---|
| `b_rapm` † | 59.91 % (7,289) | 63.71 % (4,142) | 64.45 % (2,076) | 64.29 % (1,106) | 62.37 % (659) |
| `b_torvik_sked` | 50.49 % (59,642) | 50.71 % (24,111) | 52.05 % (6,519) | 53.00 % (1,533) | 61.37 % (427) |
| `b_home` | 50.47 % (57,862) | 50.52 % (49,260) | 50.61 % (38,879) | 50.89 % (29,854) | 50.76 % (21,230) |

`b_torvik_sked`'s 61 % at edge 8 is on only 427 bets and is where the residual
line contamination of §1(a) still lives — it was 70 % on 610 bets before the sign
repair. Treat it as a data artefact, not as the Torvik model's edge.

Per-season margin MAE:

| season | b_home | b_line | b_torvik_sked | b_rapm † |
|---|---|---|---|---|
| 2015 | 10.90 | 8.14 | 8.42 | — |
| 2016 | 11.22 | 8.34 | 8.70 | — |
| 2017 | 11.34 | 8.69 | 8.76 | — |
| 2018 | 11.37 | 8.73 | 8.91 | — |
| 2019 | 11.35 | 8.78 | 8.96 | — |
| 2020 | 11.17 | 8.75 | 8.95 | — |
| 2021 | 11.50 | 9.05 | 9.33 | — |
| 2022 | 11.12 | 8.64 | 8.83 | — |
| 2023 | 11.04 | 8.83 | 8.96 | — |
| 2024 | 11.36 | 8.87 | 9.08 | — |
| 2025 | 11.48 | 8.75 | 9.02 | — |
| 2026 | 11.75 | 9.00 | 9.16 | 8.83 |
| 2027 | 14.11 | 9.32 | 9.62 | 9.28 |

### Reading the baselines

* **`b_line`** — `home = (total − spread)/2`, `away = (total + spread)/2`. The
  ceiling. Needs **both** numbers, so it declines 12.8 % of games (half of 2015)
  rather than guessing; it is scored on that subset and the `pred_pct` column
  says so. A model that beats 8.76 margin MAE *on the full slate* has done
  something real.
* **`b_torvik_sked`** — Torvik's own pregame projection. The one to actually
  beat: a strong free public model, honestly out of sample, 99.9 % coverage.
  Its `reg_model` of 0.176 (t ≈ 9.8) says it carries information the closing line
  does not, so the line is not a hard ceiling.
* **`b_home`** — league-average team points (trailing, as-of) ± a **fixed 3.5**
  home-margin split, dropped at neutral sites. The floor: a constant margin, so
  its MAE is the mean absolute deviation of the home margin about 3.5 points.
  It lands at **11.37, not the 13–14 the brief guessed** — 11.4 is simply what
  the arithmetic gives: over 2015–2027 the home margin has mean 5.20 and sd 14.41,
  and the mean absolute deviation about 3.5 is 11.33. Its `home_bias` of +2.13
  shows 3.5 is below the realized D1-vs-D1 home margin; the gap is host-quality
  selection (big programs host mid-majors), not a mis-estimated home-court edge,
  and it is left in place because a floor should not be tuned. Its 2027 row
  (14.11) looks wrong but is not: the 2027 sample stops on 2026-12-11, so it is
  all non-conference, where the home margin averages 9.57 with sd 17.27. Every
  model's 2027 number is inflated the same way — compare models within a season,
  not seasons within a model.
* **`b_rapm`** — the site's player-level RAPM (`hoops.sim.model_inputs` +
  `game_projection`, roster mode), seasons 2026–2027 only, which are the two with
  a `ratings_<season>_prior.parquet` and a `validation_<season>.json` on disk.
  **The ratings were fit on the whole season, including the games being graded**,
  so its 8.93 MAE, 75.7 % winners and 64 % ATS at edge 4 are a retrospective
  result, not a target. What *is* as-of: minutes, rosters and the pace table are
  rebuilt from box scores strictly before each window start (and from the previous
  season early on, before there is enough of the current one), so it degrades
  honestly in November. The proper out-of-sample version is a model agent's job.

---

## 8. Scoring — `hoops.exp.metrics.score_preds(preds, games) -> dict`

Built on `hoops.project.summarize` (margin block, verbatim, so the numbers are
comparable with the About page) and `hoops.marketeval.ats_record` /
`hoops.vegas.summarize`'s incremental regression.

| key | meaning |
|---|---|
| `n_games`, `n_scored_of` | games scored / games offered |
| `margin_mae`, `margin_rmse` | home-margin error |
| `winner_pct` | share of games whose winner the predicted margin's sign got right |
| `cal_slope`, `resid_sd` | slope of actual ~ predicted margin (1.0 = calibrated), residual sd |
| `total_mae`, `total_rmse` | total-points error |
| `score_mae` | per-team score error, both sides pooled |
| `home_bias`, `total_bias` | mean signed error (actual − predicted) |
| `n_lined`, `lined_pct` | scored games carrying a closing spread |
| `line_margin_mae` | the closing line's own MAE on that same subset |
| `corr_with_line` | corr(model margin, line margin) |
| `reg_line`, `reg_model`, `reg_model_se`, `reg_model_t` | `actual ~ 1 + line + model`. `reg_model` is the payload: how much the model adds on top of the market. NaN when the model *is* the line |
| `ats` | list of `{edge, bets, wins, losses, pushes, pct}` for edges 0, 2, 4, 6, 8 |

`metrics.flat(scored)` unpacks `ats` into `ats<edge>_pct` / `ats<edge>_n` columns
for tabular output.

---

## 9. The runner

`python3 -m hoops.exp.harness run <model> [--seasons 2015-2027]` writes
`data/mbb/exp/preds_<model>.parquet` with
`game_id, season, date, pred_home, pred_away, model`, then prints that model's
own scorecard.

`python3 -m hoops.exp.harness leaderboard` scores **every**
`data/mbb/exp/preds_*.parquet` against `games.parquet`, prints the table and
writes `data/mbb/exp/leaderboard.parquet`.

Default test seasons **2015–2027**. Within a season the harness walks
Monday-start, 7-day windows in date order (19–23 windows a season; 7 so far in
the in-progress 2027). A season's windows start at the Monday on or before its
first game and tile forward to its last, so every game falls in exactly one.

Per window: set the clock → select the games → strip outcomes and lines →
`predict` → keep `game_id, pred_home, pred_away` → optional `update`. Runtime
for the baselines is ~1 s per model per 13 seasons; `b_rapm` takes ~8 s for two
seasons because it rebuilds the pace and minutes tables each window.

---

## 10. Tests

`tests/test_exp.py` — 26 tests, tiny synthetic frames only, nothing reads the
data lake: hand-computed metric math on three games, the as-of boundary (asking
at date D excludes a game on D; asking past `store.now` raises), the season-file
refusals, window iteration and tiling, the harness actually hiding outcomes and
lines, the class hooks firing in order, `b_line`'s algebra and its refusal to
guess, the CBBD sign-repair vote, and the rest-day cap.

```bash
python3 -m pytest tests/test_exp.py -q
```
