# Floor Time — college basketball RAPM and game projections

Player impact ratings (RAPM) for every Division I **women's and men's** college
basketball player, team ratings built from them, every game on the schedule, and
score projections you can edit for injuries and minutes. One static site, hosted on
GitHub Pages.

This repo combines and replaces [`wbb-rapm`](https://github.com/lmcfaul/wbb-rapm) and
[`mbb-rapm`](https://github.com/lmcfaul/mbb-rapm).

## What's on the site

| Page | What it does |
|---|---|
| Schedule | Any day's games. Finals show the score; upcoming games show the projected score and win probability. Filter by conference, team, or ranked teams. |
| Game | Arena-style scoreboard with the projection and, when ESPN lists one, the betting line. Both rotations are listed with season-average minutes: switch a player OUT for an injury or type minutes, and the score, margin, total and win probability update immediately. Finals show box-score minutes and what the model says with the minutes actually played. |
| Teams | Every D1 team's rating (minute-weighted player RAPM), offense, defense, pace, and projected final record. |
| Team | Scouting report (four factors with D1 ranks, strengths, weaknesses, key players, style), rotation editor, schedule with results and projections, best five-player lineups. |
| Stanford | Stanford's team page, in whichever league is selected. |
| Prospects | A hand-weighted pro-prospect index: impact, box-score production, size and youth. |
| Home court | Each team's home-court edge in points, pooled over four seasons and shrunk toward the league average, with error bars. |
| Players | Leaderboard with four rating models plus wins added, skill ratings (four-factor RAPM), shot quality and shot-making, roles, class and height; filters, CSV download, and a player card with a shot chart. |
| Lineups | Every 2- to 5-player group's on-court numbers. |
| Transfers | 2025–26 women's transfer portal with ratings. |
| About | Method, validation, and an out-of-sample backtest of the projections. |

Everyone starts as playing at their season average (players who haven't played
recently get a "missed last N" tag). Injury and minute edits are saved in the browser
(localStorage) per team and apply to every page: mark a star out on her team page and every remaining game, the team
rating, and the projected record change.

## The projection

    minutes      season MPG of active players, scaled to 200 (cap 40); typed minutes are fixed
    team O / D   Σ ORAPM·min/40,  Σ DRAPM·min/40
    pts / 100    league level ± home team's own home edge/2 + O_own − D_opp
    possessions  pace_home × pace_away / league pace
    win prob     normal around the margin, SD from the backtest

The home edge is each team's own, from a multi-season regression of game scores
(shrunk toward the league value; see METHODOLOGY §18). Early in a season the default
ratings are **ridge with last season's rating as the prior** (shrink toward last year
instead of toward 0), starting each returning player at 1.5× last season's rating —
weights above 1 help because last season's ratings are themselves shrunk toward 0.
Players with no rating last season start from a box-score estimate instead of 0.
Backtest on 2026–27 games after Nov 22 (788 women's / 794 men's games): average miss
**10.8** pts for women (winner picked 77%) and **10.1** for men (70%), versus 12.1
and 10.9 with this season's data alone and 11.5 / 10.4 under the previous defaults
(weight 1.0, league-wide home edge). Details in [METHODOLOGY.md](METHODOLOGY.md)
§16–17 and §23.

## Seasons

| League | Seasons | Notes |
|---|---|---|
| Women | 2025–26, 2026–27 | |
| Men | 2024–25 (late season), 2025–26, 2026–27 | 2024–25 uses Feb 12 – Apr 7, 2025 only (1,574 of 6,136 games) |

ESPN's play-by-play only records substitutions from February 12, 2025, in both leagues.
2023–24 and earlier have no substitution events at all, so lineup-based ratings can't
be built for them from this source; women's 2024–25 (also late-season only) was left
out of the original site and stays out.

Each season is its own regression. "Ridge (this season only)" uses nothing but that
season's games; "Ridge + last-season prior" starts each player at the previous
season's rating and lets that season's games pull them away.
The leaderboard defaults to the single-season fit; projections use the prior version.

Season numbers follow wehoop/hoopR: `2027` is 2026–27.

## Run it

```bash
pip install -r requirements.txt

make season SEASON=2027      # fetch + model both leagues, rebuild that season's site data
make refresh SEASON=2027     # same, re-downloading last night's data first
make site                    # rebuild site data for every season
make serve                   # http://localhost:8000
make test
```

Or step by step:

```bash
python run.py --league wbb --season 2027 --refresh   # fetch, lineups, stints, ridge/lasso/enet/prior
python run.py --league mbb --season 2027 --refresh
cd src && python -m hoops.backtest --league wbb --season 2027 --cutoff 2026-11-22 && cd ..
python build_site.py --season 2027
```

Data comes straight from the sportsdataverse parquet releases (the files behind
wehoop and hoopR), so no R install is needed.

## Hosting

`.github/workflows/site.yml` refreshes the current season and deploys `site/` on every push to `main`,
and once a day from November through April it re-downloads the current season, refits
both leagues, rebuilds that season's data, and redeploys (nothing is committed back).
In the repo's **Settings → Pages**, set **Source** to **GitHub Actions**.

## Layout

```
run.py                 one league-season: fetch → lineups → stints → RAPM (4 models) → validation
build_site.py          export model outputs to site/data/
src/wbbrapm, mbbrapm   per-league lineup reconstruction, stints, regression, validation
src/hoops/             fetch (pure Python), prior-informed ridge, projections, backtest, site export
site/                  the static site: index.html, assets/app.js, assets/app.css, data/
data/<league>/raw      downloaded ESPN extracts (gitignored)
data/<league>/processed  stints, ratings, phases, validation, backtest (committed)
tests/                 fixture-game unit tests for both leagues
```

Live site: https://lukemcfaul.github.io/cbb-rapm/
