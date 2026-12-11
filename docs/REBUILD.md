# Floor Time rebuild — coordination doc

Goal: rebuild the site as a Vite + React app (`web/`) with three sections —
**Predictions** (schedule, game, season sims, model vs. market), **Teams & Scouting**
(ratings, team pages, home court), **Players** (analytics: ratings, lineups, prospects,
transfers) — plus a stronger design, deeper modeling, and more data sources.
The legacy app (`site/index.html` + `site/assets/app.js`) stays deployed until the
React port reaches feature parity; the Python data pipeline is unchanged and both
apps read the same `site/data/` files.

## Architecture facts

- `web/` is the React app. Hash routes are unchanged from the legacy site:
  `#/<w|m>/<season>/<page>[/<id>][?query]`.
- Data files are plain JS calling `FT.put(key, payload)`; `web/src/data/loader.js`
  loads them on demand. Dev server serves `../site/data` at `/data` (vite plugin);
  `npm run build` copies it into `dist/data`.
- Page components live at fixed paths listed in `web/src/registry.jsx` and receive
  `{ C, route }`. `C` is the season context (players, teams, schedule, odds, meta).
- Shared code: `lib/format.js`, `lib/store.js`, `lib/hooks.js` (useEdits),
  `model/project.js` (projection math), `model/edits.js` (localStorage edits),
  `components/ui.jsx`, `components/controls.jsx`.
- Reference page port: `web/src/sections/teams/Teams.jsx`.
- Verify with `cd web && npx vite build --outDir .check-<yourname> && rm -rf .check-<yourname>`
  (unique outDir: several agents build concurrently).

## Team charters and file ownership

| Team | Owns | Must not touch |
|---|---|---|
| Design system | `web/src/styles/**`, `web/index.html`, `web/src/components/Header.jsx`, `docs/STYLE.md` | `web/src/sections/**`, model/data code |
| Predictions port | `web/src/sections/predict/**` | registry.jsx, other sections, styles/ |
| Teams port | `web/src/sections/teams/**`, `web/src/sections/About.jsx` | registry.jsx, other sections, styles/ |
| Analytics port | `web/src/sections/analytics/**` | registry.jsx, other sections, styles/ |
| Modeling (Python) | `src/hoops/sim.py`, `src/hoops/marketeval.py`, hooks in `site.py`/`build_site.py`/`run.py`, `docs/SCHEMAS.md` | `src/hoops/scrape/**`, `web/**` |
| Scraping (Python) | `src/hoops/scrape/**`, `docs/DATA-SOURCES.md`, `data/raw/**` | existing pipeline files, `web/**` |

Rules of the road:
- Section-specific CSS goes in a `.css` file inside your own section folder, imported
  by the component, with a per-section class prefix (`pl-`, `gm-`, `tm-`). Use design
  tokens (`var(--…)`) — never hardcoded colors.
- Need a shared component that doesn't exist? Build it inside your own folder;
  a later cleanup pass promotes duplicates to `components/`.
- Data-file schemas (new `sim`, `marketeval` keys) are documented in `docs/SCHEMAS.md`
  by the modeling team; the frontend sims/market pages are built against that doc in wave 2.

## Status

- [x] Scaffold: Vite + React app builds; data loads; header with league/season
  toggles and 3-section nav; Teams ratings page ported as the reference.
- [ ] Wave 1 (parallel): **design system ✓** · **predict port ✓** · **teams port ✓** ·
  **analytics port ✓** · **sims + market eval ✓** · **scrapers ✓**. Wave 1 complete.
  - Modeling done: src/hoops/sim.py (10k correlated sims, ~2.5s/league), marketeval.py
    (ATS by edge size, calibration, edge board; retrospective flag — frontend must show
    the caveat and lead with market.js for honest quality). Keys: <l>/2027/sim,
    <l>/2027/marketeval (current season only — tolerate 404s). docs/SCHEMAS.md is the
    contract. Wired into site.py/build_site.py (--skip-sims, --n-sims). 32 tests pass.
  - Scraping done: src/hoops/scrape/ (ESPN works — rosters w/ height/class/hometown,
    AP+Coaches poll history, standings; Torvik/HerHoopStats/NCAA blocked or disallowed,
    respected; The Odds API client ready, needs THEODDS_API_KEY). docs/DATA-SOURCES.md
    has integration priorities: #1 ESPN rosters (~360 reqs, cached) → prospect model.
  - Design done: "box score, modernized" — warm-neutral light/dark, Geist + Barlow
    Condensed + Geist Mono, CVD-validated --good/--bad, docs/STYLE.md. All token/class
    contracts kept. Integration build across all four frontend teams passes.
  - Analytics port done: Players (3 views, CSV parity), PlayerCard modal + shot chart
    (exported for reuse), Lineups, Prospects, Transfers, analytics.css. Wave-2 flags:
    promote PlayerCard to components/ and wire predict/teams player links to it.
  - Predict port done: Schedule.jsx, Game.jsx (scoreboard, box-minutes reconciliation,
    rotation editor), Sims/Market shells, predict.css, common.js. Wave-2 flags: promote
    a shared PlayerCard to components/ and wire player links (both sections currently
    link to Players filtered by team); wire Sims/Market to SCHEMAS.md data.
  - Teams port done: Team.jsx (scouting + RotationEditor export), Stanford, HomeCourt,
    About, teams.css. Wave-2 flags: unify rotation editor with game page's; point
    editor player links at a shared player card once one exists (currently link to
    Players filtered by team).
- [ ] Wave 2: **sims/market frontend pages ✓** (Sims.jsx: title-races strip, sortable
  sim table, expandable win histograms; Market.jsx: edge board, retrospective-flagged
  scorecard, calibration plot; sims-market.css), **PlayerCard unification ✓**
  (promoted to components/PlayerCard.jsx + playercard.css; Game.jsx and Team.jsx
  rotation-editor names open the card; .small/.prose h3 promoted to base.css),
  browser QA, deploy cutover (`.github/workflows/site.yml` switches to `web/`).
  Remaining idea for later: unify the two rotation-editor implementations
  (predict/Game.jsx vs teams/Team.jsx) — identical behavior, duplicated code.
- [x] Wave 3 COMPLETE — integration verified: frontend build green, 51 Python tests
  pass, full `build_site.py --season 2027` regenerates sim/marketeval/bracket/brief
  for both leagues through the new hooks. Styles+Conferences ✓ (Styles.jsx scatter
  w/ axis picker + quadrant labels + extremes + table twin; Conferences.jsx standings
  from conf finals, title race, NCAA bids; styles-conf.css). Outstanding: visual QA
  (needs browser tools), deploy cutover, git commit.
- [ ] Wave 4 (user feedback): **surprises <20 filter ✓** (brief.py; blowouts excluded,
  briefs regenerated). **(a) rates rebuild ✓**: src/hoops/rates.py — 9 observed
  on-floor rates (efg/usg/ast/tov/orb/drb/ftr/stl/blk), EB shrinkage (method-of-
  moments k), percentiles; emitted as r_*/p_* cols + meta.profile.rates descriptor
  (labels live in data); legacy RAPM skill cols kept additive, old seasons fall back.
  PlayerCard/Players/Compare updated; 57 tests pass.
  **(b) error research ✓ — ADOPTED: prior ×1.5 + per-team HCA.** Backtest (cutoff
  Nov 22, team-HCA refit pre-cutoff, no leakage): w 11.53→10.83 MAE / 75.4→77.3%
  winners; m 10.38→10.14 / 68.6→69.6%. Rejected: recency, garbage-time caps, minutes
  form, rest, ensemble, sd∝√poss (table in METHODOLOGY §23). Mirrored in
  web/src/model/project.js AND legacy site/assets/app.js (hcaFor via meta.hca_team);
  Python==JS to 4dp on 6 real games. 58 tests pass.
  **(c) About tab ✓**: top-nav About section; About.jsx rewritten — 15-section
  methodology reference, TOC, live-wired numbers (prior weight, sd, rates table,
  backtest variants, HCA fit), honest limitations. Coordinator fixed a METHODOLOGY
  §16 prose/JSON mismatch (deltas 0.4/0.1, not 0.5/0.2).
  Full build_site rebuild after all agents: clean; 58 tests pass.
- Wave 3 detail (user direction: BRIGHTER look + NOVEL features, creative license):
  new sections/pages wired in registry — today (Daily brief, new default page),
  bracket (Bracketology), matchup (Matchup lab), conferences, styles (Style map),
  compare, awards. Data contracts for `<l>/<s>/brief` and `<l>/<s>/bracket` are in
  SCHEMAS.md (coordinator-dictated). Teams: design-brighten (+theme toggle, light
  default) · brief.py · bracket.py · Today page · Bracket+Matchup pages ·
  Compare+Awards pages · Styles+Conferences pages. Python agents do NOT edit
  site.py/build_site.py this wave — coordinator wires hooks after.
  - design-brighten ✓: light-by-default via data-theme attr (pre-paint script in
    index.html, ft:theme storage, ThemeToggle in header), brightened light palette,
    retuned dark, new primitives .card/.tiles/.tile/.hero/.kicker/.pills/.pill.
    Contrast + CVD re-validated. STYLE.md updated.
  - bracket.py ✓: auto-bids from sim pTitle, S-curve = z(net) + z(WAB vs top-25
    baseline), snake seeding + First Four, 10k neutral-court bracket sims; ~3s/league;
    51 tests pass. 1-seeds — W: South Carolina/Michigan/Texas/LSU; M: Illinois/
    Houston/Vanderbilt/Indiana.
  - Bracket + Matchup pages ✓: Matchup.jsx (shareable ?a=&b=&v=, searchable pickers,
    inverted scoreboard, reuses teams' RotationEditor — the one sanctioned
    cross-section import), Bracket.jsx (region cards in matchup order, sortable odds
    table, bubble rows), bracket-matchup.css. Verified vs real bracket.js both leagues.
  - Compare + Awards ✓: Compare.jsx (?p= shareable, 3 slots, percentile skills radar
    w/ table twin, side-by-side shot charts, weighted z-dist similarity engine that
    pulls picks into the comparison), Awards.jsx (PoY = WA + 2·teamQ·(MPG/40),
    All-America, conference MVPs, FOY), compare-awards.css.
  - Daily Brief page ✓: Today.jsx + LastNight.jsx + watch.js (pure, node-tested) +
    today.css. Watchability = 35·closeness + 30·quality + 25·rankings + 10·stakes
    (documented on-page); auto-lede; falls forward to next slate day; all nulls quiet.
  - Coordinator wired site.py hooks for bracket.js + brief.js (same try/except
    pattern as sim/marketeval; signatures verified; site.py parses).
  - brief.py ✓: full Hollinger GmSc from player_box parquet, surprises via
    marketeval's dressed strengths + vegas lines; ~1.9s/league; 41 tests pass.
    Hook for coordinator: brief.export_brief(league, season, cfg, io, pbox, tbox,
    sched, outdir, mi=None) — pass sim.export_sim's mi to skip recompute.
