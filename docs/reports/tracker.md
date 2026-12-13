# Model spread tracker — the forward pick ledger

**Module:** `src/hoops/tracker.py` · **Ledger:** `data/<league>/processed/picks_ledger.json`
**Site payload:** `site/data/<w|m>/tracker.js` (key `"<l>/tracker"`) · **Page:** `#/<l>/<s>/tracker`
**Built:** 2026-12-12 · Both leagues.

## Why it exists

`hoops.marketeval`'s season-to-date scorecard is retrospective: the nightly
ratings are refit on the games it grades. Measured on this project, that is worth
an enormous amount — **50.3% ATS at edge 0 becomes 64.8% at edge 4** once the
graded games are back in the fit. None of that is tradeable.

The only honest test is to write the pick down before tip and never touch it
again. That is this module: an append-only ledger, committed to git by the
nightly workflow, so the history cannot be quietly regenerated.

## What gets recorded

`record_picks(league, season)` runs each morning (03:17 PT cron, before any tip)
and keeps a game when **all** of these hold:

| Rule | Reason |
|---|---|
| Eastern tip day == today | one slate per run |
| `status_type_name == STATUS_SCHEDULED` and tip strictly in the future | never a post-tip pick |
| both teams D1 (`model_inputs["d1"]`) | the model only prices D1-vs-D1 |
| ESPN posts a spread (`hoops.odds.upcoming`) | no line, no bet |
| `abs(spread) <= 12` | the model's blowout tail is its weakest region |
| `game_id` not already in the ledger | second run of the day adds nothing |

The projection is the same one the site shows: `sim.model_inputs` (roster mode,
season-average minutes filling 200) through `sim.game_projection`. A pick exists only when |model − line| > 3.5 (MIN_EDGE, added 2026-12-12 before any
row was graded); the edge buckets (0/4/6/8) in the payload cut the record further.

One entry:

```jsonc
{
  "date": "2026-12-13",            // Eastern slate day
  "game_id": 401909498, "league": "mbb", "season": 2027,
  "teams": { "home": { "id": 156, "name": "Creighton Bluejays" },
             "away": { "id": 2250, "name": "Gonzaga Bulldogs" } },
  "neutral": false,
  "tip": "2026-12-13T03:00Z",
  "line_home": 1.5,                // home-margin scale: + = home favored
  "model_margin_home": 2.1,
  "edge": 0.6,                     // model - line; sign picks the side
  "side": "home", "side_id": 156,
  "side_label": "Creighton Bluejays -1.5",
  "book": "Draft Kings",
  "status": "pending",             // -> "graded", once
  "result": null,                  // win | loss | push | void
  "units": null,                   // +0.91 | -1.0 | 0.0
  "final_home": null, "final_away": null,
  "recorded": "2026-12-13T02:43:45+00:00"
}
```

## What gets graded

`grade(league)` settles pending rows from the refreshed schedule parquet:
`cover = (final home margin) - line_home`, judged against the **recorded** line.
Win pays `WIN_UNITS = 0.91` (1u at −110), a loss −1.0, a push 0.0; a canceled
game becomes `result: "void"` at 0.0. A graded row is never revisited — a later
score correction cannot move it (test: `test_graded_rows_are_immutable_on_a_later_grade`).

## Payload

`site/data/<l>/tracker.js` carries `meta` (start day, ±12 cap, −110 price,
0.5236 break-even), `entries` newest first, `record`, `pending`, `by_edge`
(cumulative thresholds 0/2/4/6/8, as in `vegas.EDGES`), `by_month`, and `curve`
(`[date, cumulative units, picks settled that day]`) for the chart. Written by
`tracker.export_tracker`, wired into `site.build_all` next to `market.js`.

## Pipeline wiring

`.github/workflows/site.yml`, in order: refresh both leagues (`run.py`) →
`cd src && python -m hoops.tracker --league wbb|mbb` (grade, then record) →
commit `data/*/processed/picks_ledger.json` as `Tracker: picks + grades [auto]`
and push → `build_site.py` → Vite build → Pages deploy. The job now needs
`permissions: contents: write`; a `GITHUB_TOKEN` push does not re-trigger the
workflow, so there is no loop. The commit happens before the site build so a
later failure cannot lose the morning's picks.

## Side effect: the edge board

`marketeval.edge_board` now drops games priced outside ±12 too (importing
`tracker.MAX_ABS_SPREAD`), so the recommended board and the ledger agree on what
is bettable. On the 2026-12-12 men's slate that took 21 lined games down to 14.
The display cap (`MAX_EDGE_ROWS = 25`) is unchanged, and nothing else in
`marketeval` moved.

## Running it

```bash
cd src && python -m hoops.tracker --league mbb          # grade, then record
cd src && python -m hoops.tracker --league mbb --grade-only
cd src && python -m hoops.tracker --league wbb --day 2026-12-14 --record-only
```

Idempotent: re-running the same day records nothing new and regrades nothing.
`tests/test_tracker.py` covers the filters, the dedupe, the win/loss/push/void
math, the summaries and the file round-trip on synthetic data.

## First run (2026-12-12, 21:43 ET)

Seeded late in the evening, so only the late window was still pre-tip:

| League | Qualifying games | Recorded |
|---|---|---|
| mbb | 3 | 3 pending (Gonzaga–Creighton, North Dakota–CSUN, SE Louisiana–Hawai'i) |
| wbb | 0 | 0 — every game on the slate had already tipped; empty ledger written |

A full morning run should record on the order of 10–30 picks per league.
