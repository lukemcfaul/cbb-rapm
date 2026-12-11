# Data sources — access layer status & recommendations

Owner: scraping team. Code: `src/hoops/scrape/` (one module per source,
shared plumbing in `base.py`). Response cache: `data/raw/<source>/`
(gitignored — everything is re-fetchable). Nothing here is wired into the
site build yet; this is the access layer plus recommendations.

Last validated live: **2026-12-10**.

## Ground rules baked into `base.Client`

- robots.txt fetched and cached (1 week) per host before any request; a
  correct RFC 9309 matcher (`*`/`$` wildcards — stdlib robotparser gets these
  wrong) refuses disallowed paths with `RobotsDisallowed`. 4xx robots.txt =
  no restrictions (per RFC); 5xx/unreachable = full disallow.
- ≥ 1.5 s between requests per host, raised to the robots `Crawl-delay`.
- User-Agent: `FloorTime/1.0 (github.com/lukemcfaul/cbb-rapm; luke.mcfaul@gmail.com)`.
  We never spoof a browser UA, and we don't solve anti-bot JS challenges.
- Every body cached under `data/raw/<source>/<key>`; re-runs are free.
  `_manifest.jsonl` per source logs key/url/status/time (API keys stripped).

---

## 1. ESPN public JSON APIs — `hoops.scrape.espn` — **WORKS, integrate now**

Hosts: `site.api.espn.com`, `sports.core.api.espn.com` (both return 403 for
robots.txt → no restrictions; these are the same public APIs the pipeline
already uses via `hoops.fetch`/`hoops.odds`). No key needed. League slugs:
`womens-college-basketball`, `mens-college-basketball` — full parity.

Validated live (both leagues):

| Function | Endpoint | Sample result |
|---|---|---|
| `teams(league)` | `/apis/site/v2/.../teams?groups=50&limit=500` | 363 WBB D1 teams, 1 request |
| `roster(league, team_id)` | `/apis/site/v2/.../teams/{id}/roster` | 13 WBB / 15 MBB athletes; height (inches + display), weight, position, **class (FR/SO/JR/SR)**, hometown + state, jersey |
| `rankings(league, season, week)` | `/apis/site/v2/.../rankings?seasons=&weeks=&seasontypes=2` | AP Top 25 + Coaches Poll with points & 1st-place votes; history verified (2024-25 wk 5 → UCLA #1 WBB). `seasontypes=2` is required for past weeks |
| `standings(league, season)` | `/apis/v2/.../standings?level=3` | 363 rows / 32 conferences, overall + conf W/L, one request |
| `injuries(league, team_id)` | core API `/teams/{id}/injuries` | **empty for college teams** (probed UConn MBB → 0 items). Not a usable availability feed; game-day availability is better inferred from recent box scores we already have |

Shapes: flat DataFrames, columns documented in each docstring.
Budget: teams/rankings/standings = 1 request each; full-league roster pull =
~360 requests ≈ 9 min at the rate limit, cached thereafter (re-pull weekly).

**Recommendation: integrate now.** Single most valuable dataset of this wave:
**rosters with height + class year + hometown for both leagues** — fills the
exact gaps in the prospect/newcomer model (the sportsdataverse `rosters`
parquet is marked optional/flaky in `hoops.fetch`; this is a reliable primary
source). Poll history is a cheap, fan-friendly add for team pages; standings
give conference records without deriving them from the schedule.

## 2. Bart Torvik — `hoops.scrape.torvik` — **BLOCKED (anti-bot gate)**

barttorvik.com has T-Rank JSON for men *and* a women's mirror (`/ncaaw/`),
which would have been a great ratings cross-check. Two separate obstacles:

- robots.txt: `Disallow: /*.json` (static dumps like `2026_team_results.json`),
  all db/time-machine/playerstat pages, `Crawl-Delay: 10`. The dynamic
  `trank.php?json=1` and `getadvstats.php?json=1` are robots-allowed.
- But as of 2026-12-10 the whole site sits behind a JavaScript
  browser-verification challenge (pure-JS SHA-256 proof-of-work setting a
  cookie); our client gets the challenge page on `/` and **405** on
  `trank.php?json=1`. He also explicitly blocks AI crawlers (ClaudeBot,
  GPTBot, …). This is a deliberate access control — **we do not circumvent it**
  (no headless browser, no challenge solver).

**Recommendation: skip for now; later = ask.** Torvik has historically been
friendly to credited analytics use — the honest path is emailing him for
permission or a feed. The module keeps the endpoint/column mapping so it works
the day access exists (column names past the first handful are unverified).

## 3. Her Hoop Stats — `hoops.scrape.herhoopstats` — **DISALLOWED, skip**

`herhoopstats.com/robots.txt`: `User-agent: * / Disallow: /`, with only named
search-engine crawlers allowlisted. It's also a subscription product; scraping
would bypass the paywall. **Skip.** The legitimate route is their commercial
stats API / data licensing (contact via the site). The module only exposes
`check()`, which re-verifies the robots status; `base.Client` would refuse
content fetches anyway. No content requests were made.

## 4. NCAA official stats — `hoops.scrape.ncaa` — **BLOCKED (edge 403)**

`stats.ncaa.org` (Akamai) returns 403 to our User-Agent for everything,
including robots.txt itself. The community workaround is spoofing a Chrome UA
plus cookie juggling; that's against our ground rules, so the module ships a
`probe()` (re-check access) and a `national_ranking()` parser that will work
if the edge ever serves us. Endpoint map (team pages, national stat
leaderboards, scoreboards) is in the module docstring; note NCAA team/player
IDs would need a crosswalk to ESPN IDs.

**Recommendation: skip.** Nothing here is critical: pbp/box/schedules already
come from ESPN, and polls/standings now do too. Re-probe occasionally
(`python3 -m hoops.scrape.ncaa probe`).

## 5. The Odds API — `hoops.scrape.theodds` — **READY (needs free key)**

`api.the-odds-api.com` v4, keyed JSON API. Sign up free at
https://the-odds-api.com (500 credits/month) and `export THEODDS_API_KEY=...`;
the module reads only the env var and **never fetches without it** (no key was
available this session, so the client is built but not live-validated; the
response schema is from the official docs).

- Sports: `basketball_ncaab` (men), `basketball_wncaab` (women).
- `odds(league)` → one row per (game, book, market, side): spread/total with
  price, per US book — vs. ESPN's single-partner line in `hoops.odds`.
- Cost: spreads+totals × 1 region = 2 credits per pull (~8/day free);
  `/sports` is free; remaining quota comes back in response headers.
  Cached per UTC day so same-day re-runs are free.

**Recommendation: integrate later** (wave 2, model-vs-market pages): consensus
and best-line beat a single book for closing-line-value analysis. Free tier is
enough for a daily snapshot of each league. Terms: free tier is fine for this
project's use; attribution appreciated; don't redistribute raw feeds wholesale.

---

## Summary table

| Source | Status | Women | Men | Verdict |
|---|---|---|---|---|
| ESPN JSON APIs | works, validated | yes | yes | **integrate now** — rosters (height/class/hometown) is the headline dataset; polls + standings cheap adds |
| Bart Torvik | blocked (JS anti-bot gate) | yes (if allowed) | yes (if allowed) | later — ask permission |
| Her Hoop Stats | robots disallows all scraping | — | — | skip (paid API is the route) |
| stats.ncaa.org | blocked (403 edge, non-browser UA) | — | — | skip; re-probe occasionally |
| The Odds API | client ready, awaiting key | yes | yes | later (wave 2 market pages), free key |

## CLI quick reference

```
cd src
python3 -m hoops.scrape.espn    --league wbb smoke     # teams+roster+polls+standings
python3 -m hoops.scrape.espn    --league wbb rosters   # full league (~360 req, ~9 min)
python3 -m hoops.scrape.torvik  --league mbb smoke     # reports the block
python3 -m hoops.scrape.herhoopstats check             # robots re-check
python3 -m hoops.scrape.ncaa    probe                  # access re-check
THEODDS_API_KEY=... python3 -m hoops.scrape.theodds --league mbb smoke
```
