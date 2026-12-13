"""As-of lineup RAPM for the bake-off: the honest walk-forward version of `b_rapm`.

The production RAPM (`src/mbbrapm/`, `hoops.prior`) fits one ridge per season over
every stint of that season and publishes the coefficients. `b_rapm` feeds those
coefficients to the harness, which makes its leaderboard row **retrospective**:
the ratings saw the games they are graded on. This module is the same estimator
with the clock put back - at every weekly window start `D` it refits on stints
from games strictly before `D`, anchored on a prior built from the previous
season's own fit (reliability-shrunk) plus a box-score prior for newcomers, and
calibrated from its own already-published-and-since-played predictions.

Two harness models sit on top of it (`models/rapm_blind.py`, `models/rapm_fore.py`),
identical except for where the minute allocation comes from:

* **`rapm_blind`** - `foresight.rotation_before(team, store.now)`, the trailing
  8-game minute shares. Unconditionally leak-free.
* **`rapm_fore`** - the same trailing shares with everyone who did not dress
  zeroed out and the 200 minutes re-allocated among the rest by
  `hoops.project.allocate_minutes`. `MODEL_FORESIGHT = True`; it reads the box
  score of the game it is predicting and is **not** out of sample.

Seasons 2024-2027 only, and that restriction is the data's, not a choice:
`/substitutions` (CBBD) starts at season 2024 and ESPN's play-by-play carries no
substitution events before 2025-02-12. There is no lineup information of any kind
for 2015-2023, so there is no RAPM to fit.

Where the stints come from
--------------------------
| season | source | spine games | note |
|---|---|---|---|
| 2024 | `cbbd/substitutions_2024.parquet`, intersected into 10-man segments here | 5,718 | CBBD ids mapped onto the ESPN spine; 86.7 % of seconds are five-man on both sides |
| 2025 | `cbbd/substitutions_2025.parquet`, same code path | 5,750 | a much cleaner feed - 98.0 % five-man both sides. Replaced the 1,574-game pbp reconstruction and moved the pooled MAE 0.35 |
| 2026 | `processed/stints_2026.parquet` (repo's own pbp reconstruction) | 5,727 | ESPN pbp has sub events from 2025-02-12 on, so 2026-27 can use it |
| 2027 | `processed/stints_2027.parquet` | 1,691 | season to date |

`build()` takes the CBBD route for any season with a `substitutions_<s>.parquet`
and the repo's pbp reconstruction otherwise, so dropping a new CBBD season in is
enough to switch it over. The **cleanliness screen is off by default** (`SCREEN`),
which is a measurement, not a default - see the constant's comment and
`docs/reports/player-stint.md` §4.

Leakage, stated precisely
-------------------------
1. The design matrix is built **once per season over the whole season** and the
   as-of fit is taken by zeroing the sample weight of every row whose game is
   dated on or after `D`. A zero-weight row contributes nothing to either
   `X'WX` or `X'Wy`, so the fit is identical to one built from the prefix alone.
2. The *column index* therefore contains players who have not appeared yet. A
   column with no positive-weight row gets `A[:, j] = lam * e_j` and `b[j] = 0`,
   so its coefficient is exactly 0 and its rating is exactly its prior. No
   information from the future can enter a prediction through it. `tests/
   test_exp_rapm.py::test_future_rows_cannot_change_an_as_of_fit` pins this.
3. The previous-season ratings used as the prior are a full-season fit of season
   `S-1`, which finishes in April before season `S` tips off in November. The
   engine asserts `max(prev season stint date) < store.now`.
4. The ridge penalty is cross-validated (game-grouped, 3-fold) on the **as-of
   rows only**, re-chosen each time the weighted-row count passes one of
   `CV_ROW_STEPS`. A November fit wants four times the penalty a March one does.
5. The projection is calibrated from predictions this model already published and
   which have since been played - never from a game before it is predicted. See
   `Calibrator`.

CLI
---
    cd src
    python3 -m hoops.exp.players_stint build            # stints_exp_2024 + per-season fits
    python3 -m hoops.exp.players_stint ratings          # ratings_stint.parquet (weekly as-of)
    python3 -m hoops.exp.harness run rapm_blind --seasons 2024-2027
    python3 -m hoops.exp.harness run rapm_fore  --seasons 2024-2027
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg

from .. import boxprior as BP
from .. import prior as HP
from .. import project as P
from . import foresight as F
from . import games as G
from .store import Store

SEASONS = (2024, 2025, 2026, 2027)

STINT_PATH = G.EXP / "stints_exp_{season}.parquet"
SEASON_FIT_PATH = G.EXP / "ratings_stint_season_{season}.parquet"
RATINGS_PATH = G.EXP / "ratings_stint.parquet"

# Ridge penalty grid, per-100-possession scale - mbbrapm.config.LAMBDA_GRID, trimmed
# to the four values that ever win so the as-of cross-validation stays cheap.
LAMBDA_GRID = (500.0, 1000.0, 2000.0, 4000.0)
CV_FOLDS = 3
LAMBDA_DEFAULT = 2000.0
# The penalty is re-cross-validated as the as-of design grows past each of these
# weighted-row counts. A one-week-old November fit wants a much heavier penalty
# than a March one, and all of this reads only rows before the clock.
CV_ROW_STEPS = (4_000, 16_000, 64_000, 256_000)

# Weight on the previous season's rating as the prior mean. Inherited from
# `hoops.prior.DECAY["mbb"]` (calibrated on the production 2026-27 backtest);
# NOT re-tuned here, so it is not fitted on anything this module is graded on.
DECAY = HP.DECAY["mbb"]
# ...but the production value assumes a *full* previous season behind every
# rating, and season 2025 only has 1,574 games of lineup data. Each previous-season
# rating is therefore pre-shrunk by its own reliability, minutes / (minutes + M0),
# before `DECAY` scales it: a 1,200-minute player keeps 1.5 x 0.75 = 1.13 of his
# rating, a 150-minute one keeps 1.5 x 0.27 = 0.41 of it.
PRIOR_RELIABILITY_MIN = 400.0
# How much of the box-score estimate is mixed into a *returning* player's prior.
# Production blends 0 - the box prior is for newcomers only - and 0 wins here too:
# 0.4 costs 0.06 of pooled margin MAE (10.05 -> 10.11) and halves the incremental
# regression. Blending this season's three box-score lines into last season's
# rating does not beat last season's rating. See the report's prior section.
BOX_BLEND = 0.0

# Apply the CBBD cleanliness screen (keep only segments the feed puts at exactly
# five players on both sides)? **No**, and that is a measurement, not a hunch.
# Season 2024: screening costs +0.116 [+0.070, +0.160] of margin MAE, because the
# 13.3 % of court-time it discards is conference-structured (SWAC 60.9 % kept,
# ACC 77.8 %, Big Sky 97.9 %) and RAPM is a connected regression. Season 2025's
# feed is far cleaner, so the screen discards only 2.0 % and the effect vanishes
# (+0.008 [-0.009, +0.024]). There is no season in which screening helps.
# May be a bool or a container of the seasons to screen; see `Engine.screen_for`.
SCREEN = False

MIN_PREV_MINUTES = 100.0    # below this, a previous-season rating is too thin to be a prior
MIN_FIT_ROWS = 2000         # below this many weighted rows the fit's own intercept/HCA is junk
MIN_TBOX_ROWS = 400         # below this, lean on the previous season's box for pace (as b_rapm does)
HCA100_BOUNDS = (1.0, 9.0)  # per-100 home-offense bump, clipped
FALLBACK_HCA_PTS = 3.5


# ======================================================================== 2024
# CBBD substitution intervals -> 10-man segments on the ESPN spine.

def cbbd_team_map(raw: Path = G.RAW) -> dict[str, int]:
    """CBBD `teamId` (as str) -> ESPN team id, from the published crosswalk."""
    cw = G.load_crosswalk(raw)
    cb = cw[cw["source"] == "cbbd"].dropna(subset=["espn_team_id"])
    return {str(k): int(v) for k, v in zip(cb["source_id"], cb["espn_team_id"])}


def cbbd_game_map(subs: pd.DataFrame, tmap: dict[str, int],
                  games: pd.DataFrame) -> pd.DataFrame:
    """CBBD `gameId` -> ESPN `game_id`, joined on (date +/- 1 day, unordered ESPN pair).

    `startDate` is UTC, so it is converted to Eastern before the date is taken -
    `docs/reports/cbbd.md` §"Validation against ESPN play-by-play" uses the same
    key and reports 5,721 of the 5,731 D1-vs-D1 games matching.
    """
    gg = subs.drop_duplicates("gameId")[["gameId", "startDate", "teamId", "opponentId"]].copy()
    gg["date"] = (pd.to_datetime(gg["startDate"], utc=True)
                    .dt.tz_convert("US/Eastern").dt.normalize().dt.tz_localize(None))
    gg["a"] = gg["teamId"].astype(str).map(tmap)
    gg["b"] = gg["opponentId"].astype(str).map(tmap)
    gg = gg.dropna(subset=["a", "b"])

    idx: dict[tuple[int, int], list[tuple[pd.Timestamp, int, int, int]]] = {}
    for r in games.itertuples(index=False):
        key = (min(int(r.home_id), int(r.away_id)), max(int(r.home_id), int(r.away_id)))
        idx.setdefault(key, []).append((r.date, int(r.game_id), int(r.home_id), int(r.away_id)))

    rows = []
    for r in gg.itertuples(index=False):
        key = (min(int(r.a), int(r.b)), max(int(r.a), int(r.b)))
        for d, gid, hid, aid in idx.get(key, ()):
            if abs((d - r.date).days) <= 1:
                rows.append({"cbbd_game": int(r.gameId), "game_id": gid, "date": d,
                             "home_id": hid, "away_id": aid})
                break
    return pd.DataFrame(rows)


def cbbd_athlete_map(subs: pd.DataFrame, tmap: dict[str, int], season: int,
                     raw: Path = G.RAW) -> pd.DataFrame:
    """CBBD `athleteId` -> ESPN `athlete_id` by (ESPN team, normalized name).

    `crosswalk.players.parquet` only carries the 68-row `cbbd_athlete` sample, so
    the map is rebuilt here with the same key the crosswalk uses
    (`hoops.crosswalk.normalize_player`). Exact name inside the team resolves
    98.5 % of CBBD (team, athlete) pairs and 98.3 % of court-seconds; a
    last-name fallback that picks the box-score player whose season minutes are
    closest to the CBBD court-time takes it to **99.8 % of seconds**. Whatever is
    left gets a synthetic negative id so the lineup stays five-man - those
    columns are fitted but never published.
    """
    from ..crosswalk import normalize_player

    pb = pd.read_parquet(raw / f"player_box_{season}.parquet",
                         columns=["athlete_id", "athlete_display_name", "team_id",
                                  "minutes", "did_not_play"])
    pb = pb.dropna(subset=["athlete_id", "team_id"])
    mins = (pb[~pb["did_not_play"].fillna(False)]
            .groupby([pb["team_id"].astype(int), pb["athlete_id"].astype(int)])["minutes"]
            .sum().to_dict())
    exact: dict[tuple[int, str], set[int]] = {}
    last: dict[tuple[int, str], set[int]] = {}
    for t, n, a in zip(pb["team_id"].astype(int), pb["athlete_display_name"],
                       pb["athlete_id"].astype(int)):
        nn = normalize_player(n)
        exact.setdefault((t, nn), set()).add(a)
        if nn:
            last.setdefault((t, nn.split()[-1]), set()).add(a)

    u = (subs.groupby(["teamId", "athleteId", "athlete"], as_index=False)["seconds_played"]
              .sum())
    u["espn_team_id"] = u["teamId"].astype(str).map(tmap)
    u = u.dropna(subset=["espn_team_id"])
    out_id, method = [], []
    synth = -1
    for r in u.itertuples(index=False):
        t, nn = int(r.espn_team_id), normalize_player(r.athlete)
        hit = exact.get((t, nn), set())
        if len(hit) == 1:
            out_id.append(next(iter(hit))); method.append("name"); continue
        alt = last.get((t, nn.split()[-1]), set()) if nn else set()
        if alt:
            want = r.seconds_played / 60.0
            out_id.append(min(alt, key=lambda a: abs(float(mins.get((t, a), 0.0)) - want)))
            method.append("lastname"); continue
        out_id.append(synth); method.append("synthetic"); synth -= 1
    u["athlete_id"] = out_id
    u["match"] = method
    return u[["teamId", "athleteId", "espn_team_id", "athlete", "athlete_id",
              "match", "seconds_played"]]


def _step_value(obs_t: np.ndarray, obs_v: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Running score as a monotone step function, evaluated at `at`.

    `obs_*` are (elapsed, cumulative points) readings taken at substitutions.
    Sorted and cumulative-maxed, so `value(t)` is the largest reading at or
    before `t` (0 before the first). Points in a segment telescope exactly to the
    final score, which is why the 2024 build reconciles on score even on the
    team-games whose *lineups* the feed gets wrong.
    """
    order = np.lexsort((obs_v, obs_t))
    t, v = obs_t[order], np.maximum.accumulate(obs_v[order])
    j = np.searchsorted(t, at, side="right") - 1
    return np.where(j >= 0, v[np.clip(j, 0, None)], 0.0)


def build_stints_cbbd(season: int, raw: Path = G.RAW,
                      games: pd.DataFrame | None = None,
                      verbose: bool = True) -> pd.DataFrame:
    """10-man segments for one season from the CBBD substitution intervals.

    Every substitution row is a complete on-court interval, so intersecting the
    two teams' intervals at the union of their endpoints gives exact constant-
    lineup segments. Three things are *not* in the feed and are supplied here:

    * **points** - from the `subIn_/subOut_teamPoints` readings via
      `_step_value`, so a segment's points are the score delta across it;
    * **possessions** - the feed has none, so each team's ESPN box-score
      possession count (`hoops.project.team_possessions`) is split across its
      segments in proportion to elapsed seconds. The O/D response is
      `100 * pts / poss` weighted by `poss`, so this is equivalent to weighting
      by seconds and scaling by the team's game pace;
    * **the cleanliness screen** - `n_home` / `n_away` carry how many players the
      feed puts on the floor in each segment, `clean_seg` is both-sides-five, and
      `clean_game` marks games whose every second is five-man on both sides.
      `docs/reports/cbbd.md` measures 93.1 % of court-time at exactly five and
      60.4 % of games clean on both sides, and warns that the defect rate is
      conference-structured (SWAC 41.5 % clean team-games, Big Sky 97.0 %).
    """
    season = int(season)
    games = G.load() if games is None else games
    g = games[games["season"] == season]
    subs = pd.read_parquet(raw / "cbbd" / f"substitutions_{season}.parquet")
    tmap = cbbd_team_map(raw)
    gmap = cbbd_game_map(subs, tmap, g)
    amap = cbbd_athlete_map(subs, tmap, season, raw)
    if verbose:
        sec = amap.groupby("match")["seconds_played"].sum()
        print(f"[stint] {season}: {len(gmap)}/{len(g)} spine games matched; athlete map "
              f"by seconds {(sec / sec.sum()).round(4).to_dict()}", flush=True)

    ath = {(int(t), int(a)): int(e) for t, a, e in
           zip(amap["teamId"], amap["athleteId"], amap["athlete_id"])}
    gi = gmap.set_index("cbbd_game")

    tb = pd.read_parquet(raw / f"team_box_{season}.parquet",
                         columns=["game_id", "team_id", "field_goals_attempted",
                                  "offensive_rebounds", "total_turnovers",
                                  "free_throws_attempted"])
    tb["poss"] = P.team_possessions(tb)
    poss_of = {(int(gid), int(tid)): float(p) for gid, tid, p in
               zip(tb["game_id"], tb["team_id"], tb["poss"])}

    subs = subs[subs["gameId"].isin(set(gi.index))].copy()
    subs["espn_team_id"] = subs["teamId"].astype(str).map(tmap).astype("int64")
    subs["ath"] = [ath.get((int(t), int(a)), 0) for t, a in
                   zip(subs["teamId"], subs["athleteId"])]
    subs = subs.sort_values("gameId", kind="mergesort")

    rows = []
    cols = ["gameId", "espn_team_id", "ath", "subIn_elapsed", "subOut_elapsed",
            "subIn_teamPoints", "subOut_teamPoints", "subIn_opponentPoints",
            "subOut_opponentPoints"]
    arr = subs[cols].to_numpy()
    bounds = np.r_[0, np.flatnonzero(np.diff(arr[:, 0].astype("int64")) != 0) + 1, len(arr)]
    t0 = time.time()
    for bi in range(len(bounds) - 1):
        blk = arr[bounds[bi]:bounds[bi + 1]]
        cg_ = int(blk[0, 0])
        meta = gi.loc[cg_]
        hid, aid, gid = int(meta.home_id), int(meta.away_id), int(meta.game_id)
        side = np.where(blk[:, 1].astype("int64") == hid, 0, 1)
        if side.min() != 0 or side.max() != 1:
            continue                                     # only one side in the feed
        st = blk[:, 3].astype(float)
        en = blk[:, 4].astype(float)
        end = float(en.max())
        if end <= 0:
            continue
        times = np.unique(np.r_[0.0, st, en, end])
        times = times[(times >= 0) & (times <= end)]
        m = len(times) - 1
        if m <= 0:
            continue

        # score step functions: the home team's own readings plus the away team's
        # "opponentPoints" readings, and vice versa
        h = side == 0
        hp_t = np.r_[st[h], en[h], st[~h], en[~h]]
        hp_v = np.r_[blk[h, 5].astype(float), blk[h, 6].astype(float),
                     blk[~h, 7].astype(float), blk[~h, 8].astype(float)]
        ap_t = np.r_[st[~h], en[~h], st[h], en[h]]
        ap_v = np.r_[blk[~h, 5].astype(float), blk[~h, 6].astype(float),
                     blk[h, 7].astype(float), blk[h, 8].astype(float)]
        hs = _step_value(hp_t, hp_v, times)
        as_ = _step_value(ap_t, ap_v, times)

        lo = np.searchsorted(times, st, side="left")
        hi = np.searchsorted(times, en, side="left")
        lineup: list[list[list[int]]] = [[[], []] for _ in range(m)]
        for k in range(len(blk)):
            a = int(blk[k, 2])
            s = side[k]
            for seg in range(lo[k], min(hi[k], m)):
                lineup[seg][s].append(a)

        secs = np.diff(times)
        hposs = poss_of.get((gid, hid), np.nan)
        aposs = poss_of.get((gid, aid), np.nan)
        if not np.isfinite(hposs) or not np.isfinite(aposs):
            continue
        share = secs / max(secs.sum(), 1e-9)
        n_h = np.array([len(lineup[s][0]) for s in range(m)])
        n_a = np.array([len(lineup[s][1]) for s in range(m)])
        clean_game = bool(np.all(n_h[secs > 0] == 5) and np.all(n_a[secs > 0] == 5))
        for s in range(m):
            if secs[s] <= 0 or not lineup[s][0] or not lineup[s][1]:
                continue
            rows.append((gid, meta.date, season, s, float(secs[s]), hid, aid,
                         lineup[s][0], lineup[s][1],
                         float(hs[s + 1] - hs[s]), float(as_[s + 1] - as_[s]),
                         float(hposs * share[s]), float(aposs * share[s]),
                         int(n_h[s]), int(n_a[s]),
                         bool(n_h[s] == 5 and n_a[s] == 5), clean_game))
        if verbose and bi % 1500 == 0:
            print(f"[stint] {season} {bi}/{len(bounds) - 1} games "
                  f"({time.time() - t0:.0f}s)", flush=True)

    out = pd.DataFrame(rows, columns=["game_id", "date", "season", "stint", "seconds",
                                      "home_team_id", "away_team_id", "home_lineup",
                                      "away_lineup", "home_pts", "away_pts",
                                      "home_poss", "away_poss", "n_home", "n_away",
                                      "clean_seg", "clean_game"])
    if verbose and len(out):
        w = out["seconds"]
        print(f"[stint] {season}: {len(out)} segments, {out['game_id'].nunique()} games; "
              f"five-man both sides {100 * w[out['clean_seg']].sum() / w.sum():.2f} % of "
              f"seconds; clean games {out.loc[out['clean_game'], 'game_id'].nunique()}",
              flush=True)
    return out


# =================================================================== 2025-2027

def load_processed_stints(season: int, games: pd.DataFrame) -> pd.DataFrame:
    """The repo's own pbp stint reconstruction, dated and restricted to the spine.

    `data/mbb/processed/stints_<season>.parquet` is the input the production
    full-season fit uses; it has no date column (a full-season fit does not need
    one), so the game date is joined on from the canonical game table and the
    rows are sorted by it. Production has already applied its lineup QA
    (`MINUTE_MAE_THRESHOLD = 1.5`, `MIN_SUBS_PER_GAME = 10`) so every segment is
    five-man on both sides: `clean_seg` and `clean_game` are True throughout.
    """
    src = G.ROOT / "data" / "mbb" / "processed" / f"stints_{season}.parquet"
    if not src.exists():
        return pd.DataFrame()
    s = pd.read_parquet(src, columns=["game_id", "stint", "seconds", "home_team_id",
                                      "away_team_id", "home_lineup", "away_lineup",
                                      "home_pts", "away_pts", "home_poss", "away_poss"])
    g = games[games["season"] == season][["game_id", "date"]]
    s = s.merge(g, on="game_id", how="inner")
    s["season"] = season
    s["home_lineup"] = s["home_lineup"].map(lambda x: [int(v) for v in x])
    s["away_lineup"] = s["away_lineup"].map(lambda x: [int(v) for v in x])
    s["n_home"] = 5
    s["n_away"] = 5
    s["clean_seg"] = True
    s["clean_game"] = True
    return s


# ==================================================================== loading

STINT_COLS = ["game_id", "date", "season", "stint", "seconds", "home_team_id",
              "away_team_id", "home_lineup", "away_lineup", "home_pts", "away_pts",
              "home_poss", "away_poss", "n_home", "n_away", "clean_seg", "clean_game"]


def build(seasons=SEASONS, raw: Path = G.RAW, games: pd.DataFrame | None = None,
          verbose: bool = True) -> dict[int, int]:
    """Write `stints_exp_<season>.parquet` for every season with lineup data."""
    games = G.load() if games is None else games
    out = {}
    for s in seasons:
        df = (build_stints_cbbd(s, raw, games, verbose)
              if (Path(raw) / "cbbd" / f"substitutions_{s}.parquet").exists()
              else load_processed_stints(s, games))
        if df.empty:
            if verbose:
                print(f"[stint] {s}: no lineup source", flush=True)
            continue
        df = df[STINT_COLS].sort_values(["date", "game_id", "stint"], ignore_index=True)
        p = Path(str(STINT_PATH).format(season=s))
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p, index=False)
        out[s] = len(df)
        if verbose:
            print(f"[stint] {s}: wrote {p.name} ({len(df)} segments, "
                  f"{df['game_id'].nunique()} games, "
                  f"{df['date'].min().date()}..{df['date'].max().date()})", flush=True)
    return out


def load_stints(season: int, screen: bool = True) -> pd.DataFrame:
    """Segments for one season, date-sorted. `screen=False` keeps the broken ones.

    The screen only bites on 2024 (the CBBD feed): with it on, only segments the
    feed puts at five players on both sides survive. With it off, a segment the
    feed reports with four or six players is regressed as-is - which is what
    §"Lineup-quality sensitivity" of `docs/reports/player-stint.md` measures.
    """
    p = Path(str(STINT_PATH).format(season=season))
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not built - run `cd src && python3 -m hoops.exp.players_stint build`")
    s = pd.read_parquet(p)
    if screen:
        s = s[s["clean_seg"].to_numpy(dtype=bool)]
    return s.sort_values(["date", "game_id", "stint"], ignore_index=True)


# ===================================================================== design

class Design:
    """The O/D design matrix for one season, built once and sliced by date.

    Two rows per segment, one for each side's offence, exactly as
    `mbbrapm.rapm.build_od_system`:

        100 * pts / poss  ~  intercept + sum(O over the five on offence)
                                       + sum(D over the five on defence)
                                       + [offence is at home] * hca

    columns `[O block | D block | hca | intercept]`, weight `poss`. Vectorised
    (the production builder is a Python loop over stints, which is fine once a
    season but not once a week).
    """

    def __init__(self, stints: pd.DataFrame, d1_ids: set[int],
                 athlete_team: dict[int, int] | None = None):
        hl = [np.asarray(x, dtype="int64") for x in stints["home_lineup"]]
        al = [np.asarray(x, dtype="int64") for x in stints["away_lineup"]]
        ch = np.array([len(x) for x in hl], dtype="int64")
        ca = np.array([len(x) for x in al], dtype="int64")
        fh = np.concatenate(hl) if len(hl) else np.empty(0, dtype="int64")
        fa = np.concatenate(al) if len(al) else np.empty(0, dtype="int64")

        athlete_team = athlete_team or {}
        seen = np.unique(np.r_[fh, fa])
        self.players = [int(a) for a in seen
                        if a > 0 and (not athlete_team
                                      or athlete_team.get(int(a), -1) in d1_ids)]
        n = len(self.players)
        self.non_d1_col = n                       # everyone else shares one column
        self.n_players = n + 1
        self.col_of = {a: i for i, a in enumerate(self.players)}
        # seen is sorted, so searchsorted gives each athlete's slot in O(log n)
        slot = np.full(len(seen), n, dtype="int64")
        if n:
            slot[np.searchsorted(seen, np.asarray(self.players))] = np.arange(n)
        self.hca_col = 2 * self.n_players
        self.int_col = self.hca_col + 1
        self.n_cols = self.int_col + 1

        kh = slot[np.searchsorted(seen, fh)]
        ka = slot[np.searchsorted(seen, fa)]
        ns = len(stints)
        rh = np.arange(ns) * 2          # home-offence rows
        ra = rh + 1                     # away-offence rows
        rows = np.concatenate([
            np.repeat(rh, ch), np.repeat(rh, ca), rh, rh,     # O, D, hca, intercept
            np.repeat(ra, ca), np.repeat(ra, ch), ra,         # O, D, intercept
        ])
        cols = np.concatenate([
            kh, self.n_players + ka,
            np.full(ns, self.hca_col), np.full(ns, self.int_col),
            ka, self.n_players + kh, np.full(ns, self.int_col),
        ])
        self.X = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)),
                                   shape=(2 * ns, self.n_cols))
        self.Xt = self.X.T.tocsr()

        hp = stints["home_poss"].to_numpy(float); ap = stints["away_poss"].to_numpy(float)
        hpts = stints["home_pts"].to_numpy(float); apts = stints["away_pts"].to_numpy(float)
        self.w = np.empty(2 * ns); self.w[0::2] = np.maximum(hp, 0.0)
        self.w[1::2] = np.maximum(ap, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            yh = 100.0 * hpts / np.where(hp > 0, hp, np.nan)
            ya = 100.0 * apts / np.where(ap > 0, ap, np.nan)
        self.y = np.empty(2 * ns)
        self.y[0::2] = np.nan_to_num(yh); self.y[1::2] = np.nan_to_num(ya)
        self.w[~np.isfinite(self.y)] = 0.0
        self.y = np.nan_to_num(self.y)

        self.stint_date = stints["date"].to_numpy()
        self.row_date = np.repeat(self.stint_date, 2)
        self.game = np.repeat(stints["game_id"].to_numpy(dtype="int64"), 2)
        # minutes bookkeeping: flat (stint -> player column) pairs, both sides
        self.min_stint = np.concatenate([np.repeat(np.arange(ns), ch),
                                         np.repeat(np.arange(ns), ca)])
        self.min_col = np.concatenate([kh, ka])
        self.stint_seconds = stints["seconds"].to_numpy(float)

        self.lam_vec_base = np.ones(self.n_cols)
        self.lam_vec_base[self.int_col] = 0.0      # the intercept is not penalised

    # -------------------------------------------------------------- the solve

    def weights_before(self, date) -> np.ndarray:
        """`self.w` with every row dated on or after `date` zeroed."""
        k = int(np.searchsorted(self.row_date, np.datetime64(pd.Timestamp(date)),
                                side="left"))
        w = self.w.copy()
        w[k:] = 0.0
        return w

    def minutes_before(self, date) -> np.ndarray:
        """Court seconds per design column, counting segments before `date`."""
        k = int(np.searchsorted(self.stint_date, np.datetime64(pd.Timestamp(date)),
                                side="left"))
        m = self.min_stint < k
        return np.bincount(self.min_col[m], weights=self.stint_seconds[self.min_stint[m]],
                           minlength=self.n_cols)

    def solve(self, w: np.ndarray, lam: float, prior: np.ndarray | None = None,
              x0: np.ndarray | None = None, rtol: float = 1e-6,
              maxiter: int = 400) -> np.ndarray:
        """Weighted ridge on the prior residual, by conjugate gradient.

        Matrix-free: the normal-equation operator is `X'(w * (X v)) + lam * v`, so
        nothing the size of `X'X` is ever formed and the previous window's
        solution can be handed in as `x0` (a warm start - the design only ever
        grows by one week of games).
        """
        lam_vec = lam * self.lam_vec_base
        b = prior if prior is not None else np.zeros(self.n_cols)
        resid = self.y - (self.X @ b)
        rhs = self.Xt @ (w * resid)

        def mv(v):
            return self.Xt @ (w * (self.X @ v)) + lam_vec * v

        A = LinearOperator((self.n_cols, self.n_cols), matvec=mv, dtype=float)
        try:
            sol, _ = cg(A, rhs, x0=x0, rtol=rtol, maxiter=maxiter)
        except TypeError:                                  # scipy < 1.12
            sol, _ = cg(A, rhs, x0=x0, tol=rtol, maxiter=maxiter)
        return sol + b

    def coefs(self, sol: np.ndarray, w: np.ndarray | None = None) -> dict:
        """Unpack a solution into the `mbbrapm.rapm` coefficient dict."""
        n = self.n_players
        return {"orapm": sol[:n].copy(),
                "drapm": -sol[n:2 * n].copy(),         # D is points allowed: negate
                "rapm_margin": sol[:n] - sol[n:2 * n],
                "hca_od": float(sol[self.hca_col]),
                "intercept_od": float(sol[self.int_col]),
                "n_rows": int((w > 0).sum()) if w is not None else int((self.w > 0).sum())}

    def cv_lambda(self, w: np.ndarray, prior: np.ndarray | None = None,
                  grid=LAMBDA_GRID, folds: int = CV_FOLDS) -> float:
        """Game-grouped K-fold on the weighted rows - `mbbrapm.rapm.cv_lambda`'s
        criterion (weighted MSE), on the as-of subset only."""
        live = np.flatnonzero(w > 0)
        if len(live) < MIN_FIT_ROWS:
            return LAMBDA_DEFAULT
        gid = self.game[live]
        fold = pd.factorize(gid)[0] % folds
        b = prior if prior is not None else np.zeros(self.n_cols)
        resid = self.y - (self.X @ b)
        score = {}
        for lam in grid:
            tot = 0.0
            for f in range(folds):
                wtr = np.zeros_like(w); wte = np.zeros_like(w)
                wtr[live[fold != f]] = w[live[fold != f]]
                wte[live[fold == f]] = w[live[fold == f]]
                sol = self.solve(wtr, lam, prior, rtol=1e-5, maxiter=200)
                r = resid - (self.X @ (sol - b))
                tot += float(np.sum(wte * r * r) / max(wte.sum(), 1e-9))
            score[lam] = tot
        return float(min(score, key=score.get))


# ===================================================================== engine

class Engine:
    """As-of RAPM for one walk-forward run: per-season designs, priors, weekly fits.

    `ratings(store)` is the only method a model calls. It returns

        {"o": {athlete_id: ORAPM}, "d": {...}, "level": pts/100, "hca": per-100,
         "minutes": {athlete_id: stint minutes so far}, "n_rows": ...}

    for the current `store.now`, refitting at most once per (season, clock) and
    warm-starting from the previous window.
    """

    def __init__(self, screen=SCREEN, decay: float = DECAY, raw: Path = G.RAW,
                 box_blend: float = BOX_BLEND):
        self.screen = screen
        self.decay = decay
        self.box_blend = float(box_blend)
        self.raw = Path(raw)
        self._design: dict[int, Design] = {}
        self._d1: dict[int, set[int]] = {}
        self._prev: dict[int, pd.DataFrame] = {}
        self._boxmodel: dict[int, BP.BoxModel | None] = {}
        self._lam: dict[int, float] = {}
        self._lam_meta: dict[tuple, object] = {}
        self._warm: dict[int, np.ndarray] = {}
        self._fit_key = None
        self._fit = None
        self._athlete_team: dict[int, dict[int, int]] = {}

    # ------------------------------------------------------------- ingredients

    def d1_ids(self, season: int) -> set[int]:
        if season not in self._d1:
            p = self.raw / f"teams_{season}.parquet"
            self._d1[season] = (set(pd.read_parquet(p, columns=["team_id"])["team_id"]
                                    .dropna().astype(int)) if p.exists() else set())
        return self._d1[season]

    def athlete_team(self, season: int) -> dict[int, int]:
        """athlete -> the team he logged the most minutes for, that season.

        A roster fact, not an outcome; used only to decide which design columns are
        D1 players and which collapse into the shared non-D1 column.
        """
        if season not in self._athlete_team:
            pb = pd.read_parquet(self.raw / f"player_box_{season}.parquet",
                                 columns=["athlete_id", "team_id", "minutes",
                                          "did_not_play"])
            pb = pb[~pb["did_not_play"].fillna(False)].dropna(subset=["athlete_id",
                                                                     "team_id"])
            pb = pb.assign(athlete_id=pb["athlete_id"].astype("int64"),
                           team_id=pb["team_id"].astype("int64"),
                           minutes=pb["minutes"].fillna(0.0))
            g = (pb.groupby(["athlete_id", "team_id"], as_index=False)["minutes"].sum()
                   .sort_values("minutes")
                   .drop_duplicates("athlete_id", keep="last"))
            self._athlete_team[season] = dict(zip(g["athlete_id"], g["team_id"]))
        return self._athlete_team[season]

    def screen_for(self, season: int) -> bool:
        """Whether to apply the CBBD cleanliness screen to `season`.

        `screen` may be a bool (all seasons alike) or a container of the seasons to
        screen - the 2024 and 2025 feeds are different enough in quality that the
        question has to be asked once per season (§4).
        """
        if isinstance(self.screen, bool):
            return self.screen
        return int(season) in set(self.screen)

    def design(self, season: int) -> Design:
        if season not in self._design:
            st = load_stints(season, self.screen_for(season))
            self._design[season] = Design(st, self.d1_ids(season),
                                          self.athlete_team(season))
        return self._design[season]

    def prev_ratings(self, season: int) -> pd.DataFrame:
        """Season `season - 1`'s **full-season** fit of this same engine, cached.

        Legal as a prior for `season`: season `S-1` finishes in April, season `S`
        tips off in November. The caller asserts the dates.

        Each rating is pre-shrunk by `minutes / (minutes + PRIOR_RELIABILITY_MIN)`
        so that `hoops.prior.prior_vectors`'s flat `DECAY` does not amplify a thin
        estimate - which matters because season 2025's lineup data is 27 % of a
        season, so a 2025 rating is far less reliable than a 2024 or 2026 one.
        """
        s = int(season) - 1
        if s in self._prev:
            return self._prev[s]
        p = Path(str(SEASON_FIT_PATH).format(season=s))
        if p.exists():
            df = pd.read_parquet(p)
        elif not Path(str(STINT_PATH).format(season=s)).exists():
            df = pd.DataFrame(columns=["athlete_id", "orapm", "drapm", "rapm_margin",
                                       "minutes"])
        else:
            df = self.season_fit(s)
        if len(df):
            df = df.copy()
            rel = df["minutes"] / (df["minutes"] + PRIOR_RELIABILITY_MIN)
            for c in ("orapm", "drapm"):
                df[c] = df[c] * rel
            df["rapm_margin"] = df["orapm"] + df["drapm"]
        self._prev[s] = df
        return df

    def season_fit(self, season: int, verbose: bool = True) -> pd.DataFrame:
        """Full-season fit of `season`, written to `ratings_stint_season_<S>.parquet`.

        Only ever consumed as the *next* season's prior, never to predict the
        season it was fitted on.
        """
        d = self.design(season)
        prev = self.prev_ratings(season)
        box = self.box_prior(season, None)
        pv = HP.prior_vectors(d.col_of, d.non_d1_col, prev, self.decay, box,
                              self.box_blend)
        prior = np.concatenate([pv["orapm"], -pv["drapm"], [0.0, 0.0]])
        lam = d.cv_lambda(d.w, prior)
        sol = d.solve(d.w, lam, prior)
        c = d.coefs(sol, d.w)
        mins = d.minutes_before(pd.Timestamp("2100-01-01")) / 60.0
        out = pd.DataFrame({
            "athlete_id": d.players,
            "orapm": [c["orapm"][d.col_of[a]] for a in d.players],
            "drapm": [c["drapm"][d.col_of[a]] for a in d.players],
            "minutes": [mins[d.col_of[a]] for a in d.players]})
        out["rapm_margin"] = out["orapm"] + out["drapm"]
        out["season"] = season
        out = out[out["minutes"] >= MIN_PREV_MINUTES].reset_index(drop=True)
        p = Path(str(SEASON_FIT_PATH).format(season=season))
        p.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(p, index=False)
        if verbose:
            print(f"[stint] season fit {season}: {len(out)} rated players "
                  f"(>= {MIN_PREV_MINUTES:.0f} min), lam={lam:g}, "
                  f"hca={c['hca_od']:.2f}/100, level={c['intercept_od']:.1f}", flush=True)
        return out

    def box_prior(self, season: int, before) -> dict[int, tuple[float, float]]:
        """`{athlete_id: (orapm, drapm)}` from the box-score -> RAPM mapping.

        `hoops.boxprior`'s model: fit per-40 box line -> RAPM on season `S-1`
        (whose ratings this engine produced), apply to season `S`'s box line as of
        `before`. Shrinks to the league line with 120 pseudo-minutes, so a
        three-game newcomer does not get an extreme prior.

        Every player is returned, not just the newcomers production restricts it
        to: `BOX_BLEND` mixes this estimate into the prior of returning players as
        well, which is the only player-level answer to the November problem - in
        week 2 a returning starter has three box-score lines and no usable stint
        sample at all.
        """
        prev = self.prev_ratings(season)
        if prev.empty:
            return {}
        if season not in self._boxmodel:
            prev_pbox = pd.read_parquet(self.raw / f"player_box_{season - 1}.parquet")
            try:
                self._boxmodel[season] = BP.BoxModel().fit(BP.box_lines(prev_pbox), prev)
            except Exception:                              # too few rated players
                self._boxmodel[season] = None
        model = self._boxmodel[season]
        if model is None:
            return {}
        key = ("box", season, None if before is None else pd.Timestamp(before))
        if key in self._lam_meta:
            return self._lam_meta[key]
        cur = pd.read_parquet(self.raw / f"player_box_{season}.parquet")
        lines = BP.box_lines(cur, None if before is None
                             else str(pd.Timestamp(before).date()))
        if lines.empty:
            return {}
        pred = model.predict(lines)
        out = {int(a): (float(r.orapm), float(r.drapm)) for a, r in pred.iterrows()}
        self._lam_meta[key] = out
        return out

    def _prev_last_date(self, season: int):
        """Last stint date of `season`, cached - the guard that the prior is in the past."""
        key = ("last", season)
        if key not in self._lam_meta:
            p = Path(str(STINT_PATH).format(season=season))
            self._lam_meta[key] = (pd.Timestamp(pd.read_parquet(p, columns=["date"])
                                                ["date"].max()) if p.exists() else None)
        return self._lam_meta[key]

    def lam(self, season: int, d: "Design", w: np.ndarray, prior: np.ndarray) -> float:
        """Ridge penalty, re-cross-validated as the as-of design grows.

        Game-grouped 3-fold on the rows available at the clock, redone each time
        the weighted-row count passes one of `CV_ROW_STEPS` and held in between.
        Only as-of rows are ever scored, so this is leak-free - and it has to be
        adaptive: the penalty that is right for 4,000 November rows is four times
        too light for 300,000 March ones.
        """
        n = int((w > 0).sum())
        step = sum(1 for t in CV_ROW_STEPS if n >= t)
        key = (season, step)
        if key not in self._lam:
            self._lam[key] = (d.cv_lambda(w, prior) if n >= MIN_FIT_ROWS
                              else LAMBDA_DEFAULT)
        return self._lam[key]

    # ---------------------------------------------------------------- the fit

    def ratings(self, store: Store, verbose: bool = False) -> dict:
        key = (int(store.season), pd.Timestamp(store.now))
        if self._fit_key == key:
            return self._fit
        season, now = int(store.season), pd.Timestamp(store.now)
        d = self.design(season)
        prev = self.prev_ratings(season)
        if len(prev):
            mx = self._prev_last_date(season - 1)
            if mx is not None and mx >= now:
                raise ValueError(f"season {season - 1} stints run to {mx.date()} but the "
                                 f"clock is {now.date()}: the prior would leak")
        box = self.box_prior(season, now)
        pv = HP.prior_vectors(d.col_of, d.non_d1_col, prev, self.decay, box,
                              self.box_blend)
        prior = np.concatenate([pv["orapm"], -pv["drapm"], [0.0, 0.0]])

        w = d.weights_before(now)
        n_rows = int((w > 0).sum())
        lam = self.lam(season, d, w, prior)
        sol = d.solve(w, lam, prior, x0=self._warm.get(season))
        self._warm[season] = sol - prior
        c = d.coefs(sol, w)
        mins = d.minutes_before(now) / 60.0

        o = {a: float(c["orapm"][i]) for a, i in d.col_of.items()}
        de = {a: float(c["drapm"][i]) for a, i in d.col_of.items()}
        minutes = {a: float(mins[i]) for a, i in d.col_of.items()}
        # Players with no design column at all get exactly their prior, which is what
        # the ridge would hand them if they had one. This is not a nicety: season
        # 2025's lineup feed covers only 1,574 games, so most of its rotation players
        # never appear in a stint and would otherwise be read as league-average.
        for a, (bo, bd) in box.items():
            if a not in o:
                o[a], de[a] = bo, bd
        if len(prev):
            bl = self.box_blend
            for a, po, pd_ in zip(prev["athlete_id"].astype("int64"),
                                  prev["orapm"].to_numpy(float),
                                  prev["drapm"].to_numpy(float)):
                a = int(a)
                if a in d.col_of:
                    continue
                po, pd_ = self.decay * po, self.decay * pd_
                if bl and a in box:
                    po = (1 - bl) * po + bl * box[a][0]
                    pd_ = (1 - bl) * pd_ + bl * box[a][1]
                o[a], de[a] = po, pd_
        fit = {"o": o, "d": de, "minutes": minutes, "n_rows": n_rows,
               "hca_od": c["hca_od"], "intercept_od": c["intercept_od"],
               "lam": lam, "season": season, "as_of": now}
        self._fit_key, self._fit = key, fit
        if verbose:
            print(f"[stint] {season} {now.date()}: {n_rows} rows, "
                  f"hca={c['hca_od']:.2f} level={c['intercept_od']:.1f}", flush=True)
        return fit


# ================================================================ calibration

CAL_PSEUDO = 300.0      # games of "already calibrated" mixed into every estimate


class Calibrator:
    """Walk-forward calibration of the raw projection, from its own past misses.

    A RAPM projection is systematically **under-dispersed**: ridge shrinks every
    player toward his prior, so the gap between a good team and a bad one comes
    out smaller than it really is, and the effect is worst in November when the
    shrinkage is heaviest. The fix has to be as-of, so it is taken from the
    model's own record: every window's *raw* (pre-calibration) margin is stored,
    and at the next window the games that have since finished give a genuine
    out-of-sample regression

        actual margin ~ a0 + a_neutral * [neutral] + k * raw margin
        actual total  ~ raw total + b

    Only predictions this model already published are used, so nothing is fitted
    on a game before it is predicted, and the slope cannot feed back on itself
    because the stored margin is always the uncalibrated one. Each coefficient is
    shrunk toward "no correction" with `CAL_PSEUDO` pseudo-games, so week 1 of a
    season starts from the previous season's calibration and moves off it slowly.

    The correction is kept **per maturity bucket** (how many weighted rows the fit
    behind the prediction had, bucketed by `CV_ROW_STEPS`), because a November fit
    is under-dispersed several times harder than a March one and one pooled slope
    would average the two into being wrong for both. Buckets accumulate across
    seasons, so November 2026 is corrected using what November 2024 and 2025 taught.
    """

    def __init__(self, pseudo: float = CAL_PSEUDO):
        self.pseudo = float(pseudo)
        self.hist: dict[int, tuple[float, float, bool, int]] = {}
        self.done: set[int] = set()
        self.rows: dict[int, list[tuple[float, float, float, float, float]]] = {}
        self.par: dict[int, tuple[float, float, float, float]] = {}

    def remember(self, game_id: int, margin: float, total: float, neutral: bool,
                 bucket: int = 0) -> None:
        self.hist[int(game_id)] = (float(margin), float(total), bool(neutral),
                                   int(bucket))

    def observe(self, finished: pd.DataFrame) -> None:
        """Harvest every remembered game that has since been played."""
        if finished.empty or not self.hist:
            return
        touched = set()
        for gid, hs, as_, in zip(finished["game_id"].to_numpy(dtype="int64"),
                                 finished["home_score"].to_numpy(float),
                                 finished["away_score"].to_numpy(float)):
            g = int(gid)
            if g in self.done or g not in self.hist:
                continue
            m, t, neu, bucket = self.hist.pop(g)
            self.done.add(g)
            self.rows.setdefault(bucket, []).append((m, t, float(neu), hs - as_,
                                                     hs + as_))
            touched.add(bucket)
        for bucket in touched:
            self._fit(bucket)

    def _fit(self, bucket: int) -> None:
        rows = self.rows.get(bucket, [])
        n = len(rows)
        if n < 30:
            return
        a = np.asarray(rows, float)
        X = np.column_stack([np.ones(n), a[:, 2], a[:, 0]])
        coef, *_ = np.linalg.lstsq(X, a[:, 3], rcond=None)
        s = n / (n + self.pseudo)
        self.par[bucket] = (float(np.clip(1.0 + (coef[2] - 1.0) * s, 0.5, 2.5)),
                            float(coef[0] * s), float(coef[1] * s),
                            float(np.mean(a[:, 4] - a[:, 1]) * s))

    def apply(self, margin: float, total: float, neutral: bool,
              bucket: int = 0) -> tuple[float, float]:
        k, a0, an, b = self.par.get(bucket, (1.0, 0.0, 0.0, 0.0))
        return a0 + (an if neutral else 0.0) + k * margin, total + b


# ====================================================================== model

class StintModel:
    """The harness model. `foresight=False` is `rapm_blind`, `True` is `rapm_fore`.

    Scoring is `hoops.project`'s arithmetic - the site's own - fed with this
    module's as-of ratings instead of the published full-season ones:

        team offence  O = sum ORAPM_i * min_i / 40          (hoops.project.team_strength)
        home pts/100  = level + hca/2 + (O_home - O) - (D_away - D)
        possessions   = pace_home * pace_away / league_pace

    `hca` is the home-offence coefficient of the same as-of fit, so the home edge is
    estimated from the stints available at the window start and narrows through the
    season on its own. `level` and the pace table are rebuilt from box scores
    strictly before the window start, leaning on the previous season while the
    current one is thin, exactly as `b_rapm` does. `O` / `D` are the window's mean
    team ratings (see `predict`), and the whole projection then passes through
    `Calibrator`, which corrects the ridge's under-dispersion from the model's own
    published-and-since-played predictions.
    """

    def __init__(self, foresight: bool = False, screen=SCREEN,
                 engine: Engine | None = None, decay: float = DECAY,
                 calibrate: bool = True, box_blend: float = BOX_BLEND):
        self.foresight = bool(foresight)
        self.engine = engine or Engine(screen=screen, decay=decay,
                                       box_blend=box_blend)
        self.fs = F.default()
        self.cal = Calibrator(CAL_PSEUDO if calibrate else float("inf"))
        self._pace_key = None
        self._pace: tuple[dict, float, float] | None = None
        self._rosters: dict[int, dict[int, set[int]]] = {}
        self._prev_mpg: dict[int, dict[int, dict[int, float]]] = {}

    # ------------------------------------------------------------- the minutes

    def roster(self, season: int) -> dict[int, set[int]]:
        """`{team_id: {athlete_id}}` from `rosters_<season>` (2025-2027 only).

        Published before the season, so filtering a previous-season minute
        projection through it is pregame information, not a leak.
        """
        if season not in self._rosters:
            p = self.engine.raw / f"rosters_{season}.parquet"
            out: dict[int, set[int]] = {}
            if p.exists():
                r = pd.read_parquet(p, columns=["team_id", "athlete_id"]).dropna()
                for t, a in zip(r["team_id"].astype(int), r["athlete_id"].astype(int)):
                    out.setdefault(t, set()).add(a)
            self._rosters[season] = out
        return self._rosters[season]

    def prev_mpg(self, season: int, team_id: int) -> dict[int, float]:
        """Last season's minutes per game for players who were on this team then."""
        if season not in self._prev_mpg:
            self._prev_mpg[season] = {}
        cache = self._prev_mpg[season]
        if team_id in cache:
            return cache[team_id]
        log = self.fs.team_log(int(team_id), season - 1)
        if log.empty:
            cache[team_id] = {}
            return cache[team_id]
        played = log[log["played"].to_numpy(dtype=bool)]
        n = max(played["game_id"].nunique(), 1)
        mpg = (played.groupby("athlete_id")["minutes"].sum() / n).to_dict()
        ros = self.roster(season).get(int(team_id))
        if ros:
            mpg = {a: m for a, m in mpg.items() if int(a) in ros}
        cache[team_id] = {int(a): float(m) for a, m in mpg.items() if m > 0}
        return cache[team_id]

    def minutes(self, store: Store, team_id: int, game_id: int) -> dict[int, float]:
        """Projected minutes for one team-game, summing to 200.

        Blind: the trailing 8-game minute shares (`rotation_before`), scaled to
        200 by `allocate_minutes` (water-filling at the 40-minute cap). Before the
        team's first game of the season the trailing window is empty, so the
        fallback is last season's minutes per game for players the published
        roster says are still here.

        Foresight: the same trailing shares with everyone who did not dress passed
        to `allocate_minutes` as `out`, so their minutes are redistributed among
        the players who did - the re-weighting pattern of
        `docs/reports/foresight-infra.md` §5.

        Players who dressed but were **not** in the trailing rotation are
        deliberately *not* added. Measured both ways it is a wash (0.04 of pooled
        MAE one way, 0.01 on the affected games the other); the reason for the
        choice is conceptual. How many players appear is itself an outcome - a team
        winning by 35 empties its bench - so topping the rotation up with everyone
        who logged a minute would let the final margin leak in through squad depth.
        """
        season = int(store.season)
        r = self.fs.rotation_arrays_before(int(team_id), store.now, season=season)
        if len(r["athlete_id"]):
            mpg = {int(a): float(s) * P.TEAM_MINUTES for a, s in
                   zip(r["athlete_id"], r["min_share"]) if s > 0}
        else:
            mpg = dict(self.prev_mpg(season, team_id))
        if not mpg:
            return {}
        out: set[int] = set()
        if self.foresight:
            try:
                dressed = self.fs.dressed(int(game_id)).get(int(team_id))
            except KeyError:
                dressed = None      # the 80 spine games with no player box at all
            if dressed:
                out = {a for a in mpg if a not in dressed}
                if len(out) == len(mpg):
                    out = set()                    # nobody recognised: stay blind
        return P.allocate_minutes(mpg, out=out)

    # -------------------------------------------------------- pace and level

    def pace(self, store: Store) -> tuple[dict[int, float], float, float]:
        """`({team: pace}, league pace, league points per 100)`, as of the clock.

        `hoops.project.pace_table` on box rows strictly before the window start,
        falling back to the previous season while the current one is thinner than
        `MIN_TBOX_ROWS` - the same rule `b_rapm` uses. The league scoring level
        comes from the same rows rather than from the ridge fit's intercept,
        because the intercept is only meaningful once there are stints and the
        projection has to work in week 1 as well.
        """
        key = (int(store.season), pd.Timestamp(store.now))
        if self._pace_key == key:
            return self._pace
        season = int(store.season)
        cols = ["game_id", "game_date", "team_id", "team_score",
                "field_goals_attempted", "offensive_rebounds", "total_turnovers",
                "free_throws_attempted"]
        tb = store.team_box_before(store.now, seasons=[season], columns=cols)
        d1 = self.engine.d1_ids(season)
        if len(tb) < MIN_TBOX_ROWS:
            prev = store.team_box_before(store.now, seasons=[season - 1], columns=cols)
            tb = pd.concat([prev, tb], ignore_index=True)
            d1 = d1 | self.engine.d1_ids(season - 1)
        if len(tb) < 50:
            self._pace_key, self._pace = key, ({}, 68.0, 103.0)
            return self._pace
        pace, lg_pace = P.pace_table(tb, d1)
        sub = tb[tb["team_id"].isin(d1)]
        poss = P.team_possessions(sub)
        level = float(100.0 * sub["team_score"].astype(float).sum() / max(poss.sum(), 1.0))
        self._pace_key = key
        self._pace = (pace, lg_pace, level)
        return self._pace

    # ------------------------------------------------------------- prediction

    def predict(self, store: Store, games: pd.DataFrame) -> pd.DataFrame:
        """Project every game of the window, then calibrate on the model's own past.

        The arithmetic is `hoops.project`'s, with one change: the two teams'
        offence and defence ratings are **centred on the window's own mean** before
        they are added to the league scoring level. Summing `ORAPM_i * min_i / 40`
        over a rotation does not average to zero across teams - minutes go to the
        better players - so an uncentred sum biases every total upward. Centring is
        a pure re-parameterisation of the *margin* (the same constant leaves both
        sides) and removes a 2-5 point total bias.
        """
        self.cal.observe(self._finished(store))
        fit = self.engine.ratings(store)
        pace, lg_pace, lvl = self.pace(store)
        if not pace or not np.isfinite(lg_pace) or lg_pace <= 0:
            return None
        o, d = fit["o"], fit["d"]
        hca = (float(np.clip(fit["hca_od"], *HCA100_BOUNDS))
               if fit["n_rows"] >= MIN_FIT_ROWS and np.isfinite(fit["hca_od"])
               else FALLBACK_HCA_PTS * 100.0 / lg_pace)

        rows = []
        for r in games.itertuples(index=False):
            h, a = int(r.home_id), int(r.away_id)
            if h not in pace or a not in pace:
                continue
            hm = self.minutes(store, h, int(r.game_id))
            am = self.minutes(store, a, int(r.game_id))
            if not hm or not am:
                continue
            oh, dh = P.team_strength(hm, o, d)
            oa, da = P.team_strength(am, o, d)
            if not all(np.isfinite([oh, dh, oa, da])):
                continue
            rows.append((int(r.game_id), bool(r.neutral), oh, dh, oa, da,
                         pace[h], pace[a]))
        if not rows:
            return None
        bucket = sum(1 for t in CV_ROW_STEPS if fit["n_rows"] >= t)
        arr = np.array([(x[2], x[3], x[4], x[5]) for x in rows], float)
        m_o = float(np.mean(np.r_[arr[:, 0], arr[:, 2]]))
        m_d = float(np.mean(np.r_[arr[:, 1], arr[:, 3]]))

        ids, ph, pa = [], [], []
        for (gid, neutral, oh, dh, oa, da, pace_h, pace_a) in rows:
            bump = 0.0 if neutral else hca / 2.0
            h100 = lvl + bump + (oh - m_o) - (da - m_d)
            a100 = lvl - bump + (oa - m_o) - (dh - m_d)
            poss = pace_h * pace_a / lg_pace
            hs, as_ = h100 * poss / 100.0, a100 * poss / 100.0
            m_raw, t_raw = hs - as_, hs + as_
            if not (np.isfinite(m_raw) and np.isfinite(t_raw)):
                continue
            self.cal.remember(gid, m_raw, t_raw, neutral, bucket)
            m, t = self.cal.apply(m_raw, t_raw, neutral, bucket)
            ids.append(gid); ph.append((t + m) / 2.0); pa.append((t - m) / 2.0)
        return pd.DataFrame({"game_id": ids, "pred_home": ph, "pred_away": pa})

    def _finished(self, store: Store) -> pd.DataFrame:
        """Remembered games that have since been played - the calibration feed."""
        if not self.cal.hist:
            return pd.DataFrame(columns=["game_id", "home_score", "away_score"])
        g = store.games_before(store.now)
        return g[g["game_id"].isin(self.cal.hist)][["game_id", "home_score",
                                                    "away_score"]]


# ======================================================================== CLI

def ratings_table(seasons=SEASONS, screen=SCREEN, verbose: bool = True,
                  games: pd.DataFrame | None = None) -> pd.DataFrame:
    """Weekly as-of O/D RAPM snapshots for every player - `ratings_stint.parquet`.

    One row per (season, as_of Monday, athlete) with the ratings a model saw in
    that window, the stint minutes behind them, and the prior that was in force.
    """
    from .harness import windows
    games = G.load() if games is None else games
    eng = Engine(screen=screen)
    fs = F.default()
    store = Store(games)
    rows = []
    for season in seasons:
        if not Path(str(STINT_PATH).format(season=season)).exists():
            continue
        wins = windows(games, season)
        d = eng.design(season)
        name_of: dict[int, str] = {}
        pg = fs.season_frame(season)
        last = pg.sort_values("date").drop_duplicates("athlete_id", keep="last")
        name_of = dict(zip(last["athlete_id"].astype(int), last["name"]))
        team_of = eng.athlete_team(season)
        for start, _ in wins:
            store.set_now(start, season)
            fit = eng.ratings(store)
            live = [a for a, m in fit["minutes"].items() if m > 0]
            for a in live:
                rows.append((season, start, int(a), name_of.get(int(a)),
                             team_of.get(int(a)), fit["o"][a], fit["d"][a],
                             fit["o"][a] + fit["d"][a], fit["minutes"][a],
                             fit["n_rows"], fit["lam"]))
            if verbose:
                print(f"[stint] ratings {season} {start.date()}: {len(live)} rated "
                      f"players, {fit['n_rows']} rows", flush=True)
        del d
    out = pd.DataFrame(rows, columns=["season", "as_of", "athlete_id", "name",
                                      "team_id", "orapm", "drapm", "rapm",
                                      "minutes", "fit_rows", "lam"])
    RATINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(RATINGS_PATH, index=False)
    if verbose:
        print(f"[stint] wrote {RATINGS_PATH} ({len(out)} rows)", flush=True)
    return out


# =================================================================== analysis

def walk_forward(model, seasons=SEASONS, games: pd.DataFrame | None = None,
                 store: Store | None = None, verbose: bool = False) -> pd.DataFrame:
    """`hoops.exp.harness.run`'s loop, for a model *object* instead of a module name.

    Byte-for-byte the same protocol - Monday windows in date order, the clock set
    to the window start, the frame stripped to `PREGAME_COLS` - so a variant built
    here (cleanliness screen off, calibration off) is scored under exactly the
    rules `harness run` applies. It exists only because the variants in
    `docs/reports/player-stint.md` must not be shipped as extra model modules.
    """
    from .harness import windows
    games = G.load() if games is None else games
    games = games.assign(date=pd.to_datetime(games["date"]))
    store = Store(games) if store is None else store
    pregame = list(G.PREGAME_COLS)
    rows = []
    for season in seasons:
        wins = windows(games, season)
        for start, end in wins:
            win = games[(games["date"] >= start) & (games["date"] < end)
                        & (games["season"] == season)]
            if win.empty:
                continue
            store.set_now(start, season)
            out = model.predict(store, win[pregame].reset_index(drop=True))
            if out is None or len(out) == 0:
                continue
            out = pd.DataFrame(out)[["game_id", "pred_home", "pred_away"]]
            rows.append(out[out["game_id"].isin(set(win["game_id"]))])
        if verbose:
            print(f"[stint]   walk-forward {season} done", flush=True)
    if not rows:
        return pd.DataFrame(columns=["game_id", "season", "date", "pred_home",
                                     "pred_away"])
    preds = pd.concat(rows, ignore_index=True).drop_duplicates("game_id", keep="last")
    return preds.merge(games[["game_id", "season", "date"]], on="game_id", how="left")


def _panel(preds: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """game_id | season | date | pred margin | actual margin | line margin."""
    g = games[["game_id", "season", "date", "home_score", "away_score",
               "spread_close", "neutral"]]
    j = preds[["game_id", "pred_home", "pred_away"]].merge(g, on="game_id")
    j["pred"] = j["pred_home"] - j["pred_away"]
    j["actual"] = j["home_score"] - j["away_score"]
    j["line"] = -j["spread_close"]
    return j


def mae(a) -> float:
    a = np.asarray(a, float)
    return float(np.mean(np.abs(a))) if len(a) else float("nan")


def clustered_ci(wins: np.ndarray, dates: np.ndarray, n: int = 2000,
                 seed: int = 0) -> tuple[float, float, float]:
    """Date-clustered bootstrap of a win rate - `docs/reports/edges.md` §4.2's rule.

    Games on the same day share a line regime, a slate and whatever news moved
    both, so resampling games independently understates the interval. Returns
    `(lo, hi, p_above_break_even)` at 95 % with the -110 break-even of 52.381 %.
    """
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(dates, return_inverse=True)
    by_day = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    rates = np.empty(n)
    for b in range(n):
        pick = rng.integers(0, len(by_day), len(by_day))
        idx = np.concatenate([by_day[i] for i in pick])
        rates[b] = wins[idx].mean()
    lo, hi = np.percentile(rates, [2.5, 97.5])
    return float(100 * lo), float(100 * hi), float(np.mean(rates > 0.52381))


def ats(pred: np.ndarray, line: np.ndarray, actual: np.ndarray,
        edge: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Bet the side the model prefers by >= `edge`; returns (wins, mask)."""
    m = np.abs(pred - line) >= edge
    side = np.sign(pred - line)[m]
    cover = np.sign(actual - line)[m]
    keep = cover != 0
    return (side[keep] == cover[keep]).astype(float), np.flatnonzero(m)[keep]




def paired_ci(err_a: np.ndarray, err_b: np.ndarray, dates: np.ndarray,
              n: int = 2000, seed: int = 0) -> dict:
    """Date-clustered bootstrap of `MAE(a) - MAE(b)` on the same games.

    Paired, because the two variants are graded on an identical game set and the
    question is only whether the difference survives resampling.
    """
    a, b = np.abs(np.asarray(err_a, float)), np.abs(np.asarray(err_b, float))
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(dates, return_inverse=True)
    by_day = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    d = np.empty(n)
    for i in range(n):
        pick = rng.integers(0, len(by_day), len(by_day))
        idx = np.concatenate([by_day[j] for j in pick])
        d[i] = a[idx].mean() - b[idx].mean()
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"delta": round(float(a.mean() - b.mean()), 4),
            "ci": [round(float(lo), 4), round(float(hi), 4)],
            "p_a_worse": round(float(np.mean(d > 0)), 3), "n": int(len(a))}


def screen_sensitivity(season: int = 2024, games: pd.DataFrame | None = None,
                       verbose: bool = True) -> dict:
    """One CBBD season walked forward twice: cleanliness screen on, then off.

    Only the CBBD seasons are affected - 2026-2027 come from the repo's own
    reconstruction, which has already enforced the five-man invariant. The screen
    keeps a segment only when the feed puts exactly five players on the floor for
    *both* teams; without it, a segment the feed reports with four or six is
    regressed as-is, so four players split credit five players earned.

    Both walks keep every *other* season at the shipped setting, so the number is
    the marginal value of screening this one season.

    Also reports the selection effect `docs/reports/cbbd.md` warns about: the
    share of each conference's court-time the screen keeps.
    """
    games = G.load() if games is None else games
    from . import metrics as M
    res: dict = {"season": int(season)}
    gs = games[games["season"] == int(season)]
    for label, screen in (("screen_on", True), ("screen_off", False)):
        m = StintModel(foresight=False,
                       screen=(set(SEASONS) if screen
                               else set(SEASONS) - {int(season)}))
        preds = walk_forward(m, (int(season),), games, verbose=False)
        res[label] = {k: v for k, v in M.flat(M.score_preds(preds, gs)).items()
                      if k in ("n_games", "margin_mae", "total_mae", "winner_pct",
                               "cal_slope", "line_margin_mae", "corr_with_line",
                               "reg_model", "reg_model_t")}
        res["_preds_on" if screen else "_preds_off"] = preds
        if verbose:
            print(f"[stint] {season} {label}: MAE {res[label]['margin_mae']:.4f}",
                  flush=True)
    pa = _panel(res.pop("_preds_on"), gs)
    pb_ = _panel(res.pop("_preds_off"), gs)
    mg = pa.merge(pb_[["game_id", "pred"]].rename(columns={"pred": "pred_off"}),
                  on="game_id")
    res["paired"] = paired_ci((mg["pred"] - mg["actual"]).to_numpy(),
                              (mg["pred_off"] - mg["actual"]).to_numpy(),
                              mg["date"].to_numpy())
    st = pd.read_parquet(Path(str(STINT_PATH).format(season=season)))
    w = st["seconds"]
    res["seconds_kept"] = round(float(w[st["clean_seg"]].sum() / w.sum()), 4)
    res["games"] = int(st["game_id"].nunique())
    res["clean_games"] = int(st.loc[st["clean_game"], "game_id"].nunique())
    # conference selection effect, straight off the CBBD feed
    subs = pd.read_parquet(G.RAW / "cbbd" / f"substitutions_{season}.parquet",
                           columns=["gameId", "teamId", "conference"])
    tmap = cbbd_team_map(G.RAW)
    subs["espn_team_id"] = subs["teamId"].astype(str).map(tmap)
    conf = (subs.drop_duplicates("espn_team_id")
                .set_index("espn_team_id")["conference"].to_dict())
    rows = []
    for side in ("home_team_id", "away_team_id"):
        rows.append(pd.DataFrame({"team": st[side], "sec": st["seconds"],
                                  "ok": st["clean_seg"]}))
    tg = pd.concat(rows, ignore_index=True)
    tg["conf"] = tg["team"].map(conf)
    agg = tg.groupby("conf").apply(
        lambda x: pd.Series({"kept": x.loc[x["ok"], "sec"].sum() / x["sec"].sum(),
                             "sec": x["sec"].sum()}), include_groups=False)
    agg = agg.sort_values("kept")
    res["conference_kept"] = {str(k): round(float(v), 4)
                              for k, v in agg["kept"].items()}
    return res


def analyze(seasons=SEASONS, games: pd.DataFrame | None = None,
            verbose: bool = True) -> dict:
    """Every number in `docs/reports/player-stint.md`, into a JSON summary."""
    import json

    games = G.load() if games is None else games
    live = games[games["season"].isin(seasons)]
    out: dict = {"seasons": list(seasons)}
    blind = pd.read_parquet(G.EXP / "preds_rapm_blind.parquet")
    fore = pd.read_parquet(G.EXP / "preds_rapm_fore.parquet")
    pb, pf = _panel(blind, live), _panel(fore, live)

    # ---------------------------------------------------- 1. headline accuracy
    from . import metrics as M
    out["score"] = {"blind": M.flat(M.score_preds(blind, live)),
                    "fore": M.flat(M.score_preds(fore, live))}
    out["per_season"] = {}
    for s in seasons:
        gs = games[games["season"] == s]
        out["per_season"][str(s)] = {
            "blind": M.flat(M.score_preds(blind[blind["season"] == s], gs)),
            "fore": M.flat(M.score_preds(fore[fore["season"] == s], gs))}
    pb["month"] = pb["date"].dt.to_period("M").astype(str)
    out["by_month"] = (pb.assign(e=(pb["pred"] - pb["actual"]).abs(),
                                 le=(pb["line"] - pb["actual"]).abs())
                         .groupby(["season", "month"])
                         .agg(n=("e", "size"), mae=("e", "mean"), line=("le", "mean"))
                         .round(3).reset_index().to_dict("records"))

    # ------------------------------------------------- 2. the affected games
    fs = F.default()
    ab = F.load_absences(columns=["game_id", "season", "team_id", "trailing_rank",
                                  "trailing_min_share", "absence_type"])
    ab = ab[ab["season"].isin(seasons)]
    tops = ab[ab["trailing_rank"] <= 3].groupby(["game_id", "team_id"]).size()
    share = ab.groupby(["game_id", "team_id"])["trailing_min_share"].sum()
    gi = live.set_index("game_id")[["home_id", "away_id"]]
    rows = []
    for gid in sorted(set(ab["game_id"])):
        if gid not in gi.index:
            continue
        h, a = int(gi.at[gid, "home_id"]), int(gi.at[gid, "away_id"])
        rows.append((gid, int(tops.get((gid, h), 0)), int(tops.get((gid, a), 0)),
                     float(share.get((gid, h), 0.0)), float(share.get((gid, a), 0.0))))
    af = pd.DataFrame(rows, columns=["game_id", "top3_home", "top3_away",
                                     "share_home", "share_away"])
    j = pb.merge(pf[["game_id", "pred"]].rename(columns={"pred": "pred_f"}),
                 on="game_id").merge(af, on="game_id", how="left").fillna(
                     {"top3_home": 0, "top3_away": 0, "share_home": 0.0,
                      "share_away": 0.0})
    j["net_share"] = j["share_home"] - j["share_away"]
    j["affected"] = (j["top3_home"] > 0) ^ (j["top3_away"] > 0)
    # the scalar: -5.94 points of margin per unit of net absent minute share
    j["pred_scalar"] = j["pred"] + SCALAR_SLOPE * j["net_share"]
    j["pred_f_scalar"] = j["pred_f"] + SCALAR_SLOPE * j["net_share"]
    j["line_scalar"] = j["line"] + SCALAR_SLOPE * j["net_share"]

    def block(sub: pd.DataFrame) -> dict:
        r = {"n": int(len(sub)),
             "blind": mae(sub["pred"] - sub["actual"]),
             "blind_scalar": mae(sub["pred_scalar"] - sub["actual"]),
             "fore": mae(sub["pred_f"] - sub["actual"]),
             "fore_scalar": mae(sub["pred_f_scalar"] - sub["actual"])}
        ln = sub[sub["line"].notna()]
        r["n_lined"] = int(len(ln))
        r["line"] = mae(ln["line"] - ln["actual"])
        r["line_scalar"] = mae(ln["line_scalar"] - ln["actual"])
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}

    aff_j = j[j["affected"]]
    out["absence_paired"] = {
        "fore_minus_blind_affected": paired_ci(
            (aff_j["pred_f"] - aff_j["actual"]).to_numpy(),
            (aff_j["pred"] - aff_j["actual"]).to_numpy(), aff_j["date"].to_numpy()),
        "scalar_minus_blind_affected": paired_ci(
            (aff_j["pred_scalar"] - aff_j["actual"]).to_numpy(),
            (aff_j["pred"] - aff_j["actual"]).to_numpy(), aff_j["date"].to_numpy()),
        "fore_minus_blind_all": paired_ci(
            (j["pred_f"] - j["actual"]).to_numpy(),
            (j["pred"] - j["actual"]).to_numpy(), j["date"].to_numpy()),
        "scalar_minus_blind_all": paired_ci(
            (j["pred_scalar"] - j["actual"]).to_numpy(),
            (j["pred"] - j["actual"]).to_numpy(), j["date"].to_numpy())}
    out["absence"] = {"all": block(j), "affected": block(j[j["affected"]]),
                      "unaffected": block(j[~j["affected"]]),
                      "any_absence": block(j[(j["top3_home"] + j["top3_away"]) > 0])}
    for s in seasons:
        out["absence"][f"affected_{s}"] = block(j[j["affected"] & (j["season"] == s)])

    # the blind-vs-foresight delta as a regression on who is missing
    aff = j[j["affected"] & j["line"].notna()]
    moved = j[j["net_share"] != 0]
    if len(moved) > 30:
        ns = moved["net_share"].to_numpy(float)
        out["absence"]["slopes_on_net_share"] = {
            "needed_vs_blind": round(float(np.polyfit(
                ns, moved["actual"] - moved["pred"], 1)[0]), 3),
            "delivered_by_foresight": round(float(np.polyfit(
                ns, moved["pred_f"] - moved["pred"], 1)[0]), 3),
            "corr_delta_netshare": round(float(np.corrcoef(
                ns, moved["pred_f"] - moved["pred"])[0, 1]), 3),
            "mean_abs_move_affected": round(float((j.loc[j["affected"], "pred_f"]
                                                   - j.loc[j["affected"], "pred"])
                                                  .abs().mean()), 3),
            "mean_abs_move_unaffected": round(float((j.loc[~j["affected"], "pred_f"]
                                                     - j.loc[~j["affected"], "pred"])
                                                    .abs().mean()), 3),
            "n": int(len(moved))}
        ln2 = moved[moved["line"].notna()]
        out["absence"]["slopes_on_net_share"]["needed_vs_line"] = round(float(
            np.polyfit(ln2["net_share"], ln2["actual"] - ln2["line"], 1)[0]), 3)
    del aff

    # ------------------------------------------------------------- 3. ATS
    out["ats"] = {}
    ln = j[j["line"].notna()].copy()
    for name, col in (("blind", "pred"), ("fore", "pred_f"),
                      ("blind_scalar", "pred_scalar"),
                      ("fore_scalar", "pred_f_scalar")):
        rec = []
        for edge in (0, 2, 4, 6, 8):
            w, idx = ats(ln[col].to_numpy(float), ln["line"].to_numpy(float),
                         ln["actual"].to_numpy(float), edge)
            if len(w) < 30:
                continue
            lo, hi, p = clustered_ci(w, ln["date"].to_numpy()[idx])
            rec.append({"edge": edge, "bets": int(len(w)),
                        "pct": round(100 * float(w.mean()), 2),
                        "ci": [round(lo, 2), round(hi, 2)], "p": round(p, 3)})
        out["ats"][name] = rec
    # the star-out cut: fade the shorthanded side, vs letting the model choose
    sh = ln[ln["affected"]].copy()
    sh["short_is_home"] = sh["top3_home"] > 0
    fade_w = np.where(sh["short_is_home"],
                      np.sign(sh["actual"] - sh["line"]) < 0,
                      np.sign(sh["actual"] - sh["line"]) > 0).astype(float)
    push = np.sign(sh["actual"] - sh["line"]) == 0
    fw, fd = fade_w[~push], sh["date"].to_numpy()[~push]
    lo, hi, p = clustered_ci(fw, fd)
    out["ats"]["flat_fade"] = {"bets": int(len(fw)),
                               "pct": round(100 * float(fw.mean()), 2),
                               "ci": [round(lo, 2), round(hi, 2)], "p": round(p, 3)}
    for name, col in (("blind", "pred"), ("fore", "pred_f"),
                      ("blind_scalar", "pred_scalar"),
                      ("fore_scalar", "pred_f_scalar")):
        w, idx = ats(sh[col].to_numpy(float), sh["line"].to_numpy(float),
                     sh["actual"].to_numpy(float), 0.0)
        lo, hi, p = clustered_ci(w, sh["date"].to_numpy()[idx])
        out["ats"][f"starout_{name}"] = {"bets": int(len(w)),
                                        "pct": round(100 * float(w.mean()), 2),
                                        "ci": [round(lo, 2), round(hi, 2)],
                                        "p": round(p, 3)}

    # -------------------------------------------------------- 4. decorrelation
    out["decorrelation"] = {}
    pbi = pb.set_index("game_id")
    res = {"rapm_blind": pbi["actual"] - pbi["pred"]}
    preds_m = {"rapm_blind": pbi["pred"], "actual": pbi["actual"]}
    for m in ("bayes", "stackratings", "ensemble", "b_torvik_sked", "gbm", "elo",
              "effridge", "statespace", "fourfactors", "players", "onoff_blind",
              "onoff_fore", "b_line"):
        p = G.EXP / f"preds_{m}.parquet"
        if not p.exists():
            continue
        q = _panel(pd.read_parquet(p), live).set_index("game_id")
        res[m] = q["actual"] - q["pred"]
        preds_m[m] = q["pred"]
    R = pd.DataFrame(res).dropna()
    out["decorrelation"]["n"] = int(len(R))
    out["decorrelation"]["corr_with_rapm_blind"] = {
        k: round(float(v), 4) for k, v in R.corr()["rapm_blind"].items()
        if k != "rapm_blind"}
    peers = [c for c in R.columns if c not in ("rapm_blind", "b_line", "ensemble",
                                              "b_torvik_sked", "onoff_blind",
                                              "onoff_fore")]
    cm = R[peers].corr().to_numpy()
    iu = np.triu_indices(len(peers), 1)
    out["decorrelation"]["peer_mean_corr"] = round(float(cm[iu].mean()), 4)
    out["decorrelation"]["peer_range"] = [round(float(cm[iu].min()), 4),
                                          round(float(cm[iu].max()), 4)]
    Pm = pd.DataFrame({k: v for k, v in preds_m.items()}).dropna()
    Pm = Pm.join(live.set_index("game_id")[["season"]], how="inner")
    act = Pm.pop("actual").to_numpy(float)
    out["decorrelation"]["stack"] = _stack_test(Pm, act, peers)

    # ----------------------------------------------------------- 5. ratings
    out["ratings"] = {}
    rt = pd.read_parquet(RATINGS_PATH)
    for s in (2026, 2027):
        snap = rt[rt["season"] == s]
        if snap.empty:
            continue
        snap = snap[snap["as_of"] == snap["as_of"].max()]
        prod_p = (G.ROOT / "data" / "mbb" / "processed"
                  / f"ratings_{s}_prior.parquet")
        top = snap.sort_values("rapm", ascending=False).head(25)
        out["ratings"][f"top25_{s}"] = [
            {"name": r.name_, "rapm": round(float(r.rapm), 2),
             "orapm": round(float(r.orapm), 2), "drapm": round(float(r.drapm), 2),
             "min": round(float(r.minutes))}
            for r in top.rename(columns={"name": "name_"}).itertuples(index=False)]
        if prod_p.exists():
            prod = pd.read_parquet(prod_p, columns=["athlete_id", "orapm", "drapm",
                                                    "rapm", "minutes"])
            mg = snap.merge(prod, on="athlete_id", suffixes=("_m", "_p"))
            mg = mg[mg["minutes_p"] >= 200]
            out["ratings"][f"vs_production_{s}"] = {
                "n": int(len(mg)),
                "corr_net": round(float(np.corrcoef(mg["rapm_m"], mg["rapm_p"])[0, 1]), 4),
                "corr_o": round(float(np.corrcoef(mg["orapm_m"], mg["orapm_p"])[0, 1]), 4),
                "corr_d": round(float(np.corrcoef(mg["drapm_m"], mg["drapm_p"])[0, 1]), 4),
                "sd_asof": round(float(mg["rapm_m"].std()), 3),
                "sd_production": round(float(mg["rapm_p"].std()), 3)}

    # --------------------------------- 6. the 2024 cleanliness screen, both ways
    for cbbd_season in (2024, 2025):
        if cbbd_season in seasons and (G.RAW / "cbbd"
                                       / f"substitutions_{cbbd_season}.parquet").exists():
            out[f"screen_{cbbd_season}"] = screen_sensitivity(cbbd_season, games)

    # ------------------- 7. decorrelation and stacking from December onward only
    nov = Pm.index.isin(pb.loc[pb["date"].dt.month == 11, "game_id"])
    if (~nov).sum() > 1000:
        Rd = R.loc[R.index.isin(Pm.index[~nov])]
        cmd = Rd[peers].corr().to_numpy()
        iud = np.triu_indices(len(peers), 1)
        out["decorrelation"]["december_on"] = {
            "n": int(len(Rd)),
            "corr_with_rapm_blind": {k: round(float(v), 4) for k, v in
                                     Rd.corr()["rapm_blind"].items()
                                     if k != "rapm_blind"},
            "peer_mean_corr": round(float(cmd[iud].mean()), 4),
            "stack": _stack_test(Pm[~nov], act[~nov], peers)}

    p = G.EXP / "player_stint_summary.json"
    p.write_text(json.dumps(out, indent=1, default=float))
    if verbose:
        print(f"[stint] wrote {p}", flush=True)
    return out


SCALAR_SLOPE = -5.94     # docs/reports/foresight-infra.md §4.3, vs the closing line


def _stack_test(pred: pd.DataFrame, actual: np.ndarray, peers: list[str],
                extra: str = "rapm_blind") -> dict:
    """Does a ridge stack of the bake-off members improve when RAPM is added?

    `pred` holds one column of predicted margins per member. Two readings:

    * **in-sample** - stack all of 2024-2027 at once and compare the eight-member
      stack with the nine-member one. Optimistic by construction, and labelled so;
      it answers "is there anything there at all".
    * **held-out** - fit the stack on 2024-2026 and grade it on 2027 alone, the
      only split the data allows (three seasons is not enough for the walk-forward
      selection protocol of `docs/reports/edges.md` §4.1).
    """
    from sklearn.linear_model import Ridge
    out: dict = {}
    for label, cols in (("eight", peers), ("nine", peers + [extra])):
        X = pred[cols].to_numpy(float)
        m = Ridge(alpha=1.0).fit(X, actual)
        out[f"in_sample_{label}"] = round(float(np.mean(np.abs(
            m.predict(X) - actual))), 4)
        out[f"weight_{label}"] = {c: round(float(w), 3) for c, w in zip(cols, m.coef_)}
    tr = pred["season"].to_numpy() < 2027
    if tr.sum() > 500 and (~tr).sum() > 200:
        for label, cols in (("eight", peers), ("nine", peers + [extra])):
            X = pred[cols].to_numpy(float)
            m = Ridge(alpha=1.0).fit(X[tr], actual[tr])
            out[f"heldout_2027_{label}"] = round(float(np.mean(np.abs(
                m.predict(X[~tr]) - actual[~tr]))), 4)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="hoops.exp.players_stint")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, helptext in (("build", "build stints_exp_<season>.parquet"),
                           ("fits", "full-season fits (the prior chain)"),
                           ("ratings", "weekly as-of ratings table"),
                           ("analyze", "every number in the report")):
        q = sub.add_parser(name, help=helptext)
        q.add_argument("--seasons", default="2024-2027")
    a = ap.parse_args(argv)
    lo, _, hi = a.seasons.partition("-")
    seasons = tuple(range(int(lo), int(hi or lo) + 1))
    if a.cmd == "build":
        build(seasons)
    elif a.cmd == "fits":
        eng = Engine()
        for s in seasons:
            eng.season_fit(s)
    elif a.cmd == "ratings":
        ratings_table(seasons)
    else:
        analyze(seasons)


if __name__ == "__main__":
    main()
