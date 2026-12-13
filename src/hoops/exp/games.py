"""The canonical experiment game table: one row per D1-vs-D1 game, 2010-2027.

Built from the QA-verified ESPN schedule spine (`data/mbb/raw/schedule_<season>.parquet`)
and dressed with closing betting lines from Sportsbookreviewsonline (2010-2022) and
CollegeBasketballData (2013-2027 fill). Cached to `data/mbb/exp/games.parquet`.

    cd src && python3 -m hoops.exp.games build      # ~40 s, no network
    cd src && python3 -m hoops.exp.games coverage   # per-season line coverage

Columns
-------
game_id       int64   ESPN event id (the join key for everything else)
date          datetime64[ns]  game date, timezone-naive (ESPN's `game_date`, ET)
season        int64   season N = the (N-1)-N season
home_id       int64   ESPN team id of the home side
away_id       int64   ESPN team id of the away side
home_score    int64   final score
away_score    int64   final score
neutral       bool    neutral-site game (ESPN `neutral_site`)
conf_game     bool    conference game (ESPN `conference_competition`)
rest_home     float64 days since the home team's previous game, capped at 10,
                      NaN for its first game of the season
rest_away     float64 same for the away team
spread_close  float64 closing point spread, HOME-RELATIVE, negative = home
                      favored (the SBRO convention). Home margin ~ -spread_close.
total_close   float64 closing over/under
line_source   object  provenance of the line: "sbro", "cbbd:<provider>", or
                      "<spread src>+<total src>" when the two came from different
                      files. None when the game has no line at all.

Row filters applied (every one of them documented in docs/reports/qa-catalog.md)
-------------------------------------------------------------------------------
* `status_type_completed == True`                     - 0-0 means *not played*
* `home_display_name`/`away_display_name` != "TBD"    - 76 bracket placeholders in 2027
* not (home_score == 0 and away_score == 0)           - belt-and-braces on the above
* not a 2-0 / 0-2 forfeit                             - 14 COVID/suspension no-contests
                                                        with no box score; a 2-point
                                                        forfeit margin is not a
                                                        basketball outcome
* deduped on (date, unordered team pair), keeping the higher ESPN id - the ~15 known
  legacy-id/modern-id double listings (qa-catalog Sec 6.3)
* both teams present in `teams_<season>.parquet`       - D1-vs-D1 only

Rest days are computed from *every* completed game of the season (including games
against non-D1 opponents) and only then restricted to the D1-vs-D1 rows, so a team
whose previous game was a guarantee game gets the right number.

Line sourcing
-------------
SBRO is primary wherever it exists (2010-2022; real sportsbook closes, negative =
home favored, joined on exact date + both ESPN team ids). CBBD fills every game SBRO
misses, including all of 2023-2027. CBBD's `startDate` is UTC, so its join allows the
ESPN date to be its UTC date or one day earlier. Only *market* providers are used -
`consensus`, `ESPN BET`, `Draft Kings`, `Bovada`, in that priority order.
`teamrankings` and `numberfire` are deliberately excluded: they are model
projections, not prices, and would silently turn the "line" baseline into a
third-party model baseline.

ESPN pbp's `home_team_spread` is NEVER read - it is a hard-coded 2.5 placeholder for
every game in 2024-2026 and its sign is inverted (qa-catalog Sec 6.1).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "mbb" / "raw"
EXP = ROOT / "data" / "mbb" / "exp"
GAMES_PATH = EXP / "games.parquet"

SEASONS = tuple(range(2010, 2028))
MAX_REST = 10.0

# CBBD line providers worth trusting as a market price, best first.
CBBD_PROVIDERS = ("consensus", "ESPN BET", "Draft Kings", "Bovada")
# CBBD providers that are model projections, not prices. Never used as a line;
# used only as a sign referee (see _cbbd_sign_repair).
CBBD_MODEL_PROVIDERS = ("teamrankings", "numberfire")
# a spread is treated as sign-flipped when it is within this many points of the
# *negative* of the other providers' consensus, and this far from a pick'em
SIGN_FLIP_TOL = 2.0
SIGN_FLIP_MIN = 3.0

OUTCOME_COLS = ("home_score", "away_score")
LINE_COLS = ("spread_close", "total_close", "line_source")
# what a model is allowed to see about the games it is predicting
PREGAME_COLS = ("game_id", "date", "season", "home_id", "away_id",
                "neutral", "conf_game", "rest_home", "rest_away")
COLS = PREGAME_COLS + OUTCOME_COLS + LINE_COLS

_SCHED_COLS = ["game_id", "game_date", "season", "home_id", "away_id",
               "home_score", "away_score", "neutral_site", "conference_competition",
               "status_type_completed", "home_display_name", "away_display_name"]


# ---------------------------------------------------------------- crosswalk

def load_crosswalk(raw_dir: Path = RAW) -> pd.DataFrame:
    """The verified team crosswalk: (source, source_id, source_name) -> espn_team_id."""
    p = raw_dir / "crosswalk" / "teams.parquet"
    if not p.exists():
        raise FileNotFoundError(
            f"{p} is missing - build it first: cd src && python3 -m hoops.crosswalk build")
    return pd.read_parquet(p)


def team_map(source: str, by: str = "source_name", cw: pd.DataFrame | None = None,
             raw_dir: Path = RAW) -> dict:
    """{source key -> espn_team_id} for one crosswalk source.

    `by` is "source_name" (SBRO/Torvik/Massey/KenPom) or "source_id" (CBBD/On3),
    matching whichever key that source actually carries.
    """
    cw = load_crosswalk(raw_dir) if cw is None else cw
    sub = cw[(cw["source"] == source) & cw["espn_team_id"].notna() & cw[by].notna()]
    keys = sub[by].astype(str) if by == "source_id" else sub[by]
    return dict(zip(keys, sub["espn_team_id"].astype("int64")))


# ---------------------------------------------------------------- the spine

def _schedule(season: int, raw_dir: Path) -> pd.DataFrame:
    df = pd.read_parquet(raw_dir / f"schedule_{season}.parquet", columns=_SCHED_COLS)
    df = df[df["status_type_completed"].fillna(False).astype(bool)].copy()
    tbd = (df["home_display_name"].fillna("") == "TBD") | (df["away_display_name"].fillna("") == "TBD")
    df = df[~tbd]
    for c in ("game_id", "home_id", "away_id", "home_score", "away_score"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["game_id", "home_id", "away_id", "home_score", "away_score"])
    for c in ("game_id", "home_id", "away_id", "home_score", "away_score"):
        df[c] = df[c].astype("int64")
    hs, as_ = df["home_score"], df["away_score"]
    df = df[~((hs == 0) & (as_ == 0))]                                   # not played
    df = df[~(((hs == 2) & (as_ == 0)) | ((hs == 0) & (as_ == 2)))]      # forfeits
    df["date"] = pd.to_datetime(df["game_date"]).dt.normalize()
    df["season"] = int(season)
    df["neutral"] = df["neutral_site"].fillna(False).astype(bool)
    df["conf_game"] = df["conference_competition"].fillna(False).astype(bool)
    # the known legacy-id / modern-id double listings: one row per (date, team pair)
    lo = np.minimum(df["home_id"], df["away_id"])
    hi = np.maximum(df["home_id"], df["away_id"])
    df = (df.assign(_lo=lo, _hi=hi)
            .sort_values("game_id")
            .drop_duplicates(["date", "_lo", "_hi"], keep="last")
            .drop_duplicates("game_id", keep="last")
            .drop(columns=["_lo", "_hi"]))
    return df


def _rest(sched: pd.DataFrame) -> pd.DataFrame:
    """rest_home / rest_away, from every completed game of the season."""
    long = pd.concat([
        sched[["game_id", "date", "home_id"]].rename(columns={"home_id": "team_id"}),
        sched[["game_id", "date", "away_id"]].rename(columns={"away_id": "team_id"}),
    ], ignore_index=True).sort_values(["team_id", "date", "game_id"])
    rest = long.groupby("team_id")["date"].diff().dt.days.astype("float64")
    long = long.assign(rest=rest.clip(upper=MAX_REST))
    by_game = long.set_index(["game_id", "team_id"])["rest"]
    idx_h = pd.MultiIndex.from_arrays([sched["game_id"], sched["home_id"]])
    idx_a = pd.MultiIndex.from_arrays([sched["game_id"], sched["away_id"]])
    return pd.DataFrame({"rest_home": by_game.reindex(idx_h).to_numpy(),
                         "rest_away": by_game.reindex(idx_a).to_numpy()},
                        index=sched.index)


def _d1_ids(season: int, raw_dir: Path) -> set[int]:
    t = pd.read_parquet(raw_dir / f"teams_{season}.parquet", columns=["team_id"])
    return set(t["team_id"].dropna().astype(int))


# ---------------------------------------------------------------- lines

def _sbro(season: int, raw_dir: Path, cw: pd.DataFrame) -> pd.DataFrame:
    """SBRO closes keyed on (date, home espn id, away espn id). Exact date join -
    SBRO dates are local and matched 100% of the games it carries in spot checks."""
    p = raw_dir / "lines" / f"sbro_{season}.parquet"
    if not p.exists():
        return pd.DataFrame(columns=["date", "home_id", "away_id", "spread_close",
                                     "total_close", "src"])
    mp = team_map("sbro", "source_name", cw)
    df = pd.read_parquet(p, columns=["date", "road_team", "home_team",
                                     "spread_close", "total_close"])
    df["home_id"] = df["home_team"].map(mp)
    df["away_id"] = df["road_team"].map(mp)
    df = df.dropna(subset=["home_id", "away_id"]).copy()
    df["home_id"] = df["home_id"].astype("int64")
    df["away_id"] = df["away_id"].astype("int64")
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["src"] = "sbro"
    df = df.dropna(subset=["spread_close", "total_close"], how="all")
    return (df.drop_duplicates(["date", "home_id", "away_id"])
              [["date", "home_id", "away_id", "spread_close", "total_close", "src"]])


def _cbbd_sign_repair(df: pd.DataFrame) -> pd.DataFrame:
    """Repair CBBD rows whose spread sign is the mirror of every other provider's.

    About **1-2 % of CBBD `consensus` rows, and 0.8 % of 2023 `ESPN BET` rows,
    carry the spread with the wrong sign** - e.g. 2014-11-27 Illinois vs Indiana
    State is `consensus +11.5` where `teamrankings` and `numberfire` both say
    `-11.5` and Illinois won by 26. Left alone these are worse than a missing
    line: they poison every model's ATS record and make a merely-good model look
    like it beats the market. (The artefact is visible: before this repair the
    Torvik pregame baseline went 70 % against the closing line on the 610 games
    where the two disagreed by 8+, and the "line" was missing by 14 points a game
    on exactly those games.)

    A row is "mirrored" when its spread is within `SIGN_FLIP_TOL` of the
    *negative* of the mean of the game's **other** providers (price and model
    alike) and is at least `SIGN_FLIP_MIN` points off a pick'em. Model providers
    referee the sign only - their numbers never become a line.

    What happens then depends on how many witnesses there are:

    * **three or more providers** - the mirrored row is outvoted, so its sign is
      flipped.
    * **exactly two** - each sees the other as mirrored and there is no way to
      tell which one is wrong, so **both are dropped** (spread set to NaN). A
      missing line is recoverable; a sign-flipped one is not.
    * **one** - nothing to compare against; left exactly as it is. This is why
      2024 and 2025 (single-book ESPN BET seasons) get no repair at all.
    """
    if df.empty or "gameId" not in df.columns:
        return df
    out = df.copy()
    out["_flipped"] = False
    out["_dropped"] = False
    g = out.dropna(subset=["spread"]).groupby("gameId")["spread"]
    n = pd.Series(g.count().reindex(out["gameId"]).to_numpy(),
                  index=out.index).where(out["spread"].notna())
    tot = pd.Series(g.sum().reindex(out["gameId"]).to_numpy(), index=out.index)
    other = (tot - out["spread"]) / (n - 1).where(n > 1)   # leave-one-out mean
    mirrored = other.notna() & (out["spread"].abs() >= SIGN_FLIP_MIN) \
        & ((out["spread"] + other).abs() < SIGN_FLIP_TOL) \
        & (np.sign(out["spread"]) != np.sign(other))
    flip = mirrored & (n >= 3)
    drop = mirrored & (n == 2)
    out.loc[flip, "spread"] = -out.loc[flip, "spread"]
    out.loc[drop, "spread"] = np.nan
    out["_flipped"] = flip
    out["_dropped"] = drop
    return out


def _cbbd(season: int, raw_dir: Path, cw: pd.DataFrame) -> pd.DataFrame:
    """CBBD closes keyed the same way. `startDate` is UTC, so the ESPN date is
    either that date or the day before; both candidates are emitted and the join
    picks whichever lands on a real game."""
    p = raw_dir / "cbbd" / f"lines_{season}.parquet"
    if not p.exists():
        return pd.DataFrame(columns=["date", "home_id", "away_id", "spread_close",
                                     "total_close", "src"])
    mp = team_map("cbbd", "source_id", cw)
    df = pd.read_parquet(p, columns=["gameId", "startDate", "homeTeamId", "awayTeamId",
                                     "homeScore", "provider", "spread", "overUnder"])
    keep = tuple(CBBD_PROVIDERS) + tuple(CBBD_MODEL_PROVIDERS)
    df = df[df["provider"].isin(keep) & (df["homeScore"].fillna(0) > 0)].copy()
    df = _cbbd_sign_repair(df)
    df = df[df["provider"].isin(CBBD_PROVIDERS)]
    df = df.dropna(subset=["spread", "overUnder"], how="all")
    if df.empty:
        return pd.DataFrame(columns=["date", "home_id", "away_id", "spread_close",
                                     "total_close", "src"])
    df["home_id"] = df["homeTeamId"].astype("Int64").astype(str).map(mp)
    df["away_id"] = df["awayTeamId"].astype("Int64").astype(str).map(mp)
    df = df.dropna(subset=["home_id", "away_id"]).copy()
    df["home_id"] = df["home_id"].astype("int64")
    df["away_id"] = df["away_id"].astype("int64")
    df["utc"] = pd.to_datetime(df["startDate"], errors="coerce",
                               utc=True, format="mixed").dt.tz_localize(None).dt.normalize()
    df = df.dropna(subset=["utc"])
    rank = {p: i for i, p in enumerate(CBBD_PROVIDERS)}
    df["_r"] = df["provider"].map(rank)
    df["src"] = "cbbd:" + df["provider"].astype(str)
    out = []
    for off in (0, 1):   # ESPN date = utc date, or utc date minus one day
        c = df.copy()
        c["date"] = c["utc"] - pd.Timedelta(days=off)
        c["_off"] = off
        out.append(c)
    both = pd.concat(out, ignore_index=True).sort_values(["_r", "_off"])
    return (both.drop_duplicates(["date", "home_id", "away_id"], keep="first")
                .rename(columns={"spread": "spread_close", "overUnder": "total_close"})
                [["date", "home_id", "away_id", "spread_close", "total_close", "src"]])


def _attach_lines(games: pd.DataFrame, season: int, raw_dir: Path,
                  cw: pd.DataFrame) -> pd.DataFrame:
    key = ["date", "home_id", "away_id"]
    out = games.copy()
    for col in LINE_COLS:
        out[col] = np.nan if col != "line_source" else None
    sp_src = pd.Series(pd.NA, index=out.index, dtype="object")
    tt_src = pd.Series(pd.NA, index=out.index, dtype="object")
    for feed in (_sbro(season, raw_dir, cw), _cbbd(season, raw_dir, cw)):
        if feed.empty:
            continue
        j = out[key].merge(feed, on=key, how="left")
        j.index = out.index
        take_sp = out["spread_close"].isna() & j["spread_close"].notna()
        out.loc[take_sp, "spread_close"] = j.loc[take_sp, "spread_close"]
        sp_src[take_sp] = j.loc[take_sp, "src"]
        take_tt = out["total_close"].isna() & j["total_close"].notna()
        out.loc[take_tt, "total_close"] = j.loc[take_tt, "total_close"]
        tt_src[take_tt] = j.loc[take_tt, "src"]
    # one label when both numbers came from the same file (or only one exists),
    # "spread_src+total_src" when the two really do differ
    mixed = sp_src.notna() & tt_src.notna() & (sp_src != tt_src)
    src = sp_src.fillna(tt_src).astype("object")
    src[mixed] = sp_src[mixed].astype(str) + "+" + tt_src[mixed].astype(str)
    out["line_source"] = src.where(sp_src.notna() | tt_src.notna(), None)
    return out


# ---------------------------------------------------------------- build / load

def build(seasons=SEASONS, raw_dir: Path = RAW, out: Path | None = GAMES_PATH,
          verbose: bool = True) -> pd.DataFrame:
    """Build the canonical game table and (unless out=None) cache it to parquet."""
    cw = load_crosswalk(raw_dir)
    frames = []
    for season in seasons:
        sched = _schedule(season, raw_dir)
        sched = pd.concat([sched, _rest(sched)], axis=1)
        d1 = _d1_ids(season, raw_dir)
        sched = sched[sched["home_id"].isin(d1) & sched["away_id"].isin(d1)]
        g = _attach_lines(sched, season, raw_dir, cw)[list(COLS)]
        frames.append(g)
        if verbose:
            print(f"[exp.games] {season}: {len(g):>5} D1-vs-D1 games, "
                  f"spread {g['spread_close'].notna().mean():.1%}, "
                  f"total {g['total_close'].notna().mean():.1%}", flush=True)
    games = (pd.concat(frames, ignore_index=True)
               .sort_values(["date", "game_id"]).reset_index(drop=True))
    games["game_id"] = games["game_id"].astype("int64")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        games.to_parquet(out, index=False)
        if verbose:
            print(f"[exp.games] wrote {out} ({len(games)} games)")
    return games


def load(path: Path = GAMES_PATH) -> pd.DataFrame:
    """Read the cached game table."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing - build it first: cd src && python3 -m hoops.exp.games build")
    return pd.read_parquet(path)


# ---------------------------------------------------------------- reporting

def coverage(games: pd.DataFrame) -> pd.DataFrame:
    """Per-season game counts, line coverage and the sign-convention checks."""
    rows = []
    for season, g in games.groupby("season"):
        lined = g[g["spread_close"].notna()]
        margin = (lined["home_score"] - lined["away_score"]).to_numpy(float)
        ls = -lined["spread_close"].to_numpy(float)
        nz = ls != 0
        cover = margin[nz] - ls[nz]
        dec = cover != 0
        rows.append({
            "season": int(season), "games": len(g),
            "spread_pct": round(100 * g["spread_close"].notna().mean(), 1),
            "total_pct": round(100 * g["total_close"].notna().mean(), 1),
            "sbro_pct": round(100 * g["line_source"].fillna("").str.startswith("sbro").mean(), 1),
            "cbbd_pct": round(100 * g["line_source"].fillna("").str.contains("cbbd").mean(), 1),
            "corr_margin_negspread": round(float(np.corrcoef(margin, ls)[0, 1]), 3) if len(lined) > 2 else None,
            "fav_cover_pct": round(100 * float((np.sign(cover[dec]) == np.sign(ls[nz][dec])).mean()), 1)
            if dec.sum() else None,
            "line_mae": round(float(np.abs(margin - ls).mean()), 2) if len(lined) else None,
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(prog="hoops.exp.games")
    ap.add_argument("cmd", choices=["build", "coverage"])
    ap.add_argument("--seasons", default="2010-2027")
    a = ap.parse_args()
    lo, _, hi = a.seasons.partition("-")
    seasons = tuple(range(int(lo), int(hi or lo) + 1))
    games = build(seasons) if a.cmd == "build" else load()
    cov = coverage(games)
    print(cov.to_string(index=False))
    print(f"\ntotal {len(games)} games, "
          f"{games['spread_close'].notna().mean():.1%} with a closing spread")


if __name__ == "__main__":
    main()
