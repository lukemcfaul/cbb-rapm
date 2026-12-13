"""Availability infrastructure: who actually played, and who was missing.

This module serves two information channels that must never be confused, because
one of them is a deliberate leak:

* **`rotation_before(team_id, date)` - ALWAYS LEGAL.** Minute shares over the
  team's last N *completed* games strictly before `date`. Nothing in it is
  knowable only after tip-off, so any model may call it at any clock.
* **`dressed(game_id)`, `dressed_minutes(game_id)`, `expected_absences(game_id)`
  - FORESIGHT MODE ONLY.** These read the box score of the game being predicted.
  They answer "who actually played", which in the real world is known only
  imperfectly (injury reports, beat writers, warm-up tweets) and only
  approximately. A model that calls them is being handed perfect availability
  foresight and its numbers are **not** out of sample in the usual sense. The
  point of the exercise is to measure what perfect availability information is
  worth - roughly what a sportsbook buys with its injury desk - so the channel is
  explicit, named, and reported, rather than smuggled in.

  Every model that touches them must set `MODEL_FORESIGHT = True` in its module
  and say so in its report. The leaderboard rows are only comparable with other
  foresight-mode rows.

Tables (both built here, both land in `data/mbb/exp/`, both gitignored):

    cd src
    python3 -m hoops.exp.foresight build        # player_games.parquet, ~60 s
    python3 -m hoops.exp.foresight absences     # absences.parquet, ~90 s
    python3 -m hoops.exp.foresight stats        # per-season absence statistics

`player_games.parquet` - one row per player-game, seasons 2010-2027, from
`data/mbb/raw/player_box_<season>.parquet`. ESPN lists the **whole dressed
roster**, so a player who was on the bench in street clothes appears with
`did_not_play = True` and no minutes; those rows are kept as `played = False`.
A player who is out long enough to drop off the listing has no row at all, which
is why absences are derived from the *trailing rotation* (below) rather than from
the DNP rows.

`absences.parquet` - the star-out catalog. For every (spine game, team), the
players who were in the trailing rotation (`min_share >= 0.10` over the last 8
team games, with at least 3 appearances in them) and did **not** play.

Column dictionaries are in `docs/reports/foresight-infra.md`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import games as G
from .store import season_of

PLAYER_GAMES_PATH = G.EXP / "player_games.parquet"
ABSENCES_PATH = G.EXP / "absences.parquet"

SEASONS = range(2010, 2028)

#: trailing window, in team games, used by `rotation_before` and the absence build
WINDOW_GAMES = 8
#: a player is "in the rotation" at `min_share >= this` over the trailing window
ROTATION_MIN_SHARE = 0.10
#: ...and with at least this many appearances in it
ROTATION_MIN_GAMES = 3

# raw ESPN player_box column -> our name. Everything the source carries that is a
# box-score counting stat is kept; the 40-odd colour/logo/name columns are not.
_RAW_RENAME = {
    "game_id": "game_id",
    "season": "season",
    "season_type": "season_type",
    "game_date": "raw_date",
    "athlete_id": "athlete_id",
    "athlete_display_name": "name",
    "athlete_position_abbreviation": "pos",
    "team_id": "team_id",
    "opponent_team_id": "opponent_id",
    "home_away": "home_away",
    "minutes": "minutes",
    "points": "pts",
    "field_goals_made": "fgm",
    "field_goals_attempted": "fga",
    "three_point_field_goals_made": "fg3m",
    "three_point_field_goals_attempted": "fg3a",
    "free_throws_made": "ftm",
    "free_throws_attempted": "fta",
    "offensive_rebounds": "oreb",
    "defensive_rebounds": "dreb",
    "rebounds": "reb",
    "assists": "ast",
    "steals": "stl",
    "blocks": "blk",
    "turnovers": "tov",
    "fouls": "pf",
    "starter": "starter",
    "ejected": "ejected",
    "did_not_play": "did_not_play",
}

BOX_COLS = ("pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
            "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf")

PLAYER_GAME_COLS = ("game_id", "date", "season", "season_type", "team_id",
                    "opponent_id", "home", "neutral", "spine",
                    "athlete_id", "name", "pos", "played", "starter", "ejected",
                    "minutes", "team_minutes", "min_share") + BOX_COLS

ABSENCE_COLS = ("game_id", "date", "season", "team_id", "athlete_id", "name",
                "trailing_min_share", "trailing_games", "trailing_rank",
                "top3", "consecutive_games_missed_so_far", "absence_streak_len",
                "returned_later_that_season", "permanent", "absence_type",
                "team_game_no", "team_games_left")


# --------------------------------------------------------------------------- build


def build_player_games(seasons=SEASONS, raw_dir: Path = G.RAW,
                       games: pd.DataFrame | None = None,
                       out: Path | None = PLAYER_GAMES_PATH,
                       verbose: bool = True) -> pd.DataFrame:
    """Tidy player game log for `seasons`, one row per (game_id, athlete_id).

    Keeps **both** appearances and listed DNPs (`played` tells them apart), and
    keeps games against non-D1 opponents (`spine = False`) because a team's
    trailing rotation runs through its guarantee games too. `date` comes from
    `games.parquet` where the game is on the spine and from the raw
    `game_date` otherwise.
    """
    if games is None:
        games = G.load()
    spine = games[["game_id", "date", "neutral"]].copy()

    out_frames = []
    for season in seasons:
        path = Path(raw_dir) / f"player_box_{season}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path, columns=list(_RAW_RENAME)).rename(columns=_RAW_RENAME)

        # ESPN carries a handful of null athlete ids (anonymous "team" rows) and a
        # handful of double listings per season; keep the fuller of each pair.
        df = df[df["athlete_id"].notna()].copy()
        df["did_not_play"] = df["did_not_play"].fillna(False).astype(bool)
        df["played"] = (~df["did_not_play"]) & df["minutes"].notna()
        df = (df.sort_values(["game_id", "athlete_id", "played", "minutes"],
                             ascending=[True, True, False, False])
                .drop_duplicates(["game_id", "athlete_id"], keep="first"))

        df["minutes"] = df["minutes"].where(df["played"])
        df["home"] = df["home_away"].eq("home")
        for c in ("starter", "ejected"):
            df[c] = df[c].fillna(False).astype(bool)

        # team minutes actually logged in that game - the denominator of min_share
        tm = (df.loc[df["played"]].groupby(["game_id", "team_id"])["minutes"]
                .sum().rename("team_minutes"))
        df = df.merge(tm, on=["game_id", "team_id"], how="left")
        df["team_minutes"] = df["team_minutes"].fillna(0.0)
        df["min_share"] = np.where(df["team_minutes"] > 0,
                                   df["minutes"] / df["team_minutes"], np.nan)

        df = df.merge(spine, on="game_id", how="left")
        df["spine"] = df["date"].notna()
        df["date"] = df["date"].fillna(pd.to_datetime(df["raw_date"]))
        df["neutral"] = df["neutral"].astype("boolean").fillna(False).astype(bool)

        df["athlete_id"] = df["athlete_id"].astype("int64")
        for c in ("game_id", "team_id", "opponent_id"):
            df[c] = df[c].astype("int64")
        for c in ("season", "season_type"):
            df[c] = df[c].astype("int16")
        for c in ("minutes", "team_minutes", "min_share") + BOX_COLS:
            df[c] = df[c].astype("float32")

        out_frames.append(df[list(PLAYER_GAME_COLS)])
        if verbose:
            print(f"  {season}: {len(df):>7,} player-games, "
                  f"{df['spine'].mean() * 100:5.2f} % on the game spine")

    pg = pd.concat(out_frames, ignore_index=True)
    pg = pg.sort_values(["season", "team_id", "date", "game_id", "athlete_id"],
                        ignore_index=True)
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        pg.to_parquet(out, index=False)
        if verbose:
            print(f"wrote {out}  ({len(pg):,} rows, "
                  f"{Path(out).stat().st_size / 1e6:.1f} MB)")
    return pg


def load_player_games(path: Path = PLAYER_GAMES_PATH, columns=None) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not built - run `cd src && python3 -m hoops.exp.foresight build`")
    return pd.read_parquet(path, columns=columns)


# ------------------------------------------------------------------ rotation math


def rotation_from_log(team_log: pd.DataFrame, as_of, window_games: int = WINDOW_GAMES,
                      min_share: float = 0.0, min_games: int = 0) -> pd.DataFrame:
    """Trailing minute shares from one team's player-game log. **Leak-free.**

    `team_log` needs `date, game_id, athlete_id, minutes, played` and, if present,
    `name` and `team_minutes`; rows for other teams must already be removed.
    Only games **strictly before** `as_of` count, and only the most recent
    `window_games` of them.

    Returns `athlete_id, name, min_share, games_played, minutes, last_seen`,
    sorted by `min_share` descending. `min_share` divides a player's minutes in
    the window by the team's total logged minutes in the same window, so the
    column sums to 1 across a full roster.
    """
    as_of = pd.Timestamp(as_of)
    log = team_log[team_log["date"] < as_of]
    if log.empty:
        return _empty_rotation()

    gids = (log[["game_id", "date"]].drop_duplicates()
               .sort_values(["date", "game_id"])["game_id"].to_numpy())
    keep = gids[-window_games:] if window_games else gids
    log = log[log["game_id"].isin(keep)]
    played = log[log["played"].to_numpy(dtype=bool)]
    if played.empty:
        return _empty_rotation()

    denom = float(played["minutes"].sum())
    out = (played.groupby("athlete_id")
                 .agg(minutes=("minutes", "sum"),
                      games_played=("game_id", "nunique"),
                      last_seen=("date", "max"))
                 .reset_index())
    if "name" in log.columns:
        names = (played.sort_values("date").groupby("athlete_id")["name"].last()
                       .rename("name"))
        out = out.merge(names, on="athlete_id", how="left")
    else:
        out["name"] = pd.NA
    out["min_share"] = out["minutes"] / denom if denom > 0 else np.nan
    out = out[["athlete_id", "name", "min_share", "games_played", "minutes", "last_seen"]]
    out = out[(out["min_share"] >= min_share) & (out["games_played"] >= min_games)]
    return out.sort_values(["min_share", "athlete_id"], ascending=[False, True],
                           kind="mergesort", ignore_index=True)


def _empty_rotation() -> pd.DataFrame:
    return pd.DataFrame({"athlete_id": pd.Series(dtype="int64"),
                         "name": pd.Series(dtype="object"),
                         "min_share": pd.Series(dtype="float64"),
                         "games_played": pd.Series(dtype="int64"),
                         "minutes": pd.Series(dtype="float64"),
                         "last_seen": pd.Series(dtype="datetime64[ns]")})


# ------------------------------------------------------------------ absence build


def absences_from_log(player_games: pd.DataFrame,
                      window_games: int = WINDOW_GAMES,
                      min_share: float = ROTATION_MIN_SHARE,
                      min_games: int = ROTATION_MIN_GAMES,
                      spine_only: bool = True,
                      include_present: bool = False,
                      verbose: bool = False) -> pd.DataFrame:
    """The star-out catalog for a player-game log of any size.

    For every (team, game) the trailing rotation is recomputed as of that game's
    date - strictly earlier games only, so `trailing_min_share` and
    `trailing_games` are **leak-free** - and every rotation player who did not
    appear is emitted as a row. Knowing that he did not appear is the leak; see
    the module docstring.

    Non-spine games (vs non-D1) take part in the trailing window and in the
    consecutive-missed counter but get no rows of their own when `spine_only`.

    `include_present=True` widens the output to the whole **rotation panel** -
    one row per (game, team, rotation player) whether or not he played, with an
    extra `absent` column. That is the denominator for absence-rate statistics;
    it is ~60x larger than the catalog and is not persisted.
    """
    need = {"game_id", "date", "season", "team_id", "athlete_id", "minutes", "played"}
    missing = need - set(player_games.columns)
    if missing:
        raise ValueError(f"player_games is missing {sorted(missing)}")

    rows = []
    gb = player_games.groupby(["season", "team_id"], sort=True)
    for i, ((season, team_id), log) in enumerate(gb):
        if verbose and i % 500 == 0:
            print(f"  ...{i} team-seasons")
        rows.append(_absences_one_team(log, int(season), int(team_id), window_games,
                                       min_share, min_games, spine_only,
                                       include_present))
    rows = [r for r in rows if r is not None and len(r)]
    cols = list(ABSENCE_COLS) + (["absent"] if include_present else [])
    if not rows:
        return pd.DataFrame({c: pd.Series(dtype="float64") for c in cols})
    out = pd.concat(rows, ignore_index=True)
    return out.sort_values(["season", "date", "game_id", "team_id",
                            "trailing_min_share"],
                           ascending=[True, True, True, True, False],
                           ignore_index=True)[cols]


def _absences_one_team(log: pd.DataFrame, season: int, team_id: int,
                       window_games: int, min_share: float, min_games: int,
                       spine_only: bool, include_present: bool = False):
    """One team-season, as an (athletes x games) minutes matrix. Vectorized."""
    gkey = (log[["game_id", "date", "spine"]].drop_duplicates("game_id")
               .sort_values(["date", "game_id"], ignore_index=True)
            if "spine" in log.columns else
            log[["game_id", "date"]].drop_duplicates("game_id")
               .sort_values(["date", "game_id"], ignore_index=True).assign(spine=True))
    n_g = len(gkey)
    if n_g == 0:
        return None
    gidx = pd.Series(np.arange(n_g), index=gkey["game_id"].to_numpy())

    ath = np.sort(log["athlete_id"].unique())
    aidx = pd.Series(np.arange(len(ath)), index=ath)
    n_a = len(ath)

    r = aidx.reindex(log["athlete_id"].to_numpy()).to_numpy()
    c = gidx.reindex(log["game_id"].to_numpy()).to_numpy()
    played = log["played"].to_numpy(dtype=bool)
    mins = np.nan_to_num(log["minutes"].to_numpy(dtype="float64"))

    M = np.zeros((n_a, n_g))                       # minutes, 0 when absent/DNP
    P = np.zeros((n_a, n_g), dtype=bool)           # appeared
    M[r, c] = np.where(played, mins, 0.0)
    P[r, c] = played

    T = M.sum(axis=0)                              # team minutes per game
    # trailing cumulative sums with a leading zero column -> O(1) window sums
    CM = np.concatenate([np.zeros((n_a, 1)), np.cumsum(M, axis=1)], axis=1)
    CP = np.concatenate([np.zeros((n_a, 1)), np.cumsum(P, axis=1)], axis=1)
    CT = np.concatenate([[0.0], np.cumsum(T)])

    g = np.arange(n_g)
    hi = g                                          # games strictly before g
    lo = np.maximum(0, g - window_games)
    win_min = CM[:, hi] - CM[:, lo]                 # (A, G)
    win_gp = CP[:, hi] - CP[:, lo]
    win_tm = CT[hi] - CT[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        S = np.where(win_tm > 0, win_min / np.where(win_tm > 0, win_tm, 1), 0.0)

    rotation = (S >= min_share) & (win_gp >= min_games)
    absent = rotation & ~P
    if spine_only:
        rotation = rotation & gkey["spine"].to_numpy(dtype=bool)[None, :]
        absent &= gkey["spine"].to_numpy(dtype=bool)[None, :]
    ai, gi = np.nonzero(rotation if include_present else absent)
    if len(ai) == 0:
        return None

    # rank by trailing share among everyone with any trailing minutes, per game
    order = np.argsort(-S, axis=0, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(n_a)[:, None] + 1, axis=0)

    # consecutive misses ending at g, and the full length of that run
    nonP = ~P
    streak = np.zeros((n_a, n_g), dtype=np.int32)
    for j in range(n_g):
        prev = streak[:, j - 1] if j else 0
        streak[:, j] = np.where(nonP[:, j], prev + 1, 0)
    # run length of the run containing g: walk backwards for the forward part
    fwd = np.zeros((n_a, n_g), dtype=np.int32)
    for j in range(n_g - 1, -1, -1):
        nxt = fwd[:, j + 1] if j + 1 < n_g else 0
        fwd[:, j] = np.where(nonP[:, j], nxt + 1, 0)
    run_len = streak + fwd - np.where(nonP, 1, 0)

    # did he appear again later that season?
    fut = np.concatenate([np.cumsum(P[:, ::-1], axis=1)[:, ::-1][:, 1:],
                          np.zeros((n_a, 1))], axis=1)
    returned = fut[ai, gi] > 0

    names = (log.sort_values("date").groupby("athlete_id")["name"].last()
             if "name" in log.columns else None)
    dates = gkey["date"].to_numpy()
    gids = gkey["game_id"].to_numpy()

    tms = S[ai, gi]
    out = pd.DataFrame({
        "game_id": gids[gi],
        "date": dates[gi],
        "season": season,
        "team_id": team_id,
        "athlete_id": ath[ai],
        "name": (names.reindex(ath[ai]).to_numpy() if names is not None else None),
        "trailing_min_share": tms,
        "trailing_games": win_gp[ai, gi].astype("int32"),
        "trailing_rank": rank[ai, gi].astype("int32"),
        "consecutive_games_missed_so_far": streak[ai, gi],
        "absence_streak_len": run_len[ai, gi],
        "returned_later_that_season": returned,
        "team_game_no": (gi + 1).astype("int32"),
        "team_games_left": (n_g - 1 - gi).astype("int32"),
    })
    out["top3"] = out["trailing_rank"] <= 3
    out["permanent"] = ~out["returned_later_that_season"]
    out["absence_type"] = np.where(
        out["permanent"],
        np.where(out["team_games_left"] == 0, "season_over", "permanent"),
        np.where(out["absence_streak_len"] == 1, "one_off", "multi_game"))
    if include_present:
        out["absent"] = absent[ai, gi]
        out.loc[~out["absent"], ["consecutive_games_missed_so_far",
                                 "absence_streak_len"]] = 0
        out.loc[~out["absent"], "absence_type"] = "present"
    return out


def build_absences(player_games: pd.DataFrame | None = None,
                   out: Path | None = ABSENCES_PATH,
                   verbose: bool = True, **kw) -> pd.DataFrame:
    """Build `absences.parquet` from `player_games.parquet`."""
    if player_games is None:
        player_games = load_player_games(
            columns=["game_id", "date", "season", "team_id", "athlete_id", "name",
                     "played", "minutes", "spine"])
    ab = absences_from_log(player_games, verbose=verbose, **kw)
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        ab.to_parquet(out, index=False)
        if verbose:
            print(f"wrote {out}  ({len(ab):,} rows, "
                  f"{Path(out).stat().st_size / 1e6:.1f} MB)")
    return ab


def load_absences(path: Path = ABSENCES_PATH, columns=None) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not built - run `cd src && python3 -m hoops.exp.foresight absences`")
    return pd.read_parquet(path, columns=columns)


# ------------------------------------------------------------------- the accessor


class Foresight:
    """Lazy, per-season cached access to the availability tables.

    Three of the four accessors are a **deliberate leak** (see the module
    docstring): `dressed`, `dressed_minutes` and `expected_absences` all read the
    box score of the game being asked about. `rotation_before` does not and is
    legal at any clock.

    Construction is free; each season's slice of `player_games.parquet` is read
    on first touch (~0.3 s) and then held.
    """

    def __init__(self, player_games: pd.DataFrame | None = None,
                 absences: pd.DataFrame | None = None,
                 player_games_path: Path = PLAYER_GAMES_PATH,
                 absences_path: Path = ABSENCES_PATH):
        self._pg_path = Path(player_games_path)
        self._ab_path = Path(absences_path)
        self._pg_all = player_games
        self._ab_all = absences
        self._season_pg: dict[int, pd.DataFrame] = {}
        self._dressed: dict[int, dict] = {}        # season -> {game_id: {team: {ath: min}}}
        self._team_log: dict[tuple, pd.DataFrame] = {}
        self._game_season: pd.Series | None = None
        self._ab_by_season: dict[int, dict] = {}
        self._rot: dict[tuple, dict] = {}

    # ---------------------------------------------------------------- plumbing

    def _season_of_game(self, game_id: int) -> int:
        if self._game_season is None:
            if self._pg_all is not None:
                src = self._pg_all[["game_id", "season"]]
            else:
                src = pd.read_parquet(self._pg_path, columns=["game_id", "season"])
            src = src.drop_duplicates("game_id")
            self._game_season = pd.Series(src["season"].to_numpy(),
                                          index=src["game_id"].to_numpy())
        try:
            return int(self._game_season.loc[game_id])
        except KeyError:
            raise KeyError(f"game_id {game_id} has no player_box rows") from None

    def season_frame(self, season: int) -> pd.DataFrame:
        """The player-game log for one season (cached)."""
        season = int(season)
        if season not in self._season_pg:
            if self._pg_all is not None:
                df = self._pg_all[self._pg_all["season"] == season]
            else:
                df = pd.read_parquet(
                    self._pg_path,
                    columns=["game_id", "date", "season", "team_id", "athlete_id",
                             "name", "played", "minutes", "min_share", "spine"],
                    filters=[("season", "==", season)])
            self._season_pg[season] = df.reset_index(drop=True)
        return self._season_pg[season]

    # ------------------------------------------------- THE FORESIGHT CHANNEL

    def dressed_minutes(self, game_id: int) -> dict[int, dict[int, float]]:
        """**FORESIGHT ONLY.** `{team_id: {athlete_id: minutes}}` for the players
        who actually appeared in `game_id`. Players listed as DNP are absent from
        the dict entirely."""
        season = self._season_of_game(game_id)
        if season not in self._dressed:
            df = self.season_frame(season)
            df = df[df["played"].to_numpy(dtype=bool)]
            d: dict[int, dict[int, dict[int, float]]] = {}
            for gid, tid, aid, mn in zip(df["game_id"].to_numpy(),
                                         df["team_id"].to_numpy(),
                                         df["athlete_id"].to_numpy(),
                                         df["minutes"].to_numpy()):
                d.setdefault(int(gid), {}).setdefault(int(tid), {})[int(aid)] = float(mn)
            self._dressed[season] = d
        return self._dressed[season].get(int(game_id), {})

    def dressed(self, game_id: int) -> dict[int, set]:
        """**FORESIGHT ONLY.** `{team_id: {athlete_id, ...}}` - who actually played."""
        return {t: set(m) for t, m in self.dressed_minutes(game_id).items()}

    def expected_absences(self, game_id: int) -> pd.DataFrame:
        """**FORESIGHT ONLY.** The `absences.parquet` rows for `game_id` - the
        trailing-rotation players who did not play, both teams. Empty frame when
        the game had none."""
        season = self._season_of_game(game_id)
        if season not in self._ab_by_season:
            if self._ab_all is not None:
                ab = self._ab_all[self._ab_all["season"] == season]
            else:
                ab = pd.read_parquet(self._ab_path,
                                     filters=[("season", "==", season)])
            self._ab_by_season[season] = {k: v for k, v in ab.groupby("game_id")}
        hit = self._ab_by_season[season].get(int(game_id))
        if hit is None:
            cols = list(self._ab_all.columns) if self._ab_all is not None \
                else list(ABSENCE_COLS)
            return pd.DataFrame({c: pd.Series(dtype="object") for c in cols})
        return hit.reset_index(drop=True)

    def absent_share(self, game_id: int, team_id: int) -> float:
        """**FORESIGHT ONLY.** Sum of `trailing_min_share` over `team_id`'s absent
        rotation players in `game_id` - "how much of the rotation is missing", in
        minute-share units. 0.0 when nobody is out."""
        ab = self.expected_absences(game_id)
        if ab.empty:
            return 0.0
        return float(ab.loc[ab["team_id"] == team_id, "trailing_min_share"].sum())

    # ---------------------------------------------------- ALWAYS-LEGAL CHANNEL

    def team_log(self, team_id: int, season: int) -> pd.DataFrame:
        """One team-season's player-game rows, date-sorted (cached)."""
        key = (int(season), int(team_id))
        if key not in self._team_log:
            df = self.season_frame(season)
            self._team_log[key] = (df[df["team_id"] == int(team_id)]
                                   .sort_values(["date", "game_id"])
                                   .reset_index(drop=True))
        return self._team_log[key]

    def _rot_cache(self, team_id: int, season: int) -> dict:
        """Per team-season cumulative-minute arrays - the fast path behind
        `rotation_before`. Equivalent to `rotation_from_log`, which stays the
        readable reference implementation (and the two are tested against each
        other)."""
        key = (int(season), int(team_id))
        if key not in self._rot:
            log = self.team_log(team_id, season)
            if log.empty:
                self._rot[key] = {"n_g": 0}
                return self._rot[key]
            gk = (log[["game_id", "date"]].drop_duplicates("game_id")
                     .sort_values(["date", "game_id"], ignore_index=True))
            n_g = len(gk)
            ath = np.sort(log["athlete_id"].unique())
            r = pd.Series(np.arange(len(ath)), index=ath).reindex(
                log["athlete_id"].to_numpy()).to_numpy()
            c = pd.Series(np.arange(n_g), index=gk["game_id"].to_numpy()).reindex(
                log["game_id"].to_numpy()).to_numpy()
            played = log["played"].to_numpy(dtype=bool)
            mins = np.nan_to_num(log["minutes"].to_numpy(dtype="float64"))
            M = np.zeros((len(ath), n_g))
            P = np.zeros((len(ath), n_g), dtype=bool)
            M[r, c] = np.where(played, mins, 0.0)
            P[r, c] = played
            names = (log.sort_values("date").groupby("athlete_id")["name"].last()
                     .reindex(ath).to_numpy() if "name" in log.columns
                     else np.array([None] * len(ath), dtype=object))
            self._rot[key] = {
                "n_g": n_g,
                "dates": gk["date"].to_numpy(),
                "ath": ath,
                "names": names,
                "CM": np.concatenate([np.zeros((len(ath), 1)), np.cumsum(M, axis=1)], axis=1),
                "CP": np.concatenate([np.zeros((len(ath), 1), dtype=np.int64),
                                      np.cumsum(P, axis=1, dtype=np.int64)], axis=1),
                "CT": np.concatenate([[0.0], np.cumsum(M.sum(axis=0))]),
                "LAST": np.maximum.accumulate(
                    np.where(P, np.arange(n_g)[None, :], -1), axis=1),
            }
        return self._rot[key]

    def rotation_before(self, team_id: int, date, window_games: int = WINDOW_GAMES,
                        season: int | None = None, min_share: float = 0.0,
                        min_games: int = 0) -> pd.DataFrame:
        """**LEAK-FREE.** Minute shares over `team_id`'s last `window_games`
        completed games strictly before `date`, within that date's season.

        Returns `athlete_id, name, min_share, games_played, minutes, last_seen`,
        `min_share` descending. Empty frame before the team's first game of the
        season - callers need a preseason fallback for week 1. Guarantee games
        against non-D1 opponents count, because the minutes were real.
        """
        season = season_of(date) if season is None else int(season)
        cache = self._rot_cache(team_id, season)
        if not cache["n_g"]:
            return _empty_rotation()
        hi = int(np.searchsorted(cache["dates"], np.datetime64(pd.Timestamp(date)),
                                 side="left"))
        if hi == 0:
            return _empty_rotation()
        lo = max(0, hi - window_games) if window_games else 0
        win_min = cache["CM"][:, hi] - cache["CM"][:, lo]
        win_gp = cache["CP"][:, hi] - cache["CP"][:, lo]
        denom = cache["CT"][hi] - cache["CT"][lo]
        keep = win_gp > 0
        if not keep.any():
            return _empty_rotation()
        last_idx = cache["LAST"][keep, hi - 1]
        out = pd.DataFrame({
            "athlete_id": cache["ath"][keep],
            "name": cache["names"][keep],
            "min_share": (win_min[keep] / denom) if denom > 0 else np.nan,
            "games_played": win_gp[keep],
            "minutes": win_min[keep],
            "last_seen": cache["dates"][last_idx],
        })
        out = out[(out["min_share"] >= min_share) & (out["games_played"] >= min_games)]
        return out.sort_values(["min_share", "athlete_id"], ascending=[False, True],
                               kind="mergesort", ignore_index=True)

    def rotation_arrays_before(self, team_id: int, date,
                               window_games: int = WINDOW_GAMES,
                               season: int | None = None) -> dict:
        """**LEAK-FREE**, and ~20x faster than `rotation_before` because it skips
        the DataFrame: `{"athlete_id": int64[], "min_share": float64[],
        "games_played": int64[], "minutes": float64[]}`, same filter and order.
        For hot per-game loops (a 13-season walk-forward is ~134 k calls)."""
        season = season_of(date) if season is None else int(season)
        cache = self._rot_cache(team_id, season)
        empty = {"athlete_id": np.empty(0, dtype="int64"),
                 "min_share": np.empty(0), "games_played": np.empty(0, dtype="int64"),
                 "minutes": np.empty(0)}
        if not cache["n_g"]:
            return empty
        hi = int(np.searchsorted(cache["dates"], np.datetime64(pd.Timestamp(date)),
                                 side="left"))
        if hi == 0:
            return empty
        lo = max(0, hi - window_games) if window_games else 0
        win_min = cache["CM"][:, hi] - cache["CM"][:, lo]
        win_gp = cache["CP"][:, hi] - cache["CP"][:, lo]
        denom = cache["CT"][hi] - cache["CT"][lo]
        keep = np.nonzero(win_gp > 0)[0]
        share = win_min[keep] / denom if denom > 0 else np.full(len(keep), np.nan)
        order = np.lexsort((cache["ath"][keep], -share))
        return {"athlete_id": cache["ath"][keep][order],
                "min_share": share[order],
                "games_played": win_gp[keep][order],
                "minutes": win_min[keep][order]}

    def rotation_matrix_before(self, team_ids, date, **kw) -> pd.DataFrame:
        """`rotation_before` for several teams at once; adds a `team_id` column."""
        out = []
        for t in team_ids:
            r = self.rotation_before(int(t), date, **kw)
            r.insert(0, "team_id", int(t))
            out.append(r)
        return (pd.concat(out, ignore_index=True) if out
                else _empty_rotation().assign(team_id=pd.Series(dtype="int64")))


_DEFAULT: Foresight | None = None


def default() -> Foresight:
    """Process-wide `Foresight` singleton, built on first use."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Foresight()
    return _DEFAULT


def dressed(game_id: int) -> dict[int, set]:
    """**FORESIGHT ONLY.** See `Foresight.dressed`."""
    return default().dressed(game_id)


def dressed_minutes(game_id: int) -> dict[int, dict[int, float]]:
    """**FORESIGHT ONLY.** See `Foresight.dressed_minutes`."""
    return default().dressed_minutes(game_id)


def expected_absences(game_id: int) -> pd.DataFrame:
    """**FORESIGHT ONLY.** See `Foresight.expected_absences`."""
    return default().expected_absences(game_id)


def rotation_before(team_id: int, date, window_games: int = WINDOW_GAMES,
                    **kw) -> pd.DataFrame:
    """**LEAK-FREE.** See `Foresight.rotation_before`."""
    return default().rotation_before(team_id, date, window_games=window_games, **kw)


# ------------------------------------------------------------------- statistics


def season_stats(absences: pd.DataFrame | None = None,
                 games: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-season absence rates over team-games (2 rows per game)."""
    if absences is None:
        absences = load_absences()
    if games is None:
        games = G.load()
    tg = pd.concat([games[["game_id", "season"]].assign(team_id=games["home_id"]),
                    games[["game_id", "season"]].assign(team_id=games["away_id"])],
                   ignore_index=True)
    any_abs = absences.groupby(["game_id", "team_id"]).size().rename("n_abs")
    top3 = (absences[absences["top3"]].groupby(["game_id", "team_id"]).size()
            .rename("n_top3"))
    share = (absences.groupby(["game_id", "team_id"])["trailing_min_share"].sum()
             .rename("abs_share"))
    tg = tg.join(any_abs, on=["game_id", "team_id"]).join(
        top3, on=["game_id", "team_id"]).join(share, on=["game_id", "team_id"])
    tg[["n_abs", "n_top3", "abs_share"]] = tg[["n_abs", "n_top3", "abs_share"]].fillna(0)
    out = tg.groupby("season").agg(
        team_games=("game_id", "size"),
        pct_any=("n_abs", lambda s: 100 * (s > 0).mean()),
        pct_top3=("n_top3", lambda s: 100 * (s > 0).mean()),
        pct_two_plus=("n_abs", lambda s: 100 * (s >= 2).mean()),
        mean_abs_share=("abs_share", "mean"),
        absences=("n_abs", "sum"))
    return out.round(3)


def share_decile_stats(panel: pd.DataFrame | None = None,
                       player_games: pd.DataFrame | None = None,
                       bins=None) -> pd.DataFrame:
    """Absence rate by trailing minute-share bucket.

    Needs the **rotation panel** (`absences_from_log(..., include_present=True)`),
    not the catalog, because the catalog has no present rows. Buckets are fixed
    minute-share bands rather than empirical deciles so the table is comparable
    across seasons.
    """
    if panel is None:
        if player_games is None:
            player_games = load_player_games(
                columns=["game_id", "date", "season", "team_id", "athlete_id",
                         "name", "played", "minutes", "spine"])
        panel = absences_from_log(player_games, include_present=True)
    if bins is None:
        bins = [0.10, 0.125, 0.15, 0.175, 0.20, 0.225, 0.25, 1.0]
    b = pd.cut(panel["trailing_min_share"], bins, right=False)
    out = panel.groupby(b, observed=True).agg(
        player_games=("absent", "size"),
        absences=("absent", "sum"),
        mean_share=("trailing_min_share", "mean"))
    out["absence_rate_pct"] = 100 * out["absences"] / out["player_games"]
    return out.round(3)


def _cli(argv=None):
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else "build"
    if cmd == "build":
        build_player_games()
    elif cmd == "absences":
        build_absences()
    elif cmd == "stats":
        print(season_stats().to_string())
        print()
        print(share_decile_stats().to_string())
    else:
        raise SystemExit(f"usage: python3 -m hoops.exp.foresight [build|absences|stats]")


if __name__ == "__main__":
    _cli()
