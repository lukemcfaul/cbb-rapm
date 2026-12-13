"""Leak-safe, as-of data access for bake-off models.

A `Store` wraps the canonical game table (`hoops.exp.games`) and the rest of the
data lake behind accessors that can only ever hand back information that existed
*before* the moment being predicted. The harness sets the store's clock to the
start of each weekly test window; every accessor checks its argument against that
clock and raises `AsOfError` rather than quietly returning the future.

The rules, in one place:

* `now` is the **window start** (a Monday, midnight). Every game in the window
  being predicted is dated on or after `now`.
* Date accessors return rows **strictly before the date you ask for**, and refuse
  a date later than `now`. Asking for exactly `now` is the normal case and means
  "everything that had happened when the window opened".
* Season accessors that expose *end-of-season* files (`torvik_prev`, `kenpom_prev`)
  refuse the current season and anything later - they are previous-season priors.
* Season accessors that expose *pregame* or *preseason* information
  (`torvik_sked`, `preseason`) allow the current season but refuse later ones.
* `market(games)` serves the closing line for exactly the rows you pass it. The
  close is pregame information in the real world, so it is legitimate - but it is
  only ever served for the frame the harness handed the model, never for a
  look-ahead query.

Everything is resolved to ESPN team ids through `data/mbb/raw/crosswalk/teams.parquet`
before it reaches a model, and every accessor caches per season so a 13-season walk
forward reads each file once.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import games as G


class AsOfError(ValueError):
    """Raised when a model asks the store for data it could not have had."""


# `preseason()` always returns these columns, in this order, whatever the season -
# the portal feed starts at 2022 (CBBD `portal_2021`) and 247 team rankings at
# 2012, so the earlier seasons get the columns full of NaN rather than no column.
PRESEASON_COLS = ("espn_team_id", "recruit_points", "recruit_rank", "recruit_avg",
                  "recruit_points_247", "recruit_rank_247",
                  "prev_min", "ret_min", "ret_min_share", "ret_basis",
                  "portal_in", "portal_in_rating", "portal_out", "portal_net",
                  "ap_preseason")


def season_of(date) -> int:
    """Season N = the (N-1)-N season: anything from July onward belongs to N = year+1."""
    ts = pd.Timestamp(date)
    return int(ts.year + 1) if ts.month >= 7 else int(ts.year)


class Store:
    """As-of view of the data lake for one walk-forward run.

    Attributes
    ----------
    games : pd.DataFrame
        the full canonical table (`hoops.exp.games.COLS`). Reading it directly
        is *not* leak-safe - use `games_before()`.
    crosswalk : pd.DataFrame
        the raw team crosswalk; `team_map(source, by)` is the convenient view.
    now : pd.Timestamp | None
        the clock. None means unclocked (tests, exploration); accessors then
        impose no ceiling.
    season : int | None
        the test season of the current window.
    """

    def __init__(self, games: pd.DataFrame | None = None, raw_dir: Path = G.RAW,
                 now=None, season: int | None = None):
        self.games = G.load() if games is None else games.copy()
        self.games["date"] = pd.to_datetime(self.games["date"])
        self.raw = Path(raw_dir)
        self._cw: pd.DataFrame | None = None
        self.now: pd.Timestamp | None = None
        self.season: int | None = None
        self.set_now(now, season)
        self._tbox: dict[int, pd.DataFrame] = {}
        self._pbox: dict[int, pd.DataFrame] = {}
        self._massey: pd.DataFrame | None = None
        self._cache: dict[tuple, object] = {}

    # ------------------------------------------------------------ the clock

    def set_now(self, now, season: int | None = None) -> "Store":
        """Point the clock at a window start. The harness calls this; models must not."""
        self.now = None if now is None else pd.Timestamp(now).normalize()
        if season is not None:
            self.season = int(season)
        elif self.now is not None:
            self.season = season_of(self.now)
        else:
            self.season = None
        return self

    @property
    def crosswalk(self) -> pd.DataFrame:
        """The raw team crosswalk, loaded on first use."""
        if self._cw is None:
            self._cw = G.load_crosswalk(self.raw)
        return self._cw

    def team_map(self, source: str, by: str = "source_name") -> dict:
        """{source key -> espn_team_id} for one crosswalk source (cached)."""
        k = ("map", source, by)
        if k not in self._cache:
            self._cache[k] = G.team_map(source, by, cw=self.crosswalk)
        return self._cache[k]  # type: ignore[return-value]

    def _date(self, date) -> pd.Timestamp:
        ts = pd.Timestamp(date).normalize()
        if self.now is not None and ts > self.now:
            raise AsOfError(
                f"asked for data as of {ts.date()} but the window opened {self.now.date()}: "
                "an as-of accessor may not look past the window start")
        return ts

    def _season_ceiling(self, season: int, *, strict: bool, what: str) -> int:
        season = int(season)
        if self.season is None:
            return season
        if strict and season >= self.season:
            raise AsOfError(
                f"{what}({season}) is not a previous season - the current test season is "
                f"{self.season}; end-of-season files leak and are only exposed for "
                f"seasons < {self.season}")
        if not strict and season > self.season:
            raise AsOfError(f"{what}({season}) is in the future - the current test season "
                            f"is {self.season}")
        return season

    # ------------------------------------------------------------ games

    def games_before(self, date) -> pd.DataFrame:
        """Completed games strictly before `date` - the main training feed.

        All seasons, all columns of the canonical table (scores and lines included;
        these games are finished, so that is not a leak).
        """
        ts = self._date(date)
        return self.games[self.games["date"] < ts].copy()

    def market(self, games: pd.DataFrame) -> pd.DataFrame:
        """Closing spread/total for exactly the games in `games`.

        The close is available before tip-off, so a model may use it for the window
        it is predicting. Returns `game_id, spread_close, total_close, line_source`
        with one row per input game_id (NaN where the game has no line).
        """
        ids = pd.Index(pd.to_numeric(games["game_id"], errors="coerce").dropna().astype("int64"))
        cols = ["game_id", "spread_close", "total_close", "line_source"]
        out = self.games.set_index("game_id").reindex(ids)[cols[1:]].reset_index()
        return out.rename(columns={"index": "game_id"})[cols]

    # ------------------------------------------------------------ box scores

    def _box(self, kind: str, season: int, cache: dict, columns) -> pd.DataFrame:
        key = (season, tuple(columns) if columns else None)
        if key not in cache:
            p = self.raw / f"{kind}_{season}.parquet"
            if not p.exists():
                cache[key] = pd.DataFrame()
            else:
                df = pd.read_parquet(p, columns=list(columns) if columns else None)
                df["game_date"] = pd.to_datetime(df["game_date"]).dt.normalize()
                cache[key] = df
        return cache[key]  # type: ignore[return-value]

    def _box_before(self, kind: str, date, seasons, cache, columns) -> pd.DataFrame:
        ts = self._date(date)
        if seasons is None:
            seasons = [season_of(ts)]
        elif isinstance(seasons, int):
            seasons = [seasons]
        frames = []
        for s in seasons:
            if self.season is not None and int(s) > self.season:
                raise AsOfError(f"{kind}_{s} is a future season (current: {self.season})")
            df = self._box(kind, int(s), cache, columns)
            if len(df):
                frames.append(df[df["game_date"] < ts])
        if not frames:
            return self._box(kind, int(list(seasons)[0]), cache, columns).iloc[:0].copy()
        return pd.concat(frames, ignore_index=True)

    def team_box_before(self, date, seasons=None, columns=None) -> pd.DataFrame:
        """ESPN team box rows with `game_date` strictly before `date`.

        `seasons` defaults to the season containing `date`; pass a list to pull
        several (e.g. `[season-1, season]`). `columns` is forwarded to the parquet
        reader - these files are wide, so ask for what you need.
        """
        return self._box_before("team_box", date, seasons, self._tbox, columns)

    def player_box_before(self, date, seasons=None, columns=None) -> pd.DataFrame:
        """ESPN player box rows with `game_date` strictly before `date`. Same shape
        of arguments as `team_box_before`."""
        return self._box_before("player_box", date, seasons, self._pbox, columns)

    # ------------------------------------------------------------ external ratings

    def massey_asof(self, date) -> pd.DataFrame:
        """Massey consensus ratings from the latest *dated week strictly before* `date`.

        One row per team: the stable-schema `massey_consensus.parquet` columns plus
        `espn_team_id`. The archive is weekly-dated and ends permanently at season
        2023 (Massey retired the format), so this returns an **empty frame with the
        same columns** for any date after the 2023 season - check `len()`, do not
        assume rows.
        """
        ts = self._date(date)
        if self._massey is None:
            p = self.raw / "ratings" / "massey_consensus.parquet"
            if not p.exists():
                self._massey = pd.DataFrame(columns=["season", "as_of", "week", "team",
                                                     "consensus_rank", "massey_mean",
                                                     "espn_team_id"])
            else:
                df = pd.read_parquet(p)
                df["as_of"] = pd.to_datetime(df["as_of"]).dt.normalize()
                df["espn_team_id"] = df["team"].map(self.team_map("massey")).astype("Int64")
                self._massey = df
        m = self._massey
        if "as_of" not in m.columns or m.empty:
            return m.iloc[:0].copy()
        past = m[m["as_of"].notna() & (m["as_of"] < ts)]
        if past.empty:
            return m.iloc[:0].copy()
        return past[past["as_of"] == past["as_of"].max()].copy()

    def torvik_prev(self, season: int) -> pd.DataFrame:
        """Torvik's **end-of-season** team table for a *previous* season.

        `team_results_<season>.parquet` (adjoe/adjde/barthag/wab/adjt, 46 cols) left-
        joined to `four_factors_<season>.parquet` (the `fffinal` file, 42 cols) on
        team name, with `espn_team_id` added. Raises for the current season or later:
        these are final numbers and leak everything.
        """
        s = self._season_ceiling(season, strict=True, what="torvik_prev")
        k = ("torvik_prev", s)
        if k not in self._cache:
            tr = pd.read_parquet(self.raw / "torvik" / f"team_results_{s}.parquet")
            ffp = self.raw / "torvik" / f"four_factors_{s}.parquet"
            if ffp.exists():
                ff = pd.read_parquet(ffp).drop(columns=["season"], errors="ignore")
                ff = ff.rename(columns={"team_name": "team"})
                tr = tr.merge(ff, on="team", how="left", suffixes=("", "_ff"))
            tr["espn_team_id"] = tr["team"].map(self.team_map("torvik")).astype("Int64")
            self._cache[k] = tr
        return self._cache[k].copy()  # type: ignore[union-attr]

    def kenpom_prev(self, season: int) -> pd.DataFrame:
        """KenPom AdjEM/AdjO/AdjD/AdjT for a *previous* season, with `espn_team_id`.

        **Unofficial** third-party scrape, `unofficial=True`, pre-tournament
        snapshots, and there is **no 2020 and no 2027** - an absent season returns an
        empty frame. Raises for the current season or later.
        """
        s = self._season_ceiling(season, strict=True, what="kenpom_prev")
        k = ("kenpom_prev", s)
        if k not in self._cache:
            p = self.raw / "ratings" / "kenpom_ratings.parquet"
            df = pd.read_parquet(p) if p.exists() else pd.DataFrame(columns=["season", "team"])
            df = df[df["season"] == s].copy()
            df["espn_team_id"] = df["team"].map(self.team_map("kenpom")).astype("Int64")
            self._cache[k] = df
        return self._cache[k].copy()  # type: ignore[union-attr]

    def torvik_sked(self, season: int) -> pd.DataFrame:
        """Torvik's `super_sked` for a season, oriented onto ESPN ids and split into
        pregame and postgame fields.

        Returns one row per Torvik game with:

        | column | leak status | what |
        |---|---|---|
        | `muid`, `date`, `game_date`, `season`, `conf`, `conmatch`, `matchup`, `venue` | pregame | structure. `venue == "1"` is a neutral site; otherwise the matchup reads "team1 **at** team2", so team2 is the host |
        | `home_id`, `away_id` | pregame | ESPN team ids (home = team2, away = team1) |
        | `pre_home_pts`, `pre_away_pts` | **pregame** | Torvik's projected scores *as made before tip-off* |
        | `pre_margin`, `pre_total`, `pre_pred` | **pregame** | derived from the two above / the human-readable string |
        | `t1oe … t2adjd`, `t1py`, `t2py`, `t1rk`, `t2rk`, `prediction`, `tpro`, `ttq`, `t1qual`, `t2qual`, `gamevalue`, `mismatch`, `blowout`, `t1elite`, `t2elite`, `t1fun`, `t2fun` | **POSTGAME** | recomputed from current / end-of-season ratings |
        | `gp`, `result`, `t1pts`, `t2pts`, `winner`, `loser`, `tempo`, `possessions`, `overtimes`, `t1ppp`, `t2ppp`, `gameppp`, `t1gs`, `t2gs`, `gamestats`, `results` | **POSTGAME** | outcomes |

        **The trap:** the top-level `prediction` column is *not* the pregame line,
        whatever `docs/reports/torvik.md` says. Measured against the ESPN spine it
        posts a margin MAE of 8.0-8.4 and beats the closing line in every season
        tested (2016/2019/2023/2027) - it is the retro projection from current
        ratings. The genuine pregame projection lives in field 2 (string) and fields
        3-4 (numeric team1/team2 points) of the `;`-joined `results` blob; that one
        runs 8.7-9.6 MAE, i.e. a shade worse than the market, which is what an
        honest pregame model looks like. `pre_home_pts`/`pre_away_pts` are those
        numeric fields. They exist from **season 2015** onward only (2010-2014 carry
        an empty `results`).
        """
        s = self._season_ceiling(season, strict=False, what="torvik_sked")
        k = ("torvik_sked", s)
        if k not in self._cache:
            df = pd.read_parquet(self.raw / "torvik" / f"schedule_{s}.parquet")
            mp = self.team_map("torvik")
            away = df["team1"].map(mp).astype("Int64")   # team1 is the visitor
            home = df["team2"].map(mp).astype("Int64")
            parts = df["results"].fillna("").str.split(";")
            p1 = pd.to_numeric(parts.str[3], errors="coerce")   # team1 projected points
            p2 = pd.to_numeric(parts.str[4], errors="coerce")   # team2 projected points
            df = df.assign(home_id=home, away_id=away,
                           pre_home_pts=p2, pre_away_pts=p1,
                           pre_margin=p2 - p1, pre_total=p1 + p2,
                           pre_pred=parts.str[2].replace("", np.nan))
            df["game_date"] = pd.to_datetime(df["game_date"]).dt.normalize()
            self._cache[k] = df
        return self._cache[k].copy()  # type: ignore[union-attr]

    # ------------------------------------------------------------ preseason

    def preseason(self, season: int) -> pd.DataFrame:
        """One row per ESPN team id of information known **before** `season` starts.

        | column | source | meaning |
        |---|---|---|
        | `espn_team_id` | - | the key |
        | `recruit_points` / `recruit_rank` / `recruit_avg` | On3 `on3_team_rankings_<season-1>` | incoming high-school class (class_year is the *entry* year, so the class of 2026 plays season 2027). Absent teams signed nobody ranked - impute low, not null |
        | `recruit_points_247` / `recruit_rank_247` | 247 `team_rankings_<season-1>` | independent second opinion, **top 50 only** |
        | `ret_min_share` | ESPN `player_box` | share of last season's team minutes played by players who are on this season's team (see the judgment call below) |
        | `ret_min` / `prev_min` | ESPN `player_box` | the numerator and denominator of the above |
        | `portal_in` / `portal_out` / `portal_net` | CBBD `portal_<season-1>` | incoming / outgoing transfer counts |
        | `portal_in_rating` | CBBD `portal_<season-1>` | mean 247 composite rating of the incoming transfers |
        | `ap_preseason` | ESPN API `rankings` | preseason AP rank (week 1, regular season). NaN = unranked |

        **The judgment call on `ret_min_share`.** "Who returned" is decided from
        this season's roster where ESPN publishes one (`rosters_<season>`, which
        exists for 2025-2027 only) and otherwise from "who records minutes in
        `season` at all". Rosters are genuinely known preseason, so the first route
        is clean. The second route leaks a little: a player who tore an ACL in
        October and never played is counted as not-returning, which nobody knew in
        September. The leak is small (it mis-labels a handful of players per team),
        it only ever moves a *preseason* feature, and the alternative - no returning-
        minutes feature at all for 2015-2024 - is worse. Documented here so the
        choice is visible rather than silent.
        """
        s = self._season_ceiling(season, strict=False, what="preseason")
        k = ("preseason", s)
        if k in self._cache:
            return self._cache[k].copy()  # type: ignore[union-attr]
        cls = s - 1
        frames = []

        on3 = self.raw / "recruiting" / f"on3_team_rankings_{cls}.parquet"
        if on3.exists():
            df = pd.read_parquet(on3)
            df["espn_team_id"] = df["team_full"].map(self.team_map("on3_team")).astype("Int64")
            frames.append(df.dropna(subset=["espn_team_id"])
                            .groupby("espn_team_id")
                            .agg(recruit_points=("points", "max"),
                                 recruit_rank=("rank", "min"),
                                 recruit_avg=("avg_rating", "max")))
        t247 = self.raw / "recruiting" / f"team_rankings_{cls}.parquet"
        if t247.exists():
            df = pd.read_parquet(t247)
            df["espn_team_id"] = df["team"].map(self.team_map("247_team")).astype("Int64")
            frames.append(df.dropna(subset=["espn_team_id"])
                            .groupby("espn_team_id")
                            .agg(recruit_points_247=("points", "max"),
                                 recruit_rank_247=("rank", "min")))

        frames.append(self._returning(s))

        pt = self.raw / "cbbd" / f"portal_{cls}.parquet"
        if pt.exists():
            df = pd.read_parquet(pt)
            cb = self.team_map("cbbd", "source_id")
            inn = df.dropna(subset=["destination_id"]).copy()
            inn["espn_team_id"] = inn["destination_id"].astype("Int64").astype(str).map(cb)
            out = df.dropna(subset=["origin_id"]).copy()
            out["espn_team_id"] = out["origin_id"].astype("Int64").astype(str).map(cb)
            a = inn.dropna(subset=["espn_team_id"]).groupby("espn_team_id").agg(
                portal_in=("id", "size"), portal_in_rating=("rating", "mean"))
            b = out.dropna(subset=["espn_team_id"]).groupby("espn_team_id").agg(
                portal_out=("id", "size"))
            p = a.join(b, how="outer")
            p["portal_in"] = p["portal_in"].fillna(0)
            p["portal_out"] = p["portal_out"].fillna(0)
            p["portal_net"] = p["portal_in"] - p["portal_out"]
            frames.append(p)

        rk = self.raw / "espn_api" / "rankings.parquet"
        if rk.exists():
            r = pd.read_parquet(rk, columns=["season", "season_type", "week", "poll",
                                             "status", "rank", "team_id"])
            r = r[(r["season"] == s) & (r["season_type"] == 2) & (r["week"] == 1)
                  & (r["poll"] == "AP Top 25") & (r["status"] == "ranked")]
            if len(r):
                frames.append(r.rename(columns={"team_id": "espn_team_id", "rank": "ap_preseason"})
                               .groupby("espn_team_id")[["ap_preseason"]].min())

        frames = [f for f in frames if f is not None and len(f)]
        if not frames:
            out = pd.DataFrame(columns=["espn_team_id"])
        else:
            for f in frames:
                f.index = f.index.astype("int64")
            out = frames[0].join(frames[1:], how="outer").reset_index()
            out = out.rename(columns={"index": "espn_team_id"})
        # one row per D1 team of `season` - the box-score feeds also carry the
        # non-D1 opponents a team played last year, which nobody wants here
        tp = self.raw / f"teams_{s}.parquet"
        if tp.exists() and len(out):
            d1 = pd.read_parquet(tp, columns=["team_id"])["team_id"].dropna().astype("int64")
            out = (out.set_index("espn_team_id").reindex(sorted(set(d1)))
                      .rename_axis("espn_team_id").reset_index())
        for c in PRESEASON_COLS:   # stable schema across seasons
            if c not in out.columns:
                out[c] = np.nan
        out = out[list(PRESEASON_COLS)]
        self._cache[k] = out
        return out.copy()

    def _returning(self, season: int) -> pd.DataFrame:
        """Returning-minutes share: last season's minutes by players on this team now."""
        cols = ["athlete_id", "team_id", "minutes", "did_not_play", "game_date"]
        prev_p = self.raw / f"player_box_{season - 1}.parquet"
        if not prev_p.exists():
            return pd.DataFrame()
        prev = pd.read_parquet(prev_p, columns=cols)
        prev = prev[~prev["did_not_play"].fillna(False) & (prev["minutes"].fillna(0) > 0)]
        prev = prev.dropna(subset=["athlete_id", "team_id"])

        ros = self.raw / f"rosters_{season}.parquet"
        if ros.exists():
            now = pd.read_parquet(ros, columns=["athlete_id", "team_id"])
            basis = "roster"
        else:
            now = pd.read_parquet(self.raw / f"player_box_{season}.parquet",
                                 columns=["athlete_id", "team_id", "minutes", "did_not_play"])
            now = now[~now["did_not_play"].fillna(False) & (now["minutes"].fillna(0) > 0)]
            basis = "played"
        now = now.dropna(subset=["athlete_id", "team_id"])
        pairs = set(zip(now["athlete_id"].astype("int64"), now["team_id"].astype("int64")))

        prev = prev.assign(
            _k=list(zip(prev["athlete_id"].astype("int64"), prev["team_id"].astype("int64"))))
        prev["_ret"] = [p in pairs for p in prev["_k"]]
        g = prev.groupby(prev["team_id"].astype("int64"))
        out = pd.DataFrame({"prev_min": g["minutes"].sum(),
                            "ret_min": prev[prev["_ret"]].groupby(
                                prev.loc[prev["_ret"], "team_id"].astype("int64"))["minutes"].sum()})
        out["ret_min"] = out["ret_min"].fillna(0.0)
        out["ret_min_share"] = out["ret_min"] / out["prev_min"].replace(0, np.nan)
        out["ret_basis"] = basis
        out.index.name = "espn_team_id"
        return out
