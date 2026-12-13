"""Feature plumbing for `stackratings` - the wisdom-of-the-raters stack.

Three jobs, none of them modelling:

1. **Massey composite, as of a date.** `Store.massey_asof` serves only the
   *consensus* file (`consensus_rank`, `massey_mean`, ...). The per-system
   archive lives beside it in `massey_composite_<season>.parquet`, 64-84 columns
   of **ranks** - one column per rating system, 156 distinct codes over
   2010-2023. The store does not expose it, so this module reads it, and
   re-implements the store's own clock guard (`_guard`) so that the only rows it
   can ever see are weekly snapshots dated **strictly before** the date asked for,
   from a season **no later than** the test season.

2. **Rank -> strength.** The archive stores ranks, not ratings, so "standardize
   within week" means inverting the rank: a team ranked `r` of `N` in week `w`
   gets `z = -Phi^-1((r - 0.5)/N)`, i.e. the strength a normally distributed
   league would need to sit at that rank. Rank 1 of 351 -> +3.0, median -> 0.
   This puts every system - 25-team polls and 363-team computer ratings alike -
   on one scale, which is the per-system calibration the brief asks for.

3. **As-of team form.** Opponent-adjusted margin ratings, adjusted offence /
   defence levels and tempo, all from games and box scores strictly before a
   date. These are the only features that survive the Massey cliff of 2023.

Line-derived systems
--------------------
See `LINE_DERIVED` below. The short version: the archive stores *ranks*, so no
column can literally be a point spread, and a name/URL scan of all 156 systems
turns up no sportsbook; four commercial handicapping services are dropped anyway.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..store import AsOfError, season_of

# --------------------------------------------------------------------------
# the Massey composite archive
# --------------------------------------------------------------------------

#: non-system columns of `massey_composite_<season>.parquet`
META_COLS = ("season", "as_of", "week", "team", "conf", "record", "consensus_rank",
             "massey_mean", "massey_median", "massey_stdev", "n_ranked", "n_systems")

#: first and last season with a composite file on disk. Massey retired the
#: weekly archive after 2023 - this is the cliff the model has to survive.
MASSEY_FIRST, MASSEY_LAST = 2010, 2023

#: Systems excluded as market-derived or market-adjacent.
#:
#: A name/URL scan of all 156 codes in `massey_systems.parquet` for
#: `vegas|odds|spread|line|book|bet|sportsbook|wager|pick|handicap|pinnacle|
#: bovada|draftking|fanduel|gambl|money` returns **no sportsbook and no
#: spread-named system** - Massey's basketball composite, unlike his football
#: one, carries no "Vegas" column. The archive also stores *ranks*, not ratings,
#: so a column structurally cannot be a point spread.
#:
#: These four are dropped regardless, because they are commercial handicapping
#: services whose published power numbers are sold to bettors and could be
#: anchored to, or fitted against, market prices:
#:
#: * `DUN` - Dunkel Index (dunkelindex.com), a paid handicapping service
#: * `PIG` - Pigskin / powerratings.com, a paid handicapping service
#: * `SFX` - Stat Fox (statfox.com), a paid handicapping service
#: * `PMC` - Prediction Machine (predictionmachine.com), sells picks
#:
#: `TMR` / `TRP` (TeamRankings) are **kept**: `docs/reports/harness.md` §1
#: already adjudicates TeamRankings as a model projection rather than a price,
#: and excludes it from the line baseline for exactly that reason.
LINE_DERIVED = ("DUN", "PIG", "SFX", "PMC")

#: `spread(?!sheet)` because the one hit a naive pattern gets across all 156
#: systems is Singer's Google *spreadsheet* URL, which is not a point spread.
_BOOK_PAT = re.compile(
    r"vegas|odds|spread(?!sheet)|sportsbook|wager|handicap|pinnacle|bovada|"
    r"draftking|fanduel|westgate|gambl|betting|bookmaker", re.I)


def scan_systems(raw: Path) -> pd.DataFrame:
    """One row per Massey system code: name, URL, seasons present, book-word flag.

    Pure metadata (no ratings, no dates that matter), used by the report and the
    tests to show that the exclusion list was derived rather than guessed.
    """
    p = Path(raw) / "ratings" / "massey_systems.parquet"
    if not p.exists():
        return pd.DataFrame(columns=["code", "name", "url", "first", "last", "book_word"])
    s = pd.read_parquet(p)
    out = (s.groupby("code")
            .agg(name=("name", "last"), url=("url", "last"),
                 first=("season", "min"), last=("season", "max"))
            .reset_index())
    txt = out["name"].fillna("") + " " + out["url"].fillna("")
    out["book_word"] = txt.str.contains(_BOOK_PAT)
    out["excluded"] = out["code"].isin(LINE_DERIVED)
    return out


class MasseyArchive:
    """Weekly per-system rank snapshots, served as-of and converted to strength.

    One instance per run; caches each season's composite file and each resolved
    (season, as_of) snapshot's z-matrix.
    """

    def __init__(self, raw: Path, exclude=LINE_DERIVED):
        self.raw = Path(raw)
        self.exclude = tuple(exclude)
        self._files: dict[int, pd.DataFrame] = {}
        self._snap: dict[tuple, pd.DataFrame] = {}
        self._codes: tuple[str, ...] | None = None

    # -- the clock guard, copied from Store so reading outside the store is still safe
    @staticmethod
    def _guard(store, date) -> pd.Timestamp:
        ts = pd.Timestamp(date).normalize()
        if store.now is not None and ts > store.now:
            raise AsOfError(f"massey composite asked as of {ts.date()} but the window "
                            f"opened {store.now.date()}")
        return ts

    def codes(self) -> tuple[str, ...]:
        """Every system code the archive ever carries, minus the excluded ones."""
        if self._codes is None:
            s = self.raw / "ratings" / "massey_systems.parquet"
            if s.exists():
                all_codes = sorted(set(pd.read_parquet(s, columns=["code"])["code"].dropna()))
            else:
                all_codes = []
            self._codes = tuple(c for c in all_codes if c not in self.exclude)
        return self._codes

    def _file(self, season: int) -> pd.DataFrame:
        if season not in self._files:
            p = self.raw / "ratings" / f"massey_composite_{season}.parquet"
            if not p.exists():
                self._files[season] = pd.DataFrame(columns=list(META_COLS))
            else:
                df = pd.read_parquet(p)
                df["as_of"] = pd.to_datetime(df["as_of"]).dt.normalize()
                self._files[season] = df
        return self._files[season]

    def snapshot(self, store, date, team_map: dict) -> tuple[pd.DataFrame, bool]:
        """`(z-matrix, stale)` for the latest snapshot strictly before `date`.

        The frame is indexed by `espn_team_id` and carries `z_cons` (consensus)
        plus one `z_<CODE>` column per system that ranked anybody that week, each
        a normal-quantile strength as described in the module docstring. `stale`
        is True when the snapshot had to come from the *previous* season because
        the current one has not published a week yet (November), which the model
        feeds in as its own indicator.

        Returns an empty frame after season 2023 - check `len()`.
        """
        ts = self._guard(store, date)
        want = season_of(ts)
        if store.season is not None:
            want = min(want, int(store.season))
        for season in (want, want - 1):
            if season < MASSEY_FIRST or season > MASSEY_LAST:
                continue
            df = self._file(season)
            if df.empty or "as_of" not in df.columns:
                continue
            past = df["as_of"].notna() & (df["as_of"] < ts)
            if not past.any():
                continue
            as_of = df.loc[past, "as_of"].max()
            key = (season, as_of)
            if key not in self._snap:
                self._snap[key] = self._to_z(df[df["as_of"] == as_of], team_map)
            return self._snap[key], season != want
        return pd.DataFrame(), False

    def _to_z(self, snap: pd.DataFrame, team_map: dict) -> pd.DataFrame:
        """Rank columns -> normal-quantile strength, one row per ESPN team id."""
        snap = snap.copy()
        snap["espn_team_id"] = snap["team"].map(team_map)
        snap = snap.dropna(subset=["espn_team_id"])
        if snap.empty:
            return pd.DataFrame()
        n = float(len(snap))
        out = pd.DataFrame(index=pd.Index(snap["espn_team_id"].astype("int64"),
                                         name="espn_team_id"))
        cons = pd.to_numeric(snap["consensus_rank"], errors="coerce").to_numpy(float)
        out["z_cons"] = _rank_z(cons, n)
        out["z_mean"] = np.nan
        # how far apart the systems are on this team, in ranks - the crowd's own
        # uncertainty, which the model uses to discount the consensus.
        out["z_sd"] = pd.to_numeric(snap["massey_stdev"], errors="coerce").to_numpy(float)
        for c in snap.columns:
            if c in META_COLS or c == "espn_team_id" or c in self.exclude:
                continue
            r = pd.to_numeric(snap[c], errors="coerce").to_numpy(float)
            if np.isfinite(r).sum() < 10:
                continue
            out["z_" + c] = _rank_z(r, n)
        # Consensus in *strength* space rather than rank space: Massey's own
        # `consensus_rank` is the rank of the mean rank, which throws away the
        # top-end spread the quantile transform just recovered. Averaging the z's
        # keeps it, and is the better of the two in every dev season.
        sysz = [c for c in out.columns if c not in ("z_cons", "z_mean", "z_sd")]
        if sysz:
            out["z_mean"] = out[sysz].mean(axis=1, skipna=True)
        out = out[~out.index.duplicated()]
        return out[["z_cons", "z_mean", "z_sd"] + sysz]


def _rank_z(rank: np.ndarray, n: float) -> np.ndarray:
    """`-Phi^-1((r - 0.5)/n)`: rank 1 of n is the most positive, median is 0."""
    with np.errstate(invalid="ignore"):
        q = (rank - 0.5) / max(n, 2.0)
        z = -norm.ppf(np.clip(q, 1e-6, 1 - 1e-6))
    return np.where(np.isfinite(rank), z, np.nan)


# --------------------------------------------------------------------------
# as-of team form, from games and box scores
# --------------------------------------------------------------------------

def adjusted_ratings(g: pd.DataFrame, hca: float = 3.5, iters: int = 12,
                     k: float = 5.0, prior: pd.Series | None = None,
                     w: np.ndarray | None = None) -> pd.DataFrame:
    """Opponent-adjusted margin / offence / defence from completed games.

    Ridge-damped Massey-style fixed point: a team's rating is the mean of
    `(its margin) - (its home edge) + (opponent rating)` over its games, shrunk
    toward a `prior` by `k` pseudo-games - so `r = (sum + k * prior) / (n + k)`
    and a team with no games yet simply *is* its prior. That is what makes the
    rating usable in the first week of November instead of only in January.
    Twelve sweeps is well past convergence at this size. Returns one row per
    team id with

    * `net` - adjusted margin, in points per game, centred on the league
    * `off` / `def` - adjusted points scored / allowed, as deviations from the
      league mean (so `off - def` tracks `net`)
    * `gp` - games played, the maturity weight the model interacts with.
    """
    cols = ["net", "off", "def", "gp"]
    if g.empty:
        if prior is None or not len(prior):
            return pd.DataFrame(columns=cols).rename_axis("team_id")
        return pd.DataFrame({"net": prior.to_numpy(float), "off": 0.0, "def": 0.0,
                             "gp": 0.0}, index=prior.index.rename("team_id"))
    h = g["home_id"].to_numpy("int64")
    a = g["away_id"].to_numpy("int64")
    teams = np.unique(np.concatenate([h, a]))
    pos = {t: i for i, t in enumerate(teams)}
    hi = np.fromiter((pos[t] for t in h), dtype=np.int64, count=len(h))
    ai = np.fromiter((pos[t] for t in a), dtype=np.int64, count=len(a))
    n = len(teams)
    hs = g["home_score"].to_numpy(float)
    as_ = g["away_score"].to_numpy(float)
    hc = np.where(g["neutral"].to_numpy(bool), 0.0, hca)
    ww = np.ones(len(g)) if w is None else np.asarray(w, float)
    gp = (np.bincount(hi, weights=ww, minlength=n)
          + np.bincount(ai, weights=ww, minlength=n))
    lg_pts = float(np.concatenate([hs, as_]).mean())

    pri = np.zeros(n)
    if prior is not None and len(prior):
        pri = np.nan_to_num(prior.reindex(teams).to_numpy(float))

    def solve(y_home, y_away, sign, p0):
        """Fixed point for a two-sided additive rating; `sign` is -1 for defence."""
        r = p0.copy()
        for _ in range(iters):
            s = (np.bincount(hi, weights=ww * (y_home + sign * r[ai]), minlength=n)
                 + np.bincount(ai, weights=ww * (y_away + sign * r[hi]), minlength=n))
            r = (s + k * p0) / (gp + k)
            r -= r.mean()
        return r

    net = solve(hs - as_ - hc, as_ - hs + hc, +1, pri)
    z = np.zeros(n)
    off = solve(hs - lg_pts - hc / 2, as_ - lg_pts + hc / 2, -1, z)
    dff = solve(as_ - lg_pts + hc / 2, hs - lg_pts - hc / 2, -1, z)
    out = pd.DataFrame({"net": net, "off": off, "def": dff, "gp": gp.astype(float)},
                       index=pd.Index(teams, name="team_id"))
    if prior is not None and len(prior):
        extra = prior.index.difference(out.index)
        if len(extra):
            out = pd.concat([out, pd.DataFrame(
                {"net": prior.reindex(extra).to_numpy(float), "off": 0.0, "def": 0.0,
                 "gp": 0.0}, index=extra.rename("team_id"))])
    return out


def home_edge(g: pd.DataFrame, lg_hca: float = 3.5, k: float = 40.0) -> pd.Series:
    """Per-host home-court edge, as a deviation from the league's, shrunk by `k`.

    Residualise each game against an opponent-adjusted rating fitted on the same
    frame, then average the residual over the games a team *hosted*: altitude,
    travel and a genuinely hostile building show up here and nowhere else in the
    feature set. Fed previous seasons only, so it is constant within a season and
    can be cached.
    """
    if g.empty:
        return pd.Series(dtype=float)
    r = adjusted_ratings(g, hca=lg_hca)
    nn = g[~g["neutral"].to_numpy(bool)]
    if nn.empty:
        return pd.Series(dtype=float)
    rh = r["net"].reindex(nn["home_id"].to_numpy("int64")).to_numpy(float)
    ra = r["net"].reindex(nn["away_id"].to_numpy("int64")).to_numpy(float)
    resid = ((nn["home_score"] - nn["away_score"]).to_numpy(float)
             - np.nan_to_num(rh - ra) - lg_hca)
    d = pd.DataFrame({"team_id": nn["home_id"].to_numpy("int64"), "r": resid})
    agg = d.groupby("team_id")["r"].agg(["sum", "size"])
    return (agg["sum"] / (agg["size"] + k)).rename("hca")


BOX_COLS = ("game_id", "team_id", "game_date", "team_score", "opponent_team_score",
            "field_goals_attempted", "offensive_rebounds",
            "turnovers", "free_throws_attempted")


def possessions_before(store, date, season: int) -> pd.DataFrame:
    """Per-team, per-game possession estimates from box scores before `date`.

    `poss = FGA - OREB + TO + 0.475 * FTA`. ESPN's own `sc_poss` column is not
    this (it averages 9.4) and is absent from the 2024+ schema, so it is not used.
    """
    try:
        b = store.team_box_before(date, [season], list(BOX_COLS))
    except Exception:
        return pd.DataFrame()
    if b.empty or "field_goals_attempted" not in b.columns:
        return pd.DataFrame()
    poss = (b["field_goals_attempted"].astype(float)
            - b["offensive_rebounds"].astype(float)
            + b["turnovers"].astype(float)
            + 0.475 * b["free_throws_attempted"].astype(float))
    return pd.DataFrame({"game_id": b["game_id"].astype("int64"),
                         "team_id": b["team_id"].astype("int64"),
                         "poss": poss.to_numpy(float)}).dropna()


def tempo_before(pos: pd.DataFrame) -> pd.DataFrame:
    """Rolling possessions per game per team, from `possessions_before` output.

    Returns `poss` indexed by `team_id`, plus the league mean as `.attrs["lg"]`.
    """
    if pos is None or pos.empty:
        out = pd.DataFrame({"poss": []}, index=pd.Index([], name="team_id", dtype="int64"))
        out.attrs["lg"] = np.nan
        return out
    out = pos.groupby("team_id")[["poss"]].mean()
    out.attrs["lg"] = float(pos["poss"].mean())
    return out


def efficiency_ratings(g: pd.DataFrame, pos: pd.DataFrame, k: float = 6.0,
                       prior: pd.Series | None = None) -> pd.DataFrame:
    """Opponent-adjusted net points per 100 possessions, as-of.

    Adjusted *margin* conflates how well a team plays with how fast it plays:
    a 10-point win in 55 possessions is a better performance than the same win in
    80. Dividing each game's margin by its possession count before running the
    same fixed point separates them, which is the one place a box score earns its
    keep in a ratings-stacking model. Game possessions are the mean of the two
    teams' estimates (they face the same number, up to rounding).
    """
    if g.empty or pos is None or pos.empty:
        return pd.DataFrame()
    gp = pos.groupby("game_id")["poss"].mean()
    p = gp.reindex(g["game_id"].to_numpy("int64")).to_numpy(float)
    ok = np.isfinite(p) & (p > 40)
    if ok.sum() < 25:
        return pd.DataFrame()
    g = g.loc[ok]
    eff = 100.0 * (g["home_score"] - g["away_score"]).to_numpy(float) / p[ok]
    base = 100.0
    g2 = g.assign(home_score=base + eff, away_score=base)
    return adjusted_ratings(g2, hca=100.0 * 3.5 / float(np.nanmean(p[ok])),
                            k=k, prior=prior)


def torvik_sked_index(store, season: int) -> pd.DataFrame:
    """Torvik's **pregame** projection keyed by (date, unordered ESPN pair).

    Same join as `models/b_torvik_sked.py`: `matchup` reads "team1 at team2", so
    team2 hosts, and at neutral sites ESPN's home/away pick is arbitrary - hence
    the unordered pair plus a `_h` column to orient with.
    """
    t = store.torvik_sked(season)
    t = t.dropna(subset=["home_id", "away_id", "pre_home_pts", "pre_away_pts"])
    if t.empty:
        return pd.DataFrame(columns=["game_date", "_lo", "_hi", "_h",
                                     "pre_home_pts", "pre_away_pts"])
    h = t["home_id"].astype("int64")
    a = t["away_id"].astype("int64")
    t = t.assign(_lo=np.minimum(h, a), _hi=np.maximum(h, a), _h=h)
    return (t[["game_date", "_lo", "_hi", "_h", "pre_home_pts", "pre_away_pts"]]
            .drop_duplicates(["game_date", "_lo", "_hi"]))


# --------------------------------------------------------------------------
# ridge on accumulated normal equations
# --------------------------------------------------------------------------

class SeasonGram:
    """Per-season `X'X` / `X'y` blocks, so a refit is a 180x180 solve.

    The walk-forward fit is an expanding window, and normal equations are
    additive over rows - so rather than rebuilding a 90k x 180 design matrix at
    every one of ~250 windows (minutes of BLAS), each window's rows are folded
    into the Gram block for their season once, and a fit is
    `solve(sum_s w_s G_s + Lambda, sum_s w_s b_s)`. Keeping the blocks *per
    season* is what lets the fit weight recent seasons more heavily, and what
    guarantees that only seasons already complete (plus the current season's
    completed games) ever enter it.
    """

    def __init__(self, p: int):
        self.p = int(p)
        self.G: dict[int, np.ndarray] = {}
        self.b: dict[int, np.ndarray] = {}
        self.n: dict[int, float] = {}

    def add(self, season: int, X: np.ndarray, y: np.ndarray) -> None:
        season = int(season)
        if season not in self.G:
            self.G[season] = np.zeros((self.p, self.p))
            self.b[season] = np.zeros(self.p)
            self.n[season] = 0.0
        self.G[season] += X.T @ X
        self.b[season] += X.T @ y
        self.n[season] += float(len(y))

    def fit(self, seasons, alpha: np.ndarray, half_life: float | None = None,
            ref: int | None = None) -> tuple[np.ndarray, float]:
        """Ridge coefficients from the chosen seasons, plus the effective row count.

        `alpha` is a per-column penalty *rate*; the applied penalty is
        `n_eff * alpha`, so the amount of shrinkage is scale-free in the sample
        size. `half_life` (in seasons, relative to `ref`) down-weights the past.
        """
        G = np.zeros((self.p, self.p))
        b = np.zeros(self.p)
        n = 0.0
        for s in seasons:
            if s not in self.G:
                continue
            w = 1.0
            if half_life and ref is not None:
                w = 0.5 ** ((ref - int(s)) / float(half_life))
            G += w * self.G[s]
            b += w * self.b[s]
            n += w * self.n[s]
        if n < 1:
            return np.zeros(self.p), 0.0
        A = G + np.diag(alpha) * n
        try:
            w = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            w = np.linalg.lstsq(A, b, rcond=None)[0]
        return w, n
