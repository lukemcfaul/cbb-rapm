"""Pieces for the bottom-up roster model (`models/players.py`).

Nothing here touches the data lake directly - every frame arrives from a
`hoops.exp.store.Store` accessor. The module is three things:

1. **`score_ridge`** - team offence/defence effects from game scores, with an
   optional *prior mean* per team so the fit shrinks toward a roster projection
   instead of toward the league average.
2. **box aggregation** - per-40 rate lines for players and for teams, built from
   the same `player_box` rows so that a team's line is exactly the
   minutes-weighted mean of its players' lines (the identity the whole model
   rests on).
3. **the box map** - a ridge fitted at *team-season* level mapping a per-40 line
   to adjusted offence / defence, then applied to individual players.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge

# ---------------------------------------------------------------- box columns

RAW_STATS = {
    "pts": "points",
    "fg3m": "three_point_field_goals_made",
    "fg3a": "three_point_field_goals_attempted",
    "ftm": "free_throws_made",
    "fta": "free_throws_attempted",
    "orb": "offensive_rebounds",
    "drb": "defensive_rebounds",
    "ast": "assists",
    "stl": "steals",
    "blk": "blocks",
    "tov": "turnovers",
    "pf": "fouls",
}
STATS = tuple(RAW_STATS) + ("fg2m", "fg2a")
FEATURES = list(STATS) + ["mpg", "start", "sos_o", "sos_d"]

PBOX_COLS = ["game_id", "game_date", "athlete_id", "team_id", "opponent_team_id",
             "minutes", "did_not_play", "starter",
             "field_goals_made", "field_goals_attempted"] + list(RAW_STATS.values())

# a non-D1 opponent, in the same points-per-game units as the ridge's effects
NON_D1 = -8.0
NOND1_ID = -99   # every non-D1 opponent, collapsed onto one shared pseudo-team

TBOX_COLS = ["game_id", "game_date", "team_id", "opponent_team_id",
             "team_score", "opponent_team_score", "team_home_away"]


def guarantee_games(tbox: pd.DataFrame, d1: set) -> pd.DataFrame:
    """A D1 team's games against non-D1 opponents, as score-ridge rows.

    The canonical game table is D1-vs-D1 only, so a team that opened with three
    guarantee games looks, in week three, like it has played nothing. Those games
    are real evidence about it. They are added here with every non-D1 opponent
    collapsed onto one shared pseudo-team whose own offence and defence the ridge
    estimates from the many hundreds of such games - crude, since a D2 school and
    a transitioning program are not the same opponent, but far better than
    throwing the games away in the month where a team has fewest of them.
    """
    if tbox is None or not len(tbox):
        return pd.DataFrame(columns=["home_id", "away_id", "home_score",
                                     "away_score", "neutral"])
    tb = tbox[tbox["team_id"].isin(d1) & ~tbox["opponent_team_id"].isin(d1)]
    tb = tb.drop_duplicates(["game_id", "team_id"])
    if not len(tb):
        return pd.DataFrame(columns=["home_id", "away_id", "home_score",
                                     "away_score", "neutral"])
    home = tb["team_home_away"].eq("home").to_numpy()
    tid = tb["team_id"].to_numpy(np.int64)
    ts = pd.to_numeric(tb["team_score"], errors="coerce").to_numpy(float)
    os_ = pd.to_numeric(tb["opponent_team_score"], errors="coerce").to_numpy(float)
    out = pd.DataFrame({
        "home_id": np.where(home, tid, NOND1_ID),
        "away_id": np.where(home, NOND1_ID, tid),
        "home_score": np.where(home, ts, os_),
        "away_score": np.where(home, os_, ts),
        "neutral": False})
    return out[np.isfinite(out["home_score"]) & np.isfinite(out["away_score"])]


def prep_pbox(pb: pd.DataFrame, teams: set[int] | None = None) -> pd.DataFrame:
    """Played rows only, short stat names, two-point shots derived."""
    if pb is None or not len(pb):
        return pd.DataFrame(columns=PBOX_COLS + list(STATS))
    m = pd.to_numeric(pb["minutes"], errors="coerce").fillna(0.0)
    keep = (~pb["did_not_play"].fillna(False).to_numpy()) & (m.to_numpy() > 0)
    out = pb.loc[keep].copy()
    out["minutes"] = m[keep].to_numpy()
    for c in ("game_id", "athlete_id", "team_id", "opponent_team_id"):
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(-1).astype("int64")
    if teams is not None:
        out = out[out["team_id"].isin(teams)]
    for short, raw in RAW_STATS.items():
        out[short] = pd.to_numeric(out[raw], errors="coerce").fillna(0.0)
    fgm = pd.to_numeric(out["field_goals_made"], errors="coerce").fillna(0.0)
    fga = pd.to_numeric(out["field_goals_attempted"], errors="coerce").fillna(0.0)
    out["fg2m"] = fgm - out["fg3m"]
    out["fg2a"] = fga - out["fg3a"]
    out["starter"] = out["starter"].fillna(False).astype(float)
    return out


# ---------------------------------------------------------------- the score ridge

class Ratings:
    """Team offence/defence effects in points per game, plus level and home edge."""

    __slots__ = ("off", "dfn", "hca", "level", "games")

    def __init__(self, off, dfn, hca, level, games):
        self.off, self.dfn = off, dfn
        self.hca, self.level, self.games = hca, level, games

    def net(self) -> dict[int, float]:
        return {t: self.off.get(t, 0.0) + self.dfn.get(t, 0.0) for t in self.off}


def score_ridge(g: pd.DataFrame, lam: float = 25.0,
                prior_o: dict | None = None, prior_d: dict | None = None,
                level: float | None = None, hca0: float | None = None,
                hca_w: float = 0.0, weight=None) -> Ratings:
    """Ridge of team scores on (offence of the scorer − defence of the opponent).

        home_score = L + hca/2 + off_home − def_away
        away_score = L − hca/2 + off_away − def_home

    `prior_o` / `prior_d` give each team a non-zero prior mean; the penalty
    `lam` then shrinks the team's *deviation from its prior*, which is how a
    roster projection becomes the early-season answer and the games take over as
    they accumulate. `hca0`/`hca_w` add `hca_w` pseudo-observations pulling the
    home-edge coefficient toward `hca0` (it is badly determined in week one).
    """
    if g is None or not len(g):
        return Ratings({}, {}, 3.4 if hca0 is None else hca0,
                       70.0 if level is None else level, {})
    h = g["home_id"].to_numpy(np.int64)
    a = g["away_id"].to_numpy(np.int64)
    hs = g["home_score"].to_numpy(float)
    as_ = g["away_score"].to_numpy(float)
    nonneu = 1.0 - g["neutral"].to_numpy(float)

    teams = np.unique(np.concatenate([h, a]))
    pos = pd.Series(np.arange(len(teams)), index=teams)
    hi = pos.reindex(h).to_numpy()
    ai = pos.reindex(a).to_numpy()
    n = len(teams)

    L = float(np.concatenate([hs, as_]).mean()) if level is None else float(level)
    po = np.zeros(n) if not prior_o else pd.Series(prior_o).reindex(teams).fillna(0.0).to_numpy()
    pdf = np.zeros(n) if not prior_d else pd.Series(prior_d).reindex(teams).fillna(0.0).to_numpy()

    m = len(g)
    # columns: 0 = hca, 1..n = offence deviation, n+1..2n = defence deviation
    y = np.concatenate([hs - L - po[hi] + pdf[ai], as_ - L - po[ai] + pdf[hi]])
    rows = np.concatenate([np.arange(m), np.arange(m), np.arange(m),
                           m + np.arange(m), m + np.arange(m), m + np.arange(m)])
    cols = np.concatenate([np.zeros(m, int), 1 + hi, 1 + n + ai,
                           np.zeros(m, int), 1 + ai, 1 + n + hi])
    vals = np.concatenate([0.5 * nonneu, np.ones(m), -np.ones(m),
                           -0.5 * nonneu, np.ones(m), -np.ones(m)])
    X = sparse.csr_matrix((vals, (rows, cols)), shape=(2 * m, 1 + 2 * n))

    if weight is None:
        XtX = np.asarray((X.T @ X).todense())
        Xty = X.T @ y
    else:
        w2 = np.tile(np.asarray(weight, float), 2)
        W = sparse.diags(w2)
        XtX = np.asarray((X.T @ W @ X).todense())
        Xty = X.T @ (w2 * y)
    XtX[np.arange(1, 1 + 2 * n), np.arange(1, 1 + 2 * n)] += lam
    if hca_w > 0 and hca0 is not None:
        XtX[0, 0] += hca_w
        Xty[0] += hca_w * float(hca0)
    try:
        theta = np.linalg.solve(XtX, Xty)
    except np.linalg.LinAlgError:
        theta = np.linalg.lstsq(XtX, Xty, rcond=None)[0]

    off = dict(zip(teams.tolist(), (po + theta[1:1 + n]).tolist()))
    dfn = dict(zip(teams.tolist(), (pdf + theta[1 + n:1 + 2 * n]).tolist()))
    cnt = pd.Series(np.concatenate([h, a])).value_counts()
    return Ratings(off, dfn, float(theta[0]), L,
                   {int(k): int(v) for k, v in cnt.items()})


def week_index(dates, first) -> np.ndarray:
    """Week of the season for each date, counted from its first completed game."""
    if first is None:
        return np.zeros(len(dates), int)
    d = (pd.to_datetime(pd.Series(dates)).dt.normalize() - pd.Timestamp(first)).dt.days
    return np.clip((d // 7).fillna(0).to_numpy(int), 0, 10)


def home_edge_by_week(games: pd.DataFrame, ratings: dict, w_shrink: float = 400.0,
                      max_wk: int = 10) -> pd.Series:
    """The realised home edge, week of season by week of season.

    Measured as the mean residual of non-neutral games against *end-of-season*
    ratings for each completed season, so it is the home edge itself and not
    rating error. It is not flat: opening week runs about 4.4 points and the
    number settles near 3.0 by January. A model that uses one season-average
    number is systematically short on every November home favourite.
    """
    res, wks = [], []
    for s, g in games.groupby("season"):
        rt = ratings.get(s)
        if rt is None or not rt.off:
            continue
        off, dfn = pd.Series(rt.off), pd.Series(rt.dfn)
        pm = (off.reindex(g["home_id"]).to_numpy() - dfn.reindex(g["away_id"]).to_numpy()
              - off.reindex(g["away_id"]).to_numpy() + dfn.reindex(g["home_id"]).to_numpy())
        am = (g["home_score"] - g["away_score"]).to_numpy(float)
        keep = ~g["neutral"].to_numpy(bool) & np.isfinite(pm)
        res.append((am - pm)[keep])
        wks.append(week_index(g["date"].to_numpy()[keep], g["date"].min()))
    if not res:
        return pd.Series(3.4, index=range(max_wk + 1))
    df = pd.DataFrame({"wk": np.concatenate(wks), "r": np.concatenate(res)})
    base = float(df["r"].mean())
    g = df.groupby("wk")["r"].agg(["mean", "size"])
    out = ((g["mean"] * g["size"] + base * w_shrink) / (g["size"] + w_shrink))
    return out.reindex(range(max_wk + 1)).fillna(base)


# ---------------------------------------------------------------- box lines

def _shrunk_rates(tot: pd.DataFrame, pseudo: float) -> pd.DataFrame:
    """Per-40 rates with `pseudo` minutes of league-average production added."""
    lg = tot[list(STATS)].sum() / max(float(tot["minutes"].sum()), 1.0)
    out = pd.DataFrame(index=tot.index)
    for c in STATS:
        out[c] = 40.0 * (tot[c] + pseudo * lg[c]) / (tot["minutes"] + pseudo)
    return out


def add_opp(pb: pd.DataFrame, opp_off: dict, opp_dfn: dict) -> pd.DataFrame:
    """Attach the opponent's offence/defence effect to every box row.

    Opponents outside the D1 rating universe (guarantee games) are not dropped -
    they are scored at `NON_D1`, so the strength-of-opposition feature knows the
    production was earned against a bad team instead of silently losing it.
    """
    if not len(pb):
        return pb
    o = pb["opponent_team_id"]
    pb["_opp_o"] = o.map(opp_off).fillna(NON_D1).to_numpy(float)
    pb["_opp_d"] = o.map(opp_dfn).fillna(NON_D1).to_numpy(float)
    pb["_mo"] = pb["minutes"] * pb["_opp_o"]
    pb["_md"] = pb["minutes"] * pb["_opp_d"]
    return pb


def player_lines(pb: pd.DataFrame, team_games: pd.Series,
                 pseudo: float = 25.0, start_pseudo: float = 3.0) -> pd.DataFrame:
    """One row per athlete: shrunk per-40 line, role, strength of opposition."""
    if not len(pb):
        return pd.DataFrame(columns=FEATURES + ["minutes", "team_id", "games"])
    g = pb.groupby("athlete_id", sort=False)
    tot = g[list(STATS) + ["minutes", "_mo", "_md", "starter"]].sum()
    gms = g["game_id"].size().rename("games")
    out = _shrunk_rates(tot, pseudo)
    lg_start = float(tot["starter"].sum() / max(float(gms.sum()), 1.0))
    out["start"] = (tot["starter"] + start_pseudo * lg_start) / (gms + start_pseudo)
    out["sos_o"] = tot["_mo"] / tot["minutes"]
    out["sos_d"] = tot["_md"] / tot["minutes"]
    out["minutes"] = tot["minutes"]
    out["games"] = gms
    tm = (pb.groupby(["athlete_id", "team_id"], sort=False)["minutes"].sum()
            .reset_index().sort_values("minutes")
            .drop_duplicates("athlete_id", keep="last")
            .set_index("athlete_id")["team_id"])
    out["team_id"] = tm.reindex(out.index)
    out["mpg"] = out["minutes"] / out["team_id"].map(team_games).fillna(1.0).clip(lower=1.0)
    return out


def team_lines(pb: pd.DataFrame, pl: pd.DataFrame) -> pd.DataFrame:
    """One row per team: the minutes-weighted mean of its players' lines.

    Rates come straight off the team's totals (which *is* that weighted mean);
    `mpg`/`start` are weighted from the player table, so the team feature vector
    and the player feature vectors live on the same scale.
    """
    if not len(pb):
        return pd.DataFrame(columns=FEATURES + ["minutes", "games"])
    g = pb.groupby("team_id", sort=False)
    tot = g[list(STATS) + ["minutes", "_mo", "_md"]].sum()
    out = pd.DataFrame(index=tot.index)
    for c in STATS:
        out[c] = 40.0 * tot[c] / tot["minutes"]
    out["sos_o"] = tot["_mo"] / tot["minutes"]
    out["sos_d"] = tot["_md"] / tot["minutes"]
    out["minutes"] = tot["minutes"]
    out["games"] = g["game_id"].nunique()
    w = pl.dropna(subset=["team_id"])
    tid = w["team_id"].astype("int64")
    den = w["minutes"].groupby(tid).sum()
    out["mpg"] = ((w["minutes"] * w["mpg"]).groupby(tid).sum() / den).reindex(out.index)
    out["start"] = ((w["minutes"] * w["start"]).groupby(tid).sum() / den).reindex(out.index)
    out["mpg"] = out["mpg"].fillna(out["mpg"].median())
    out["start"] = out["start"].fillna(out["start"].median())
    return out


# ---------------------------------------------------------------- linear maps

class LinMap:
    """A standardised two-target ridge: features -> (offence, defence).

    Three things in this model are the same shape - a per-40 box line mapped to a
    team rating, preseason team features mapped to a newcomer's value, and a
    roster projection plus last season's rating mapped to this season's rating -
    so they share one small class. Missing features fall back to the training
    mean rather than dropping the row, because an absent recruiting class means
    *nobody ranked*, not *unknown*.
    """

    def __init__(self, feats, alpha: float = 10.0):
        self.feats = list(feats)
        self.alpha = alpha
        self.ok = False
        self.base = (0.0, 0.0)

    def fit(self, X: pd.DataFrame, yo, yd, w=None, min_rows: int = 40) -> "LinMap":
        A = X[self.feats].to_numpy(float)
        yo = np.asarray(yo, float)
        yd = np.asarray(yd, float)
        w = np.ones(len(A)) if w is None else np.asarray(w, float)
        good = np.isfinite(A).all(1) & np.isfinite(yo) & np.isfinite(yd) & (w > 0)
        if good.sum() < min_rows:
            return self
        A, yo, yd, w = A[good], yo[good], yd[good], w[good]
        self.base = (float(np.average(yo, weights=w)), float(np.average(yd, weights=w)))
        self.mu, self.sd = A.mean(0), A.std(0) + 1e-9
        Z = (A - self.mu) / self.sd
        self.mo = Ridge(alpha=self.alpha).fit(Z, yo, sample_weight=w)
        self.md = Ridge(alpha=self.alpha).fit(Z, yd, sample_weight=w)
        self.r2 = (float(self.mo.score(Z, yo, sample_weight=w)),
                   float(self.md.score(Z, yd, sample_weight=w)))
        self.n = int(len(A))
        self.ok = True
        return self

    def coefs(self) -> pd.DataFrame:
        if not self.ok:
            return pd.DataFrame()
        return pd.DataFrame({"off": self.mo.coef_, "dfn": self.md.coef_}, index=self.feats)

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if not len(X):
            return np.zeros(0), np.zeros(0)
        if not self.ok:
            return (np.full(len(X), self.base[0]), np.full(len(X), self.base[1]))
        A = X[self.feats].to_numpy(float)
        A = np.where(np.isfinite(A), A, self.mu[None, :])
        Z = (A - self.mu) / self.sd
        return self.mo.predict(Z), self.md.predict(Z)


# ---------------------------------------------------------------- recruiting prior

PRE_FEATS = ["rec_pts", "rec_rank", "rec_avg", "rec_pts_247", "ap", "portal_rating",
             "prev_off", "prev_def", "has_rec"]
BLEND_FEATS = ["do", "dd", "ret", "p2o", "p2d"] + PRE_FEATS


def preseason_features(pre: pd.DataFrame, prev=None) -> pd.DataFrame:
    """Preseason team frame -> the numeric block the priors are fitted on.

    Recruiting coverage is 54-75 % of D1 and an absent team *signed nobody
    ranked*, so the missing values are imputed low (zero points, rank 400) with a
    `has_rec` flag rather than dropped. `ret_min_share` is deliberately absent:
    the Store derives it from who records minutes in the season being predicted
    for every year before 2025, which nobody knew in September.
    """
    p = pre.set_index("espn_team_id")
    out = pd.DataFrame(index=p.index)
    pts = pd.to_numeric(p.get("recruit_points"), errors="coerce")
    out["has_rec"] = pts.notna().astype(float)
    out["rec_pts"] = np.log1p(pts.fillna(0.0))
    out["rec_rank"] = 1.0 / np.sqrt(pd.to_numeric(p.get("recruit_rank"),
                                                  errors="coerce").fillna(400.0))
    out["rec_avg"] = pd.to_numeric(p.get("recruit_avg"), errors="coerce").fillna(0.0)
    out["rec_pts_247"] = np.log1p(pd.to_numeric(p.get("recruit_points_247"),
                                                errors="coerce").fillna(0.0))
    ap = pd.to_numeric(p.get("ap_preseason"), errors="coerce")
    out["ap"] = np.where(ap.notna(), 26.0 - ap.fillna(26.0), 0.0)
    pr = pd.to_numeric(p.get("portal_in_rating"), errors="coerce")
    out["portal_rating"] = pr.fillna(pr.mean() if pr.notna().any() else 0.0)
    if prev is not None and prev.off:
        out["prev_off"] = pd.Series(prev.off).reindex(out.index).fillna(NON_D1)
        out["prev_def"] = pd.Series(prev.dfn).reindex(out.index).fillna(NON_D1)
    else:
        out["prev_off"] = 0.0
        out["prev_def"] = 0.0
    return out.astype(float)


# ---------------------------------------------------------------- attrition

MPG_BINS = (0.0, 6.0, 14.0, 22.0, 41.0)
EXP_CAP = 4


def attrition_table(rows: pd.DataFrame) -> pd.DataFrame:
    """P(a player with minutes for team T in season s has minutes for T in s+1).

    Keyed on (seasons of D1 minutes so far, minutes-per-game bucket) - seniority
    is the strongest available signal for who leaves, and nothing in the lake
    says who is actually a senior.
    """
    if not len(rows):
        return pd.DataFrame()
    r = rows.copy()
    r["exp"] = r["exp"].clip(upper=EXP_CAP)
    r["mb"] = pd.cut(r["mpg"].clip(0, 40.99), bins=MPG_BINS, right=False, labels=False)
    tab = r.groupby(["exp", "mb"])["ret"].agg(["mean", "size"])
    base = float(r["ret"].mean())
    tab["p"] = (tab["mean"] * tab["size"] + base * 20.0) / (tab["size"] + 20.0)
    tab["base"] = base
    return tab


def attrition_p(tab: pd.DataFrame, exp: np.ndarray, mpg: np.ndarray,
                default: float = 0.62) -> np.ndarray:
    if tab is None or not len(tab):
        return np.full(len(exp), default)
    e = np.clip(exp, 1, EXP_CAP)
    mb = pd.cut(pd.Series(mpg).clip(0, 40.99), bins=MPG_BINS, right=False, labels=False)
    key = pd.MultiIndex.from_arrays([e.astype(int), mb.fillna(0).astype(int)])
    return tab["p"].reindex(key).fillna(float(tab["base"].iloc[0])).to_numpy()
