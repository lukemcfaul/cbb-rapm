"""KenPom-style adjusted efficiency: ridge on per-possession game efficiencies.

The whole model in four lines, for a game between home `h` and away `a`:

    eff_home = L + o_h + d_a + conf*C + site * (hca_off + hdev_h)
    eff_away = L + o_a + d_h + conf*C + site * (hca_def - hdev_h)
    poss     = exp(c + t_h + t_a + venue*c_home + conf*c_conf)
    score    = eff * poss / 100

`o` is a team-offense effect, `d` a team-defense effect (**positive `d` = allows
more**, so a good defense is negative), `L` the league efficiency level, and `t`
an opponent-adjusted log-tempo effect. All of it comes out of two weighted ridge
regressions refit from scratch at every weekly window:

* **efficiency** - two rows per completed game (home offense vs away defense, away
  offense vs home defense), response `100 * points / game_possessions`, where
  possessions are the house estimator `FGA - ORB + TO + 0.44*FTA` averaged over the
  two teams so both sides of a game share one denominator (`hoops.project`);
* **tempo** - one row per game, response `log(game_possessions)`, team dummies on
  both sides. Logs make the house pace interaction `poss = pace_h*pace_a/lg_pace`
  exactly additive, and solving it as a ridge opponent-adjusts it.

`site` is how much of the league home edge the game gets: all of it in a conference
game, `hca_nc_mult` of it in a non-conference one, `hca_neutral_mult` of it at a
"neutral" site - ESPN's nominal home team still beats the ratings by about half a
point, and Torvik's pregame projection misses the same way, so the venue flag is
what is approximate (see docs/reports/model-effridge.md section 4).

Rows are weighted by `0.5 ** (age_days / P["half_life"])` times
`possessions / mean possessions` (efficiency is a ratio, so a 75-possession game is
a more precise observation than a 60-possession one).

**Early season** is handled by *anchoring* rather than blending: the ridge penalty
pulls each coefficient toward a preseason prior instead of toward zero, so the
penalty strength `P["prior_games"]` is literally "how many games of prior" each
team carries, and the blend schedule falls out of games played with no explicit
schedule to tune. The prior is last season's (and 30% of the one before that)
*own* fitted ratings regressed toward the mean by `P["carry"]`, blended with
Torvik's end-of-season adjoe/adjde, plus a preseason correction fit on earlier
seasons from `store.preseason` (returning minutes, recruiting, portal, preseason
AP). Teams with no previous rating start at a replacement level.

Only `store.games_before`, `store.team_box_before`, `store.preseason` and
`store.torvik_prev` (previous seasons only) are read, all at the window start, so
nothing from the window being predicted touches the fit. Lines are never read at
all.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

MODEL_NAME = "effridge"
SEASONS = range(2015, 2028)

TBOX_COLS = ("game_id", "season", "team_id", "game_date", "team_score",
             "team_home_away", "opponent_team_id", "opponent_team_score",
             "field_goals_attempted", "offensive_rebounds",
             "total_turnovers", "free_throws_attempted")

NON_D1 = -1   # every sub-D1 opponent shares one pooled offense/defense/tempo rating

# ---------------------------------------------------------------- knobs
# The chosen values, tuned on seasons {2016, 2019, 2023} only. A tuner overrides
# entries of `P` in place; the zeros are levers that were tried and rejected and
# are kept switchable so the negative results stay reproducible
# (see docs/reports/model-effridge.md).
P: dict = dict(
    # --- efficiency ridge
    half_life=120.0,       # days; within-season exponential decay
    prior_games=6.0,       # ridge penalty on team off/def = this many games of prior
    poss_weight=True,      # weight rows by possessions / mean possessions
    lg_hca=4.7,            # league home edge, per-100 *margin*, in a conference game
    hca_nc_mult=1.15,      # x that, in a non-conference game
    hca_neutral_mult=0.2,  # x that, at a neutral site (ESPN's nominal home team)
    hca_split=0.6,         # share of it added to the home offense (rest taken off the away)
    hca_pen=1e7,           # penalty anchoring the two league HCA terms (pinned)
    eos_hca_pen=1e7,       # the same, inside the end-of-season (prior source) fits
    hdev_pen=900.0,        # penalty anchoring per-team home deviations to 0
    team_hca=False,        # fit per-team home deviations at all (measured: no effect)
    conf_pen=200.0,        # penalty on the conference-game level / tempo shifts
    conf_terms=True,       # use them when predicting
    # --- prior
    carry=0.70,            # last season's fitted rating x this
    carry_d=0.0,           # >0: a different carry for the defense half of the prior
    carry2=0.30,           # weight on the season before that (of `carry`)
    torvik_w=0.40,         # blend weight on Torvik's end-of-season adjoe/adjde prior
    pen_d=0.0,             # >0: a different prior strength for the defense ratings
    replacement=1.0,       # unknown team: replacement = this x the 10th pct of the prior
    preseason_adj=True,    # fit the preseason-feature correction
    preseason_seasons=6,   # how many (u-1 -> u) pairs to fit it on
    pre_interact=True,     # let the correction interact with last season's rating
    ret_pen_slope=1.0,     # per-team prior strength x (1 + slope*(ret_min_share-.45))
    nond1=0.25,            # weight on sub-D1 guarantee games (0 = leave them out)
    # --- tempo ridge
    pace_half_life=90.0,
    pace_prior_games=5.0,
    pace_carry=0.78,
    pace_exp=1.0,          # margin uses lg_poss^(1-e) * poss^e
    eos_pen=0.3,           # ridge penalty of the end-of-season (prior source) fits
    eos_half_life=0.0,     # 0 = no decay in the end-of-season fits
    # --- tried and rejected, left switchable
    rest=0.0,              # points of margin per day of rest advantage (capped at 3)
    prior_fade=0.0,        # >0: prior strength halves every this many days of season
    margin_scale=1.0,      # final stretch of the projected margin
    ot_bump=0.0,           # expected extra possessions from overtime in a close game
    prev_w=0.0,            # flat weight on previous-season games in the window fit
    huber=0.0,             # >0: Huber IRLS on efficiency residuals, in per-100 units
)

LG_EFF = 103.0    # fallback league efficiency level
LG_LOGP = np.log(68.0)


def _hca_split() -> tuple[float, float]:
    """League home edge, split into a home-offense bump and an away-offense drop."""
    h = float(P["lg_hca"])
    k = float(P["hca_split"])
    return h * k, -h * (1.0 - k)


def _site_weight(neutral, conf) -> np.ndarray:
    """How much of the league home edge this game gets.

    Measured on the development seasons: the home edge is clearly larger in
    non-conference games (November hosts, long trips, the real crowd) and clearly
    *not* zero at "neutral" sites - ESPN's nominal home team still wins by about
    half a point more than the ratings say, and Torvik's pregame numbers miss the
    same way, so it is the venue flag that is approximate, not the model.
    """
    neu = np.asarray(neutral, dtype=bool)
    cf = np.asarray(conf, dtype=bool)
    return np.where(neu, float(P["hca_neutral_mult"]),
                    np.where(cf, 1.0, float(P["hca_nc_mult"]))).astype(float)


# ---------------------------------------------------------------- linear algebra

def _ridge(X: sparse.csr_matrix, y: np.ndarray, w: np.ndarray,
           prior: np.ndarray, pen: np.ndarray) -> np.ndarray:
    """Solve min_b sum_i w_i (y_i - x_i b)^2 + sum_k pen_k (b_k - prior_k)^2."""
    if X.shape[0] == 0:
        return prior.copy()
    Xw = X.multiply(w[:, None]).tocsr()
    A = np.asarray((X.T @ Xw).todense())
    A[np.diag_indices_from(A)] += pen
    z = y - X @ prior
    b = Xw.T @ z
    try:
        return prior + np.linalg.solve(A, b)
    except np.linalg.LinAlgError:          # pragma: no cover - pathological window
        return prior + np.linalg.lstsq(A, b, rcond=None)[0]


def _huber_w(resid: np.ndarray, k: float) -> np.ndarray:
    a = np.abs(resid)
    return np.where(a <= k, 1.0, k / np.maximum(a, 1e-9))


# ---------------------------------------------------------------- game table

def _poss(tb: pd.DataFrame) -> pd.Series:
    return (tb["field_goals_attempted"] - tb["offensive_rebounds"]
            + tb["total_turnovers"] + 0.44 * tb["free_throws_attempted"]).astype(float)


def _tbox(store, upto, seasons) -> pd.DataFrame:
    tb = store.team_box_before(upto, seasons=list(seasons), columns=list(TBOX_COLS))
    if not len(tb):
        return tb
    return tb.assign(poss=_poss(tb))


def _game_poss(tb: pd.DataFrame) -> pd.Series:
    """game_id -> possessions, the mean of the two teams' estimates."""
    if not len(tb):
        return pd.Series(dtype=float)
    return tb["poss"].groupby(tb["game_id"].to_numpy()).mean()


SPINE_COLS = ["game_id", "date", "season", "home_id", "away_id", "neutral",
              "conf_game", "home_score", "away_score", "poss"]


def _buy_games(tb: pd.DataFrame, known: pd.Index, d1: set) -> pd.DataFrame:
    """D1-vs-sub-D1 rows from the team box, oriented like the canonical table.

    The canonical game table is D1-only, so a team's November guarantee games are
    invisible to it; the box score still has them. The sub-D1 side is collapsed to
    one pooled team (`NON_D1`) and the site is taken from ESPN's home/away flag
    (these are almost never neutral).
    """
    if not len(tb) or not d1:
        return pd.DataFrame(columns=SPINE_COLS)
    x = tb[~tb["game_id"].isin(known)]
    if not len(x):
        return pd.DataFrame(columns=SPINE_COLS)
    x = x.assign(_d1=x["team_id"].isin(d1), _od1=x["opponent_team_id"].isin(d1))
    x = x[x["_d1"] & ~x["_od1"]]                      # the D1 side of a buy game
    if not len(x):
        return pd.DataFrame(columns=SPINE_COLS)
    q = _game_poss(tb).reindex(x["game_id"].to_numpy()).to_numpy()
    at_home = (x["team_home_away"].astype(str).str.lower() == "home").to_numpy()
    me = x["team_id"].astype("int64").to_numpy()
    my = x["team_score"].astype(float).to_numpy()
    opp = x["opponent_team_score"].astype(float).to_numpy() \
        if "opponent_team_score" in x else np.full(len(x), np.nan)
    return pd.DataFrame({
        "game_id": x["game_id"].to_numpy(),
        "date": x["game_date"].to_numpy(),
        "season": x["season"].to_numpy() if "season" in x else np.nan,
        "home_id": np.where(at_home, me, NON_D1),
        "away_id": np.where(at_home, NON_D1, me),
        "neutral": False,
        "conf_game": False,
        "home_score": np.where(at_home, my, opp),
        "away_score": np.where(at_home, opp, my),
        "poss": q,
    })


def _spine(store, upto, seasons, d1: set | None = None) -> pd.DataFrame:
    """Completed games before `upto` in `seasons`, with game possessions attached.

    D1-vs-D1 comes from the canonical table; with `d1` given and `P["nond1"]` on,
    the box score's guarantee games are appended with a pooled sub-D1 opponent.
    """
    g = store.games_before(upto)
    g = g[g["season"].isin(list(seasons))]
    tb = _tbox(store, upto, seasons)
    if g.empty and not len(tb):
        return pd.DataFrame(columns=SPINE_COLS)
    q = _game_poss(tb)
    g = g.assign(poss=g["game_id"].map(q).astype(float))[SPINE_COLS]
    if d1 and P["nond1"] > 0:
        extra = _buy_games(tb, pd.Index(g["game_id"]), d1)
        if len(extra):
            g = pd.concat([g, extra], ignore_index=True)
    g = g[g["poss"].to_numpy() > 20.0]
    g = g[np.isfinite(g["home_score"].to_numpy(float))
          & np.isfinite(g["away_score"].to_numpy(float))]
    g["date"] = pd.to_datetime(g["date"])
    return g.reset_index(drop=True)


# ---------------------------------------------------------------- designs

class _Index:
    """Team -> column index, with the block layout of the efficiency design."""

    def __init__(self, teams, team_hca: bool):
        self.teams = np.asarray(sorted(int(t) for t in teams), dtype=np.int64)
        self.pos = {int(t): i for i, t in enumerate(self.teams)}
        self.n = len(self.teams)
        self.off0 = 4
        self.def0 = 4 + self.n
        self.hdev0 = 4 + 2 * self.n if team_hca else None
        self.size = 4 + 2 * self.n + (self.n if team_hca else 0)

    def col(self, ids) -> np.ndarray:
        return np.array([self.pos.get(int(t), -1) for t in ids], dtype=np.int64)


def _eff_design(g: pd.DataFrame, ix: _Index):
    """Two rows per game. Returns (X, y, base_w, ok_mask)."""
    hc, ac = ix.col(g["home_id"]), ix.col(g["away_id"])
    keep = (hc >= 0) & (ac >= 0)
    g, hc, ac = g[keep], hc[keep], ac[keep]
    ng = len(g)
    if ng == 0:
        return sparse.csr_matrix((0, ix.size)), np.zeros(0), np.zeros(0), keep
    q = g["poss"].to_numpy(float)
    site = _site_weight(g["neutral"].to_numpy(bool),
                        g["conf_game"].fillna(False).to_numpy(bool))
    y = np.concatenate([100.0 * g["home_score"].to_numpy(float) / q,
                        100.0 * g["away_score"].to_numpy(float) / q])
    rows, cols, data = [], [], []
    r = np.arange(ng)

    def add(rr, cc, dd):
        rows.append(rr); cols.append(cc); data.append(dd)

    conf = g["conf_game"].fillna(False).to_numpy(bool).astype(float)
    add(np.concatenate([r, r + ng]), np.zeros(2 * ng, np.int64), np.ones(2 * ng))
    add(r, np.full(ng, 1, np.int64), site)                    # home offense bump
    add(r + ng, np.full(ng, 2, np.int64), site)               # away offense bump
    add(np.concatenate([r, r + ng]), np.full(2 * ng, 3, np.int64),
        np.concatenate([conf, conf]))                         # conference-game level
    add(r, ix.off0 + hc, np.ones(ng))
    add(r, ix.def0 + ac, np.ones(ng))
    add(r + ng, ix.off0 + ac, np.ones(ng))
    add(r + ng, ix.def0 + hc, np.ones(ng))
    if ix.hdev0 is not None:
        add(r, ix.hdev0 + hc, site)
        add(r + ng, ix.hdev0 + hc, -site)
    X = sparse.csr_matrix((np.concatenate(data),
                           (np.concatenate(rows), np.concatenate(cols))),
                          shape=(2 * ng, ix.size))
    w = np.concatenate([q, q]) / max(q.mean(), 1.0) if P["poss_weight"] \
        else np.ones(2 * ng)
    return X, y, w, keep


def _pace_design(g: pd.DataFrame, ix: _Index):
    """One row per game: log(possessions) ~ c + c_home + t_home + t_away."""
    hc, ac = ix.col(g["home_id"]), ix.col(g["away_id"])
    keep = (hc >= 0) & (ac >= 0)
    g, hc, ac = g[keep], hc[keep], ac[keep]
    ng = len(g)
    size = 3 + ix.n
    if ng == 0:
        return sparse.csr_matrix((0, size)), np.zeros(0), keep
    site = (~g["neutral"].to_numpy(bool)).astype(float)
    conf = g["conf_game"].fillna(False).to_numpy(bool).astype(float)
    r = np.arange(ng)
    rows = np.concatenate([r, r, r, r, r])
    cols = np.concatenate([np.zeros(ng, np.int64), np.ones(ng, np.int64),
                           np.full(ng, 2, np.int64), 3 + hc, 3 + ac])
    data = np.concatenate([np.ones(ng), site, conf, np.ones(ng), np.ones(ng)])
    X = sparse.csr_matrix((data, (rows, cols)), shape=(ng, size))
    return X, np.log(g["poss"].to_numpy(float)), keep


# ---------------------------------------------------------------- one fit

def _fit_eff(g: pd.DataFrame, ix: _Index, prior: np.ndarray, pen: np.ndarray,
             half_life: float, now, prev_season: int | None = None) -> np.ndarray:
    X, y, w, keep = _eff_design(g, ix)
    if X.shape[0] == 0:
        return prior.copy()
    gg = g[keep]
    if half_life > 0:
        age = (pd.Timestamp(now) - gg["date"]).dt.days.to_numpy(float)
        dec = 0.5 ** (np.clip(age, 0, None) / half_life)
    else:
        dec = np.ones(len(gg))
    if prev_season is not None and P["prev_w"] > 0:
        old = (gg["season"].to_numpy() == prev_season)
        dec = np.where(old, P["prev_w"], dec)
    if P["nond1"] > 0:
        buy = ((gg["home_id"].to_numpy() == NON_D1)
               | (gg["away_id"].to_numpy() == NON_D1))
        dec = np.where(buy, dec * float(P["nond1"]), dec)
    w = w * np.concatenate([dec, dec])
    b = _ridge(X, y, w, prior, pen)
    if P["huber"] > 0:
        for _ in range(2):
            b = _ridge(X, y, w * _huber_w(y - X @ b, P["huber"]), prior, pen)
    return b


def _fit_pace(g: pd.DataFrame, ix: _Index, prior: np.ndarray, pen: np.ndarray,
              half_life: float, now) -> np.ndarray:
    X, y, keep = _pace_design(g, ix)
    if X.shape[0] == 0:
        return prior.copy()
    gg = g[keep]
    if half_life > 0:
        age = (pd.Timestamp(now) - gg["date"]).dt.days.to_numpy(float)
        w = 0.5 ** (np.clip(age, 0, None) / half_life)
    else:
        w = np.ones(len(gg))
    return _ridge(X, y, w, prior, pen)


class _Fit:
    """A solved (efficiency, tempo) pair, in a form `predict` can read."""

    def __init__(self, ix: _Index, be: np.ndarray, bp: np.ndarray):
        self.ix = ix
        self.level = float(be[0])
        self.hca_off = float(be[1])
        self.hca_def = float(be[2])
        self.off = be[ix.off0:ix.off0 + ix.n]
        self.dfn = be[ix.def0:ix.def0 + ix.n]
        self.hdev = be[ix.hdev0:ix.hdev0 + ix.n] if ix.hdev0 is not None \
            else np.zeros(ix.n)
        self.conf = float(be[3])
        self.pc = float(bp[0])
        self.pc_home = float(bp[1])
        self.pc_conf = float(bp[2])
        self.pace = bp[3:]

    def net(self) -> pd.Series:
        """Adjusted efficiency margin per 100 possessions, by team id."""
        return pd.Series(self.off - self.dfn, index=self.ix.teams)


# ---------------------------------------------------------------- the model

class Model:
    """Refits both ridges at every window; carries the per-season prior and the
    cached end-of-season fits that build it."""

    def __init__(self):
        self._eos: dict[int, _Fit] = {}      # season -> fit on that whole season
        self._prior = None                   # (_Index, prior_eff, prior_pace, prior_pen)
        self._season = None
        self._pre_coef = None
        self._d1: dict[int, set] = {}        # season -> D1 team ids (from preseason)

    # ----------------------------------------------------- end-of-season fits

    def _d1_set(self, store, season: int) -> set:
        """D1 membership for `season`, from the (preseason-legal) team list."""
        if season not in self._d1:
            try:
                pre = store.preseason(season)
                self._d1[season] = set(int(t) for t in pre["espn_team_id"].dropna())
            except Exception:                  # pragma: no cover
                self._d1[season] = set()
        return self._d1[season]

    def _eos_fit(self, store, season: int) -> _Fit | None:
        """Plain ridge on every completed game of `season` (a previous season)."""
        if season in self._eos:
            return self._eos[season]
        g = _spine(store, store.now, [season], self._d1_set(store, season))
        if len(g) < 200:
            self._eos[season] = None
            return None
        teams = set(int(t) for t in g["home_id"]) | set(int(t) for t in g["away_id"])
        ix = _Index(teams, team_hca=False)
        pe = np.zeros(ix.size)
        pe[0] = LG_EFF
        pe[1], pe[2] = _hca_split()
        pen = np.full(ix.size, float(P["eos_pen"]))
        pen[0] = 1e-6
        pen[1] = pen[2] = float(P["eos_hca_pen"])
        pen[3] = float(P["conf_pen"])
        be = _fit_eff(g, ix, pe, pen, P["eos_half_life"], store.now)
        pp = np.zeros(3 + ix.n)
        pp[0] = LG_LOGP
        ppen = np.full(3 + ix.n, float(P["pace_prior_games"]))
        ppen[0] = 1e-6
        ppen[1] = ppen[2] = float(P["conf_pen"])
        bp = _fit_pace(g, ix, pp, ppen, P["eos_half_life"], store.now)
        self._eos[season] = _Fit(ix, be, bp)
        return self._eos[season]

    # ----------------------------------------------------- preseason correction

    def _preseason_coef(self, store, season: int):
        """OLS of (this season's net - carry x last season's net) on preseason
        features, fit on the `preseason_seasons` most recent completed pairs."""
        if self._pre_coef is not None and self._pre_coef[0] == season:
            return self._pre_coef[1]
        rows = []
        for u in range(season - int(P["preseason_seasons"]), season):
            cur, prv = self._eos_fit(store, u), self._eos_fit(store, u - 1)
            if cur is None or prv is None:
                continue
            try:
                pre = store.preseason(u)
            except Exception:                 # pragma: no cover
                continue
            f = _pre_features(pre, prv.net())
            if f is None or f.empty:
                continue
            tgt = cur.net().reindex(f.index)
            base = P["carry"] * prv.net().reindex(f.index)
            df = f.copy()
            df["_y"] = tgt - base.fillna(0.0)
            df["_known"] = prv.net().reindex(f.index).notna().astype(float)
            rows.append(df[df["_y"].notna() & (df["_known"] > 0)])
        coef = None
        if rows:
            d = pd.concat(rows)
            cols = [c for c in d.columns if not c.startswith("_")]
            A = np.column_stack([np.ones(len(d))] + [d[c].to_numpy(float) for c in cols])
            y = d["_y"].to_numpy(float)
            G = A.T @ A + np.eye(A.shape[1]) * 1.0
            coef = (cols, np.linalg.solve(G, A.T @ y))
        self._pre_coef = (season, coef)
        return coef

    # ----------------------------------------------------- the per-season prior

    def fit(self, store) -> None:
        season = int(store.season)
        self._season = season
        prv = self._eos_fit(store, season - 1)
        prv2 = self._eos_fit(store, season - 2) if P["carry2"] > 0 else None

        d1 = self._d1_set(store, season)
        try:
            pre = store.preseason(season)
        except Exception:                      # pragma: no cover
            pre = None
        teams = set(d1) | ({NON_D1} if P["nond1"] > 0 else set())
        if prv is not None:
            teams |= set(int(t) for t in prv.ix.teams)
        if not teams:       # no team list and no previous season: fall back to history
            h = store.games_before(store.now)
            teams = set(int(t) for t in h["home_id"]) | set(int(t) for t in h["away_id"])
        ix = _Index(teams, team_hca=bool(P["team_hca"]))

        off = pd.Series(0.0, index=ix.teams)
        dfn = pd.Series(0.0, index=ix.teams)
        pace = pd.Series(0.0, index=ix.teams)
        level, pc, pc_home, pc_conf, conf = LG_EFF, LG_LOGP, 0.0, 0.0, 0.0
        hca_off, hca_def = _hca_split()
        known = pd.Series(False, index=ix.teams)

        if prv is not None:
            k = float(P["carry"])
            o = pd.Series(prv.off, index=prv.ix.teams).reindex(ix.teams)
            d = pd.Series(prv.dfn, index=prv.ix.teams).reindex(ix.teams)
            t = pd.Series(prv.pace, index=prv.ix.teams).reindex(ix.teams)
            if prv2 is not None:
                k2 = float(P["carry2"])
                o2 = pd.Series(prv2.off, index=prv2.ix.teams).reindex(ix.teams)
                d2 = pd.Series(prv2.dfn, index=prv2.ix.teams).reindex(ix.teams)
                o = o.fillna(0.0) * (1 - k2) + o2.fillna(o.fillna(0.0)) * k2
                d = d.fillna(0.0) * (1 - k2) + d2.fillna(d.fillna(0.0)) * k2
            if P["torvik_w"] > 0:
                tv = _torvik_prior(store, season - 1)
                if tv is not None:
                    tw = float(P["torvik_w"])
                    to = tv["off"].reindex(ix.teams)
                    td = tv["dfn"].reindex(ix.teams)
                    o = o.where(to.isna(), (1 - tw) * o.fillna(to) + tw * to)
                    d = d.where(td.isna(), (1 - tw) * d.fillna(td) + tw * td)
            known = o.notna()
            kd = float(P["carry_d"]) or k
            off, dfn = k * o, kd * d
            pace = float(P["pace_carry"]) * t
            level, pc, pc_home = prv.level, prv.pc, prv.pc_home
            pc_conf, conf = prv.pc_conf, prv.conf
            hca_off, hca_def = prv.hca_off, prv.hca_def

        # preseason-feature correction on top of the carried net rating
        if P["preseason_adj"] and pre is not None and prv is not None:
            coef = self._preseason_coef(store, season)
            f = _pre_features(pre, pd.Series(prv.off - prv.dfn, index=prv.ix.teams))
            if coef is not None and f is not None and not f.empty:
                cols, beta = coef
                A = np.column_stack([np.ones(len(f))]
                                    + [f[c].to_numpy(float) for c in cols])
                adj = pd.Series(A @ beta, index=f.index).reindex(ix.teams).fillna(0.0)
                adj = adj.where(known.reindex(ix.teams).fillna(False), 0.0)
                off = off + adj / 2.0
                dfn = dfn - adj / 2.0

        # replacement level for teams with no previous rating
        net = (off - dfn).dropna()
        rep = float(np.nanpercentile(net, 10)) * float(P["replacement"]) \
            if len(net) > 20 else -10.0
        off = off.fillna(rep / 2.0)
        dfn = dfn.fillna(-rep / 2.0)
        pace = pace.fillna(0.0)

        pe = np.zeros(ix.size)
        pe[0], pe[1], pe[2], pe[3] = level, hca_off, hca_def, conf
        pe[ix.off0:ix.off0 + ix.n] = off.to_numpy(float)
        pe[ix.def0:ix.def0 + ix.n] = dfn.to_numpy(float)
        pp = np.zeros(3 + ix.n)
        pp[0], pp[1], pp[2] = pc, pc_home, pc_conf
        pp[3:] = pace.to_numpy(float)

        # per-team prior strength: a team that returns most of its minutes is better
        # described by last season than one that turned the roster over
        mult = np.ones(ix.n)
        if P["ret_pen_slope"] and pre is not None:
            f = _pre_features(pre, None)
            if f is not None and not f.empty:
                r = f["ret"].reindex(ix.teams).fillna(0.0).to_numpy(float)
                mult = np.clip(1.0 + float(P["ret_pen_slope"]) * r, 0.25, 3.0)
        self._prior = (ix, pe, pp, mult)

    # ----------------------------------------------------- per-window refit

    def _window_fit(self, store) -> _Fit:
        ix, pe, pp, mult = self._prior
        seasons = [store.season] if P["prev_w"] <= 0 else [store.season - 1, store.season]
        g = _spine(store, store.now, seasons, self._d1_set(store, store.season))
        fade = 1.0
        if P["prior_fade"] > 0 and len(g):
            cur = g[g["season"].to_numpy() == store.season]
            if len(cur):
                days = (pd.Timestamp(store.now) - cur["date"].min()).days
                fade = 0.5 ** (max(days, 0) / float(P["prior_fade"]))
        pen = np.full(ix.size, float(P["prior_games"]) * fade)
        pen[ix.def0:ix.def0 + ix.n] = (float(P["pen_d"]) or float(P["prior_games"])) * fade
        pen[ix.off0:ix.off0 + ix.n] *= mult
        pen[ix.def0:ix.def0 + ix.n] *= mult
        pen[0] = 1e-6
        pen[1] = pen[2] = float(P["hca_pen"])
        pen[3] = float(P["conf_pen"])
        if ix.hdev0 is not None:
            pen[ix.hdev0:ix.hdev0 + ix.n] = float(P["hdev_pen"])
        be = _fit_eff(g, ix, pe, pen, P["half_life"], store.now,
                      prev_season=store.season - 1)
        ppen = np.full(3 + ix.n, float(P["pace_prior_games"]))
        ppen[0] = 1e-6
        ppen[1] = ppen[2] = float(P["conf_pen"])
        bp = _fit_pace(g, ix, pp, ppen, P["pace_half_life"], store.now)
        return _Fit(ix, be, bp)

    def predict(self, store, games: pd.DataFrame) -> pd.DataFrame | None:
        if self._prior is None or self._season != int(store.season):
            self.fit(store)
        f = self._window_fit(store)
        ix = f.ix
        if ix.n == 0:                      # nothing to rate yet: decline the window
            return None
        hc, ac = ix.col(games["home_id"]), ix.col(games["away_id"])
        ok = (hc >= 0) & (ac >= 0)
        hs, as_ = np.where(ok, hc, 0), np.where(ok, ac, 0)
        cgb = games["conf_game"].fillna(False).to_numpy(bool)
        site = _site_weight(games["neutral"].to_numpy(bool), cgb)

        cg = games["conf_game"].fillna(False).to_numpy(bool).astype(float) \
            if P["conf_terms"] else np.zeros(len(games))
        eh = f.level + site * (f.hca_off + f.hdev[hs]) + f.off[hs] + f.dfn[as_] \
            + cg * f.conf
        ea = f.level + site * (f.hca_def - f.hdev[hs]) + f.off[as_] + f.dfn[hs] \
            + cg * f.conf
        venue = (~games["neutral"].to_numpy(bool)).astype(float)   # the tempo design's
        logp = f.pc + venue * f.pc_home + cg * f.pc_conf + f.pace[hs] + f.pace[as_]
        poss = np.exp(logp)
        e = float(P["pace_exp"])
        if e != 1.0:
            poss = np.exp(f.pc) ** (1.0 - e) * poss ** e

        if P["ot_bump"]:
            m = (eh - ea) * poss / 100.0
            poss = poss * (1.0 + float(P["ot_bump"]) * np.exp(-(m ** 2) / (2 * 11.0 ** 2)))
        ph, pa = eh * poss / 100.0, ea * poss / 100.0
        if P["margin_scale"] != 1.0:
            mid, half = (ph + pa) / 2.0, (ph - pa) / 2.0 * float(P["margin_scale"])
            ph, pa = mid + half, mid - half
        if P["rest"]:
            dr = (pd.to_numeric(games["rest_home"], errors="coerce").fillna(2.0)
                  - pd.to_numeric(games["rest_away"], errors="coerce").fillna(2.0))
            bump = float(P["rest"]) * np.clip(dr.to_numpy(float), -3.0, 3.0) / 2.0
            ph, pa = ph + bump, pa - bump

        out = pd.DataFrame({"game_id": games["game_id"].to_numpy(),
                            "pred_home": ph, "pred_away": pa})
        return out[ok].reset_index(drop=True)


# ---------------------------------------------------------------- features

def _torvik_prior(store, season: int):
    """Torvik's end-of-season adjoe/adjde for `season`, centred onto our scale.

    A second opinion on last season's team strength: `adjoe`/`adjde` are already
    points per 100 against an average opponent, so centring them gives exactly the
    units of the fitted `off`/`dfn` effects (positive `dfn` = allows more).
    """
    try:
        tv = store.torvik_prev(season)
    except Exception:                          # pragma: no cover
        return None
    if tv is None or not len(tv) or "adjoe" not in tv:
        return None
    tv = tv.dropna(subset=["espn_team_id", "adjoe", "adjde"]).copy()
    if not len(tv):
        return None
    tv["espn_team_id"] = tv["espn_team_id"].astype("int64")
    tv = tv.groupby("espn_team_id")[["adjoe", "adjde"]].mean()
    return pd.DataFrame({"off": tv["adjoe"] - tv["adjoe"].mean(),
                         "dfn": tv["adjde"] - tv["adjde"].mean()})

def _pre_features(pre: pd.DataFrame, prev_net: pd.Series | None) -> pd.DataFrame | None:
    """Preseason frame -> numeric features indexed by espn_team_id.

    Everything is imputed to a sensible *low* value rather than dropped: an absent
    On3 class means the team signed nobody ranked, not that the datum is missing.
    """
    if pre is None or not len(pre):
        return None
    d = pre.dropna(subset=["espn_team_id"]).copy()
    d["espn_team_id"] = d["espn_team_id"].astype("int64")
    d = d.set_index("espn_team_id")
    out = pd.DataFrame(index=d.index)
    ret = pd.to_numeric(d.get("ret_min_share"), errors="coerce")
    out["ret"] = (ret.fillna(ret.median() if ret.notna().any() else 0.45) - 0.45)
    rp = pd.to_numeric(d.get("recruit_points"), errors="coerce").fillna(0.0)
    out["rec"] = np.log1p(rp) - np.log1p(rp[rp > 0].median() if (rp > 0).any() else 1.0)
    ap = pd.to_numeric(d.get("ap_preseason"), errors="coerce")
    out["ap"] = np.where(ap.notna(), (26.0 - ap.fillna(26.0)) / 25.0, 0.0)
    pn = pd.to_numeric(d.get("portal_net"), errors="coerce").fillna(0.0)
    out["portal"] = np.clip(pn, -8, 8) / 8.0
    pr = pd.to_numeric(d.get("portal_in_rating"), errors="coerce")
    out["portal_rtg"] = (pr.fillna(0.0) - (pr.median() if pr.notna().any() else 0.0)) \
        * (pr.notna().astype(float))
    r247 = pd.to_numeric(d.get("recruit_points_247"), errors="coerce")
    out["rec247"] = np.where(r247.notna(), r247.fillna(0.0) / 300.0, 0.0)
    if prev_net is not None and P["pre_interact"]:
        pn = prev_net.reindex(out.index).fillna(0.0).astype(float)
        out["prev"] = pn / 10.0
        out["prev_ret"] = (pn / 10.0) * out["ret"]
        out["prev_ap"] = (pn / 10.0) * out["ap"]
    return out.astype(float)
