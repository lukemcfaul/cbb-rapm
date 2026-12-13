"""The matchup engine: predict each side's four factors, then convert factors to points.

The pipeline, in four steps, all of it rebuilt from `store.team_box_before` at the
start of every weekly window:

1. **Profiles.** Every team-game of the season to date is reduced to the four
   factors (eFG%, TOV%, ORB%, FTR) plus the shot mix (3PA rate, 3P%, 2P%), the
   pace of the game and the points per possession. Each of those is then
   opponent-adjusted by one ridge regression with a team-**offence** dummy, a
   team-**defence** dummy, an intercept, a site term and a neutral-floor term,
   fit in the natural link of the quantity (log-odds for rates, log for FTR and
   pace). Every outcome shares one design matrix, so nine adjusted profiles cost
   one Cholesky factorisation - which is why 13 seasons run in 21 seconds.

2. **Matchup.** The offensive factor team A gets against defence B is the
   additive standard in link space, `mu + o_A + d_B + hca*site`. Second-stage
   interaction terms (rebounding super-additivity, three-point reliance against
   three-point defence, pace mismatch) are implemented and measured but ship
   switched off: see docs/reports/model-fourfactors.md section 4.

3. **Factors to points.** A weighted least-squares fit of realised PPP on the
   realised factors, refit each window on the same rows (`R^2 ~ 0.98`), is the
   conversion. Linear, so plugging shrunk predicted factors into it is honest.

4. **Points.** `poss = exp(mu_pace + p_home + p_away)` - the same multiplicative
   form as `hoops.project.project` - times PPP, with the summed efficiency shrunk
   harder than the difference (the total regresses at ~0.7 where the margin
   regresses at 1.0) and an as-of recalibration of margin and total on top.

Early season the profiles are held up by a prior: the two previous seasons are
fit first, the older of them decayed, and the current-season fit is penalised
*toward* that prior times a year-to-year carryover rather than toward the league
mean - so week 1 is last year's team properly regressed and March is almost all
current-season evidence. A small regression of realised ratings on the carried
prior plus preseason features (returning minutes, recruiting, portal, AP),
pooled over the last three completed seasons, corrects the prior in September.
Non-D1 opponents (3-4 % of box rows, median one game apiece) are pooled into a
single bucket team rather than given dummies of their own, so a 40-point win over
a non-D1 visitor is credited against a bad team instead of an average one.

Nothing here reads a line, a score from the window being predicted, or any
end-of-season file. The only direct read of the raw tree is `teams_<season>`
for the D1 membership list, which the Store has no accessor for and which is
never asked for a season later than the test season.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

MODEL_NAME = "fourfactors"

# ---------------------------------------------------------------- knobs

CFG = dict(
    prior_mode="center",  # "center": shrink toward a regressed prev-season prior
                          # "pool":   one fit over both seasons, prev rows downweighted
    lam_team=6.0,         # ridge weight on each team O/D effect (units: team-games)
    lam_prev=0.3,         # ... in the previous-season fit, which has a full season
    lam_level=1e-6,       # intercept and site term are effectively unpenalised
    carry=0.85,           # year-to-year carryover of a team rating (centre mode)
    prior_seasons=2,      # how many previous seasons feed the prior fit
    recency_tau=180.0,    # in-season exponential recency decay constant, in days
    preseason_prior=True, # shift the carried prior with preseason roster features
    pre_hist=3,           # completed seasons the preseason regression is fit on
    use_ret=False,        # include ret_min_share (leaks a little; adds nothing)
    neutral_hca=0.25,     # share of the home edge the designated host keeps at a
                          # "neutral" site
    lam_def_mult=1.0,     # extra shrinkage on the defensive half of every factor
    cal_obj="mae",        # "mae": pick the calibration slope by absolute error
    ppp_sum_gain=0.75,    # shrinkage of the two sides' summed efficiency
    ot_bump=0.0,          # expected overtime points added to a pick'em total
    ot_sd=11.0,           # ... falling off with the projected margin at this sd
    winsor=2.5,           # clip each fitted outcome at this many sd (0 = off)
    rest=0.0,             # points of margin per day of rest advantage
    carry0=0.5,           # weight on previous-season rows at game 0 (pool mode)
    carry_k=12.0,         # ... halved every `carry_k` games played per team
    carry_floor=0.05,
    ft_shrink=40.0,       # pseudo free-throw attempts of shrinkage on team FT%
    interactions=False,   # second-stage style-clash terms - measured, did not help
    factor_hca=True,      # home edge inside each factor, not as a flat margin
    flat_hca=0.0,         # extra flat home-margin bump (points) on top
    blend_direct=0.7,     # weight on directly-adjusted PPP vs the factor-built PPP
    calibrate=True,       # as-of recalibration of margin and total
    cal_min=3000,         # ... once this many graded predictions are in hand
    cal_window=0,         # fit it on only the most recent N graded games (0 = all)
    cal_shrink_m=1.0,     # 0 = bias correction only, 1 = full slope correction
    cal_shrink_t=1.0,
)

# the box-score columns this model reads, and nothing else
BOX_COLS = ["game_id", "game_date", "team_id", "opponent_team_id", "team_home_away",
            "team_score", "opponent_team_score", "field_goals_made",
            "field_goals_attempted", "three_point_field_goals_made",
            "three_point_field_goals_attempted", "free_throws_made",
            "free_throws_attempted", "offensive_rebounds", "defensive_rebounds",
            "total_turnovers", "turnovers"]

# outcome name -> (link, inverse link). All nine share one design matrix.
EPS = 1e-3


def _logit(p):
    p = np.clip(np.asarray(p, float), 0.02, 0.98)
    return np.log(p / (1.0 - p))


def _expit(x):
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, float), -12, 12)))


def _log(x):
    return np.log(np.clip(np.asarray(x, float), EPS, None))


LINKS = {
    "efg":   (_logit, _expit),
    "tov":   (_logit, _expit),
    "orb":   (_logit, _expit),
    "ftr":   (_log, np.exp),
    "fg3r":  (_logit, _expit),
    "fg3p":  (_logit, _expit),
    "fg2p":  (_logit, _expit),
    "lposs": (lambda x: _log(x), np.exp),
    "ppp":   (lambda x: np.asarray(x, float), lambda x: np.asarray(x, float)),
}
OUTCOMES = tuple(LINKS)
FACTORS = ("efg", "tov", "orb", "ftr")


PRE_FEATS = ("ret", "new", "rec", "ap", "pnet", "pin")


# ---------------------------------------------------------------- team-game table

def team_games(box: pd.DataFrame, neutral: set | None = None) -> pd.DataFrame:
    """One row per team-game: the four factors, the shot mix, pace and PPP.

    `box` is raw ESPN `team_box` rows (both sides of every game). Rows are paired
    on (game_id, opponent) so each row carries its opponent's defensive rebounds
    and possession estimate.

    `neutral` is the set of neutral-site game ids. ESPN's team box labels one side
    of a neutral-site game "home" anyway, so without this the home-court term is
    fit partly on games that had no home court; those rows instead get `site = 0`
    and a `neut` flag of their own, which lets the fit carry the separate
    neutral-floor effect (tournament games are slower and lower-scoring).
    """
    if box is None or box.empty:
        return pd.DataFrame(columns=["team_id", "opp_id", "game_date", "site",
                                     "neut"] + list(OUTCOMES))
    b = box.copy()
    to = b["total_turnovers"].where(b["total_turnovers"].notna(), b["turnovers"])
    b["tov_n"] = to.astype(float)
    b["poss"] = (b["field_goals_attempted"] - b["offensive_rebounds"] + b["tov_n"]
                 + 0.44 * b["free_throws_attempted"]).astype(float)
    right = b[["game_id", "team_id", "defensive_rebounds", "poss"]].rename(
        columns={"team_id": "opponent_team_id", "defensive_rebounds": "opp_drb",
                 "poss": "opp_poss"})
    m = b.merge(right, on=["game_id", "opponent_team_id"], how="inner")
    m = m[(m["field_goals_attempted"] > 0) & (m["poss"] > 10) & (m["opp_poss"] > 10)]
    neut = (m["game_id"].isin(neutral).to_numpy() if neutral
            else np.zeros(len(m), bool))
    if m.empty:
        return pd.DataFrame(columns=["team_id", "opp_id", "game_date", "site",
                                     "neut"] + list(OUTCOMES))

    fga = m["field_goals_attempted"].astype(float)
    fgm = m["field_goals_made"].astype(float)
    tpa = m["three_point_field_goals_attempted"].astype(float)
    tpm = m["three_point_field_goals_made"].astype(float)
    fta = m["free_throws_attempted"].astype(float)
    ftm = m["free_throws_made"].astype(float)
    orb = m["offensive_rebounds"].astype(float)
    gposs = 0.5 * (m["poss"] + m["opp_poss"])

    out = pd.DataFrame({
        "team_id": m["team_id"].astype("int64"),
        "opp_id": m["opponent_team_id"].astype("int64"),
        "game_date": m["game_date"],
        "site": np.where(neut, 0.0,
                         np.where(m["team_home_away"].eq("home"), 0.5,
                                  np.where(m["team_home_away"].eq("away"), -0.5, 0.0))),
        "neut": neut.astype(float),
        "efg": (fgm + 0.5 * tpm) / fga,
        "tov": m["tov_n"].astype(float) / gposs,
        "orb": orb / (orb + m["opp_drb"].astype(float)).replace(0, np.nan),
        "ftr": fta / fga,
        "fg3r": tpa / fga,
        "fg3p": (tpm / tpa.replace(0, np.nan)),
        "fg2p": ((fgm - tpm) / (fga - tpa).replace(0, np.nan)),
        "lposs": gposs,
        "ppp": m["team_score"].astype(float) / gposs,
        "fta": fta, "ftm": ftm,
    })
    out["orb"] = out["orb"].fillna(0.30)
    out["fg3p"] = out["fg3p"].fillna(0.34)
    out["fg2p"] = out["fg2p"].fillna(0.49)
    return out.reset_index(drop=True)


# ---------------------------------------------------------------- the ridge

class Profiles:
    """Opponent-adjusted offence / defence effects for every outcome, in link space."""

    def __init__(self, mu, off, dff, site, neut, idx, lg):
        self.mu = mu          # {outcome: intercept}
        self.off = off        # {outcome: array over team slots}
        self.dff = dff
        self.site = site      # {outcome: home-minus-away coefficient}
        self.neut = neut      # {outcome: neutral-site level shift}
        self.idx = idx        # {team_id: slot}; slot 0 is the pooled non-D1 bucket
        self.lg = lg          # {outcome: league mean in natural units}
        self.ft_pct = {}      # offence-only, shrunk; defence barely touches it
        self.ft_lg = 0.70
        self.conv = None      # factors -> PPP coefficients
        self.conv_r2 = float("nan")
        self.inter = {}       # second-stage interaction coefficients

    def slot(self, team_id):
        return self.idx.get(int(team_id), 0)


def _season_of_date(ts) -> int:
    ts = pd.Timestamp(ts)
    return int(ts.year + 1) if ts.month >= 7 else int(ts.year)


def team_index(d1: set[int]) -> dict:
    """{team_id -> design slot}. Slot 0 is the pooled non-D1 bucket.

    Non-D1 opponents are 3-4 % of box rows with a median of one game apiece, so a
    dummy of its own would be shrunk straight back to the league mean and a
    40-point win over one would be credited as a 40-point win over an average D1
    team. One shared bucket, fit on all several hundred such games, is honest.

    Built from the D1 roster of the season rather than from the rows in hand, so
    the slot numbering is identical in the previous-season fit and in every
    window of the current one.
    """
    return {int(t): i + 1 for i, t in enumerate(sorted(d1))}


def fit_profiles(tg: pd.DataFrame, idx: dict, w: np.ndarray, lam: float,
                 cfg: dict, prior: "Profiles | None" = None,
                 carry: float = 1.0) -> Profiles:
    """One ridge per outcome, all sharing a single design matrix.

    Design columns: intercept, one offence dummy per team slot, one defence dummy
    per team slot, and the site term (+1/2 home, -1/2 away, 0 neutral). Team
    effects are penalised toward `prior` (its ratings multiplied by `carry`, the
    year-to-year carryover) with weight `lam`, in units of effective team-games;
    with no prior they are penalised toward the league mean. The intercept and
    the site term are free.
    """
    T = len(idx) + 1
    oi = tg["team_id"].map(lambda t: idx.get(int(t), 0)).to_numpy(np.int64)
    di = tg["opp_id"].map(lambda t: idx.get(int(t), 0)).to_numpy(np.int64)
    n = len(tg)
    p = 1 + 2 * T + 2   # intercept | offence | defence | site | neutral floor

    rows = np.repeat(np.arange(n), 3)
    cols = np.empty(3 * n, np.int64)
    cols[0::3] = 0
    cols[1::3] = 1 + oi
    cols[2::3] = 1 + T + di
    vals = np.ones(3 * n)
    X = sparse.csr_matrix((vals, (rows, cols)), shape=(n, p - 2))
    site = tg["site"].to_numpy(float)
    neut = tg["neut"].to_numpy(float) if "neut" in tg else np.zeros(n)
    X = sparse.hstack([X, sparse.csr_matrix(np.column_stack([site, neut]))],
                      format="csr")

    Xw = X.multiply(w.reshape(-1, 1)).tocsr()
    A = np.asarray((X.T @ Xw).todense())
    pen = np.full(p, float(lam))
    # defence is the less persistent half of most factors (opponent three-point
    # percentage above all), so it may be shrunk harder than offence
    pen[1 + T:1 + 2 * T] = float(lam) * float(cfg["lam_def_mult"])
    pen[0] = pen[-2] = pen[-1] = float(cfg["lam_level"])
    A[np.diag_indices_from(A)] += pen
    c = cho_factor(A, lower=True)

    mu, off, dff, sc, nt, lg = {}, {}, {}, {}, {}, {}
    for name in OUTCOMES:
        link, _ = LINKS[name]
        y = link(tg[name].to_numpy(float))
        y = np.nan_to_num(y, nan=float(np.nanmean(y)))
        if cfg["winsor"]:
            # one 35-point blow-out should not move a rating as far as its raw
            # factor line says it should
            m, sd = float(np.mean(y)), float(np.std(y))
            y = np.clip(y, m - cfg["winsor"] * sd, m + cfg["winsor"] * sd)
        rhs = np.asarray(Xw.T @ y).ravel()
        if prior is not None:
            ctr = np.concatenate([[prior.mu[name]], carry * prior.off[name],
                                  carry * prior.dff[name],
                                  [prior.site[name], prior.neut[name]]])
            ctr = np.nan_to_num(ctr)
            rhs = rhs + pen * ctr
        beta = cho_solve(c, rhs)
        mu[name] = float(beta[0])
        off[name] = beta[1:1 + T]
        dff[name] = beta[1 + T:1 + 2 * T]
        sc[name] = float(beta[-2])
        nt[name] = float(beta[-1])
        lg[name] = float(np.average(tg[name].to_numpy(float), weights=w))
    prof = Profiles(mu, off, dff, sc, nt, idx, lg)

    fta = tg["fta"].to_numpy(float) * w
    ftm = tg["ftm"].to_numpy(float) * w
    prof.ft_lg = float(ftm.sum() / max(fta.sum(), 1.0))
    if prior is not None:
        prof.ft_lg = prior.ft_lg if fta.sum() < 500 else prof.ft_lg
    g = pd.DataFrame({"t": tg["team_id"].to_numpy(np.int64), "a": fta, "m": ftm}) \
        .groupby("t")[["a", "m"]].sum()
    pri = prof.ft_pct if prior is None else prior.ft_pct
    base = pd.Series({t: pri.get(t, prof.ft_lg) for t in g.index}) if prior is not None \
        else pd.Series(prof.ft_lg, index=g.index)
    k = float(cfg["ft_shrink"])
    prof.ft_pct = ((g["m"] + k * base) / (g["a"] + k)).to_dict()
    return prof


# ---------------------------------------------------------------- factors -> points

def fit_conversion(tg: pd.DataFrame, w: np.ndarray, prof: Profiles) -> None:
    """Weighted least squares of realised PPP on the realised factors.

    `ftpts` is FTR x FT%, i.e. free-throw points per field-goal attempt - the piece
    of the scoring identity the four factors alone cannot carry, since FTR counts
    trips and not makes.
    """
    ftpct = (tg["ftm"] / tg["fta"].replace(0, np.nan)).fillna(prof.ft_lg).to_numpy(float)
    Z = np.column_stack([np.ones(len(tg)),
                         tg["efg"].to_numpy(float),
                         tg["tov"].to_numpy(float),
                         tg["orb"].to_numpy(float),
                         tg["ftr"].to_numpy(float),
                         tg["ftr"].to_numpy(float) * ftpct])
    y = tg["ppp"].to_numpy(float)
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(Z * sw.reshape(-1, 1), y * sw, rcond=None)
    prof.conv = beta
    resid = y - Z @ beta
    ybar = np.average(y, weights=w)
    prof.conv_r2 = float(1.0 - np.average(resid ** 2, weights=w)
                         / np.average((y - ybar) ** 2, weights=w))


def ppp_from_factors(prof: Profiles, efg, tov, orb, ftr, ftpct):
    b = prof.conv
    return (b[0] + b[1] * efg + b[2] * tov + b[3] * orb + b[4] * ftr
            + b[5] * ftr * ftpct)


# ---------------------------------------------------------------- interactions

INTER_NAMES = ("orb_x", "three_x", "pace_x")


def _inter_features(prof: Profiles, oi, di):
    """Style-clash features for one matchup, built from the adjusted profiles.

    * `orb_x`   - offensive-rebounding strength x the opponent's rebounding defence
                  (does elite ORB beat elite DRB by more than additively?)
    * `three_x` - three-point reliance x the opponent's three-point defence
    * `pace_x`  - how far this matchup's tempo sits from the league's
    """
    o_orb, d_orb = prof.off["orb"][oi], prof.dff["orb"][di]
    o_3r, d_3p = prof.off["fg3r"][oi], prof.dff["fg3p"][di]
    pace = prof.off["lposs"][oi] + prof.dff["lposs"][di]
    return {"orb_x": o_orb * d_orb, "three_x": o_3r * d_3p, "pace_x": pace}


def fit_interactions(tg: pd.DataFrame, w: np.ndarray, prof: Profiles) -> None:
    """Second stage: regress the additive model's residuals on the clash terms."""
    oi = tg["team_id"].map(prof.slot).to_numpy(np.int64)
    di = tg["opp_id"].map(prof.slot).to_numpy(np.int64)
    site = tg["site"].to_numpy(float)
    feats = _inter_features(prof, oi, di)
    sw = np.sqrt(w)
    for name in ("efg", "tov", "orb", "ftr", "lposs", "ppp"):
        link, _ = LINKS[name]
        y = link(tg[name].to_numpy(float))
        y = np.nan_to_num(y, nan=float(np.nanmean(y)))
        pred = (prof.mu[name] + prof.off[name][oi] + prof.dff[name][di]
                + prof.site[name] * site)
        r = y - pred
        Z = np.column_stack([np.ones(len(tg))] + [feats[k] for k in INTER_NAMES])
        beta, *_ = np.linalg.lstsq(Z * sw.reshape(-1, 1), r * sw, rcond=None)
        prof.inter[name] = beta[1:]      # drop the intercept: the ridge owns the level


def predict_outcome(prof: Profiles, name: str, oi, di, site, use_inter: bool,
                    factor_hca: bool, neut=0.0):
    """The matchup model for one outcome, in link space, then inverted."""
    x = prof.mu[name] + prof.off[name][oi] + prof.dff[name][di] + prof.neut[name] * neut
    if factor_hca:
        x = x + prof.site[name] * site
    if use_inter and name in prof.inter:
        feats = _inter_features(prof, oi, di)
        for k, b in zip(INTER_NAMES, prof.inter[name]):
            x = x + b * feats[k]
    return LINKS[name][1](x)


# ---------------------------------------------------------------- the model

class Model:
    """Rebuilt once per weekly window; keeps only its own prediction history."""

    def __init__(self, **over):
        self.cfg = dict(CFG)
        self.cfg.update(over)
        self._prev_box: dict[int, pd.DataFrame] = {}
        self._d1: dict[int, set] = {}
        self._hist: list[pd.DataFrame] = []
        self._cal = None
        self._base: dict = {}
        self._idx: dict = {}
        self._idx_key = None
        self._pre = None
        self._pre_key = None
        self._neut: set = set()
        self._neut_at = None

    # ---------------- data

    def _d1_set(self, store, season: int) -> set:
        if season not in self._d1:
            p = store.raw / f"teams_{season}.parquet"
            ids = set()
            if p.exists():
                ids = set(pd.read_parquet(p, columns=["team_id"])["team_id"]
                          .dropna().astype("int64"))
            self._d1[season] = ids
        return self._d1[season]

    def _neutral(self, store) -> set:
        """Neutral-site game ids, from the canonical table's completed games."""
        if self._neut_at != store.now:
            gb = store.games_before(store.now)
            self._neut = set(gb.loc[gb["neutral"].fillna(False), "game_id"]
                             .astype("int64"))
            self._neut_at = store.now
        return self._neut

    def _season_rows(self, store, season: int) -> pd.DataFrame:
        """One completed season's team-games. Fixed once the season is over."""
        if season not in self._prev_box:
            try:
                box = store.team_box_before(store.now, seasons=[season],
                                            columns=BOX_COLS)
            except Exception:
                box = pd.DataFrame()
            self._prev_box[season] = team_games(box, self._neutral(store))
        return self._prev_box[season]

    def _back_rows(self, store, season: int, back: int) -> pd.DataFrame:
        """The `back` seasons before `season`, older ones decayed by `carry`."""
        frames = []
        for s in range(season - back, season):
            tg = self._season_rows(store, s)
            if len(tg):
                frames.append(tg.assign(_w=self.cfg["carry"] ** (season - 1 - s)))
        if not frames:
            return pd.DataFrame(columns=["team_id", "opp_id", "site", "neut", "_w"])
        return pd.concat(frames, ignore_index=True)

    def _season_idx(self, store, season: int) -> dict:
        """One design index per test season, wide enough for every fit it needs."""
        if self._idx_key != season:
            span = int(self.cfg["prior_seasons"]) + int(self.cfg["pre_hist"]) + 1
            d1: set = set()
            for s in range(season - span, season + 1):
                d1 |= self._d1_set(store, s)
            # the slot numbering changes with the span, so every fit cached
            # against the old one goes
            self._idx, self._idx_key = team_index(d1), season
            self._base, self._pre, self._pre_key = {}, None, None
        return self._idx

    def _base_prior(self, store, season: int, idx: dict):
        """Carry-decayed ridge fit on the seasons before `season` - the raw prior."""
        if season not in self._base:
            rows = self._back_rows(store, season, int(self.cfg["prior_seasons"]))
            self._base[season] = None if len(rows) < 200 else fit_profiles(
                rows, idx, rows["_w"].to_numpy(float), self.cfg["lam_prev"], self.cfg)
        return self._base[season]

    def _full_fit(self, store, season: int, idx: dict):
        """Ridge fit on one complete season - the target of the preseason regression."""
        key = ("full", season)
        if key not in self._base:
            rows = self._season_rows(store, season)
            self._base[key] = None if len(rows) < 200 else fit_profiles(
                rows, idx, np.ones(len(rows)), self.cfg["lam_prev"], self.cfg)
        return self._base[key]

    # ---------------- the preseason prior

    def _pre_features(self, store, season: int, idx: dict) -> np.ndarray:
        """Preseason features per design slot, z-scored within the season.

        Columns: returning-minutes share, a newcomer flag, the incoming recruiting
        class, preseason AP standing, and net / incoming-quality transfer portal.
        Portal columns only exist from 2022 and 247 ranks are top-50 only, so an
        absent feature arrives as a column of zeros and its coefficient simply
        stops mattering.
        """
        T = len(idx) + 1
        ps = store.preseason(season)
        if ps is None or ps.empty:
            return np.zeros((T, len(PRE_FEATS)))
        ps = ps.dropna(subset=["espn_team_id"]).copy()
        ps["slot"] = ps["espn_team_id"].astype("int64").map(idx)
        ps = ps.dropna(subset=["slot"])
        raw = pd.DataFrame({
            "ret": ps["ret_min_share"] if self.cfg["use_ret"] else np.nan,
            "new": ps["prev_min"].isna() | (ps["prev_min"].fillna(0) <= 0),
            "rec": np.log1p(ps["recruit_points"].fillna(0.0)),
            "ap": np.where(ps["ap_preseason"].notna(),
                           (26.0 - ps["ap_preseason"].fillna(26.0)) / 25.0, 0.0),
            "pnet": ps["portal_net"],
            "pin": ps["portal_in_rating"],
        }, index=ps["slot"].astype(int).to_numpy())
        out = np.zeros((T, len(PRE_FEATS)))
        for k, name in enumerate(PRE_FEATS):
            v = pd.to_numeric(raw[name], errors="coerce").astype(float)
            if not np.isfinite(v).any():
                continue
            v = v.fillna(v.median())
            sd = float(v.std())
            z = (v - v.mean()) / sd if sd > 1e-9 else v * 0.0
            out[v.index.to_numpy(), k] = z.to_numpy()
        return out

    def _pre_prior(self, store, season: int, idx: dict, base):
        """Shift the carried prior with preseason roster information.

        For each of the last `pre_hist` completed seasons the model already knows
        both halves of the answer: what the carried prior said in September, and
        what the season's own ridge fit ended up saying. Regressing the second on
        the first plus the preseason features - pooled over those seasons, one
        small OLS per outcome and side - gives the September correction, which is
        then applied to this season's prior. Nothing in it is fit on the season
        being predicted.
        """
        if not self.cfg["preseason_prior"] or base is None:
            return base, self.cfg["carry"]
        if self._pre_key == season:
            return self._pre, 1.0

        hist = []
        for s in range(season - int(self.cfg["pre_hist"]), season):
            tgt, bse = self._full_fit(store, s, idx), self._base_prior(store, s, idx)
            if tgt is None or bse is None:
                continue
            live = np.zeros(len(idx) + 1, bool)
            for t in self._d1_set(store, s):
                sl = idx.get(int(t))
                if sl is not None:
                    live[sl] = True
            hist.append((tgt, bse, self._pre_features(store, s, idx), live))
        if not hist:
            return base, self.cfg["carry"]

        feats_now = self._pre_features(store, season, idx)
        carry = float(self.cfg["carry"])
        adj = Profiles(dict(base.mu), {}, {}, dict(base.site), dict(base.neut),
                       idx, dict(base.lg))
        adj.ft_pct, adj.ft_lg = base.ft_pct, base.ft_lg
        for name in OUTCOMES:
            for side in ("off", "dff"):
                X = np.vstack([np.column_stack(
                    [np.ones(l.sum()), carry * getattr(b, side)[name][l], f[l]])
                    for _, b, f, l in hist])
                y = np.concatenate([getattr(t, side)[name][l] for t, _, _, l in hist])
                beta, *_ = np.linalg.lstsq(X, y, rcond=None)
                Z = np.column_stack([np.ones(len(idx) + 1),
                                     carry * getattr(base, side)[name], feats_now])
                getattr(adj, side)[name] = Z @ beta
        self._pre, self._pre_key = adj, season
        return adj, 1.0

    def _profiles(self, store, season: int):
        """Fit every adjusted profile as of the window start."""
        cfg = self.cfg
        cur = team_games(store.team_box_before(store.now, seasons=[season],
                                               columns=BOX_COLS),
                         self._neutral(store))
        if len(cur) and cfg["recency_tau"] < 1e6:
            age = (pd.Timestamp(store.now) - cur["game_date"]).dt.days.to_numpy(float)
            cur = cur.assign(_w=np.exp(-np.clip(age, 0, None) / cfg["recency_tau"]))
        else:
            cur = cur.assign(_w=1.0)
        idx = self._season_idx(store, season)
        prev = self._back_rows(store, season, int(cfg["prior_seasons"]))
        n_teams = max(len(self._d1_set(store, season)), 1)
        gp = len(cur) / n_teams                       # games played per team, so far
        decay = max(cfg["carry0"] * 0.5 ** (gp / cfg["carry_k"]), cfg["carry_floor"])

        if prev.empty:
            pooled, w = cur, cur["_w"].to_numpy(float)
        elif cur.empty:
            pooled, w = prev, decay * prev["_w"].to_numpy(float)
        else:
            pooled = pd.concat([prev, cur], ignore_index=True)
            w = np.concatenate([decay * prev["_w"].to_numpy(float),
                                cur["_w"].to_numpy(float)])
        if len(pooled) < 200:
            return None, None, None

        base = self._base_prior(store, season, idx) \
            if cfg["prior_mode"] == "center" else None
        if base is None:
            return fit_profiles(pooled, idx, w, cfg["lam_team"], cfg), pooled, w
        prior, carry = self._pre_prior(store, season, idx, base)
        use, wu = (cur, cur["_w"].to_numpy(float)) if len(cur) >= 50 \
            else (prev, np.full(len(prev), 1e-9))
        prof = fit_profiles(use, idx, wu, cfg["lam_team"], cfg,
                            prior=prior, carry=carry)
        return prof, pooled, w

    # ---------------- prediction

    def predict(self, store, games: pd.DataFrame):
        season = int(games["season"].iloc[0])
        prof, tg, w = self._profiles(store, season)
        if prof is None:
            return None
        fit_conversion(tg, w, prof)
        if self.cfg["interactions"]:
            fit_interactions(tg, w, prof)

        hid = games["home_id"].to_numpy(np.int64)
        aid = games["away_id"].to_numpy(np.int64)
        ho = np.array([prof.slot(t) for t in hid])
        ao = np.array([prof.slot(t) for t in aid])
        # the site term is fit against a +1/2 home, -1/2 away coding, so that is
        # what the two sides of a matchup get back. A "neutral" game is not always
        # neutral - ESPN's designated home team at one still wins by more than
        # nothing - so it keeps `neutral_hca` of the edge.
        neut = games["neutral"].to_numpy(bool)
        site = np.where(neut, 0.5 * float(self.cfg["neutral_hca"]), 0.5)

        kw = dict(use_inter=self.cfg["interactions"],
                  factor_hca=self.cfg["factor_hca"], neut=neut.astype(float))
        hf = {f: predict_outcome(prof, f, ho, ao, +site, **kw) for f in FACTORS}
        af = {f: predict_outcome(prof, f, ao, ho, -site, **kw) for f in FACTORS}
        h_ft = np.array([prof.ft_pct.get(int(t), prof.ft_lg) for t in hid])
        a_ft = np.array([prof.ft_pct.get(int(t), prof.ft_lg) for t in aid])

        ppp_h = ppp_from_factors(prof, hf["efg"], hf["tov"], hf["orb"], hf["ftr"], h_ft)
        ppp_a = ppp_from_factors(prof, af["efg"], af["tov"], af["orb"], af["ftr"], a_ft)
        alpha = float(self.cfg["blend_direct"])
        if alpha > 0:
            ppp_h = (1 - alpha) * ppp_h + alpha * predict_outcome(
                prof, "ppp", ho, ao, +site, **kw)
            ppp_a = (1 - alpha) * ppp_a + alpha * predict_outcome(
                prof, "ppp", ao, ho, -site, **kw)

        # The *sum* of the two efficiencies is far less predictable than their
        # difference: measured against realised games the sum regresses with a
        # slope near 0.7 while pace comes back at 0.97 and the margin at 1.0. So
        # the sum gets its own shrinkage, applied before pace multiplies it up,
        # which moves the total without touching the margin.
        g = float(self.cfg["ppp_sum_gain"])
        if g != 1.0:
            lg = 2.0 * prof.lg["ppp"]
            tot = lg + g * (ppp_h + ppp_a - lg)
            dif = ppp_h - ppp_a
            ppp_h, ppp_a = 0.5 * (tot + dif), 0.5 * (tot - dif)

        # possessions: the multiplicative pace form of hoops.project.project
        poss = predict_outcome(prof, "lposs", ho, ao, site * 0.0, **kw)
        poss = np.clip(poss, 55.0, 85.0)

        ph = ppp_h * poss
        pa = ppp_a * poss
        if self.cfg["ot_bump"]:
            # a game that projects close has a real chance of overtime, and an
            # overtime is worth about 17 points of total. Blow-outs have none of
            # that, so the expected total is not a pure function of pace x PPP.
            pclose = np.exp(-(ph - pa) ** 2 / (2.0 * self.cfg["ot_sd"] ** 2))
            ph = ph + 0.5 * self.cfg["ot_bump"] * pclose
            pa = pa + 0.5 * self.cfg["ot_bump"] * pclose
        if self.cfg["rest"]:
            dr = (games["rest_home"].fillna(3.0) - games["rest_away"].fillna(3.0))
            bump = 0.5 * self.cfg["rest"] * np.clip(dr.to_numpy(float), -4, 4)
            ph, pa = ph + bump, pa - bump
        if self.cfg["flat_hca"]:
            bump = 0.5 * self.cfg["flat_hca"] * site
            ph, pa = ph + bump, pa - bump

        raw_h, raw_a = ph.copy(), pa.copy()
        ph, pa = self._calibrate(ph, pa)
        out = pd.DataFrame({"game_id": games["game_id"].to_numpy(),
                            "pred_home": ph, "pred_away": pa})
        if self.cfg["calibrate"]:
            self._hist.append(out.assign(_raw_h=raw_h, _raw_a=raw_a))
            self._refit_cal(store)
        return out

    # ---------------- as-of recalibration

    def _calibrate(self, ph, pa):
        if self._cal is None:
            return ph, pa
        (ma, mb), (ta, tb) = self._cal
        margin = mb * (ph - pa) + ma
        total = tb * (ph + pa) + ta
        return 0.5 * (total + margin), 0.5 * (total - margin)

    def _refit_cal(self, store) -> None:
        """Fit `actual ~ a + b*pred` on this model's own already-graded predictions."""
        if not self._hist:
            return
        h = pd.concat(self._hist, ignore_index=True)
        if len(h) < self.cfg["cal_min"]:
            return
        past = store.games_before(store.now)[["game_id", "home_score", "away_score"]]
        j = h.merge(past, on="game_id", how="inner")
        if len(j) < self.cfg["cal_min"]:
            return
        # the relation drifts - scoring levels and the spread of team quality both
        # move - so only the most recent graded games are used
        win = int(self.cfg["cal_window"])
        if win and len(j) > win:
            j = j.iloc[-win:]
        am = (j["home_score"] - j["away_score"]).to_numpy(float)
        at = (j["home_score"] + j["away_score"]).to_numpy(float)
        pm = (j["_raw_h"] - j["_raw_a"]).to_numpy(float)
        pt = (j["_raw_h"] + j["_raw_a"]).to_numpy(float)

        def fit(p, a, s):
            if self.cfg["cal_obj"] == "mae":
                # least squares calibrates the mean; the scorer is MAE, which wants
                # the conditional median, and with leptokurtic residuals the two
                # ask for slightly different slopes
                grid = np.linspace(0.80, 1.20, 41)
                err = [np.abs(a - (a.mean() - g * p.mean()) - g * p).mean()
                       for g in grid]
                b = float(grid[int(np.argmin(err))])
            else:
                b = float(np.polyfit(p, a, 1)[0])
            b = 1.0 + s * (b - 1.0)
            return float(a.mean() - b * p.mean()), b

        self._cal = (fit(pm, am, float(self.cfg["cal_shrink_m"])),
                     fit(pt, at, float(self.cfg["cal_shrink_t"])))
