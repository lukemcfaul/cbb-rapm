"""`bayes` - a hierarchical Bayesian scoring model (Dixon-Coles, basketballised).

Each team carries three latent parameters: an **attack** and a **defence** offset in
points per 100 possessions, and a **pace** offset in possessions. For a game at
`p` possessions,

    home_eff = mu + h*H + att_home - def_away          (+ e_h)
    away_eff = mu - h*H + att_away - def_home          (+ e_a)
    p        = pi + pace_home + pace_away              (+ e_p)
    (e_h, e_a) ~ N(0, sigma^2 [[1, rho], [rho, 1]])

and the projected scores are `p * eff / 100`. `H` is 1 at a hosted game, 0 at a
neutral site, so `2h` is the whole home-court edge per 100.

Three layers of pooling, which is the whole point of the model:

1. **Within season** - `att_i` is shrunk toward a preseason prior mean with a
   precision of `k_att` pseudo-games, so a team's rating is literally
   `(n * data + k * prior) / (n + k)`. November is prior-dominated by
   construction rather than by a hand-tuned blend weight.
2. **Conference** - `att_i ~ N(prior_i + ca_c, tau^2)`, `ca_c ~ N(0, nu^2)`. A
   conference whose members are collectively beating their priors moves together,
   which is how a low-data team inherits information from its peers.
3. **Season to season** - the preseason prior is a regression of last season's
   fitted rating onto itself interacted with `Store.preseason`'s returning-minutes
   share, plus recruiting, portal and preseason-AP shifts. The regression is fit
   on *previous* season pairs only, so the carryover weight is learned from history
   rather than asserted.

Inference is MAP by one sparse normal solve per weekly refit - normal likelihood
times normal priors is a structured ridge, so there is no optimiser loop and
nothing to warm-start. See `bayes_helpers` for the algebra, including what the
bivariate `rho` does (it re-weights the total channel against the margin channel).

A Laplace posterior covariance gives a predictive SD per game; with `DIAG = True`
the per-game SDs are dumped to `data/mbb/exp/bayes_diag.parquet` at exit so
interval coverage can be measured.

    cd src && python3 -m hoops.exp.harness run bayes
"""
from __future__ import annotations

import atexit
import collections
import os

import numpy as np
import pandas as pd

from . import bayes_helpers as H
from .. import games as G

MODEL_NAME = "bayes"
SEASONS = range(2015, 2028)

#: earliest season whose games may be used to build a previous-season rating
MIN_SEASON = 2011

#: write per-game predictive SDs for calibration checking
DIAG = os.environ.get("BAYES_DIAG", "") not in ("", "0")

HP: dict = {
    # ---- within-season shrinkage, in pseudo-games (k = sigma^2 / tau^2)
    "k_att": 8.0,
    "k_def": 8.0,
    "k_ca": 40.0,          # conference-offset prior; large => no conference layer
    "k_cd": 40.0,
    "k_pace": 4.0,
    "k_cp": 30.0,
    # ---- intercepts, shrunk to last season's value
    "k_mu": 40.0,
    "k_h": 60.0,
    "k_pi": 40.0,
    # ---- home-court structure: "one" = a single edge, "conf" = separate
    #      non-conference and conference edges (`conf_game` is pregame info)
    "hca": "one",
    # ---- own-team rest covariates (back-to-back flag + centred rest days)
    "rest": False,
    "k_z": 30.0,
    # ---- separate non-conference level for pace and scoring: November is all
    #      non-conference, and non-conference games run faster than the season mean
    "nc_level": False,
    "k_nc": 40.0,
    # ---- time decay inside the season (days); <=0 disables
    "half_life": 130.0,
    # ---- GLS weight exponent on possessions: scoring variance grows with
    #      possessions, so an efficiency residual is *less* noisy in a fast game
    "poss_weight": 0.0,
    # ---- previous season's games carried into the in-season fit
    "prev_w": 0.0,
    "prev_half_life": 260.0,
    # ---- bivariate home/away residual correlation (estimated, see report)
    "rho": 0.0,
    "fit_rho": True,
    # ---- winsorise the efficiency margin of a training game (per 100 poss).
    #      Blowouts are garbage time, not information; <=0 disables.
    "margin_cap": 0.0,
    # ---- share of three-point conversion replaced by the league rate before
    #      fitting: a hot shooting night is mostly luck, not information
    "luck": 0.3,
    "ft_luck": 0.3,
    # ---- re-inflation of the predicted margin / total after a luck-adjusted fit
    "margin_scale": 1.04,
    "total_scale": 1.0,
    # ---- end-of-season ("true talent") fits used as the carryover feature
    "eos_k_att": 4.0,
    "eos_k_def": 4.0,
    "eos_k_ca": 8.0,
    "eos_k_pace": 6.0,
    "eos_k_cp": 12.0,
    # ---- decay inside the end-of-season fit, anchored on the season's last game:
    #      March form predicts next November better than November form does
    "eos_half_life": 0.0,
    # ---- how many (t-1 -> t) pairs the transition regression is fit on
    "trans_pairs": 9,
    "trans_ridge": 1.0,
    # ---- add last season's Torvik end-of-season efficiencies to the prior design
    "use_torvik_prior": False,
    # ---- ablation switch: False shrinks every team to the league/conference mean
    #      instead of to a preseason prior (i.e. drops the season-to-season layer)
    "use_prior": True,
    # ---- fallbacks before any season has been fitted
    "mu0": 103.0,
    "h0": 1.9,
    "pi0": 69.0,
    "sigma2_0": 120.0,
}


# ---------------------------------------------------------------- the model

class Model:
    """Walk-forward hierarchical Bayes. One normal solve per weekly window."""

    def __init__(self, hp: dict | None = None):
        self.hp = dict(HP)
        if hp:
            self.hp.update(hp)
        self._conf: dict[int, dict] = {}        # season -> {team_id: conf label}
        self._sfit: dict[int, dict] = {}        # season -> end-of-season ratings
        self._poss: dict[int, pd.Series] = {}   # season -> game_id -> possessions
        self._tv: dict[int, pd.DataFrame] = {}  # season -> torvik prior features
        self._gb_key = None
        self._gb = None
        self._state: dict | None = None
        self.diag: list[pd.DataFrame] = []
        self.trace: list[dict] = []
        if DIAG:
            atexit.register(self._dump_diag)

    # ------------------------------------------------------------ plumbing

    def _games_before(self, store) -> pd.DataFrame:
        """`store.games_before(store.now)`, cached for the current clock."""
        if self._gb_key != store.now:
            self._gb = store.games_before(store.now)
            self._gb_key = store.now
        return self._gb

    def _poss_for(self, store, season: int) -> pd.DataFrame:
        """Per-game possessions and three-point volume for `season`, as of the clock."""
        if season in self._poss:
            return self._poss[season]
        tb = store.team_box_before(store.now, seasons=[season],
                                   columns=list(H.POSS_COLS))
        p = H.game_box(tb)
        if store.season is not None and season < store.season:
            self._poss[season] = p          # a finished season never changes again
        return p

    def _train(self, store, seasons) -> pd.DataFrame:
        """Completed games of `seasons` before the clock, joined to their box line.

        Adds `poss` and, when `luck > 0`, the luck-adjusted scores `ha`/`aa`: a share
        of each side's three-point conversion is replaced by the league rate, because
        a 12-for-20 night from deep is mostly variance and a rating model that takes
        it at face value chases noise.
        """
        gb = self._games_before(store)
        g = gb[gb["season"].isin(list(seasons))]
        if not len(g):
            return g.assign(poss=pd.Series(dtype="float64"),
                            ha=pd.Series(dtype="float64"),
                            aa=pd.Series(dtype="float64"))
        box = pd.concat([self._poss_for(store, int(s)) for s in sorted(set(g["season"]))])
        g = g.join(box, on="game_id")
        g = g[g["poss"].between(40.0, 120.0)]
        hs = g["home_score"].astype("float64")
        as_ = g["away_score"].astype("float64")
        for wt, m, a, pts, base in ((self.hp["luck"], "fg3m", "fg3a", 3.0, 0.345),
                                    (self.hp["ft_luck"], "ftm", "fta", 1.0, 0.700)):
            if not wt:
                continue
            made = g[f"{m}_home"].fillna(0) + g[f"{m}_away"].fillna(0)
            att = g[f"{a}_home"].fillna(0) + g[f"{a}_away"].fillna(0)
            # shrink the league rate toward its historical level: with a handful of
            # November games the pooled rate is itself noisy
            rate = float((made.sum() + 5000.0 * base) / (att.sum() + 5000.0))
            hs = hs - wt * pts * (g[f"{m}_home"] - rate * g[f"{a}_home"]).fillna(0.0)
            as_ = as_ - wt * pts * (g[f"{m}_away"] - rate * g[f"{a}_away"]).fillna(0.0)
        return g.assign(ha=hs, aa=as_)

    def _conf_map(self, store, season: int) -> dict:
        """team_id -> conference label, parsed from Torvik's pregame `conmatch`.

        `conmatch` reads "AWAYCONF at HOMECONF" (or "... vs. ..." at a neutral
        site) and is structural, pregame information - the only conference feed the
        Store exposes. Each team is assigned its modal label over the season's
        schedule, which is robust to the handful of mislabelled rows.
        """
        if season in self._conf:
            return self._conf[season]
        out: dict = {}
        try:
            sk = store.torvik_sked(season)
        except Exception:
            sk = None
        if sk is not None and len(sk):
            cm = sk["conmatch"].fillna("").astype(str)
            sep = np.where(cm.str.contains(" vs. "), " vs. ", " at ")
            rec: dict = collections.defaultdict(collections.Counter)
            for c, s, aw, hm in zip(cm, sep, sk["away_id"], sk["home_id"]):
                if s not in c:
                    continue
                c1, _, c2 = c.partition(s)
                if pd.notna(aw) and c1:
                    rec[int(aw)][c1.strip()] += 1
                if pd.notna(hm) and c2:
                    rec[int(hm)][c2.strip()] += 1
            out = {k: v.most_common(1)[0][0] for k, v in rec.items() if len(v)}
        self._conf[season] = out
        return out

    def _covars(self, g: pd.DataFrame):
        """(hx, z1, z2) design blocks for a frame of games.

        `hx` is antisymmetric (home +, away -): one column for a flat home edge, or
        two when `hca == "conf"` so non-conference and conference hosting get their
        own coefficient. `z1`/`z2` are each team's own rest.
        """
        hc = (~g["neutral"].to_numpy(bool)).astype(float)
        if self.hp["hca"] == "conf":
            cg = g["conf_game"].to_numpy(bool).astype(float)
            hx = np.column_stack([hc * (1.0 - cg), hc * cg])
        else:
            hx = hc.reshape(-1, 1)
        nc = (~g["conf_game"].to_numpy(bool)).astype(float).reshape(-1, 1) \
            if self.hp["nc_level"] else np.zeros((len(g), 0))
        if not self.hp["rest"]:
            return hx, nc, nc.copy()
        zs = []
        for c in ("rest_home", "rest_away"):
            r = pd.to_numeric(g[c], errors="coerce").to_numpy(float)
            r = np.where(np.isfinite(r), r, 3.0)
            zs.append(np.column_stack([(r <= 1.0).astype(float),
                                       (np.clip(r, 0.0, 7.0) - 3.0) / 3.0]))
        return hx, np.hstack([nc, zs[0]]), np.hstack([nc, zs[1]])

    def _zprior(self, prev) -> np.ndarray:
        """Prior means for the shared own-team coefficients (non-conference first)."""
        n_nc = 1 if self.hp["nc_level"] else 0
        n_rest = 2 if self.hp["rest"] else 0
        out = np.zeros(n_nc + n_rest)
        if prev is not None and n_nc:
            z = np.atleast_1d(np.asarray(prev.get("zc", []))).astype(float)
            if len(z):
                out[0] = z[0]
        return out

    def _kz(self) -> np.ndarray:
        """Per-coefficient prior precision for the shared own-team block."""
        hp = self.hp
        return np.array(([hp["k_nc"]] if hp["nc_level"] else [])
                        + ([hp["k_z"]] * 2 if hp["rest"] else []))

    # ------------------------------------------------- end-of-season ratings

    def _season_ratings(self, store, season: int) -> dict | None:
        """Fit the model to one *finished* season: the carryover feature.

        Flat priors (shrink to the conference/global mean), no time decay - this is
        a retrospective "true talent" estimate of a season that is entirely in the
        past, used only as an input to the next season's preseason prior.
        """
        if season in self._sfit:
            return self._sfit[season]
        if season < MIN_SEASON:
            return None
        hp = self.hp
        gm = self._train(store, [season])
        if len(gm) < 500:
            self._sfit[season] = None
            return None
        conf = self._conf_map(store, season)
        ids = sorted(set(gm["home_id"]) | set(gm["away_id"]))
        tidx = {t: i for i, t in enumerate(ids)}
        cidx, n_conf = _conf_index(ids, conf)
        hi = gm["home_id"].map(tidx).to_numpy(np.int64)
        ai = gm["away_id"].map(tidx).to_numpy(np.int64)
        hx, z1, z2 = self._covars(gm)
        p = gm["poss"].to_numpy(float)
        y1 = 100.0 * gm["ha"].to_numpy(float) / p
        y2 = 100.0 * gm["aa"].to_numpy(float) / p
        y1, y2 = H.winsorise_margin(y1, y2, hp["margin_cap"])
        w = H.decay_weights(gm["date"].to_numpy("datetime64[ns]"),
                            gm["date"].max(), hp["eos_half_life"])
        if hp["poss_weight"]:
            w = w * (p / 69.0) ** hp["poss_weight"]
        z = np.zeros(len(ids))

        kw = dict(n_team=len(ids), cidx=cidx, n_conf=n_conf,
                  prior_att=z, prior_def=z,
                  k_att=hp["eos_k_att"], k_def=hp["eos_k_def"],
                  k_ca=hp["eos_k_ca"], k_cd=hp["eos_k_ca"], z1=z1, z2=z2,
                  k_z=self._kz() if len(self._kz()) else 0.0, z0=0.0,
                  mu0=hp["mu0"], h0=hp["h0"], k_mu=1.0, k_h=1.0)
        fe = H.solve_eff(hi, ai, hx, y1, y2, w, rho=0.0, **kw)
        rho = float(np.clip(fe["rho_hat"], -0.6, 0.6)) if hp["fit_rho"] else hp["rho"]
        fe = H.solve_eff(hi, ai, hx, y1, y2, w, rho=rho, **kw)
        pzx = (~gm["conf_game"].to_numpy(bool)).astype(float) if hp["nc_level"] else None
        fp = H.solve_pace(hi, ai, p, w, n_team=len(ids), cidx=cidx, n_conf=n_conf,
                          prior_pace=z, k_pace=hp["eos_k_pace"], k_cp=hp["eos_k_cp"],
                          pi0=hp["pi0"], k_pi=1.0, zx=pzx, k_z=1.0)

        # residual variance against the *raw* (un-luck-adjusted) efficiencies - the
        # intervals have to cover the scores that actually happen, not the adjusted
        # target the ratings were fit to
        yr1 = 100.0 * gm["home_score"].to_numpy(float) / p
        yr2 = 100.0 * gm["away_score"].to_numpy(float) / p
        pr = H.predict_scores(fe, fp, hi, ai, hx, z1, z2, pzx)
        er1 = yr1 - 100.0 * pr[0] / pr[2]
        er2 = yr2 - 100.0 * pr[1] / pr[2]
        sig_raw = float((er1 * er1 + er2 * er2).mean() / 2.0)
        rho_raw = float((er1 * er2).mean() / sig_raw)

        out = {"season": season,
               "att": pd.Series(fe["att"], index=ids),
               "def": pd.Series(fe["def"], index=ids),
               "pace": pd.Series(fp["pace"], index=ids),
               "mu": fe["mu"], "h": fe["h"], "zc": fe["zc"], "pi": fp["pi"],
               "pzc": fp["zc"], "sigma2_raw": sig_raw, "rho_raw": rho_raw,
               "sigma2": fe["sigma2"], "sigma2_p": fp["sigma2"], "rho": rho,
               "conf": conf}
        self._sfit[season] = out
        return out

    # ------------------------------------------------- preseason transition

    def _torvik_prior(self, store, season: int) -> pd.DataFrame:
        """Previous season's Torvik end-of-season efficiencies, z-scored.

        `torvik_prev` is an *end-of-season* file for a season strictly before the
        test season - allowed, and a cleaner measurement of last year's team than a
        one-season fit of my own (it is four-factor and schedule adjusted). Gated by
        `use_torvik_prior` so the report can say what it is worth.
        """
        if season in self._tv:
            return self._tv[season]
        try:
            tv = store.torvik_prev(season - 1)
        except Exception:
            tv = None
        if tv is None or not len(tv):
            out = pd.DataFrame(columns=["tv_o", "tv_d", "tv_t"])
        else:
            tv = tv.dropna(subset=["espn_team_id"]).copy()
            tv["espn_team_id"] = tv["espn_team_id"].astype("int64")
            tv = tv.drop_duplicates("espn_team_id").set_index("espn_team_id")
            out = pd.DataFrame({
                "tv_o": H.zscore(tv.get("adjoe", pd.Series(index=tv.index, dtype=float))),
                "tv_d": -H.zscore(tv.get("adjde", pd.Series(index=tv.index, dtype=float))),
                "tv_t": H.zscore(tv.get("adjt", pd.Series(index=tv.index, dtype=float))),
            }, index=tv.index)
        self._tv[season] = out
        return out

    def _trans_design(self, store, season: int, prev: dict,
                      prev2: dict | None) -> pd.DataFrame:
        """Transition features for `season`: last season's fit + the preseason feed."""
        ps = store.preseason(season)
        ps = ps.dropna(subset=["espn_team_id"]).copy()
        ps["espn_team_id"] = ps["espn_team_id"].astype("int64")
        ps = ps.drop_duplicates("espn_team_id").set_index("espn_team_id")
        ids = sorted(set(prev["att"].index) | set(ps.index))
        rs = pd.to_numeric(ps["ret_min_share"], errors="coerce").clip(0, 1) \
               .reindex(ids).fillna(0.5) - 0.5
        rec = H.zscore(np.log1p(pd.to_numeric(ps["recruit_points"], errors="coerce")),
                       fill=-0.6).reindex(ids).fillna(-0.6)
        ap = pd.to_numeric(ps["ap_preseason"], errors="coerce").reindex(ids)
        ap = ((26.0 - ap) / 25.0).fillna(0.0)
        por = H.zscore(pd.to_numeric(ps["portal_in_rating"], errors="coerce"),
                       fill=0.0).reindex(ids).fillna(0.0)
        cols = {"rs": rs.to_numpy(), "rec": rec.to_numpy(),
                "ap": ap.to_numpy(), "por": por.to_numpy()}
        for k in ("att", "def", "pace"):
            cols[f"{k}_prev"] = prev[k].reindex(ids).to_numpy()
            p2 = prev2[k].reindex(ids) if prev2 else pd.Series(np.nan, index=ids)
            cols[f"{k}_prev2"] = p2.fillna(prev[k].reindex(ids)).to_numpy()
        if self.hp["use_torvik_prior"]:
            tv = self._torvik_prior(store, season).reindex(ids)
            for c in ("tv_o", "tv_d", "tv_t"):
                cols[c] = tv[c].fillna(0.0).to_numpy() if c in tv else np.zeros(len(ids))
        return pd.DataFrame(cols, index=ids)

    #: which design columns each response uses, in order after the intercept
    _FEATS = {
        "att": ("att_prev", "def_prev", "att_prev2", "rs", "_i", "rec", "ap", "por",
                "tv_o", "tv_d"),
        "def": ("def_prev", "att_prev", "def_prev2", "rs", "_i", "rec", "ap", "por",
                "tv_d", "tv_o"),
        "pace": ("pace_prev", "pace_prev2", "rs", "_i", "tv_t"),
    }

    def _xmat(self, df: pd.DataFrame, key: str) -> np.ndarray:
        rs = df["rs"].to_numpy(float)
        base = df[f"{key}_prev"].to_numpy(float)
        cols = [np.ones(len(df))]
        for c in self._FEATS[key]:
            if c == "_i":
                cols.append(base * rs)                    # carryover x returning min
            elif c in df.columns:
                cols.append(df[c].to_numpy(float))
        return np.column_stack(cols)

    def _preseason_prior(self, store, season: int) -> dict:
        """Prior means for `season`'s attack / defence / pace, fit on past pairs.

        The carryover weight is *learned*: the design interacts last season's rating
        with `ret_min_share`, so a team returning 80 % of its minutes keeps more of
        its rating than one returning 20 %, and by how much is estimated from
        previous (t-1 -> t) pairs rather than asserted.
        """
        hp = self.hp
        prev = self._season_ratings(store, season - 1)
        if prev is None:
            return {}
        rows_x: dict[str, list] = {"att": [], "def": [], "pace": []}
        rows_y: dict[str, list] = {"att": [], "def": [], "pace": []}
        for t in range(season - 1, season - 1 - int(hp["trans_pairs"]), -1):
            tgt, src = self._season_ratings(store, t), self._season_ratings(store, t - 1)
            if tgt is None or src is None:
                continue
            des = self._trans_design(store, t, src, self._season_ratings(store, t - 2))
            for key in ("att", "def", "pace"):
                y = tgt[key].reindex(des.index)
                m = y.notna() & des[f"{key}_prev"].notna()
                if m.sum() < 50:
                    continue
                rows_x[key].append(self._xmat(des[m.to_numpy()], key))
                rows_y[key].append(y[m].to_numpy(float))

        des_s = self._trans_design(store, season, prev,
                                   self._season_ratings(store, season - 2))
        out: dict[str, pd.Series] = {}
        for key in ("att", "def", "pace"):
            have = des_s[f"{key}_prev"].notna().to_numpy()
            if not rows_x[key] or not have.any():
                out[key] = prev[key].reindex(des_s.index)
                continue
            x = np.vstack(rows_x[key])
            y = np.concatenate(rows_y[key])
            beta = H.ridge_lstsq(x, y, lam=float(hp["trans_ridge"]))
            pred = pd.Series(np.nan, index=des_s.index, dtype="float64")
            pred.iloc[np.flatnonzero(have)] = self._xmat(des_s[have], key) @ beta
            out[key] = pred
            out[f"beta_{key}"] = beta
        out["design"] = des_s
        return out

    # ------------------------------------------------------------ per season

    def fit(self, store) -> None:
        """Season setup: previous-season fits, conference map, preseason priors."""
        season = int(store.season)
        hp = self.hp
        if DIAG:
            self._dump_diag()        # flush the previous season while threads live
        prior = self._preseason_prior(store, season)
        prev = self._sfit.get(season - 1)
        conf = self._conf_map(store, season)

        ps = store.preseason(season)
        d1 = set(pd.to_numeric(ps["espn_team_id"], errors="coerce").dropna().astype("int64"))
        gb = self._games_before(store)
        recent = gb[gb["season"] >= season - 2]
        ids = sorted(d1 | set(recent["home_id"]) | set(recent["away_id"]))
        tidx = {t: i for i, t in enumerate(ids)}
        cidx, n_conf = _conf_index(ids, conf)

        pa = np.zeros(len(ids))
        pd_ = np.zeros(len(ids))
        pp = np.zeros(len(ids))
        if prior and hp["use_prior"]:
            for vec, key in ((pa, "att"), (pd_, "def"), (pp, "pace")):
                s = prior[key].reindex(ids)
                # a team with no history inherits its conference's prior mean
                byc = pd.Series(s.to_numpy(), index=cidx).groupby(level=0).mean()
                fill = pd.Series(cidx, index=ids).map(byc)
                s = s.fillna(fill).fillna(0.0)
                vec[:] = s.to_numpy(float)
            # centre on the season's D1 set so `mu` stays the league mean
            act = np.array([t in d1 for t in ids])
            if act.any():
                pa -= pa[act].mean()
                pd_ -= pd_[act].mean()
                pp -= pp[act].mean()

        self._state = {
            "season": season, "ids": ids, "tidx": tidx, "cidx": cidx,
            "n_conf": n_conf, "prior_att": pa, "prior_def": pd_, "prior_pace": pp,
            "mu0": float(prev["mu"]) if prev else hp["mu0"],
            "h0": np.asarray(prev["h"], float) if prev else np.array([hp["h0"]]),
            "pi0": float(prev["pi"]) if prev else hp["pi0"],
            "rho": float(prev["rho"]) if prev else hp["rho"],
            "kz": self._kz(), "z0": self._zprior(prev),
            "pz0": (np.atleast_1d(prev["pzc"]) if prev is not None
                    and len(np.atleast_1d(prev.get("pzc", []))) else 0.0),
            "sigma2": float(prev["sigma2_raw"]) if prev else hp["sigma2_0"],
            "rho_raw": float(prev["rho_raw"]) if prev else hp["rho"],
            "sigma2_p": float(prev["sigma2_p"]) if prev else 36.0,
        }

    # ------------------------------------------------------------ per window

    def predict(self, store, games: pd.DataFrame):
        season = int(games["season"].iloc[0])
        if self._state is None or self._state["season"] != season:
            self.fit(store)
        st = self._state
        hp = self.hp
        tidx, cidx = st["tidx"], st["cidx"]
        n_team, n_conf = len(st["ids"]), st["n_conf"]

        seasons = [season] if hp["prev_w"] <= 0 else [season - 1, season]
        gm = self._train(store, seasons)
        gm = gm[gm["home_id"].isin(tidx) & gm["away_id"].isin(tidx)]

        if len(gm):
            hi = gm["home_id"].map(tidx).to_numpy(np.int64)
            ai = gm["away_id"].map(tidx).to_numpy(np.int64)
            hx, z1, z2 = self._covars(gm)
            p = gm["poss"].to_numpy(float)
            y1 = 100.0 * gm["ha"].to_numpy(float) / p
            y2 = 100.0 * gm["aa"].to_numpy(float) / p
            y1, y2 = H.winsorise_margin(y1, y2, hp["margin_cap"])
            w = H.decay_weights(gm["date"].to_numpy("datetime64[ns]"), store.now,
                                hp["half_life"])
            if hp["poss_weight"]:
                w = w * (p / 69.0) ** hp["poss_weight"]
            if hp["prev_w"] > 0:
                old = (gm["season"].to_numpy() == season - 1)
                w = np.where(old,
                             hp["prev_w"] * H.decay_weights(
                                 gm["date"].to_numpy("datetime64[ns]"), store.now,
                                 hp["prev_half_life"]),
                             w)
        else:
            hi = ai = np.zeros(0, np.int64)
            p = y1 = y2 = w = np.zeros(0)
            hx, z1, z2 = self._covars(gm)

        fe = H.solve_eff(hi, ai, hx, y1, y2, w,
                         n_team=n_team, cidx=cidx, n_conf=n_conf,
                         prior_att=st["prior_att"], prior_def=st["prior_def"],
                         rho=st["rho"], k_att=hp["k_att"], k_def=hp["k_def"],
                         k_ca=hp["k_ca"], k_cd=hp["k_cd"],
                         mu0=st["mu0"], h0=st["h0"], z1=z1, z2=z2,
                         k_z=st["kz"] if len(st["kz"]) else 0.0, z0=st["z0"],
                         k_mu=hp["k_mu"], k_h=hp["k_h"], want_cov=DIAG)
        pzx = (~gm["conf_game"].to_numpy(bool)).astype(float) if hp["nc_level"] else None
        fp = H.solve_pace(hi, ai, p, w, n_team=n_team, cidx=cidx, n_conf=n_conf,
                          prior_pace=st["prior_pace"], k_pace=hp["k_pace"],
                          k_cp=hp["k_cp"], pi0=st["pi0"], k_pi=hp["k_pi"],
                          zx=pzx, z0=st["pz0"], k_z=hp["k_nc"])

        ok = games["home_id"].isin(tidx) & games["away_id"].isin(tidx)
        g = games[ok]
        if not len(g):
            return None
        ghi = g["home_id"].map(tidx).to_numpy(np.int64)
        gai = g["away_id"].map(tidx).to_numpy(np.int64)
        ghx, gz1, gz2 = self._covars(g)
        gpz = (~g["conf_game"].to_numpy(bool)).astype(float) if hp["nc_level"] else None
        ph, pa_, pp = H.predict_scores(fe, fp, ghi, gai, ghx, gz1, gz2, gpz,
                                       margin_scale=hp["margin_scale"],
                                       total_scale=hp["total_scale"])

        out = pd.DataFrame({"game_id": g["game_id"].to_numpy(),
                            "pred_home": ph, "pred_away": pa_})
        if DIAG:
            var_par = H.margin_param_var(fe, n_team, ghi, gai, ghx)
            s2 = st["sigma2"]
            var_eff = s2 * (hp["margin_scale"] ** 2 * var_par
                            + 2.0 * (1.0 - st["rho_raw"]))
            sd = (pp / 100.0) * np.sqrt(np.maximum(var_eff, 1e-9))
            self.diag.append(pd.DataFrame({
                "game_id": g["game_id"].to_numpy(), "season": season,
                "date": g["date"].to_numpy(), "pred_margin": ph - pa_,
                "pred_total": ph + pa_, "pred_poss": pp, "sd_margin": sd,
                "n_train": len(gm)}))
        self.trace.append({"season": season, "now": store.now, "n_train": len(gm),
                           "mu": fe["mu"], "h": fe["h"], "zc": fe["zc"], "pi": fp["pi"],
                           "rho_hat": fe.get("rho_hat"), "sigma2": fe.get("sigma2")})
        return out

    # ------------------------------------------------------------ diagnostics

    def _dump_diag(self) -> None:
        """Best-effort write of the per-game predictive SDs (see `DIAG`)."""
        if not self.diag:
            return
        try:
            p = G.EXP / "bayes_diag.parquet"
            p.parent.mkdir(parents=True, exist_ok=True)
            pd.concat(self.diag, ignore_index=True) \
              .drop_duplicates("game_id", keep="last").to_parquet(p, index=False)
        except Exception:        # atexit runs after pyarrow's thread pool is gone
            pass


# ---------------------------------------------------------------- utilities

def _conf_index(ids, conf: dict) -> tuple[np.ndarray, int]:
    """Map team ids onto contiguous conference slots; unknown teams share a slot."""
    labels = sorted({conf[t] for t in ids if t in conf})
    pos = {lab: i for i, lab in enumerate(labels)}
    unknown = len(labels)
    cidx = np.array([pos.get(conf.get(t), unknown) for t in ids], dtype=np.int64)
    return cidx, unknown + 1
