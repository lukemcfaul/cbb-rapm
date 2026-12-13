"""The sequential score-Elo engine behind `models/elo.py`.

Two ratings per team, both in **points**, both updated by online gradient descent
on the game's own residual:

* `net[i]`  - margin rating. `pred_margin = (net_home - net_away) + home_edge`.
* `lvl[i]`  - scoring-level rating. `pred_total = lvl_home + lvl_away`.

`net` is a margin-of-victory Elo written in points instead of Elo units (the
logistic link and the 400/elo scale buy nothing when the target is a margin, not
a win probability); `lvl` is the same machinery pointed at the total, which is
what lets the model emit two scores instead of a spread. Together they give

    pred_home = (pred_total + pred_margin) / 2
    pred_away = (pred_total - pred_margin) / 2

Everything that makes it more than a textbook Elo:

* **Residual clipping** - the 538 MOV multiplier's job (stop a 40-point win from
  moving a rating 40 points' worth) done directly in margin space.
* **Autocorrelation guard** - `K / (1 + guard * |pred_margin|)`, so a team that
  is already projected to win by 25 does not keep inflating by beating bad teams.
* **Glicko-style early-season widening** - `K` is multiplied by
  `1 + early_boost * exp(-games_played / early_tau)`, per team, so a team with no
  games this season moves several times faster than one with twenty.
* **Preseason anchor** - at every season boundary a team's rating is reset to a
  ridge regression of *last* season's and the season before's end-of-season
  rating plus `Store.preseason()` (recruiting points, returning minutes, portal,
  preseason AP) onto *this* season's end-of-season rating. The regression is
  refit at each rollover on completed seasons only, optionally with the older
  season-pairs down-weighted (`train_halflife`), so the carryover fraction and
  the weight on each preseason signal are learned from the past rather than
  hand-set - and can follow a regime change. `ret_min_share` gets a second,
  ridge-shrunk coefficient for the seasons where the store derives it from a
  published roster rather than from who played, because the two are not the same
  measurement (see `docs/reports/model-elo.md`).
* **Home-court** - a league edge with a per-team shrunk deviation and an extra
  bump over a team's first games of the season, where the home side beats the
  model by a point.
* **A fast league scoring offset** so a rule change (2016's 30-second clock)
  moves the totals in a week rather than over a month of per-team updates.

Two alternatives are implemented and selected by parameter, both of which were
measured and **rejected**: `mode="kf"` replaces the K schedule with a per-team
Glicko/Kalman variance, and `extra=` feeds `walk()` games against non-D1
opponents through a shared pseudo-opponent (`SENTINEL`).

The engine is deliberately ignorant of the harness: it exposes
`set_season`, `predict_frame` and `observe`, and `walk()` at the bottom drives it
over a games table in exactly the order the harness would, which is how the model
and the tuning grid share one implementation.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- parameters

DEFAULTS = dict(
    # learning rates (points of rating per point of clipped residual)
    k_net=0.040,
    k_lvl=0.035,
    k_hca=0.003,
    k_hcadev=0.0,
    hca_decay=0.0,
    hca0=3.3,
    hca_neutral=0.0,        # residual edge for the nominal home side at neutral sites
    hca_carry=0.5,          # season-to-season carryover of the per-team deviation
    # residual clipping (points)
    clip_m=22.0,
    clip_t=30.0,
    # early-season K widening
    early_boost=1.6,
    early_tau=6.0,
    # autocorrelation guard and output calibration
    guard=0.0,
    shrink=1.0,
    beta=0.0,               # pace interaction exponent on the margin
    # early-season corrections, decaying in the two teams' mean games played
    shr_boost=0.0,          # extra expansion of the rating gap (anchors compress)
    shr_tau=6.0,
    hca_boost=0.0,          # extra home edge
    hca_tau=6.0,
    # Polyak averaging: predict from a blend of the live rating and an EMA of its
    # own trajectory, which turns the exponential memory kernel into a gamma one
    avg_rate=0.0,
    avg_w=0.0,
    # pull toward the preseason anchor, per game played
    pull=0.0,
    pull_lvl=0.0,
    # season rollover
    carry_net=0.70,
    carry_lvl=0.55,
    anchor_w=1.0,           # 1 = pure regression anchor, 0 = pure carryover
    anchor_scale=1.0,       # expand/compress the anchor's spread about its mean
    ridge=25.0,
    min_train_seasons=2,
    train_halflife=0.0,     # seasons; >0 down-weights older season-pairs in the
                            # anchor fit, so the carryover fraction can follow a
                            # regime change (the transfer portal) instead of being
                            # an average over fifteen years
    anchor_target="end",    # "end" = last rating of the season, "snap" = after snap_at games
    snap_at=10,
    use_prev2=False,        # add the rating from two seasons ago to the design
    # Glicko / Kalman mode: per-team rating variance replaces the K schedule.
    # gain = v_i / (v_i + v_j + kf_s2); v shrinks by (1 - gain) and regains kf_q
    # per game played, so an idle or barely-played team keeps moving fast.
    mode="sgd",             # "sgd" or "kf"
    kf_s2=121.0,            # single-game margin noise variance
    kf_q=0.30,              # process noise per game played
    kf_v0=16.0,             # rating variance at a season boundary
    kf_vnew=80.0,           # rating variance for a team never seen before
    # totals
    tot_mode="add",         # "add": total = lvl_h + lvl_a;  "log": log-additive, i.e.
                            # multiplicative in the two sides' scoring levels
    shrink_tot=1.0,         # calibration of the total about the running league mean
    k_goff=0.0,             # fast league-wide scoring offset: one number fed by every
                            # game, so it tracks a rule change (2016's 30-second clock)
                            # in a week instead of the per-team levels' several weeks
    # initial values
    lvl0=70.0,
    new_net=-5.0,
    k_lbar=0.002,           # league mean total, for the pace interaction
    # anchor feature switches
    use_ret_min=True,
)

# anchor design matrix: f_prev is kept in raw points so its coefficient reads as
# the carryover fraction; the external signals are z-scored within their season.
EXT_FEATS = ("f_recr", "f_247", "f_ret", "f_ret_roster", "f_prat", "f_pnet", "f_ap")

# Games against non-D1 opponents are folded in against one shared pseudo-team,
# which learns its own rating and so becomes "the average non-D1 opponent".
SENTINEL = -1


def _z(x: np.ndarray) -> np.ndarray:
    m = np.nanmean(x) if np.isfinite(x).any() else 0.0
    x = np.where(np.isfinite(x), x, m)
    s = x.std()
    return (x - m) / s if s > 1e-9 else x * 0.0


class EloEngine:
    """Sequential two-rating score Elo. One instance walks the whole run."""

    def __init__(self, params: dict | None = None, preseason=None, ext_rating=None):
        p = dict(DEFAULTS)
        p.update(params or {})
        self.p = p
        self.pre = preseason                 # callable(season) -> preseason frame
        self.extr = ext_rating               # callable(season) -> {team_id: prior rating}
        self.ix: dict[int, int] = {}
        self.net: list[float] = []
        self.lvl: list[float] = []
        self.anc: list[float] = []
        self.anc_l: list[float] = []
        self.gp: list[int] = []
        self.dev: list[float] = []
        self.var: list[float] = []
        self.snap: list[float] = []
        self.bar: list[float] = []
        self.season: int | None = None
        self.hca = float(p["hca0"])
        self.lbar = 2.0 * float(p["lvl0"])
        self.goff = 0.0
        self.log = p["tot_mode"] == "log"
        self._l0 = math.log(float(p["lvl0"])) if self.log else float(p["lvl0"])
        self.hist: dict[int, dict[int, tuple]] = {}
        self.coef: dict[int, np.ndarray] = {}   # the anchor fit, per season, for audit
        self._ext: dict[int, tuple] = {}
        # exp() lookup for the early-season K multiplier
        tau = max(float(p["early_tau"]), 1e-6)
        self._kmul = np.array([1.0 + p["early_boost"] * math.exp(-g / tau)
                               for g in range(201)])
        st = max(float(p["shr_tau"]), 1e-6)
        self._smul = np.array([p["shrink"] * (1.0 + p["shr_boost"] * math.exp(-g / st))
                               for g in range(201)])
        ht = max(float(p["hca_tau"]), 1e-6)
        self._hmul = np.array([p["hca_boost"] * math.exp(-g / ht) for g in range(201)])

    # ------------------------------------------------------------ bookkeeping

    def _idx(self, tid: int) -> int:
        i = self.ix.get(tid)
        if i is None:
            i = len(self.net)
            self.ix[tid] = i
            self.net.append(float(self.p["new_net"]))
            self.lvl.append(self._l0)
            self.anc.append(float(self.p["new_net"]))
            self.anc_l.append(self._l0)
            self.gp.append(0)
            self.dev.append(0.0)
            self.var.append(float(self.p["kf_vnew"]))
            self.snap.append(np.nan)
            self.bar.append(float(self.p["new_net"]))
        return i

    def ratings(self) -> pd.DataFrame:
        """Current ratings, one row per team seen so far."""
        return pd.DataFrame({"team_id": list(self.ix),
                             "net": [self.net[i] for i in self.ix.values()],
                             "lvl": [self.lvl[i] for i in self.ix.values()],
                             "gp": [self.gp[i] for i in self.ix.values()]})

    # ------------------------------------------------------------ anchors

    def _ext_features(self, season: int):
        """(ids, X_ext) of z-scored preseason signals for `season`, cached."""
        if season in self._ext:
            return self._ext[season]
        if self.pre is None:
            out = (np.zeros(0, dtype="int64"), np.zeros((0, len(EXT_FEATS))))
            self._ext[season] = out
            return out
        pre = self.pre(season)
        if pre is None or len(pre) == 0:
            out = (np.zeros(0, dtype="int64"), np.zeros((0, len(EXT_FEATS))))
            self._ext[season] = out
            return out
        ids = pre["espn_team_id"].to_numpy("int64")
        g = lambda c: pd.to_numeric(pre[c], errors="coerce").to_numpy(float)
        recr = np.log1p(np.nan_to_num(g("recruit_points"), nan=0.0))
        p247 = np.log1p(np.nan_to_num(g("recruit_points_247"), nan=0.0))
        ret = g("ret_min_share")
        if not self.p["use_ret_min"]:
            ret = np.full(len(ids), np.nan)
        # `ret_min_share` changes definition at season 2025, when ESPN starts
        # publishing rosters: before that the store infers "returned" from who
        # records minutes in the season at all, which is a documented small leak
        # and a *stronger* signal than the clean roster version. Carrying one
        # pooled coefficient across the break mis-weights the roster seasons, so
        # the roster regime gets a ridge-shrunk delta of its own.
        roster = (pre["ret_basis"].astype(str) == "roster").to_numpy()
        prat = g("portal_in_rating")
        pnet = np.nan_to_num(g("portal_net"), nan=0.0)
        ap = g("ap_preseason")
        ap = np.where(np.isfinite(ap), np.maximum(0.0, 26.0 - ap) / 25.0, 0.0)
        zret = _z(ret)
        X = np.column_stack([_z(recr), _z(p247), zret, np.where(roster, zret, 0.0),
                             _z(prat), _z(pnet), _z(ap)])
        out = (ids, X)
        self._ext[season] = out
        return out

    def _ext_rating(self, season: int) -> dict:
        """Previous-season third-party rating (z-scored) for teams entering `season`."""
        key = ("er", season)
        if key not in self._ext:
            r = self.extr(season) if self.extr is not None else None
            if r is None or len(r) == 0:
                self._ext[key] = {}
            else:
                s = pd.Series(r, dtype=float)
                mu, sd = s.mean(), s.std()
                self._ext[key] = ((s - mu) / sd).to_dict() if sd > 1e-9 else {}
        return self._ext[key]

    def _design(self, season: int, prev: dict, teams, prev2: dict | None = None):
        """Design matrix for `teams` entering `season`, given last season's ratings."""
        ids, Xe = self._ext_features(season)
        pos = {int(t): k for k, t in enumerate(ids)}
        er = self._ext_rating(season)
        p2 = prev2 or {}
        extra = 2 if self.p["use_prev2"] else 0
        n = len(teams)
        X = np.zeros((n, 4 + extra + len(EXT_FEATS)))
        for r, t in enumerate(teams):
            t = int(t)
            pv = prev.get(t)
            X[r, 0] = pv[0] if pv is not None else 0.0
            X[r, 1] = 0.0 if pv is not None else 1.0
            ev = er.get(t)
            X[r, 2] = 0.0 if ev is None or not np.isfinite(ev) else float(ev)
            X[r, 3] = 0.0 if ev is None or not np.isfinite(ev) else 1.0
            if extra:
                q = p2.get(t)
                X[r, 4] = q[0] if q is not None else 0.0
                X[r, 5] = 0.0 if q is not None else 1.0
            k = pos.get(t)
            if k is not None:
                X[r, 4 + extra:] = Xe[k]
        return X

    def _fit_anchor(self, season: int):
        """Ridge fit of next-season rating on (prev rating + preseason signals).

        Trained on every completed season pair in the engine's own history, which
        at the first test season means the 2010-2014 burn-in. Returns (w, mu) or
        None when there is not enough history yet.
        """
        rows_X, rows_y, rows_w = [], [], []
        hl = float(self.p["train_halflife"])
        snap = self.p["anchor_target"] == "snap"
        for t in sorted(self.hist):
            if (t - 1) not in self.hist:
                continue
            cur, prv = self.hist[t], self.hist[t - 1]
            teams = [k for k, v in cur.items() if k >= 0 and v[2] >= 5
                     and (not snap or np.isfinite(v[3]))]
            if len(teams) < 50:
                continue
            rows_X.append(self._design(t, prv, teams, self.hist.get(t - 2)))
            rows_y.append(np.array([cur[k][3] if snap else cur[k][0] for k in teams]))
            wt = 0.5 ** ((season - 1 - t) / hl) if hl > 0 else 1.0
            rows_w.append(np.full(len(teams), wt))
        if len(rows_X) < int(self.p["min_train_seasons"]):
            return None
        X = np.vstack(rows_X)
        y = np.concatenate(rows_y)
        sw = np.sqrt(np.concatenate(rows_w))
        X1 = np.column_stack([np.ones(len(X)), X]) * sw[:, None]
        yw = y * sw
        lam = float(self.p["ridge"]) * np.eye(X1.shape[1])
        lam[0, 0] = 0.0
        w = np.linalg.solve(X1.T @ X1 + lam, X1.T @ yw)
        self.coef[int(season)] = w
        return w

    # ------------------------------------------------------------ season roll

    def set_season(self, season: int) -> None:
        season = int(season)
        if season == self.season:
            return
        if self.season is None:
            self.season = season
            return
        # close the book on the season just finished
        self.hist[self.season] = {t: (self.net[i], self.lvl[i], self.gp[i], self.snap[i])
                                  for t, i in self.ix.items() if self.gp[i] > 0}
        prev = self.hist[self.season]
        prev2 = self.hist.get(self.season - 1)
        w = self._fit_anchor(season)
        p = self.p
        real = [v for k, v in prev.items() if k >= 0]
        lmean = float(np.mean([v[1] for v in real])) if real else self._l0

        ids, _ = self._ext_features(season)
        # the pseudo-opponent is excluded from the rollover: it keeps its rating
        # and its cumulative game count, so its K stays small and it drifts
        # slowly toward whatever the average non-D1 opponent is worth
        teams = sorted((set(self.ix) | {int(t) for t in ids}) - {SENTINEL})
        X = self._design(season, prev, teams, prev2) if w is not None else None
        pred = (np.column_stack([np.ones(len(teams)), X]) @ w) if w is not None else None

        carry = np.array([(p["carry_net"] * prev[int(t)][0]) if int(t) in prev
                          else float(p["new_net"]) for t in teams])
        base = carry if pred is None else (p["anchor_w"] * pred
                                           + (1.0 - p["anchor_w"]) * carry)
        if p["anchor_scale"] != 1.0 and len(base):
            base = base.mean() + p["anchor_scale"] * (base - base.mean())

        for r, t in enumerate(teams):
            i = self._idx(int(t))
            pv = prev.get(int(t))
            self.net[i] = float(base[r])
            self.anc[i] = float(base[r])
            lv = (lmean + p["carry_lvl"] * (pv[1] - lmean)) if pv is not None else lmean
            self.lvl[i] = lv
            self.anc_l[i] = lv
            self.gp[i] = 0
            self.dev[i] *= float(p["hca_carry"])
            self.var[i] = float(p["kf_v0"] if pv is not None else p["kf_vnew"])
            self.snap[i] = np.nan
            self.bar[i] = float(base[r])
        self.season = season

    # ------------------------------------------------------------ predict

    def predict_frame(self, games: pd.DataFrame):
        """Vectorised (pred_home, pred_away) for a window of pregame rows."""
        hi = np.array([self._idx(int(t)) for t in games["home_id"]])
        ai = np.array([self._idx(int(t)) for t in games["away_id"]])
        net = np.asarray(self.net)
        lvl = np.asarray(self.lvl)
        dev = np.asarray(self.dev)
        tot = lvl[hi] + lvl[ai]
        if self.log:
            tot = np.exp(tot)
        tot = tot + self.goff
        if self.p["shrink_tot"] != 1.0:
            tot = self.lbar + self.p["shrink_tot"] * (tot - self.lbar)
        neu = games["neutral"].to_numpy(bool)
        gav = np.clip((np.asarray(self.gp)[hi] + np.asarray(self.gp)[ai]) // 2, 0, 200)
        edge = np.where(neu, self.p["hca_neutral"],
                        self.hca + dev[hi] + self._hmul[gav])
        eff = net
        if self.p["avg_w"]:
            w = self.p["avg_w"]
            eff = (1.0 - w) * net + w * np.asarray(self.bar)
        diff = eff[hi] - eff[ai]
        if self.p["beta"]:
            diff = diff * (tot / max(self.lbar, 1.0)) ** self.p["beta"]
        margin = self._smul[gav] * diff + edge
        return (tot + margin) / 2.0, (tot - margin) / 2.0

    # ------------------------------------------------------------ update

    def observe(self, games: pd.DataFrame) -> None:
        """Fold a batch of *finished* games into the ratings, in date order."""
        if games is None or len(games) == 0:
            return
        g = games.sort_values(["date", "game_id"], kind="stable")
        p = self.p
        k_net, k_lvl = p["k_net"], p["k_lvl"]
        k_hca, k_hcadev, hca_decay = p["k_hca"], p["k_hcadev"], p["hca_decay"]
        clip_m, clip_t = p["clip_m"], p["clip_t"]
        guard, beta, pull, pull_l = p["guard"], p["beta"], p["pull"], p["pull_lvl"]
        k_lbar, hca_n, k_goff = p["k_lbar"], p["hca_neutral"], p["k_goff"]
        kmul, hmul = self._kmul, self._hmul
        net, lvl, gp, dev, anc, anc_l, var = (self.net, self.lvl, self.gp, self.dev,
                                              self.anc, self.anc_l, self.var)
        kf = p["mode"] == "kf"
        kf_s2, kf_q = p["kf_s2"], p["kf_q"]
        snaps, snap_at = self.snap, int(p["snap_at"])
        bar, avg_rate, avg_w = self.bar, p["avg_rate"], p["avg_w"]
        logt = self.log
        if logt:
            clip_t = clip_t / max(self.lbar, 1.0)   # same points-equivalent clip
        idx = self._idx

        for season, hid, aid, hs, asc, neu in zip(
                g["season"].to_numpy("int64"), g["home_id"].to_numpy("int64"),
                g["away_id"].to_numpy("int64"), g["home_score"].to_numpy(float),
                g["away_score"].to_numpy(float), g["neutral"].to_numpy(bool)):
            if season != self.season:
                self.set_season(int(season))
            i = idx(int(hid))
            j = idx(int(aid))
            lh, la = lvl[i], lvl[j]
            pt = (math.exp(lh + la) if logt else lh + la) + self.goff
            gi, gj = gp[i], gp[j]
            gav = (gi + gj) // 2
            if gav > 200:
                gav = 200
            fac = (pt / self.lbar) ** beta if beta else 1.0
            edge = hca_n if neu else self.hca + dev[i] + hmul[gav]
            # the learning prediction is deliberately *unshrunk*: `shrink` is an
            # output calibration, so keeping it out of the gradient leaves K and
            # the calibration orthogonal during tuning.
            if avg_w:
                pm = (((1 - avg_w) * net[i] + avg_w * bar[i])
                      - ((1 - avg_w) * net[j] + avg_w * bar[j])) * fac + edge
            else:
                pm = (net[i] - net[j]) * fac + edge
            at = hs + asc
            rm = (hs - asc) - pm
            rt = (math.log(at / pt) if logt and at > 0 else at - pt)
            cm = clip_m if rm > clip_m else (-clip_m if rm < -clip_m else rm)
            ct = clip_t if rt > clip_t else (-clip_t if rt < -clip_t else rt)
            mi = kmul[gi] if gi < 201 else 1.0
            mj = kmul[gj] if gj < 201 else 1.0
            if guard:
                gd = 1.0 + guard * (pm if pm > 0 else -pm)
                mi /= gd
                mj /= gd
            if kf:
                vi, vj = var[i], var[j]
                den = vi + vj + kf_s2
                ki, kj = vi / den, vj / den
                net[i] += ki * cm * fac
                net[j] -= kj * cm * fac
                var[i] = vi * (1.0 - ki) + kf_q
                var[j] = vj * (1.0 - kj) + kf_q
            else:
                net[i] += k_net * mi * cm * fac
                net[j] -= k_net * mj * cm * fac
            lvl[i] += k_lvl * mi * ct
            lvl[j] += k_lvl * mj * ct
            if pull:
                net[i] -= pull * (net[i] - anc[i])
                net[j] -= pull * (net[j] - anc[j])
            if pull_l:
                lvl[i] -= pull_l * (lvl[i] - anc_l[i])
                lvl[j] -= pull_l * (lvl[j] - anc_l[j])
            if not neu:
                self.hca += k_hca * cm
                if k_hcadev:
                    dev[i] += k_hcadev * cm - hca_decay * dev[i]
            if k_goff:
                self.goff += k_goff * ct
            if k_lbar:
                self.lbar += k_lbar * (at - self.lbar)
            gp[i] = gi + 1
            gp[j] = gj + 1
            if avg_rate:
                bar[i] += avg_rate * (net[i] - bar[i])
                bar[j] += avg_rate * (net[j] - bar[j])
            if gp[i] == snap_at:
                snaps[i] = net[i]
            if gp[j] == snap_at:
                snaps[j] = net[j]


# ---------------------------------------------------------------- driver

def monday(dates: pd.Series) -> pd.Series:
    d = pd.to_datetime(dates).dt.normalize()
    return d - pd.to_timedelta(d.dt.dayofweek, unit="D")


def walk(games: pd.DataFrame, params: dict | None = None, test_seasons=(),
         preseason=None, ext_rating=None, extra: pd.DataFrame | None = None) -> pd.DataFrame:
    """Replay the whole table the way the harness would and return predictions.

    Monday-start windows in date order: predict the window if its season is a
    test season, *then* fold it in. Identical in information to the harness walk,
    which is why `models/elo.py` and the tuner can share a single engine.
    """
    g = games.assign(date=pd.to_datetime(games["date"]), _pred=True)
    if extra is not None and len(extra):
        e = extra.assign(date=pd.to_datetime(extra["date"]), _pred=False)
        g = pd.concat([g, e[[c for c in g.columns if c in e.columns]]], ignore_index=True)
    g = g.assign(_w=monday(g["date"])).sort_values(["_w", "date", "game_id"],
                                                   kind="stable")
    eng = EloEngine(params, preseason=preseason, ext_rating=ext_rating)
    want = set(int(s) for s in test_seasons)
    out = []
    for _, win in g.groupby("_w", sort=True):
        season = int(win["season"].max())
        eng.set_season(season)
        if season in want:
            ask = win[win["_pred"]]
            if len(ask):
                ph, pa = eng.predict_frame(ask)
                out.append(pd.DataFrame({"game_id": ask["game_id"].to_numpy(),
                                         "season": ask["season"].to_numpy(),
                                         "pred_home": ph, "pred_away": pa}))
        eng.observe(win)
    if not out:
        return pd.DataFrame(columns=["game_id", "season", "pred_home", "pred_away"])
    return pd.concat(out, ignore_index=True)
