"""`players` - bottom-up roster composition.

A team is not a rating, it is a roster. This model builds every team's strength
from the people who will be on the floor:

    team offence = sum over players of  (projected minutes / 200) x player offence
    team defence = likewise

and then lets the season's completed games pull that projection toward what the
team has actually done.

The pieces
----------

**1. A player value, in team points per game.** A ridge is fitted at *team-season*
level mapping a per-40 box line (`players_helpers.FEATURES`) to that team's
adjusted offence and defence, which come from a score ridge over completed games.
Because a team's per-40 line *is* the minutes-weighted mean of its players' per-40
lines, and the map is linear, applying the same coefficients to one player gives
"the rating a team of five of him would have", and the minutes-weighted mean of a
roster's player values reproduces the team value. Strength of opposition is a
feature of the line, so production piled up in a one-bid league is discounted
*at the player level* - which is exactly what a transfer needs to carry with him.
A share `ADJ` of the team-season residual (the part of a team's rating its box
score cannot explain) is distributed to its players, BPM-style; what is left of a
programme beyond its box score is carried by the blend of piece 5.

**2. Between-season carry.** A player's value is a precision-weighted blend of
every season he has box-score minutes for, weighted by minutes and decayed by
`DECAY` a season, plus `W_VET` pseudo-minutes of league average. A player with no
D1 minutes at all - a true freshman, a JUCO or an overseas arrival - instead gets
`W_NEW` pseudo-minutes of a **recruiting prior**: the Store exposes On3/247
recruiting at *team* level only, so the prior is a ridge on preseason team
features (On3 points/rank/average, 247 points, preseason AP, portal rating, last
season's offence and defence) fitted against what teams' newcomers actually went
on to be worth. Newcomers on the same team are not told apart until their own
minutes start separating them - documented tradeoff, see `docs/reports/model-players.md`.

**3. Minutes.** Season-to-date minutes per team game, weighted `RECENT_W` toward
the last `RECENT` team games so emerging rotations are picked up, water-filled to
200 team minutes by `hoops.project.allocate_minutes`. A player with zero minutes
in his team's last `OUT_GAMES` games is treated as unavailable; since minutes are
counted over team games rather than games played, missed games already drag a
player's projection down before that.

**4. The preseason roster.** Nobody's roster is known in week one, and reading
"who records minutes in this season" would be reading the future. So the November
roster is *projected*: last season's players, each kept with probability
P(return | seasons of D1 minutes so far, minutes per game) from an attrition
table fitted on earlier seasons, their minutes water-filled, and the minutes they
do not cover handed to unknown newcomers at the team's recruiting prior. That
projection carries `W_PRE` games of weight and fades as the real roster appears.

**5. The blend, and then the games.** The roster projection is not used raw. A
third ridge (`BLEND_FEATS`), fitted on the previous `BLEND_TRAIN` seasons, maps
[the roster's *change* from last season's roster at its own minutes, projected
returning-minutes share, last season's offence/defence, the season before's, and
the recruiting block] onto this season's rating - so the roster channel arrives
calibrated against what it has historically been worth rather than
hand-weighted. Once games exist, the team's own current-season box line is mixed
into that prior with weight `g / (g + W_BOX)`. Finally a score ridge over the
season's completed games is run **with the result as each team's prior mean**,
penalty `LAM` on the deviation. Week one is pure roster composition; by March the
games dominate and the roster projection is a prior the data overwrote long ago.

Two smaller things, both measured in `docs/reports/model-players.md`: guarantee
games against non-D1 opponents are recovered from `team_box_before` and added to
the ridge at weight `W_GUAR` (the canonical game table is D1-vs-D1 only, so in
week three a team that opened with three buy games otherwise looks unplayed), and
the home edge is taken from a **week-of-season** table measured on earlier
seasons - it is 4.4 points in opening week and 3.0 by January, and a flat number
is short on every November home favourite.

Leakage: every frame comes from a Store accessor at `store.now`. The current
season's box, minutes and games are all strictly before the window; previous
seasons are read in full because they are. `preseason()`'s `ret_min_share` is
deliberately **not** used (it is derived from who played, which in November
nobody knows); only the recruiting, portal and AP columns are, all genuinely
preseason. Lines are never read.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ...project import allocate_minutes
from . import players_helpers as H

MODEL_NAME = "players"
SEASONS = range(2015, 2028)

NEWCOMER = -1  # pseudo-athlete holding a team's unassigned preseason minutes


class Model:
    # ---- history -----------------------------------------------------
    SEEN_BACK = 6        # seasons of box score scanned (to know who is a newcomer)
    LOOKBACK = 4         # seasons of box score that feed a player's value
    MAP_TRAIN = 5        # team-seasons used to fit the box map
    NEW_TRAIN = 3        # seasons used to fit the recruiting prior
    BLEND_TRAIN = 4      # seasons used to fit the roster -> rating blend
    BOX_ALPHA = 30.0
    NEW_ALPHA = 20.0
    BLEND_ALPHA = 5.0
    # ---- player value ------------------------------------------------
    PSEUDO = 25.0        # minutes of league average inside a per-40 line
    DECAY = 0.55         # weight decay per season back
    W_VET = 250.0        # pseudo-minutes pulling a rated player toward average
    W_NEW = 420.0        # pseudo-minutes of recruiting prior for a newcomer
    ADJ = 0.45           # share of a team-season residual carried by its players
    MIN_CAP = 1400.0     # cap on the weight one season's minutes can carry
    # ---- team ----------------------------------------------------------
    W_PRE = 2.0          # games of weight on the preseason roster projection
    W_BOX = 45.0         # games of weight before the team box rating is half the prior
    PRIOR_SCALE = 1.0    # de-shrink the fitted prior (ridge under-disperses)
    LAM = 8.0            # ridge penalty on a team's deviation from its prior
    SOS_LAM = 12.0       # ridge penalty for the opponent-strength ratings
    W_GUAR = 0.3         # weight on a guarantee game against a non-D1 opponent
    PREV_LAM = 0.4       # ridge penalty for a completed season's own ratings
    HCA_W = 400.0        # pseudo-observations anchoring the home edge
    # ---- minutes -------------------------------------------------------
    RECENT = 10          # team games in the recent-minutes window
    RECENT_W = 0.65      # weight on recent minutes vs season-long minutes
    OUT_GAMES = 3        # consecutive missed team games that mark a player out
    BOOST = 1.12         # how far returning minutes stretch to cover departures
    USE_ROSTER = True    # False ablates the roster channel (for the report's table)

    def __init__(self, **kw):
        for k, v in kw.items():
            if not hasattr(type(self), k):
                raise AttributeError(k)
            setattr(self, k, v)
        self.seasons: dict[int, dict] = {}
        self.S = None
        self._key = None

    # ================================================================ seasons

    def _ensure(self, store, s: int, gb: pd.DataFrame) -> dict:
        """Cache the end-of-season view of a *previous* season `s`."""
        if s in self.seasons:
            return self.seasons[s]
        gs = gb[gb["season"] == s]
        rt = H.score_ridge(gs, lam=self.PREV_LAM)
        if not len(gs):
            self.seasons[s] = {"rt": rt, "pl": pd.DataFrame(), "tl": pd.DataFrame()}
            return self.seasons[s]
        pb = H.prep_pbox(store.player_box_before(store.now, seasons=[s], columns=H.PBOX_COLS),
                         teams=set(rt.off))
        pb = H.add_opp(pb, rt.off, rt.dfn)
        tg = pb.groupby("team_id")["game_id"].nunique()
        pl = H.player_lines(pb, tg, self.PSEUDO)
        tl = H.team_lines(pb, pl)
        self.seasons[s] = {"rt": rt, "pl": pl, "tl": tl}
        self._prune(store)
        return self.seasons[s]

    def _prune(self, store) -> None:
        """Drop the Store's raw-box cache for seasons this model is done with."""
        keep = None if self.S is None else self.S - self.SEEN_BACK
        if keep is None:
            return
        try:
            for k in [k for k in store._pbox if isinstance(k, tuple) and k[0] < keep]:
                store._pbox.pop(k, None)
        except Exception:
            pass

    # ================================================================ fit

    def fit(self, store) -> None:
        """Once per test season, with the clock at week one."""
        S = int(store.season)
        self.S = S
        gb = store.games_before(store.now)
        hist = [s for s in range(S - self.SEEN_BACK, S) if s >= 2010]
        for s in hist:
            self._ensure(store, s, gb)
        self.hist = hist
        self.prev = self.seasons.get(S - 1, {}).get("rt") or H.score_ridge(None)

        # ---- which seasons each athlete has D1 minutes in -------------------
        self._seen = {s: set(self.seasons[s]["pl"].index.astype("int64"))
                      for s in hist if len(self.seasons[s]["pl"])}
        self.ever = set().union(*self._seen.values()) if self._seen else set()

        # ---- the box map, fitted on team-seasons ---------------------------
        X, yo, yd, w = [], [], [], []
        for s in [s for s in hist if s >= S - self.MAP_TRAIN and len(self.seasons[s]["tl"])]:
            tl, rt = self.seasons[s]["tl"], self.seasons[s]["rt"]
            X.append(tl)
            yo.append(pd.Series(rt.off).reindex(tl.index).to_numpy(float))
            yd.append(pd.Series(rt.dfn).reindex(tl.index).to_numpy(float))
            w.append(tl["games"].to_numpy(float))
        self.box = H.LinMap(H.FEATURES, self.BOX_ALPHA)
        if X:
            self.box.fit(pd.concat(X), np.concatenate(yo), np.concatenate(yd),
                         np.concatenate(w))

        # ---- what a team's box score cannot explain, season by season -------
        self.resid = {}
        for s in hist:
            tl = self.seasons[s]["tl"]
            if not len(tl):
                continue
            po, pdd = self.box.predict(tl)
            rt = self.seasons[s]["rt"]
            self.resid[s] = pd.DataFrame(
                {"o": pd.Series(rt.off).reindex(tl.index).to_numpy(float) - po,
                 "d": pd.Series(rt.dfn).reindex(tl.index).to_numpy(float) - pdd},
                index=tl.index).fillna(0.0)

        self.hca_wk = H.home_edge_by_week(
            gb[gb["season"].isin(hist)], {s: self.seasons[s]["rt"] for s in hist})

        self._fit_newcomer(store, S, hist)
        self._fit_attrition(hist)

        # ---- the player values this season starts from ----------------------
        self.pri_o, self.pri_d, self.pri_n = self._player_prior(S)
        self.pre = self._roster_prior(store, S)

        # ---- the blend: roster projection + last season -> this season -------
        rows = []
        for s in [x for x in hist if x >= S - self.BLEND_TRAIN and (x - 1) in self.seasons]:
            r = self._roster_prior(store, s, *self._player_prior(s))
            if r is None or not len(r):
                continue
            f = self._blend_frame(store, s, r)
            rt = self.seasons[s]["rt"]
            f["yo"] = pd.Series(rt.off).reindex(f.index)
            f["yd"] = pd.Series(rt.dfn).reindex(f.index)
            rows.append(f.dropna(subset=["yo", "yd"]))
        self.blend = H.LinMap(H.BLEND_FEATS, self.BLEND_ALPHA)
        if rows:
            r = pd.concat(rows)
            self.blend.fit(r, r["yo"].to_numpy(float), r["yd"].to_numpy(float))
        self.frame0 = self._blend_frame(store, S, self.pre)
        self._key = None

    # ---------------------------------------------------------------- priors

    def _newcomer_rows(self, s: int):
        """Minutes-weighted value of each team's first-year players in season `s`."""
        pl = self.seasons[s]["pl"]
        if not len(pl) or s not in self.resid:
            return None
        before = set().union(*([v for k, v in self._seen.items() if k < s] or [set()]))
        new = pl[~pl.index.isin(before)]
        if not len(new):
            return None
        ro, rd = self._season_values(new, s)
        m = new["minutes"].to_numpy(float)
        g = pd.DataFrame({"t": new["team_id"].astype("int64").to_numpy(),
                          "m": m, "o": m * ro, "d": m * rd}).groupby("t").sum()
        return pd.DataFrame({"yo": g["o"] / g["m"], "yd": g["d"] / g["m"], "w": g["m"]})

    def _season_values(self, pl: pd.DataFrame, s: int):
        """A player's value from one season's line: box map + his team's adjustment."""
        ro, rd = self.box.predict(pl)
        res = self.resid.get(s)
        if res is not None:
            tid = pl["team_id"].astype("int64").to_numpy()
            ro = ro + self.ADJ * res["o"].reindex(tid).fillna(0.0).to_numpy()
            rd = rd + self.ADJ * res["d"].reindex(tid).fillna(0.0).to_numpy()
        return ro, rd

    def _fit_newcomer(self, store, S: int, hist: list[int]) -> None:
        """Team recruiting -> the value of the team's first-year players."""
        rows = []
        for s in [x for x in hist if x >= S - self.NEW_TRAIN]:
            tgt = self._newcomer_rows(s)
            if tgt is None:
                continue
            try:
                feat = H.preseason_features(store.preseason(s),
                                            self.seasons.get(s - 1, {}).get("rt"))
            except Exception:
                continue
            j = feat.join(tgt, how="inner").dropna(subset=["yo", "yd"])
            if len(j):
                rows.append(j)
        self.newc = H.LinMap(H.PRE_FEATS, self.NEW_ALPHA)
        if rows:
            r = pd.concat(rows)
            self.newc.fit(r, r["yo"].to_numpy(float), r["yd"].to_numpy(float),
                          r["w"].to_numpy(float))
        try:
            pre = store.preseason(S)
            self.d1 = set(pd.to_numeric(pre["espn_team_id"], errors="coerce")
                          .dropna().astype("int64"))
        except Exception:
            self.d1 = set()
        self.v0 = self._newcomer_values(store, S)

    def _newcomer_values(self, store, s: int) -> pd.DataFrame:
        try:
            feat = H.preseason_features(store.preseason(s),
                                        self.seasons.get(s - 1, {}).get("rt"))
        except Exception:
            return pd.DataFrame(columns=["o", "d"])
        o, d = self.newc.predict(feat)
        return pd.DataFrame({"o": o, "d": d}, index=feat.index)

    def _fit_attrition(self, hist: list[int]) -> None:
        rows = []
        for s in hist[:-1]:
            if s not in self._seen or (s + 1) not in self._seen:
                continue
            pl, nx = self.seasons[s]["pl"], self.seasons[s + 1]["pl"]
            pairs = set(zip(nx.index.astype("int64"), nx["team_id"].astype("int64")))
            rows.append(pd.DataFrame({
                "exp": self._exp_through(s, pl.index),
                "mpg": pl["mpg"].to_numpy(float),
                "ret": [(int(a), int(t)) in pairs for a, t in
                        zip(pl.index, pl["team_id"].astype("int64"))]}))
        self.att = H.attrition_table(pd.concat(rows) if rows else pd.DataFrame())

    def _exp_through(self, s: int, index) -> np.ndarray:
        """Seasons of D1 minutes a player has on his record through season `s`."""
        e = np.zeros(len(index), int)
        for k, ids in self._seen.items():
            if k <= s:
                e += index.isin(ids).astype(int)
        return np.maximum(e, 1)

    def _player_prior(self, S0: int):
        """Every player's value going into season `S0`, from seasons before it.

        A minutes-weighted, season-decayed blend of his box lines plus `W_VET`
        pseudo-minutes of league average - the shrinkage that stops a 40-minute
        cameo from becoming a rating.
        """
        num_o, num_d, den = {}, {}, {}
        for s in [x for x in self.hist if S0 - self.LOOKBACK <= x < S0]:
            pl = self.seasons[s]["pl"]
            if not len(pl):
                continue
            ro, rd = self._season_values(pl, s)
            ws = (np.minimum(pl["minutes"].to_numpy(float), self.MIN_CAP)
                  * self.DECAY ** (S0 - s))
            for i, a in enumerate(pl.index.to_numpy()):
                num_o[a] = num_o.get(a, 0.0) + ws[i] * ro[i]
                num_d[a] = num_d.get(a, 0.0) + ws[i] * rd[i]
                den[a] = den.get(a, 0.0) + ws[i]
        return (pd.Series(num_o, dtype=float), pd.Series(num_d, dtype=float),
                pd.Series(den, dtype=float) + self.W_VET)

    def _roster_prior(self, store, S0: int, pri_o=None, pri_d=None, pri_n=None):
        """Project season `S0`'s November roster, team by team.

        Last season's players are kept with the attrition probability for their
        seniority and role, their minutes water-filled, and whatever minutes they
        do not cover are handed to unknown newcomers at the team's recruiting
        prior. No current-season information is involved, which is the point:
        in week one there is none.
        """
        if pri_o is None:
            pri_o, pri_d, pri_n = self.pri_o, self.pri_d, self.pri_n
        pl = self.seasons.get(S0 - 1, {}).get("pl")
        if pl is None or not len(pl):
            return pd.DataFrame(columns=["ro", "rd", "ret"])
        v0 = self.v0 if S0 == self.S else self._newcomer_values(store, S0)
        n = pri_n.reindex(pl.index)
        vo = (pri_o.reindex(pl.index).fillna(0.0) / n).fillna(0.0).to_numpy()
        vd = (pri_d.reindex(pl.index).fillna(0.0) / n).fillna(0.0).to_numpy()
        e = self._exp_through(S0 - 1, pl.index)
        p = H.attrition_p(self.att, e, pl["mpg"].to_numpy(float))
        frame = pd.DataFrame({"team": pl["team_id"].astype("int64").to_numpy(),
                              "m0": pl["mpg"].to_numpy(float),
                              "w": p * pl["mpg"].to_numpy(float), "o": vo, "d": vd},
                             index=pl.index)
        out = {}
        for tid, grp in frame.groupby("team"):
            ov, dv = grp["o"], grp["d"]
            R = float(grp["w"].sum())
            n_new = min(200.0, max(0.0, 200.0 - self.BOOST * R))
            mpg = dict(zip(grp.index.tolist(), grp["w"].tolist()))
            mpg[NEWCOMER] = n_new
            alloc = allocate_minutes(mpg, locked={NEWCOMER: n_new})
            o0, d0 = (float(v0.at[tid, "o"]), float(v0.at[tid, "d"])) \
                if tid in v0.index else self.newc.base
            so, sd = n_new * o0, n_new * d0
            for a, m in alloc.items():
                if a != NEWCOMER and m > 0:
                    so += m * float(ov.at[a])
                    sd += m * float(dv.at[a])
            # the same roster valued as it actually played last season: the
            # reference the projection is a *change* from
            base = allocate_minutes(dict(zip(grp.index.tolist(), grp["m0"].tolist())))
            bo = sum(m * float(ov.at[a]) for a, m in base.items() if m > 0) / 200.0
            bd = sum(m * float(dv.at[a]) for a, m in base.items() if m > 0) / 200.0
            out[int(tid)] = (so / 200.0, sd / 200.0, min(R / 200.0, 1.0), bo, bd)
        return pd.DataFrame.from_dict(out, orient="index",
                                      columns=["ro", "rd", "ret", "bo", "bd"])

    def _blend_frame(self, store, S0: int, roster: pd.DataFrame) -> pd.DataFrame:
        """Features for the roster-projection -> team-rating blend."""
        try:
            pre = store.preseason(S0)
        except Exception:
            pre = pd.DataFrame({"espn_team_id": roster.index})
        f = H.preseason_features(pre, self.seasons.get(S0 - 1, {}).get("rt"))
        p2 = self.seasons.get(S0 - 2, {}).get("rt")
        f["p2o"] = pd.Series(p2.off).reindex(f.index).fillna(0.0) if p2 else 0.0
        f["p2d"] = pd.Series(p2.dfn).reindex(f.index).fillna(0.0) if p2 else 0.0
        f = f.join(roster[["ro", "rd", "ret", "bo", "bd"]])
        f["do"] = (f["ro"] - f["bo"]).fillna(0.0)
        f["dd"] = (f["rd"] - f["bd"]).fillna(0.0)
        f["ret"] = f["ret"].fillna(0.0)
        if not self.USE_ROSTER:
            f[["do", "dd", "ret"]] = 0.0
        return f

    # ================================================================ window

    def _build(self, store, S: int) -> None:
        gb = store.games_before(store.now)
        d1cur = gb[gb["season"] == S]
        prev = self.prev

        # ---- the games the canonical table leaves out ------------------------
        gua = H.guarantee_games(
            store.team_box_before(store.now, seasons=[S], columns=H.TBOX_COLS),
            self.d1) if self.W_GUAR > 0 and self.d1 else None
        cols = ["home_id", "away_id", "home_score", "away_score", "neutral"]
        if gua is not None and len(gua):
            cur = pd.concat([d1cur[cols], gua[cols]], ignore_index=True)
            wts = np.r_[np.ones(len(d1cur)), np.full(len(gua), self.W_GUAR)]
        else:
            cur, wts = d1cur[cols] if len(d1cur) else d1cur, None

        # ---- opponent strength, for the strength-of-opposition feature -----
        sos = H.score_ridge(cur, lam=self.SOS_LAM, weight=wts,
                            prior_o={t: 0.8 * v for t, v in prev.off.items()},
                            prior_d={t: 0.8 * v for t, v in prev.dfn.items()},
                            hca0=prev.hca, hca_w=self.HCA_W)

        # ---- the level and the home edge ------------------------------------
        if len(d1cur):
            lvl_cur = float(np.concatenate([d1cur["home_score"].to_numpy(float),
                                            d1cur["away_score"].to_numpy(float)]).mean())
        else:
            lvl_cur = prev.level
        n = len(d1cur)
        level = (n * lvl_cur + 300.0 * prev.level) / (n + 300.0)

        # ---- this season's box, to date --------------------------------------
        pb = H.prep_pbox(store.player_box_before(store.now, seasons=[S], columns=H.PBOX_COLS),
                         teams=self.d1 or None)
        pb = H.add_opp(pb, sos.off, sos.dfn)
        tg = pb.groupby("team_id")["game_id"].nunique() if len(pb) else pd.Series(dtype=int)
        pl = H.player_lines(pb, tg, self.PSEUDO) if len(pb) else pd.DataFrame()
        tbox = H.team_lines(pb, pl) if len(pl) and self.W_BOX > 0 else None

        # ---- every player's value -------------------------------------------
        if len(pl):
            ro, rd = self.box.predict(pl)
            idx = pl.index
            num_o = self.pri_o.reindex(idx).fillna(0.0).to_numpy()
            num_d = self.pri_d.reindex(idx).fillna(0.0).to_numpy()
            den = self.pri_n.reindex(idx).to_numpy()
            fresh = ~np.isfinite(den)
            if fresh.any():
                tid = pl["team_id"].astype("int64").to_numpy()
                v0o = (self.v0["o"].reindex(tid).fillna(self.newc.base[0]).to_numpy()
                       if len(self.v0) else np.full(len(pl), self.newc.base[0]))
                v0d = (self.v0["d"].reindex(tid).fillna(self.newc.base[1]).to_numpy()
                       if len(self.v0) else np.full(len(pl), self.newc.base[1]))
                veteran = np.array([a in self.ever for a in idx])
                # a veteran with no usable recent line: league average, not a recruit prior
                num_o[fresh] = np.where(veteran[fresh], 0.0, self.W_NEW * v0o[fresh])
                num_d[fresh] = np.where(veteran[fresh], 0.0, self.W_NEW * v0d[fresh])
                den[fresh] = np.where(veteran[fresh], self.W_VET, self.W_NEW)
            wc = np.minimum(pl["minutes"].to_numpy(float), self.MIN_CAP)
            v_o = (num_o + wc * ro) / (den + wc)
            v_d = (num_d + wc * rd) / (den + wc)
        else:
            v_o = v_d = np.zeros(0)

        # ---- projected minutes, water-filled to 200 ---------------------------
        roster_o, roster_d = {}, {}
        if len(pl):
            gd = (pb[["team_id", "game_id", "game_date"]].drop_duplicates()
                    .sort_values("game_date"))
            gd["r"] = gd.groupby("team_id").cumcount(ascending=False)
            pbr = pb.merge(gd[["team_id", "game_id", "r"]], on=["team_id", "game_id"],
                           how="left")
            rec = (pbr[pbr["r"] < self.RECENT]
                   .groupby(["team_id", "athlete_id"])["minutes"].sum())
            last = (pbr[pbr["r"] < self.OUT_GAMES]
                    .groupby(["team_id", "athlete_id"])["minutes"].sum())
            lastset = set(last.index)
            frame = pd.DataFrame({"team": pl["team_id"].astype("int64").to_numpy(),
                                  "mpg_all": pl["mpg"].to_numpy(float),
                                  "o": v_o, "d": v_d}, index=pl.index)
            key = pd.MultiIndex.from_arrays([frame["team"], frame.index])
            gcount = frame["team"].map(tg).fillna(1.0).clip(lower=1.0)
            win = np.minimum(gcount.to_numpy(float), self.RECENT)
            frame["mpg_rec"] = rec.reindex(key).fillna(0.0).to_numpy() / win
            frame["mpg"] = (self.RECENT_W * frame["mpg_rec"]
                            + (1.0 - self.RECENT_W) * frame["mpg_all"])
            frame["out"] = [(gc >= 4) and (k not in lastset)
                            for gc, k in zip(gcount.to_numpy(), key)]
            for tid, grp in frame.groupby("team"):
                mpg = dict(zip(grp.index.tolist(), grp["mpg"].tolist()))
                outs = set(grp.index[grp["out"].to_numpy()].tolist())
                alloc = allocate_minutes(mpg, out=outs)
                so = sd = 0.0
                for a, m in alloc.items():
                    if m <= 0:
                        continue
                    so += m * float(grp.at[a, "o"])
                    sd += m * float(grp.at[a, "d"])
                roster_o[tid] = so / 200.0
                roster_d[tid] = sd / 200.0

        # ---- the roster projection, calibrated onto the rating scale ---------
        f = self.frame0.copy()
        if roster_o and self.USE_ROSTER:
            g = f.index.map(lambda t: float(tg.get(t, 0.0))).to_numpy(float) \
                if len(tg) else np.zeros(len(f))
            cur_o = pd.Series(roster_o).reindex(f.index)
            cur_d = pd.Series(roster_d).reindex(f.index)
            wk = np.where(cur_o.notna().to_numpy(), g / (g + self.W_PRE), 0.0)
            ro_ = (1 - wk) * f["ro"].fillna(0.0).to_numpy() + wk * cur_o.fillna(0.0).to_numpy()
            rd_ = (1 - wk) * f["rd"].fillna(0.0).to_numpy() + wk * cur_d.fillna(0.0).to_numpy()
            bo_ = f["bo"].to_numpy(float)
            bd_ = f["bd"].to_numpy(float)
            f["do"] = ro_ - np.where(np.isfinite(bo_), bo_, ro_)
            f["dd"] = rd_ - np.where(np.isfinite(bd_), bd_, rd_)
        bo, bd = self.blend.predict(f)
        k = self.PRIOR_SCALE
        bo = bo.mean() + k * (bo - bo.mean())
        bd = bd.mean() + k * (bd - bd.mean())
        if tbox is not None and len(tbox):
            # the team's own box score, converted by the same map: a second,
            # faster-converging read on the same games the ridge is fitting
            to, td = self.box.predict(tbox)
            gg = f.index.map(lambda t: float(tg.get(t, 0.0))).to_numpy(float)
            mu = gg / (gg + self.W_BOX)
            bo = (1 - mu) * bo + mu * pd.Series(to, index=tbox.index).reindex(
                f.index).fillna(pd.Series(bo, index=f.index)).to_numpy()
            bd = (1 - mu) * bd + mu * pd.Series(td, index=tbox.index).reindex(
                f.index).fillna(pd.Series(bd, index=f.index)).to_numpy()
        prior_o = dict(zip(f.index.tolist(), bo.tolist()))
        prior_d = dict(zip(f.index.tolist(), bd.tolist()))

        # ---- the games get the last word --------------------------------------
        main = H.score_ridge(cur, lam=self.LAM, prior_o=prior_o, prior_d=prior_d,
                             level=level, hca0=prev.hca, hca_w=self.HCA_W, weight=wts)
        main.off.pop(H.NOND1_ID, None)
        main.dfn.pop(H.NOND1_ID, None)
        self.off = {**prior_o, **main.off}
        self.dfn = {**prior_d, **main.dfn}
        self.level = level
        self.first = pd.Timestamp(d1cur["date"].min()) if len(d1cur) else None
        # the ridge's own home coefficient once there is a season to fit it on,
        # rescaled by the week-of-season shape measured on earlier seasons
        base = main.hca if len(d1cur) > 600 else float(self.hca_wk.mean())
        self.hca = (self.hca_wk / float(self.hca_wk.mean()) * base).to_dict()
        self._key = (S, store.now)

    # ================================================================ predict

    def predict(self, store, games: pd.DataFrame) -> pd.DataFrame:
        S = int(games["season"].iloc[0])
        if self.S != S:
            self.fit(store)
        if self._key != (S, store.now):
            self._build(store, S)
        h = games["home_id"].to_numpy(np.int64)
        a = games["away_id"].to_numpy(np.int64)
        off = pd.Series(self.off, dtype=float)
        dfn = pd.Series(self.dfn, dtype=float)
        oh = off.reindex(h).fillna(0.0).to_numpy()
        oa = off.reindex(a).fillna(0.0).to_numpy()
        dh = dfn.reindex(h).fillna(0.0).to_numpy()
        da = dfn.reindex(a).fillna(0.0).to_numpy()
        wk = H.week_index(games["date"].to_numpy(), self.first)
        hca = np.array([self.hca.get(int(k), 3.4) for k in wk])
        bump = np.where(games["neutral"].to_numpy(bool), 0.0, hca / 2.0)
        return pd.DataFrame({"game_id": games["game_id"].to_numpy(),
                             "pred_home": self.level + bump + oh - da,
                             "pred_away": self.level - bump + oa - dh})
