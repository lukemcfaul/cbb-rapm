"""How much should last season count against this one? Backtest a range of settings.

Two families, both producing the offense/defense ratings the projections use:

  pooled w   One regression on this season's stints plus last season's stints, with
             last season's possessions down-weighted by w (w=0: this season only;
             w=1: a game last year counts as much as a game this year). Ridge shrinks
             toward 0; its penalty is re-chosen by cross-validation for each w.
  prior λ    The site's current method: start each player at (scale x) last season's
             rating and let this season pull them away; λ is how hard the rating is
             held to that start (smaller λ = this season matters more).

Each setting is scored on two separate test windows (fit on games before the window,
project every D1-vs-D1 game in it with the players who dressed).

    cd src && python -m hoops.recency --league wbb --season 2027
"""
from __future__ import annotations

import argparse
import importlib
import json
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from . import prior as hprior
from . import project as P

warnings.filterwarnings("ignore")

WINDOWS = [("2026-11-15", "2026-11-25"), ("2026-11-25", "2026-12-31")]
POOL_W = [0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
PRIOR_LAM = [125.0, 250.0, 500.0, 1000.0, 2000.0]
CV_GRID = [250.0, 500.0, 1000.0, 2000.0]


def _cv_lam(X, y, w, g):
    best, score = None, np.inf
    for lam in CV_GRID:
        s = 0.0
        for tr, te in GroupKFold(n_splits=3).split(X, y, g):
            m = Ridge(alpha=lam, solver="sparse_cg").fit(X[tr], y[tr], sample_weight=w[tr])
            s += float(np.average((y[te] - m.predict(X[te])) ** 2, weights=w[te]))
        if s < score:
            best, score = lam, s
    return best


class League:
    def __init__(self, league: str, season: int):
        self.league = league
        self.rapm = importlib.import_module(f"{league}rapm.rapm")
        io = importlib.import_module(f"{league}rapm.io")
        cfg = importlib.import_module(f"{league}rapm.config")
        cur, prev = cfg.SeasonPaths(season), cfg.SeasonPaths(season - 1)
        self.stints = pd.read_parquet(cur.stints)
        self.prev_stints = pd.read_parquet(prev.stints)
        self.pbox = io.load_player_box(cur)
        self.prev_pbox = io.load_player_box(prev)
        self.tbox = io.load_team_box(cur)
        self.d1 = io.d1_team_ids(cur)
        self.prev_d1 = io.d1_team_ids(prev)
        self.prev_ratings = pd.read_parquet(prev.ratings)
        for df in (self.pbox, self.tbox):
            df["date"] = df["game_date"].astype(str).str[:10]
        self.gdate = self.pbox.drop_duplicates("game_id").set_index("game_id")["date"].to_dict()
        sc = pd.read_parquet(cur.pbp.parent / f"schedule_{season}.parquet", columns=["game_id", "neutral_site"])
        self.neutral = dict(zip(sc["game_id"].astype(int), sc["neutral_site"].fillna(False).astype(bool)))

    @staticmethod
    def _team_of(pbox):
        pl = pbox[~pbox["did_not_play"].fillna(False) & (pbox["minutes"].fillna(0) > 0)]
        return pl.groupby("athlete_id")["team_id"].agg(lambda s: s.mode().iloc[0]).astype(int).to_dict()

    def window(self, start: str, end: str):
        tr_games = {g for g, d in self.gdate.items() if d < start}
        tr = self.stints[self.stints["game_id"].isin(tr_games)].reset_index(drop=True)
        pre = self.pbox[self.pbox["date"] < start]
        played = pre[~pre["did_not_play"].fillna(False) & (pre["minutes"].fillna(0) > 0)]
        mpg = played.groupby("athlete_id")["minutes"].mean().to_dict()
        pace, lg = P.pace_table(self.tbox[self.tbox["date"] < start], self.d1)
        post = self.tbox[(self.tbox["date"] >= start) & (self.tbox["date"] < end)
                         & self.tbox["team_id"].isin(self.d1) & self.tbox["opponent_team_id"].isin(self.d1)]
        home = post[post["team_home_away"] == "home"]
        gb = self.pbox[(self.pbox["date"] >= start) & (self.pbox["date"] < end)]
        gb = gb[~gb["did_not_play"].fillna(False) & (gb["minutes"].fillna(0) > 0)]
        dressed = gb.groupby(["game_id", "team_id"])["athlete_id"].apply(list).to_dict()
        games = []
        for r in home.itertuples(index=False):
            g, h, a = int(r.game_id), int(r.team_id), int(r.opponent_team_id)
            hp, ap = dressed.get((g, h)), dressed.get((g, a))
            if hp and ap and h in pace and a in pace:
                games.append((g, h, a, hp, ap, float(r.team_score - r.opponent_team_score)))
        return dict(tr=tr, pre=pre, mpg=mpg, pace=pace, lg=lg, games=games)

    def score(self, W, o, d, level, hca):
        preds, acts = [], []
        for g, h, a, hp, ap, act in W["games"]:
            hm = P.allocate_minutes({p: W["mpg"].get(p, 5.0) for p in hp})
            am = P.allocate_minutes({p: W["mpg"].get(p, 5.0) for p in ap})
            hs, as_ = P.project(hm, am, o, d, W["pace"][h], W["pace"][a], W["lg"], level, hca,
                                neutral=self.neutral.get(g, False))
            preds.append(hs - as_); acts.append(act)
        return np.array(preds), np.array(acts)

    def fit_pooled(self, W, w_prev: float):
        team = {**self._team_of(self.prev_pbox), **self._team_of(W["pre"])}
        stints = [W["tr"]] + ([self.prev_stints] if w_prev > 0 else [])
        both = pd.concat(stints, ignore_index=True)
        col_of, nd1, _ = self.rapm.build_player_index(both, team, self.d1 | self.prev_d1)
        Xc, yc, wc, gc = self.rapm.build_od_system(W["tr"], col_of, nd1)
        if w_prev > 0:
            Xp, yp, wp, gp = self.rapm.build_od_system(self.prev_stints, col_of, nd1)
            X = sparse.vstack([Xc, Xp]).tocsr()
            y = np.concatenate([yc, yp]); w = np.concatenate([wc, w_prev * wp])
            g = np.concatenate([gc, gp])
        else:
            X, y, w, g = Xc, yc, wc, gc
        lam = _cv_lam(X, y, w, g)
        m = Ridge(alpha=lam, solver="sparse_cg").fit(X, y, sample_weight=w)
        n = nd1 + 1
        o = {a: float(m.coef_[i]) for a, i in col_of.items()}
        d = {a: float(-m.coef_[n + i]) for a, i in col_of.items()}
        hca = float(m.coef_[2 * n])
        return o, d, float(m.intercept_) + hca / 2, hca, lam

    def fit_prior(self, W, lam: float, scale: float):
        team = self._team_of(W["pre"])
        col_of, nd1, _ = self.rapm.build_player_index(W["tr"], team, self.d1)
        c = hprior.fit_prior_models(self.rapm, W["tr"], col_of, nd1, self.prev_ratings,
                                    lam_margin=500.0, lam_od=lam, decay=scale, verbose=False)
        o = {a: float(c["orapm"][i]) for a, i in col_of.items()}
        d = {a: float(c["drapm"][i]) for a, i in col_of.items()}
        return o, d, c["intercept_od"] + c["hca_od"] / 2, c["hca_od"]


def run(league: str, season: int) -> dict:
    L = League(league, season)
    wins = [L.window(s, e) for s, e in WINDOWS]
    scale = hprior.DECAY[league]
    out = {"windows": [{"start": s, "end": e, "games": len(W["games"])} for (s, e), W in zip(WINDOWS, wins)],
           "prior_scale": scale, "results": []}

    def record(family, knob, fits):
        p_all, a_all, per = [], [], []
        for W, (o, d, level, hca) in zip(wins, fits):
            p, a = L.score(W, o, d, level, hca)
            per.append(float(np.mean(np.abs(a - p))))
            p_all.append(p); a_all.append(a)
        s = P.summarize(np.concatenate(p_all), np.concatenate(a_all))
        s.update(family=family, knob=knob, mae_by_window=per)
        out["results"].append(s)
        print(f"{league} {family:6s} {knob:>7} mae={s['mae']:.2f} ({per[0]:.2f}/{per[1]:.2f}) "
              f"rmse={s['rmse']:.2f} win={s['winner_acc']:.3f} slope={s['slope']:.2f}", flush=True)

    for w in POOL_W:
        fits, lams = [], []
        for W in wins:
            o, d, level, hca, lam = L.fit_pooled(W, w)
            fits.append((o, d, level, hca)); lams.append(lam)
        record("pooled", w, fits)
        out["results"][-1]["lam"] = lams
    for lam in PRIOR_LAM:
        record("prior", lam, [L.fit_prior(W, lam, scale) for W in wins])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", required=True)
    ap.add_argument("--season", type=int, required=True)
    a = ap.parse_args()
    res = run(a.league, a.season)
    cfg = importlib.import_module(f"{a.league}rapm.config")
    (cfg.PROCESSED_DIR / f"recency_{a.season}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
