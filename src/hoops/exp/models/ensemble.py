"""`ensemble` - a walk-forward ridge stack of the eight bake-off models.

What it is
----------
The eight model agents produced eight different readings of the same games:
`elo`, `effridge`, `statespace`, `gbm`, `stackratings`, `players`, `fourfactors`
and `bayes`. Their pooled margin MAEs sit in a 0.19-point band (8.822 - 9.007)
and their predictions correlate 0.93-0.99 with each other, but the residuals are
not the same residuals: a score Elo, a Kalman filter, a boosted residual model
and a ridge over 152 published rating systems make *different* mistakes. This
module learns, out of sample and week by week, what weighted combination of the
eight to believe.

    pred_margin = w0 + sum_k w_k * margin_k        (ridge, lam = 100)
    pred_total  = v0 + sum_k v_k * total_k         (ridge, lam = 100)
    pred_home   = (total + margin) / 2
    pred_away   = (total - margin) / 2

Why it is run this way, and not off the stored parquets
-------------------------------------------------------
The obvious shortcut is to read the eight `data/mbb/exp/preds_<model>.parquet`
files. Those files are themselves walk-forward, so a game's row in them was
produced without seeing that game, and using them would not leak the *outcome*.
It would, however, make this module a wrapper around a build artefact: it could
not be run on a date the harness had not already walked, it would silently go
stale, and nothing in it could be audited against the clock. So this module
instead **instantiates the eight models and drives them in lockstep**, through
the same `fit` / `predict` / `update` protocol the harness uses, one weekly
window at a time. Every sub-model therefore sees exactly the store, the clock
and the stripped game frame it would see on its own run, and this module's
predictions for a window are built from theirs for the same window.

The cost is runtime: ~8 minutes for 2015-2027, which is the sum of the eight
(`gbm` alone is 302 s). That is the price of the entry being a model rather than
a spreadsheet.

Leakage discipline
------------------
* No store accessor is called by this module at all. Its only inputs are the
  sub-models' predictions for the frame it was handed, plus the actual scores of
  games the clock has already passed, which come from
  `store.games_before(store.now)` - the main training feed, read at the window
  start exactly as the contract intends.
* `store.market` is never called; no line is an input anywhere.
* The blend weights are fit on **accumulated normal equations**: a window's rows
  are folded in only once `store.now` has moved past their game dates and the
  outcomes are visible in `games_before`. A game is therefore never in the
  training set of the fit that predicts it. The window being predicted is held
  in a pending buffer until the following week.
* Until `MIN_ROWS` of history exist (the first two windows of 2015) the blend
  falls back to the equal-weight mean of the eight margins and totals.

Measured, 2015-2027, 67,056 games (see `docs/reports/bakeoff.md`)
----------------------------------------------------------------
| split | ensemble | best single (`stackratings`) | `b_line` |
|---|---|---|---|
| pooled margin MAE | **8.800** | 8.822 | 8.759 (87 % of the slate) |
| live regime 2024-2027 | **9.023** | 9.077 | 8.914 |
| November | **9.295** | 9.310 | 9.295 |
| pooled total MAE | **13.374** | 13.397 | 13.133 |

The gain over the best single model is small (0.022 pooled, 0.054 in the live
regime) and comes almost entirely from two things: a ~0.72 weight on
`stackratings` plus a ~0.53 weight on `bayes`, and small *negative* weights on
`statespace` and `elo`, which act as noise cancellers rather than as forecasts.
The learned weights are written to `data/mbb/exp/ensemble_weights.parquet`.
"""
from __future__ import annotations

import atexit

import numpy as np
import pandas as pd

MODEL_NAME = "ensemble"
SEASONS = range(2015, 2028)

#: the eight bake-off models, in a fixed order (the weight columns follow it)
SUB_MODELS = ("elo", "effridge", "statespace", "gbm", "stackratings",
              "players", "fourfactors", "bayes")

RIDGE_LAM = 100.0       # on the slopes only; the intercept is unpenalised
MIN_ROWS = 400          # rows of history before the ridge replaces equal weights
MARGIN_CLIP = 45.0
TOTAL_LO, TOTAL_HI = 100.0, 200.0
WEIGHTS_PATH = "ensemble_weights.parquet"


def _ridge(G: np.ndarray, b: np.ndarray, lam: float) -> np.ndarray:
    """Ridge solve of `G w = b` with the first (intercept) column unpenalised."""
    A = G + lam * np.eye(len(b))
    A[0, 0] = G[0, 0]
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, b, rcond=None)[0]


class Model:
    """Drives the eight sub-models in lockstep and ridge-stacks their output."""

    def __init__(self, names=SUB_MODELS, lam: float = RIDGE_LAM):
        self.names = tuple(names)
        self.lam = float(lam)
        self.subs: list | None = None
        p = len(self.names) + 1
        self.Gm = np.zeros((p, p)); self.bm = np.zeros(p)
        self.Gt = np.zeros((p, p)); self.bt = np.zeros(p)
        self.nrow = 0
        self.pending: list[pd.DataFrame] = []
        self.trace: list[dict] = []
        atexit.register(self._dump_weights)

    # ------------------------------------------------------------ sub-models

    def _load(self) -> None:
        if self.subs is not None:
            return
        from ..harness import load_model          # local: avoids an import cycle
        self.subs = [load_model(n) for n in self.names]

    def _sub_preds(self, store, games: pd.DataFrame) -> pd.DataFrame:
        """One column pair per sub-model, indexed by `game_id`, NaN where absent."""
        gid = pd.Index(games["game_id"].to_numpy("int64"), name="game_id")
        out = pd.DataFrame(index=gid)
        for name, sub in zip(self.names, self.subs):
            m = pd.Series(np.nan, index=gid)
            t = pd.Series(np.nan, index=gid)
            if sub.allowed(int(games["season"].iloc[0])):
                res = sub.predict(store, games.copy())
                if res is not None and len(res):
                    r = pd.DataFrame(res).drop_duplicates("game_id", keep="last")
                    r["game_id"] = pd.to_numeric(r["game_id"], errors="coerce").astype("int64")
                    r = r.set_index("game_id").reindex(gid)
                    m = r["pred_home"] - r["pred_away"]
                    t = r["pred_home"] + r["pred_away"]
            out[f"m_{name}"] = m.to_numpy(float)
            out[f"t_{name}"] = t.to_numpy(float)
        return out

    # ------------------------------------------------------------ the walk

    def fit(self, store) -> None:
        """Forwarded to every sub-model that has a `fit` hook, once per season."""
        self._load()
        for sub in self.subs:
            if sub.fit is not None and sub.allowed(int(store.season)):
                sub.fit(store)

    def update(self, store, games: pd.DataFrame) -> None:
        """Forwarded to every sub-model that has an `update` hook."""
        self._load()
        for sub in self.subs:
            if sub.update is not None and sub.allowed(int(games["season"].iloc[0])):
                sub.update(store, games.copy())

    def predict(self, store, games: pd.DataFrame) -> pd.DataFrame | None:
        self._load()
        if games.empty:
            return None
        sp = self._sub_preds(store, games)
        self._absorb(store)

        mcols = [f"m_{n}" for n in self.names]
        tcols = [f"t_{n}" for n in self.names]
        Xm = np.column_stack([np.ones(len(sp)), sp[mcols].to_numpy(float)])
        Xt = np.column_stack([np.ones(len(sp)), sp[tcols].to_numpy(float)])

        fitted = self.nrow >= MIN_ROWS
        full = np.isfinite(Xm).all(axis=1) & np.isfinite(Xt).all(axis=1)
        margin = np.full(len(sp), np.nan)
        total = np.full(len(sp), np.nan)
        if fitted and full.any():
            wm = _ridge(self.Gm, self.bm, self.lam)
            wt = _ridge(self.Gt, self.bt, self.lam)
            margin[full] = Xm[full] @ wm
            total[full] = Xt[full] @ wt
            self.trace.append({"now": store.now, "season": int(games["season"].iloc[0]),
                               "n_train": self.nrow,
                               **{f"wm_{c}": float(v) for c, v in
                                  zip(["const"] + list(self.names), wm)},
                               **{f"wt_{c}": float(v) for c, v in
                                  zip(["const"] + list(self.names), wt)}})
        # equal-weight fallback: cold start, or a row some sub-model declined
        rest = ~full if fitted else np.ones(len(sp), bool)
        if rest.any():
            margin[rest] = np.nanmean(sp[mcols].to_numpy(float)[rest], axis=1)
            total[rest] = np.nanmean(sp[tcols].to_numpy(float)[rest], axis=1)

        self._stash(games, sp)

        ok = np.isfinite(margin) & np.isfinite(total)
        if not ok.any():
            return None
        margin = np.clip(margin, -MARGIN_CLIP, MARGIN_CLIP)
        total = np.clip(total, TOTAL_LO, TOTAL_HI)
        return pd.DataFrame({"game_id": games["game_id"].to_numpy()[ok],
                             "pred_home": (total[ok] + margin[ok]) / 2.0,
                             "pred_away": (total[ok] - margin[ok]) / 2.0})

    # ------------------------------------------------------------ the blend fit

    def _stash(self, games: pd.DataFrame, sp: pd.DataFrame) -> None:
        self.pending.append(sp.assign(_date=games["date"].to_numpy()))

    def _absorb(self, store) -> None:
        """Fold every buffered window whose games the clock has passed into the Gram.

        Outcomes come from `games_before(store.now)`, so a row can only enter the
        fit once its game is finished *and* visible at the current clock.
        """
        if not self.pending:
            return
        buf = pd.concat(self.pending)
        ripe = buf["_date"].to_numpy() < np.datetime64(store.now)
        if not ripe.any():
            self.pending = [buf]
            return
        done = buf[ripe]
        self.pending = [buf[~ripe]] if (~ripe).any() else []
        res = store.games_before(store.now)[["game_id", "home_score", "away_score"]]
        res = res.drop_duplicates("game_id").set_index("game_id")
        done = done.join(res, how="inner")
        mcols = [f"m_{n}" for n in self.names]
        tcols = [f"t_{n}" for n in self.names]
        keep = (done[mcols + tcols].notna().all(axis=1)
                & done["home_score"].notna() & done["away_score"].notna())
        done = done[keep.to_numpy()]
        if done.empty:
            return
        Xm = np.column_stack([np.ones(len(done)), done[mcols].to_numpy(float)])
        Xt = np.column_stack([np.ones(len(done)), done[tcols].to_numpy(float)])
        ym = (done["home_score"] - done["away_score"]).to_numpy(float)
        yt = (done["home_score"] + done["away_score"]).to_numpy(float)
        self.Gm += Xm.T @ Xm; self.bm += Xm.T @ ym
        self.Gt += Xt.T @ Xt; self.bt += Xt.T @ yt
        self.nrow += len(done)

    # ------------------------------------------------------------ diagnostics

    def weights(self) -> pd.DataFrame:
        return pd.DataFrame(self.trace)

    def _dump_weights(self) -> None:
        """Write the per-window weight trace beside the predictions, at exit."""
        if not self.trace:
            return
        try:
            from ..games import EXP
            path = EXP / WEIGHTS_PATH
            path.parent.mkdir(parents=True, exist_ok=True)
            self.weights().to_parquet(path, index=False)
        except Exception:                                   # diagnostics only
            pass
