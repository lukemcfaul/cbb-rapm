"""The walk-forward runner and the leaderboard.

    cd src && python3 -m hoops.exp.harness run b_line
    cd src && python3 -m hoops.exp.harness run my_model --seasons 2015-2027
    cd src && python3 -m hoops.exp.harness leaderboard

Protocol
--------
Test seasons default to 2015-2027. Inside each test season the harness walks
**weekly windows that start on a Monday**, in date order. For every window it

1. sets the store's clock to the window start (`Store.set_now(monday, season)`),
2. selects that window's games,
3. **strips the outcomes and the lines** - the model receives only
   `hoops.exp.games.PREGAME_COLS` -
4. calls `predict(store, games)`,
5. keeps `game_id, pred_home, pred_away`, and
6. optionally calls `model.update(store, games)`.

Because the clock only ever moves forward and every `Store` accessor refuses a
date past it, a model cannot see the window it is predicting, nor any later one.
The results of window *k* become visible in window *k+1* through
`store.games_before(now)`.

See `docs/reports/harness.md` and the `hoops.exp` package docstring for the model
contract.
"""
from __future__ import annotations

import argparse
import importlib
import json
import time
from pathlib import Path

import pandas as pd

from . import games as G
from . import metrics as M
from .store import Store

TEST_SEASONS = tuple(range(2015, 2028))
WINDOW_DAYS = 7
PRED_PATH = G.EXP / "preds_{model}.parquet"
LEADERBOARD_PATH = G.EXP / "leaderboard.parquet"

LEADERBOARD_COLS = ["model", "seasons", "n_games", "n_scored_of", "pred_pct",
                    "margin_mae", "margin_rmse", "total_mae", "score_mae",
                    "winner_pct", "cal_slope", "resid_sd", "n_lined",
                    "line_margin_mae", "corr_with_line", "reg_model",
                    "reg_model_se", "ats0_pct", "ats4_pct", "ats8_pct"]


# ---------------------------------------------------------------- windows

def monday_on_or_before(date) -> pd.Timestamp:
    ts = pd.Timestamp(date).normalize()
    return ts - pd.Timedelta(days=int(ts.dayofweek))


def windows(games: pd.DataFrame, season: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Monday-start, 7-day windows covering every game of `season`, in date order."""
    g = games[games["season"] == season]
    if g.empty:
        return []
    start = monday_on_or_before(g["date"].min())
    end = pd.Timestamp(g["date"].max()).normalize()
    out = []
    while start <= end:
        nxt = start + pd.Timedelta(days=WINDOW_DAYS)
        out.append((start, nxt))
        start = nxt
    return out


# ---------------------------------------------------------------- model loading

class Loaded:
    """A model module normalised to one calling convention."""

    def __init__(self, name: str, mod):
        self.name = name
        self.mod = mod
        self.label = getattr(mod, "MODEL_NAME", name)
        self.seasons = getattr(mod, "SEASONS", None)
        cls = getattr(mod, "Model", None)
        self.obj = cls() if cls is not None else None
        fn = getattr(self.obj, "predict", None) if self.obj is not None \
            else getattr(mod, "predict", None)
        if fn is None:
            raise TypeError(f"model {name} exposes neither predict() nor Model.predict()")
        self.predict = fn
        self.fit = getattr(self.obj, "fit", None)
        self.update = getattr(self.obj, "update", None)

    def allowed(self, season: int) -> bool:
        return self.seasons is None or season in set(self.seasons)


def load_model(name: str) -> Loaded:
    """Import `hoops.exp.models.<name>` (or a dotted path) and normalise it."""
    target = name if "." in name else f"{__package__}.models.{name}"
    return Loaded(name, importlib.import_module(target))


# ---------------------------------------------------------------- the run

def run(name: str, seasons=TEST_SEASONS, games: pd.DataFrame | None = None,
        store: Store | None = None, verbose: bool = True) -> pd.DataFrame:
    """Walk `name` forward through `seasons`; return the predictions frame."""
    games = G.load() if games is None else games
    games = games.assign(date=pd.to_datetime(games["date"]))
    model = load_model(name)
    store = Store(games) if store is None else store
    pregame = list(G.PREGAME_COLS)
    rows, t0 = [], time.time()
    for season in seasons:
        if not model.allowed(season):
            if verbose:
                print(f"[harness] {model.label}: season {season} out of scope, skipped")
            continue
        wins = windows(games, season)
        store.set_now(wins[0][0] if wins else None, season)
        if model.fit is not None:
            model.fit(store)
        n = 0
        for start, end in wins:
            win = games[(games["date"] >= start) & (games["date"] < end)
                        & (games["season"] == season)]
            if win.empty:
                continue
            store.set_now(start, season)
            ask = win[pregame].reset_index(drop=True)
            out = model.predict(store, ask)
            if out is None or len(out) == 0:
                if model.update is not None:
                    model.update(store, ask)
                continue
            out = pd.DataFrame(out)[["game_id", "pred_home", "pred_away"]].copy()
            out["game_id"] = pd.to_numeric(out["game_id"], errors="coerce").astype("int64")
            out = out[out["game_id"].isin(set(win["game_id"]))]
            rows.append(out)
            n += len(out)
            if model.update is not None:
                model.update(store, ask)
        if verbose:
            tot = int((games["season"] == season).sum())
            print(f"[harness] {model.label} {season}: {len(wins):>2} windows, "
                  f"{n:>5}/{tot} games predicted  ({time.time() - t0:.0f}s)", flush=True)
    if not rows:
        return pd.DataFrame(columns=["game_id", "season", "date", "pred_home",
                                     "pred_away", "model"])
    preds = pd.concat(rows, ignore_index=True).drop_duplicates("game_id", keep="last")
    meta = games[["game_id", "season", "date"]]
    preds = preds.merge(meta, on="game_id", how="left")
    preds["model"] = model.label
    return preds[["game_id", "season", "date", "pred_home", "pred_away", "model"]]


def write_preds(name: str, preds: pd.DataFrame) -> Path:
    p = Path(str(PRED_PATH).format(model=name))
    p.parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(p, index=False)
    return p


# ---------------------------------------------------------------- leaderboard

def score_file(path: Path, games: pd.DataFrame, seasons=None) -> dict:
    preds = pd.read_parquet(path)
    name = path.stem[len("preds_"):]
    label = str(preds["model"].iloc[0]) if "model" in preds.columns and len(preds) else name
    have = sorted(set(preds["season"].dropna().astype(int))) if "season" in preds.columns else []
    seasons = set(have) if seasons is None else (set(seasons) & set(have))
    sub = games[games["season"].isin(seasons)] if seasons else games.iloc[:0]
    res = M.flat(M.score_preds(preds, sub))
    res["model"] = label
    res["file"] = path.name
    res["seasons"] = f"{min(have)}-{max(have)}" if have else ""
    res["pred_pct"] = round(100 * res["n_games"] / res["n_scored_of"], 1) \
        if res.get("n_scored_of") else None
    return res


def leaderboard(games: pd.DataFrame | None = None, exp_dir: Path = G.EXP) -> pd.DataFrame:
    """Score every preds_*.parquet in `exp_dir` against the canonical game table.

    Each model is scored on **its own** test seasons (so the 2026-2027-only RAPM
    baseline is not compared against 13 seasons of games it never saw) - the
    `seasons` column says which, and `pred_pct` says what share of those seasons'
    games it actually predicted.
    """
    games = G.load() if games is None else games
    rows = [score_file(p, games) for p in sorted(exp_dir.glob("preds_*.parquet"))]
    if not rows:
        return pd.DataFrame(columns=LEADERBOARD_COLS)
    lb = pd.DataFrame(rows).sort_values("margin_mae").reset_index(drop=True)
    cols = [c for c in LEADERBOARD_COLS if c in lb.columns]
    return lb[cols + [c for c in lb.columns if c not in cols]]


def _fmt(lb: pd.DataFrame) -> str:
    show = [c for c in LEADERBOARD_COLS if c in lb.columns]
    out = lb[show].copy()
    for c in out.columns:
        if out[c].dtype.kind == "f":
            out[c] = out[c].round(3)
    return out.to_string(index=False)


# ---------------------------------------------------------------- CLI

def main() -> None:
    ap = argparse.ArgumentParser(prog="hoops.exp.harness")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="walk one model forward and write its predictions")
    r.add_argument("model")
    r.add_argument("--seasons", default="2015-2027")
    r.add_argument("--quiet", action="store_true")
    lb = sub.add_parser("leaderboard", help="score every preds_*.parquet")
    lb.add_argument("--json", action="store_true")
    a = ap.parse_args()

    if a.cmd == "run":
        lo, _, hi = a.seasons.partition("-")
        seasons = tuple(range(int(lo), int(hi or lo) + 1))
        games = G.load()
        preds = run(a.model, seasons, games, verbose=not a.quiet)
        path = write_preds(a.model, preds)
        print(f"[harness] wrote {path} ({len(preds)} predictions)")
        scored = M.score_preds(preds, games[games["season"].isin(
            sorted(set(preds["season"].dropna().astype(int))) or list(seasons))])
        print(json.dumps(M.flat(scored), indent=1, default=float))
    else:
        board = leaderboard()
        print(_fmt(board))
        LEADERBOARD_PATH.parent.mkdir(parents=True, exist_ok=True)
        board.drop(columns=[c for c in board.columns if c == "ats"], errors="ignore") \
             .to_parquet(LEADERBOARD_PATH, index=False)
        print(f"\n[harness] wrote {LEADERBOARD_PATH}")


if __name__ == "__main__":
    main()
