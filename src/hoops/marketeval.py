"""Model vs. betting market: season-to-date scorecard and the upcoming edge board.

Completed games: every D1-vs-D1 final whose ESPN play-by-play carries the listed
closing spread (vegas.lines; already on the home-margin scale, + = home favored)
is projected with the site's current model (sim.model_inputs) using the players
who actually dressed that game at their season-average minutes. From those:
against-the-spread record by disagreement size, straight-up pick records (model
vs. the market favorite), margin accuracy (model / line / both vs. the final
margin), and win-probability calibration buckets (on all finals, lined or not).

IMPORTANT caveat, carried in the payload: these season-to-date numbers are
RETROSPECTIVE - the ratings were fit on the very games being graded, so the
model looks better here than it would have live. The honest out-of-sample
model-vs-line history is <l>/market (data/<league>/processed/market.json,
refreshed by hoops.vegas weekly refits); this file complements it with an
automated current-season view and the live edge board.

Upcoming games: ESPN's listed lines (the odds.js feed) against the model's
projection, sorted by disagreement - a genuine out-of-sample comparison.

Writes site/data/<l>/<season>/marketeval.js (key "<l>/<season>/marketeval").

    cd src && python -m hoops.marketeval --league wbb --season 2027
"""
from __future__ import annotations

import argparse
import importlib
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import project as P
from . import sim as S
from .tracker import MAX_ABS_SPREAD

EDGES = (0, 2, 4, 6)   # minimum model-line disagreement, points
MAX_EDGE_ROWS = 25
CAL_BUCKETS = 10


# ---------------------------------------------------------------- pure metrics

def accuracy(pred: np.ndarray, actual: np.ndarray) -> dict:
    e = np.asarray(actual, float) - np.asarray(pred, float)
    return {"mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2)))}


def ats_record(model: np.ndarray, line: np.ndarray, actual: np.ndarray,
               edges=EDGES) -> list[dict]:
    """Bet the side the model prefers when it disagrees with the line by >= edge.
    Win if the final margin lands on the model's side of the line; push if exact."""
    model, line, actual = (np.asarray(x, float) for x in (model, line, actual))
    diff = model - line
    cover = actual - line
    out = []
    for e in edges:
        m = np.abs(diff) >= max(e, 0.01)
        push = m & (cover == 0)
        dec = m & (cover != 0)
        wins = int((np.sign(diff[dec]) == np.sign(cover[dec])).sum())
        n = int(dec.sum())
        out.append({"edge": e, "bets": int(m.sum()), "wins": wins, "losses": n - wins,
                    "pushes": int(push.sum()), "pct": round(wins / n, 4) if n else None})
    return out


def straight_up(model: np.ndarray, line: np.ndarray, actual: np.ndarray) -> dict:
    """Winner-picking: the model's margin sign vs. the market favorite's.
    Games the market calls a pick'em (line = 0) or that the model calls dead even
    are dropped from that side's record; disagreements are scored head-to-head."""
    model, line, actual = (np.asarray(x, float) for x in (model, line, actual))
    res = {}
    for key, pred in (("model", model), ("market", line)):
        m = (np.sign(pred) != 0) & (np.sign(actual) != 0)
        n = int(m.sum())
        c = int((np.sign(pred[m]) == np.sign(actual[m])).sum())
        res[key] = {"n": n, "correct": c, "pct": round(c / n, 4) if n else None}
    m = (np.sign(model) != np.sign(line)) & (np.sign(model) != 0) & (np.sign(line) != 0) \
        & (np.sign(actual) != 0)
    n = int(m.sum())
    c = int((np.sign(model[m]) == np.sign(actual[m])).sum())
    res["disagree"] = {"n": n, "model_right": c, "pct": round(c / n, 4) if n else None}
    return res


def calibration(wp: np.ndarray, won: np.ndarray, buckets: int = CAL_BUCKETS) -> list[dict]:
    """Predicted home win probability vs. realized home win rate, by bucket."""
    wp, won = np.asarray(wp, float), np.asarray(won, float)
    out = []
    for i in range(buckets):
        lo, hi = i / buckets, (i + 1) / buckets
        m = (wp >= lo) & (wp < hi) if i < buckets - 1 else (wp >= lo) & (wp <= hi)
        n = int(m.sum())
        out.append({"lo": round(lo, 2), "hi": round(hi, 2), "n": n,
                    "pred": round(float(wp[m].mean()), 4) if n else None,
                    "act": round(float(won[m].mean()), 4) if n else None})
    return out


# ---------------------------------------------------------------- data assembly

def dressed_strengths(mi: dict, pbox: pd.DataFrame) -> dict[tuple[int, int], tuple[float, float]]:
    """(game_id, team_id) -> (O, D) from the players who dressed that game,
    at season-average minutes filling 200 (vegas.py's like-for-like mode)."""
    played = pbox[~pbox["did_not_play"].fillna(False) & (pbox["minutes"].fillna(0) > 0)]
    out = {}
    for (g, t), grp in played.groupby(["game_id", "team_id"]):
        ps = [int(a) for a in grp["athlete_id"]]
        mins = P.allocate_minutes({a: mi["mpg"].get(a, 5.0) for a in ps})
        out[(int(g), int(t))] = P.team_strength(mins, mi["o"], mi["d"])
    return out


def completed(mi: dict, sched: pd.DataFrame, pbox: pd.DataFrame,
              line: pd.Series | None) -> pd.DataFrame:
    """One row per completed D1-vs-D1 game: model margin, line (NaN if none), actual."""
    ds = dressed_strengths(mi, pbox)
    d1 = mi["d1"]
    rows = []
    fin = sched[sched["status_type_name"] == "STATUS_FINAL"]
    for r in fin.itertuples(index=False):
        try:
            g, h, a = int(r.game_id), int(r.home_id), int(r.away_id)
            hs, as_ = float(r.home_score), float(r.away_score)
        except (TypeError, ValueError):
            continue
        if h not in d1 or a not in d1 or (g, h) not in ds or (g, a) not in ds:
            continue
        oh, dh = ds[(g, h)]
        oa, da = ds[(g, a)]
        neutral = bool(r.neutral_site) if pd.notna(r.neutral_site) else False
        m, _ = S.game_projection(mi, h, a, neutral, oh=oh, dh=dh, oa=oa, da=da)
        rows.append({"game_id": g, "model": m, "actual": hs - as_,
                     "line": float(line.get(g, np.nan)) if line is not None else np.nan})
    return pd.DataFrame(rows)


def edge_board(mi: dict, sched: pd.DataFrame, odds: dict) -> dict:
    """Upcoming games where the model and the listed line disagree the most.

    Games priced outside +-MAX_ABS_SPREAD (hoops.tracker) are left off: the
    model's blowout tail is its weakest region, so the forward pick ledger skips
    them and this recommended board matches it. The row cap stays MAX_EDGE_ROWS.
    """
    cols = ["id", "date", "home", "away", "neutral", "model", "spread", "edge",
            "wp", "mtotal", "total", "book"]
    rows = []
    byid = {}
    for r in sched.itertuples(index=False):
        try:
            byid[int(r.game_id)] = r
        except (TypeError, ValueError):
            continue
    for gid, o in (odds or {}).items():
        try:
            gid = int(gid)
        except (TypeError, ValueError):
            continue
        r = byid.get(gid)
        if r is None or r.status_type_name not in S.PLAYABLE or o.get("spread") is None:
            continue
        try:
            h, a = int(r.home_id), int(r.away_id)
        except (TypeError, ValueError):
            continue
        spread = float(o["spread"])
        if abs(spread) > MAX_ABS_SPREAD:
            continue
        neutral = bool(r.neutral_site) if pd.notna(r.neutral_site) else False
        m, t = S.game_projection(mi, h, a, neutral)
        rows.append([gid, str(r.date), h, a, 1 if neutral else 0,
                     round(m, 1), spread, round(m - spread, 1),
                     round(float(norm.cdf(m / mi["sd"])), 3), round(t, 1),
                     o.get("total"), o.get("book") or ""])
    rows.sort(key=lambda x: -abs(x[7]))
    return {"cols": cols, "rows": rows[:MAX_EDGE_ROWS]}


def read_odds_file(path) -> dict:
    """Recover the odds dict from an existing odds.js (FT.put("key",{...});)."""
    try:
        txt = path.read_text()
        return json.loads(txt[txt.index(",") + 1:txt.rindex(")")])
    except Exception:  # noqa: BLE001
        return {}


# ---------------------------------------------------------------- export

def run(league: str, season: int, cfg, io, pbox, tbox, sched,
        odds: dict | None = None, mi: dict | None = None) -> dict:
    mi = mi or S.model_inputs(league, season, cfg, io, pbox, tbox)
    paths = cfg.SeasonPaths(season)
    try:
        from .vegas import lines
        line = lines(paths.pbp)
    except Exception as e:  # noqa: BLE001
        print(f"[marketeval] no lines from pbp: {type(e).__name__}")
        line = None
    df = completed(mi, sched, pbox, line)
    lined = df.dropna(subset=["line"]) if len(df) else df

    payload = {
        "meta": {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                 "model": mi["model"], "sd": round(mi["sd"], 2),
                 "retrospective": True,
                 "minutes": "players who dressed, at season-average minutes",
                 "line_source": "ESPN pbp listed line (closing)",
                 "n_final": int(len(df)), "n_lined": int(len(lined))},
        "ats": [], "su": None, "err": None, "cal": [],
        "edges": {"cols": [], "rows": []},
    }
    if len(lined) >= 10:
        m, l, a = (lined[c].to_numpy() for c in ("model", "line", "actual"))
        payload["ats"] = ats_record(m, l, a)
        payload["su"] = straight_up(m, l, a)
        payload["err"] = {"model": {k: round(v, 2) for k, v in accuracy(m, a).items()},
                          "line": {k: round(v, 2) for k, v in accuracy(l, a).items()},
                          "n": int(len(lined))}
    if len(df):
        wp = norm.cdf(df["model"].to_numpy() / mi["sd"])
        payload["cal"] = calibration(wp, (df["actual"] > 0).to_numpy())
    payload["edges"] = edge_board(mi, sched, odds or {})
    return payload


def export_marketeval(league, season, cfg, io, pbox, tbox, sched, outdir,
                      odds: dict | None = None, mi: dict | None = None) -> None:
    """Build-time hook: write site/data/<l>/<season>/marketeval.js."""
    from .site import _write
    if odds is None:
        odds = read_odds_file(outdir / "odds.js")
    payload = run(league, season, cfg, io, pbox, tbox, sched, odds, mi)
    _write(outdir / "marketeval.js", f"{S.LEAGUES[league]}/{season}/marketeval", payload)
    print(f"[site] {league} market eval: {payload['meta']['n_lined']} lined finals, "
          f"{len(payload['edges']['rows'])} edge-board games")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", choices=["wbb", "mbb"], required=True)
    ap.add_argument("--season", type=int, required=True)
    a = ap.parse_args()
    cfg = importlib.import_module(f"{a.league}rapm.config")
    io = importlib.import_module(f"{a.league}rapm.io")
    paths = cfg.SeasonPaths(a.season)
    pbox, tbox = io.load_player_box(paths), io.load_team_box(paths)
    sched = pd.read_parquet(paths.pbp.parent / f"schedule_{a.season}.parquet")
    from .site import DATA, LEAGUES as L
    export_marketeval(a.league, a.season, cfg, io, pbox, tbox, sched,
                      DATA / L[a.league] / str(a.season))


if __name__ == "__main__":
    main()
