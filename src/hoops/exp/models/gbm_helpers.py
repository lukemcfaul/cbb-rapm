"""Feature machinery for `models/gbm.py` - as-of team state, one snapshot per week.

The whole design rests on a single invariant:

    **a snapshot taken at date D is a pure function of data strictly before D.**

Every feature a game gets - whether that game is being *predicted* or is a
*training* row - comes from the snapshot at the Monday on or before its date. So
training rows and prediction rows are produced by the same code from the same
staleness distribution (0-6 days), which is what keeps a gradient-boosted model
honest: there is no quantity a training row can see that the matching prediction
row could not have seen.

What a snapshot contains, per ESPN team id (all of it from
`store.team_box_before` / `store.games_before` / the previous-season and preseason
accessors, never from `store.games`):

* season-to-date and trailing-5/10 offensive and defensive efficiency per 100
  possessions, pace, and the four factors;
* an **as-of ridge rating** - a team-strength fit on the season's games so far
  with a home-court term and the previous season's rating as the ridge centre.
  This is the feature that does the real work;
* a simple iterative opponent (SOS) correction, as a cheaper second opinion;
* form: win %, signed streak, trailing margin, home/away split, schedule density;
* previous-season efficiency (our own ridge on last season's completed box),
  `torvik_prev`, `kenpom_prev`;
* `preseason` (recruiting, returning minutes, portal, AP) and `massey_asof`.

Possessions are the standard estimate `FGA - OR + TO + 0.475*FTA`, averaged over
the two teams' rows for the game. Teams that are not in `preseason(season)`'s D1
list are pooled into one pseudo-team (`NON_D1`), so guarantee games still feed the
ridge instead of being dropped or, worse, inflating a one-game "team" rating.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..store import season_of

# ESPN team-box columns the features need. The files are 80 wide; ask for 19.
BOX_COLS = ("game_id", "season", "game_date", "team_id", "opponent_team_id",
            "team_home_away", "team_score", "opponent_team_score",
            "field_goals_made", "field_goals_attempted",
            "three_point_field_goals_made", "three_point_field_goals_attempted",
            "free_throws_made", "free_throws_attempted",
            "offensive_rebounds", "defensive_rebounds", "total_turnovers",
            "assists", "steals")

NON_D1 = -1          # pseudo-team every non-D1 opponent is pooled into
RIDGE_LAM = 6.0      # ridge weight, in units of "pseudo team-games"
PRIOR_W = 0.90       # how much of the previous-season rating survives as the centre
MIN_GAMES_RATED = 1

# the schema `long_box` always returns, so an empty season does not change shape
LONG_COLS = ("game_id", "date", "team_id", "opp_id", "site", "pts", "opp_pts",
             "poss", "off", "def_", "efg", "tov_r", "orb_r", "ftr", "efg_d",
             "tov_r_d", "orb_r_d", "ftr_d", "fg3_rate", "fg3_pct", "ft_pct",
             "ast_r", "stl_r", "win", "margin", "net")

# Team features whose home-minus-away difference is also handed to the model.
DIFF_COLS = ("adj_net", "adj_off", "adj_def", "rec_net", "sos_net", "off_sd", "def_sd",
             "net_l10", "margin_l10", "win_pct", "prev_net", "tv_adjem",
             "kp_adjem", "massey_rank", "ap_rank", "recruit_rank", "ret_min_share")


# ---------------------------------------------------------------- box -> team-games

def _empty_long() -> pd.DataFrame:
    e = pd.DataFrame({c: pd.Series(dtype="float64") for c in LONG_COLS})
    e["date"] = pd.Series(dtype="datetime64[ns]")
    for c in ("game_id", "team_id", "opp_id"):
        e[c] = pd.Series(dtype="int64")
    return e


def long_box(tb: pd.DataFrame) -> pd.DataFrame:
    """One row per team-game: efficiency, pace and four factors.

    `tb` is raw `team_box` rows (both teams of each game). Games that do not have
    exactly two rows are dropped - without the opponent's row there is no
    possession estimate to average and no defensive rebound count for OR%.
    """
    if tb is None or len(tb) == 0 or "team_id" not in tb.columns:
        return _empty_long()
    d = tb.dropna(subset=["team_id", "opponent_team_id", "game_id"]).copy()
    d = d.drop_duplicates(subset=["game_id", "team_id"])
    n = d.groupby("game_id")["team_id"].transform("size")
    d = d[n == 2]
    if d.empty:
        return _empty_long()

    fga = d["field_goals_attempted"].astype("float64")
    fta = d["free_throws_attempted"].astype("float64")
    orb = d["offensive_rebounds"].astype("float64")
    drb = d["defensive_rebounds"].astype("float64")
    tov = d["total_turnovers"].astype("float64")
    poss = (fga - orb + tov + 0.475 * fta).clip(lower=40.0)
    d = d.assign(_poss=poss, _drb=drb, _orb=orb, _fga=fga, _fta=fta, _tov=tov)

    g = d.groupby("game_id")
    opp_poss = g["_poss"].transform("sum") - d["_poss"]
    opp_drb = g["_drb"].transform("sum") - d["_drb"]
    opp_orb = g["_orb"].transform("sum") - d["_orb"]
    opp_fga = g["_fga"].transform("sum") - d["_fga"]
    opp_fta = g["_fta"].transform("sum") - d["_fta"]
    opp_tov = g["_tov"].transform("sum") - d["_tov"]
    gposs = (0.5 * (d["_poss"] + opp_poss)).clip(lower=40.0)

    pts = d["team_score"].astype("float64")
    opp_pts = d["opponent_team_score"].astype("float64")
    fgm = d["field_goals_made"].astype("float64")
    fg3m = d["three_point_field_goals_made"].astype("float64")
    fg3a = d["three_point_field_goals_attempted"].astype("float64")
    ftm = d["free_throws_made"].astype("float64")

    site = np.where(d["team_home_away"].eq("home"), 1.0,
                    np.where(d["team_home_away"].eq("away"), -1.0, 0.0))

    out = pd.DataFrame({
        "game_id": d["game_id"].astype("int64").to_numpy(),
        "date": pd.to_datetime(d["game_date"]).dt.normalize().to_numpy(),
        "team_id": d["team_id"].astype("int64").to_numpy(),
        "opp_id": d["opponent_team_id"].astype("int64").to_numpy(),
        "site": site,
        "pts": pts.to_numpy(), "opp_pts": opp_pts.to_numpy(),
        "poss": gposs.to_numpy(),
        "off": (100.0 * pts / gposs).to_numpy(),
        "def_": (100.0 * opp_pts / gposs).to_numpy(),
        "efg": (np.where(fga > 0, (fgm + 0.5 * fg3m) / fga.replace(0, np.nan), np.nan)),
        "tov_r": (d["_tov"] / gposs).to_numpy(),
        "orb_r": (d["_orb"] / (d["_orb"] + opp_drb).replace(0, np.nan)).to_numpy(),
        "ftr": (ftm / fga.replace(0, np.nan)).to_numpy(),
        "efg_d": np.nan,                      # filled from the opponent's row below
        "tov_r_d": (opp_tov / gposs).to_numpy(),
        "orb_r_d": (opp_orb / (opp_orb + d["_drb"]).replace(0, np.nan)).to_numpy(),
        "ftr_d": (opp_fta / opp_fga.replace(0, np.nan)).to_numpy(),
        "fg3_rate": (fg3a / fga.replace(0, np.nan)).to_numpy(),
        "fg3_pct": (np.where(fg3a > 0, fg3m / fg3a.replace(0, np.nan), np.nan)),
        "ft_pct": (np.where(d["_fta"] > 0, ftm / d["_fta"].replace(0, np.nan), np.nan)),
        "ast_r": (d["assists"].astype("float64") / fgm.replace(0, np.nan)).to_numpy(),
        "stl_r": (d["steals"].astype("float64") / gposs).to_numpy(),
    })
    # opponent eFG% needs the opponent's own made/attempted, which is the other row
    paired = out[["game_id", "team_id", "efg"]].copy()
    tot = paired.groupby("game_id")["efg"].transform("sum")
    out["efg_d"] = (tot - out["efg"]).to_numpy()
    out["win"] = (out["pts"] > out["opp_pts"]).astype("float64")
    out["margin"] = out["pts"] - out["opp_pts"]
    out["net"] = out["off"] - out["def_"]
    return out.sort_values(["date", "game_id"], kind="mergesort").reset_index(drop=True)


# ---------------------------------------------------------------- ridge rating

def recency_weights(lb: pd.DataFrame, asof, half_life_days: float) -> np.ndarray:
    """`0.5 ** (age_in_days / half_life)`, normalised to mean 1 so `lam` keeps its
    meaning in pseudo-team-game units."""
    if lb is None or len(lb) == 0:
        return np.ones(0)
    age = (pd.Timestamp(asof) - pd.to_datetime(lb["date"])).dt.days.to_numpy("float64")
    w = 0.5 ** (np.clip(age, 0, None) / float(half_life_days))
    m = float(w.mean())
    return w / m if m > 0 else np.ones(len(w))


def ridge_offdef(lb: pd.DataFrame, d1: set[int], prior: pd.DataFrame | None,
                 lam: float = RIDGE_LAM,
                 w: np.ndarray | None = None) -> tuple[pd.DataFrame, dict]:
    """As-of offence/defence ratings from the team-games in `lb`.

    Model, one row per team-game::

        off_eff(i vs j) = mu + o_i + d_j + site * h

    fit by ridge with the previous-season rating as the penalty *centre* rather
    than zero, so a team with two games sits near where it finished last year and
    drifts toward its own form as the season fills in. `mu` and `h` are
    unpenalised. Teams outside `d1` are pooled into one `NON_D1` pseudo-team.

    Returns `(ratings, context)` where `ratings` is indexed by team id with
    `adj_off`, `adj_def`, `adj_net` as deviations from the league mean, and
    `context` carries the fitted league mean, home-court and pace.
    """
    cols = ["adj_off", "adj_def", "adj_net"]
    if lb is None or len(lb) == 0:
        return pd.DataFrame(columns=cols, dtype="float64"), {
            "lg_off": np.nan, "lg_hca": np.nan, "lg_pace": np.nan, "lg_n": 0}

    team = np.where(lb["team_id"].isin(d1), lb["team_id"], NON_D1)
    opp = np.where(lb["opp_id"].isin(d1), lb["opp_id"], NON_D1)
    ids = np.unique(np.concatenate([team, opp]))
    pos = {int(t): k for k, t in enumerate(ids)}
    T = len(ids)
    ti = np.fromiter((pos[int(t)] for t in team), dtype=np.int64, count=len(team))
    oi = np.fromiter((pos[int(t)] for t in opp), dtype=np.int64, count=len(opp))

    y = lb["off"].to_numpy(dtype="float64")
    site = lb["site"].to_numpy(dtype="float64")
    wt = np.ones(len(y)) if w is None else np.asarray(w, dtype="float64")
    mu = float(np.average(y, weights=wt)) if len(y) else np.nan
    yc = (y - mu) * wt                      # weighted right-hand side
    n = len(y)

    # centre of the ridge penalty: previous-season rating, shrunk
    c = np.zeros(2 * T + 1)
    if prior is not None and len(prior):
        po = prior["adj_off"].reindex(ids).to_numpy(dtype="float64")
        pdf = prior["adj_def"].reindex(ids).to_numpy(dtype="float64")
        c[:T] = np.nan_to_num(PRIOR_W * po)
        c[T:2 * T] = np.nan_to_num(PRIOR_W * pdf)

    # normal equations for [o (T), d (T), h (1)] - built analytically, no sparse matrix
    p = 2 * T + 1
    A = np.zeros((p, p))
    b = np.zeros(p)
    ws = wt * site
    np.add.at(A, (ti, ti), wt)
    np.add.at(A, (T + oi, T + oi), wt)
    np.add.at(A, (ti, T + oi), wt)
    np.add.at(A, (T + oi, ti), wt)
    np.add.at(A, (ti, p - 1), ws)
    np.add.at(A, (p - 1, ti), ws)
    np.add.at(A, (T + oi, p - 1), ws)
    np.add.at(A, (p - 1, T + oi), ws)
    A[p - 1, p - 1] = float(np.sum(ws * site))
    np.add.at(b, ti, yc)
    np.add.at(b, T + oi, yc)
    b[p - 1] = float(np.sum(site * yc))

    pen = np.full(p, lam)
    pen[p - 1] = 1e-6                       # home court effectively unpenalised
    A[np.diag_indices(p)] += pen
    b += pen * c
    try:
        sol = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(A, b, rcond=None)[0]

    o = sol[:T]
    dd = sol[T:2 * T]
    # identify: offence and defence both measured against the league mean
    o = o - o.mean()
    dd = dd - dd.mean()
    out = pd.DataFrame({"adj_off": o, "adj_def": dd, "adj_net": o - dd}, index=ids)
    out.index.name = "team_id"
    ctx = {"lg_off": mu, "lg_hca": float(sol[p - 1]), "lg_n": int(n),
           "lg_pace": float(np.average(lb["poss"].to_numpy(), weights=wt))}
    return out, ctx


def sos_iterate(lb: pd.DataFrame, d1: set[int], iters: int = 8) -> pd.DataFrame:
    """Cheap second opinion: additive opponent correction by fixed-point iteration.

    `adj_off_i = mean_j(off_ij - adj_def_j)`, `adj_def_i = mean_j(def_ij - adj_off_j)`,
    both as deviations from the league mean. No shrinkage and no prior, so it is
    noisy in November and informative by February - a usefully different error
    profile from the ridge.
    """
    if lb is None or len(lb) == 0:
        return pd.DataFrame(columns=["sos_off", "sos_def", "sos_net"], dtype="float64")
    team = pd.Series(np.where(lb["team_id"].isin(d1), lb["team_id"], NON_D1))
    opp = pd.Series(np.where(lb["opp_id"].isin(d1), lb["opp_id"], NON_D1))
    off = lb["off"].to_numpy(dtype="float64")
    dfn = lb["def_"].to_numpy(dtype="float64")
    mu = float(np.nanmean(off))
    ids = pd.Index(np.unique(np.concatenate([team.to_numpy(), opp.to_numpy()])),
                   name="team_id")
    ao = pd.Series(0.0, index=ids)
    ad = pd.Series(0.0, index=ids)
    for _ in range(iters):
        adj_o = pd.Series(off - mu - ad.reindex(opp).to_numpy(), index=team.to_numpy())
        adj_d = pd.Series(dfn - mu - ao.reindex(opp).to_numpy(), index=team.to_numpy())
        ao = adj_o.groupby(level=0).mean().reindex(ids).fillna(0.0)
        ad = adj_d.groupby(level=0).mean().reindex(ids).fillna(0.0)
        ao = ao - ao.mean()
        ad = ad - ad.mean()
    return pd.DataFrame({"sos_off": ao, "sos_def": ad, "sos_net": ao - ad})


# ---------------------------------------------------------------- rolling form

_ROLL = ("off", "def_", "poss", "margin", "win", "efg", "tov_r", "orb_r", "ftr",
         "efg_d", "tov_r_d", "orb_r_d", "ftr_d", "fg3_rate", "fg3_pct", "ft_pct",
         "ast_r", "stl_r")


def form_table(lb: pd.DataFrame) -> pd.DataFrame:
    """Season-to-date and trailing-window form, one row per team id in `lb`."""
    empty = pd.DataFrame(dtype="float64")
    if lb is None or len(lb) == 0:
        return empty
    d = lb.sort_values(["team_id", "date", "game_id"], kind="mergesort")
    g = d.groupby("team_id", sort=True)

    out = g[list(_ROLL)].mean()
    out.columns = [f"{c}_std" for c in out.columns]
    out = out.rename(columns={"off_std": "off_raw", "def__std": "def_raw",
                              "poss_std": "pace", "margin_std": "margin_pg",
                              "win_std": "win_pct"})
    out["n_games"] = g.size()
    out["net_raw"] = out["off_raw"] - out["def_raw"]
    out["off_sd"] = g["off"].std()
    out["def_sd"] = g["def_"].std()
    out["margin_sd"] = g["margin"].std()

    for n in (5, 10):
        tail = d.groupby("team_id", sort=True).tail(n)
        t = tail.groupby("team_id", sort=True)[["off", "def_", "margin", "win", "poss"]].mean()
        out[f"off_l{n}"] = t["off"]
        out[f"def_l{n}"] = t["def_"]
        out[f"net_l{n}"] = t["off"] - t["def_"]
        out[f"margin_l{n}"] = t["margin"]
        out[f"win_l{n}"] = t["win"]
        out[f"pace_l{n}"] = t["poss"]

    # home / away split: trailing margin at home minus trailing margin on the road
    hm = d[d["site"] > 0].groupby("team_id")["margin"].mean()
    am = d[d["site"] < 0].groupby("team_id")["margin"].mean()
    out["split_home_margin"] = hm.reindex(out.index)
    out["split_away_margin"] = am.reindex(out.index)
    out["split_gap"] = out["split_home_margin"] - out["split_away_margin"]
    out["home_share_l5"] = (d.groupby("team_id").tail(5)
                             .assign(_h=lambda x: (x["site"] > 0).astype(float))
                             .groupby("team_id")["_h"].mean().reindex(out.index))

    # signed current streak, vectorised
    rn = d.groupby("team_id").cumcount()
    last = d.groupby("team_id")["win"].transform("last")
    mism = rn.where(~d["win"].eq(last))
    last_mism = mism.groupby(d["team_id"]).transform("max")
    nmax = rn.groupby(d["team_id"]).transform("max")
    streak_len = (nmax - last_mism.fillna(-1)).astype("float64")
    sgn = np.where(last > 0, 1.0, -1.0)
    sk = pd.Series(streak_len.to_numpy() * sgn, index=d["team_id"].to_numpy())
    out["streak"] = sk.groupby(level=0).last().reindex(out.index)
    out["last_date"] = g["date"].max()
    return out


# ---------------------------------------------------------------- schedule spots

def schedule_spots(target: pd.DataFrame, past: pd.DataFrame) -> pd.DataFrame:
    """Games played in the 5 / 10 days before each target game, per side.

    `past` must carry `date, home_id, away_id` for every game the model is allowed
    to know about: history strictly before the window plus the *other games of the
    window itself*, which the harness hands over in the pregame frame and which are
    genuinely known at tip-off. Only dates and team ids are read - never scores.
    """
    out = pd.DataFrame(index=target.index)
    if past is None or len(past) == 0:
        for s in ("home", "away"):
            out[f"{s}_g5"] = 0.0
            out[f"{s}_g10"] = 0.0
        return out
    long = pd.concat([
        pd.DataFrame({"team_id": past["home_id"].to_numpy(), "date": past["date"].to_numpy()}),
        pd.DataFrame({"team_id": past["away_id"].to_numpy(), "date": past["date"].to_numpy()}),
    ], ignore_index=True)
    long = long.sort_values(["team_id", "date"], kind="mergesort")
    grp = {int(k): v["date"].to_numpy() for k, v in long.groupby("team_id")}
    tdate = target["date"].to_numpy()
    for side, col in (("home", "home_id"), ("away", "away_id")):
        g5 = np.zeros(len(target))
        g10 = np.zeros(len(target))
        tids = target[col].to_numpy()
        for k in range(len(target)):
            arr = grp.get(int(tids[k]))
            if arr is None:
                continue
            hi = np.searchsorted(arr, tdate[k], side="left")
            g5[k] = hi - np.searchsorted(arr, tdate[k] - np.timedelta64(5, "D"), side="left")
            g10[k] = hi - np.searchsorted(arr, tdate[k] - np.timedelta64(10, "D"), side="left")
        out[f"{side}_g5"] = g5
        out[f"{side}_g10"] = g10
    return out
