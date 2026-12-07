"""Box-score prior: a starting rating for players with no rating last season.

Freshmen, players new to D1, and players who didn't play last season would otherwise
start at 0 (exactly average). Instead, fit a regression on LAST season that maps a
player's per-40 box score line to his or her offensive and defensive RAPM, then apply
it to THIS season's box score lines. That's the same idea as the box-score
components of public models (BPM, EPM): stats aren't impact, but they predict it far
better than assuming everyone new is average.

Per-40 rates are shrunk toward the league average with PSEUDO_MIN minutes of average
production, so a newcomer with two games doesn't get an extreme prior.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

PSEUDO_MIN = 120.0     # minutes of league-average production added to every line
MIN_TRAIN_MIN = 150.0  # players need this many rated minutes to train the mapping
STATS = {
    "pts": "points",
    "fg2a": None,  # derived
    "fg3a": "three_point_field_goals_attempted",
    "fta": "free_throws_attempted",
    "orb": "offensive_rebounds",
    "drb": "defensive_rebounds",
    "ast": "assists",
    "stl": "steals",
    "blk": "blocks",
    "tov": "turnovers",
    "pf": "fouls",
}


def box_lines(pbox: pd.DataFrame, before: str | None = None) -> pd.DataFrame:
    """Per-40 rates (shrunk), starter share, and minutes per game, one row per player."""
    pb = pbox
    if before is not None:
        pb = pb[pb["game_date"].astype(str).str[:10] < before]
    pb = pb[~pb["did_not_play"].fillna(False) & (pb["minutes"].fillna(0) > 0)].copy()
    pb["fg2a"] = pb["field_goals_attempted"] - pb["three_point_field_goals_attempted"]
    cols = {k: (v or k) for k, v in STATS.items()}
    for c in cols.values():
        pb[c] = pd.to_numeric(pb[c], errors="coerce").fillna(0.0)
    pb["start"] = pb["starter"].fillna(False).astype(float)
    g = pb.groupby("athlete_id")
    tot = g[list(cols.values()) + ["minutes"]].sum()
    lg = tot[list(cols.values())].sum() / tot["minutes"].sum()  # league per-minute rates
    out = pd.DataFrame(index=tot.index)
    for k, c in cols.items():
        out[k] = 40.0 * (tot[c] + PSEUDO_MIN * lg[c]) / (tot["minutes"] + PSEUDO_MIN)
    out["start"] = g["start"].mean()
    out["mpg"] = g["minutes"].mean()
    out["box_min"] = tot["minutes"]
    return out


FEATURES = list(STATS) + ["start", "mpg"]


class BoxModel:
    def __init__(self, alpha: float = 10.0):
        self.alpha = alpha

    def fit(self, lines: pd.DataFrame, ratings: pd.DataFrame) -> "BoxModel":
        r = ratings.set_index("athlete_id")
        df = lines.join(r[["orapm", "drapm", "minutes"]], how="inner")
        df = df[df["minutes"] >= MIN_TRAIN_MIN]
        X = df[FEATURES].to_numpy(float)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        w = df["minutes"].to_numpy(float)
        self.models = {k: Ridge(alpha=self.alpha).fit(Z, df[k].to_numpy(float), sample_weight=w)
                       for k in ("orapm", "drapm")}
        self.n_train = len(df)
        self.r2 = {k: float(m.score(Z, df[k], sample_weight=w)) for k, m in self.models.items()}
        return self

    def predict(self, lines: pd.DataFrame) -> pd.DataFrame:
        Z = (lines[FEATURES].to_numpy(float) - self.mu) / self.sd
        return pd.DataFrame({k: m.predict(Z) for k, m in self.models.items()}, index=lines.index)


def newcomer_priors(prev_ratings: pd.DataFrame, prev_pbox: pd.DataFrame, cur_pbox: pd.DataFrame,
                    before: str | None = None) -> tuple[dict[int, tuple[float, float]], BoxModel]:
    """{athlete_id: (orapm, drapm)} box-score priors for players with no prior-season rating."""
    model = BoxModel().fit(box_lines(prev_pbox), prev_ratings)
    cur = box_lines(cur_pbox, before)
    have = set(prev_ratings["athlete_id"].astype(int))
    cur = cur[~cur.index.isin(have)]
    pred = model.predict(cur)
    return {int(a): (float(r.orapm), float(r.drapm)) for a, r in pred.iterrows()}, model
