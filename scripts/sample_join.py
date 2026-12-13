#!/usr/bin/env python3
"""End-to-end integration proof: one tidy game frame from four independent sources.

For a window of dates it joins

    ESPN schedule  (the spine: game id, teams, final scores)
      + ESPN pbp               -> play count, ESPN's own stored spread
      + Torvik team_results    -> both teams' adjoe / adjde   (via crosswalk, source="torvik")
      + CBBD lines             -> closing spread + total      (via crosswalk, source="cbbd")
      + SBRO closing lines     -> closing spread + total      (via crosswalk, source="sbro", <= 2022)

into one row per game, and prints the join success rate per leg.

Everything joins through `data/mbb/raw/crosswalk/teams.parquet` (ESPN team id is
the spine). No network, read-only, deterministic.

Usage
-----
    cd /path/to/cbb-rapm
    python3 scripts/sample_join.py                              # default: 2025-01-20..26
    python3 scripts/sample_join.py --season 2025 --start 2025-01-20 --end 2025-01-26
    python3 scripts/sample_join.py --season 2019 --start 2019-02-01 --end 2019-02-02
    python3 scripts/sample_join.py --out /tmp/joined.parquet --all-games

Conventions this script encodes (each one is a trap documented in
docs/reports/qa-catalog.md):

* season N is the (N-1)-N season.
* `spread_home` is **home-relative, negative = home favored** everywhere in the
  output. SBRO `spread_close` and CBBD `spread` already use that sign; ESPN pbp's
  `home_team_spread` is the **opposite** sign and is negated on the way in.
* ESPN pbp's `home_team_spread` is a hard-coded 2.5 placeholder wherever
  `game_spread_available` is False (all of seasons 2024-2026), so it is only
  read where that flag is True.
* CBBD `startDate` is UTC, so a night game lands on the next calendar day; the
  CBBD join therefore allows +/- 1 day on the date.
* ESPN schedules include non-D1 opponents (~6% of rows). Those games have no
  Torvik rating and no line by construction, so the default run restricts to
  D1-vs-D1 using `teams_<season>.parquet`. Pass --all-games to keep them.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "data", "mbb", "raw")


# --------------------------------------------------------------------------- #
# crosswalk helpers
# --------------------------------------------------------------------------- #
def load_crosswalk() -> pd.DataFrame:
    p = os.path.join(RAW, "crosswalk", "teams.parquet")
    if not os.path.exists(p):
        sys.exit(f"missing {p}\n  rebuild with: cd src && python3 -m hoops.crosswalk build")
    return pd.read_parquet(p)


def name_to_espn(cw: pd.DataFrame, source: str) -> dict:
    """source_name -> espn_team_id, for name-keyed sources (torvik, sbro, massey)."""
    s = cw[(cw.source == source) & cw.espn_team_id.notna()]
    return dict(zip(s.source_name, s.espn_team_id.astype("int64")))


def id_to_espn(cw: pd.DataFrame, source: str) -> dict:
    """source_id -> espn_team_id, for id-keyed sources (cbbd, ncaa, kenpom)."""
    s = cw[(cw.source == source) & cw.espn_team_id.notna() & cw.source_id.notna()]
    s = s.drop_duplicates(subset=["source_id"])
    return dict(zip(s.source_id.astype(str), s.espn_team_id.astype("int64")))


def _ids(series: pd.Series, mapping: dict) -> pd.Series:
    return pd.to_numeric(series.map(mapping), errors="coerce").astype("Int64")


# --------------------------------------------------------------------------- #
# legs
# --------------------------------------------------------------------------- #
def espn_spine(season: int, start: str, end: str, d1_only: bool) -> pd.DataFrame:
    p = os.path.join(RAW, f"schedule_{season}.parquet")
    cols = ["id", "game_date", "season", "neutral_site", "conference_competition",
            "home_id", "home_display_name", "home_score",
            "away_id", "away_display_name", "away_score", "status_type_completed"]
    g = pd.read_parquet(p, columns=cols)
    g["date"] = pd.to_datetime(g.game_date).dt.normalize()
    g = g[g.date.between(pd.Timestamp(start), pd.Timestamp(end))].copy()
    g["game_id"] = g["id"].astype("int64")
    g["home_id"] = pd.to_numeric(g.home_id, errors="coerce").astype("Int64")
    g["away_id"] = pd.to_numeric(g.away_id, errors="coerce").astype("Int64")
    g["home_score"] = pd.to_numeric(g.home_score, errors="coerce")
    g["away_score"] = pd.to_numeric(g.away_score, errors="coerce")

    if d1_only:
        tp = os.path.join(RAW, f"teams_{season}.parquet")
        d1 = set(pd.read_parquet(tp, columns=["team_id"]).team_id.astype("int64"))
        g["d1_matchup"] = g.home_id.isin(d1) & g.away_id.isin(d1)
        g = g[g.d1_matchup]
    return g[["game_id", "date", "season", "neutral_site", "conference_competition",
              "home_id", "home_display_name", "home_score",
              "away_id", "away_display_name", "away_score"]].reset_index(drop=True)


def espn_pbp_leg(season: int, game_ids) -> pd.DataFrame:
    """play count + ESPN's own spread, read only where it is flagged available."""
    import pyarrow.parquet as pq

    p = os.path.join(RAW, f"pbp_{season}.parquet")
    want = ["game_id", "home_team_spread", "game_spread_available"]
    have = pq.ParquetFile(p).schema_arrow.names
    t = pq.read_table(p, columns=[c for c in want if c in have]).to_pandas()
    t = t[t.game_id.isin(game_ids)]
    n = t.groupby("game_id").size().rename("pbp_plays")
    sp = (t[t.get("game_spread_available", False) == True]  # noqa: E712
          .groupby("game_id")
          .home_team_spread.first())
    out = pd.concat([n, (-sp).rename("spread_home_espn")], axis=1).reset_index()
    out["game_id"] = out.game_id.astype("int64")
    return out


def torvik_leg(season: int, cw: pd.DataFrame) -> pd.DataFrame:
    p = os.path.join(RAW, "torvik", f"team_results_{season}.parquet")
    t = pd.read_parquet(p, columns=["team", "conf", "adjoe", "adjde", "barthag", "adjt", "wab"])
    t["espn_team_id"] = _ids(t.team, name_to_espn(cw, "torvik"))
    t = t.dropna(subset=["espn_team_id"]).drop_duplicates(subset=["espn_team_id"])
    return t.rename(columns={"team": "torvik_team"})


def cbbd_lines_leg(season: int, cw: pd.DataFrame) -> pd.DataFrame:
    p = os.path.join(RAW, "cbbd", f"lines_{season}.parquet")
    if not os.path.exists(p):
        return pd.DataFrame(columns=["date", "home_id", "away_id", "spread_home_cbbd"])
    c = pd.read_parquet(p)
    m = id_to_espn(cw, "cbbd")
    c["home_id"] = _ids(c.homeTeamId.astype("Int64").astype(str), m)
    c["away_id"] = _ids(c.awayTeamId.astype("Int64").astype(str), m)
    c["date"] = (pd.to_datetime(c.startDate, format="mixed", utc=True)
                 .dt.tz_convert(None).dt.normalize())
    c = c.dropna(subset=["home_id", "away_id", "spread"])
    g = (c.groupby(["date", "home_id", "away_id"])
          .agg(spread_home_cbbd=("spread", "median"),
               total_cbbd=("overUnder", "median"),
               cbbd_books=("provider", "nunique"),
               cbbd_providers=("provider", lambda s: ",".join(sorted(set(s)))))
          .reset_index())
    return g


def sbro_leg(season: int, cw: pd.DataFrame) -> pd.DataFrame:
    p = os.path.join(RAW, "lines", f"sbro_{season}.parquet")
    if not os.path.exists(p):
        return pd.DataFrame(columns=["date", "home_id", "away_id", "spread_home_sbro"])
    s = pd.read_parquet(p)
    m = name_to_espn(cw, "sbro")
    s["home_id"] = _ids(s.home_team, m)
    s["away_id"] = _ids(s.road_team, m)
    s["date"] = pd.to_datetime(s.date).dt.normalize()
    s = s.dropna(subset=["home_id", "away_id"])
    return (s[["date", "home_id", "away_id", "spread_close", "total_close"]]
            .rename(columns={"spread_close": "spread_home_sbro", "total_close": "total_sbro"})
            .drop_duplicates(subset=["date", "home_id", "away_id"]))


def join_tolerant(base: pd.DataFrame, right: pd.DataFrame, cols, days=1) -> pd.DataFrame:
    """Left-join `right` onto `base` on (date, home_id, away_id), allowing +/- `days`."""
    if right.empty:
        for c in cols:
            base[c] = np.nan
        return base
    acc = None
    for off in range(-days, days + 1):
        r = right.copy()
        r["date"] = r["date"] + pd.Timedelta(days=off)
        hit = base[["game_id", "date", "home_id", "away_id"]].merge(
            r, on=["date", "home_id", "away_id"], how="inner")[["game_id"] + cols]
        acc = hit if acc is None else pd.concat([acc, hit])
    acc = acc.drop_duplicates(subset=["game_id"], keep="first")
    return base.merge(acc, on="game_id", how="left")


# --------------------------------------------------------------------------- #
def build(season: int, start: str, end: str, d1_only: bool = True) -> pd.DataFrame:
    cw = load_crosswalk()
    g = espn_spine(season, start, end, d1_only)
    if g.empty:
        sys.exit(f"no ESPN schedule rows for season {season} in {start}..{end}")

    g = g.merge(espn_pbp_leg(season, set(g.game_id)), on="game_id", how="left")

    tv = torvik_leg(season, cw)
    for side in ("home", "away"):
        t = tv.rename(columns={c: f"{side}_torvik_{c}" for c in
                               ("torvik_team", "conf", "adjoe", "adjde", "barthag", "adjt", "wab")})
        g = g.merge(t, left_on=f"{side}_id", right_on="espn_team_id", how="left").drop(columns=["espn_team_id"])

    g = join_tolerant(g, cbbd_lines_leg(season, cw),
                      ["spread_home_cbbd", "total_cbbd", "cbbd_books", "cbbd_providers"], days=1)
    g = join_tolerant(g, sbro_leg(season, cw), ["spread_home_sbro", "total_sbro"], days=0)

    # one authoritative closing spread, best source first
    g["spread_home"] = g.spread_home_sbro.combine_first(g.spread_home_cbbd).combine_first(g.spread_home_espn)
    g["spread_source"] = np.select(
        [g.spread_home_sbro.notna(), g.spread_home_cbbd.notna(), g.spread_home_espn.notna()],
        ["sbro", "cbbd", "espn_pbp"], default=None)
    g["total"] = g.total_sbro.combine_first(g.total_cbbd)

    g["home_margin"] = g.home_score - g.away_score
    # crude expected margin from the two teams' adjusted efficiencies, at ~68 possessions.
    # NOTE team_results_<season> is the SEASON-FINAL rating, so for a mid-season game this is
    # hindsight, not a pregame projection. It is here only as a join sanity check.
    g["torvik_margin_proj"] = (((g.home_torvik_adjoe + g.away_torvik_adjde)
                                - (g.away_torvik_adjoe + g.home_torvik_adjde)) / 2) / 100 * 68.0
    return g


def report(g: pd.DataFrame) -> None:
    n = len(g)
    def pct(mask):
        return f"{int(mask.sum()):5d} / {n}  ({100 * mask.mean():5.1f}%)"

    print(f"\n=== sample integration join: {n} ESPN games, "
          f"{g.date.min().date()} .. {g.date.max().date()} (season {int(g.season.iloc[0])}) ===\n")
    print("leg                                        joined")
    print("-" * 62)
    print(f"ESPN schedule (spine)                      {pct(pd.Series(True, index=g.index))}")
    print(f"  final score present                      {pct(g.home_score.notna() & g.away_score.notna())}")
    print(f"ESPN pbp                                   {pct(g.pbp_plays.notna())}")
    print(f"Torvik ratings, home team                  {pct(g.home_torvik_adjoe.notna())}")
    print(f"Torvik ratings, away team                  {pct(g.away_torvik_adjoe.notna())}")
    print(f"Torvik ratings, BOTH teams                 {pct(g.home_torvik_adjoe.notna() & g.away_torvik_adjoe.notna())}")
    print(f"CBBD closing spread                        {pct(g.spread_home_cbbd.notna())}")
    print(f"SBRO closing spread                        {pct(g.spread_home_sbro.notna())}")
    print(f"ESPN pbp spread (available=True only)      {pct(g.spread_home_espn.notna())}")
    print(f"ANY closing spread                         {pct(g.spread_home.notna())}")
    print("-" * 62)
    full = (g.home_score.notna() & g.away_score.notna()
            & g.home_torvik_adjoe.notna() & g.away_torvik_adjoe.notna() & g.spread_home.notna())
    print(f"FULLY JOINED (scores + both ratings + line) {pct(full)}")

    ok = g[full]
    if len(ok) > 2:
        print(f"\nsanity: corr(home_margin, -spread_home) = "
              f"{np.corrcoef(ok.home_margin, -ok.spread_home)[0,1]:+.3f}   "
              f"mean(margin + spread) = {(ok.home_margin + ok.spread_home).mean():+.2f}")
        print(f"        corr(torvik_margin_proj, -spread_home) = "
              f"{np.corrcoef(ok.torvik_margin_proj, -ok.spread_home)[0,1]:+.3f}")
    if g.spread_source.notna().any():
        print("\nspread source mix:", dict(g.spread_source.value_counts()))

    show = ["date", "away_display_name", "home_display_name", "away_score", "home_score",
            "home_torvik_adjoe", "home_torvik_adjde", "away_torvik_adjoe", "away_torvik_adjde",
            "spread_home", "spread_source"]
    print("\nfirst 10 rows of the tidy frame:")
    with pd.option_context("display.width", 300, "display.max_columns", 40):
        print(g[show].head(10).to_string(index=False))

    miss = g[~full]
    if len(miss):
        print(f"\n{len(miss)} unjoined game(s) — reasons:")
        for _, r in miss.head(15).iterrows():
            why = []
            if pd.isna(r.home_score):
                why.append("no final score")
            if pd.isna(r.home_torvik_adjoe):
                why.append("no torvik (home)")
            if pd.isna(r.away_torvik_adjoe):
                why.append("no torvik (away)")
            if pd.isna(r.spread_home):
                why.append("no line")
            print(f"  {r.date.date()} {r.away_display_name} @ {r.home_display_name}: {', '.join(why)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", type=int, default=2025)
    ap.add_argument("--start", default="2025-01-20")
    ap.add_argument("--end", default="2025-01-26")
    ap.add_argument("--all-games", action="store_true",
                    help="keep games with a non-D1 opponent (they have no rating and no line)")
    ap.add_argument("--out", default=None, help="write the tidy frame to this parquet/csv path")
    a = ap.parse_args()

    os.chdir(ROOT)
    g = build(a.season, a.start, a.end, d1_only=not a.all_games)
    report(g)
    if a.out:
        if a.out.endswith(".csv"):
            g.to_csv(a.out, index=False)
        else:
            g.to_parquet(a.out)
        print(f"\n[write] {a.out}: {len(g)} rows x {g.shape[1]} cols")


if __name__ == "__main__":
    main()
