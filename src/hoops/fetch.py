"""Stage 1 (pure Python): pull ESPN extracts from the sportsdataverse data releases.

wehoop (WBB) and hoopR (MBB) publish their nightly ESPN scrapes as parquet files on
GitHub releases; this module downloads them directly so the pipeline needs no R.

    python -m hoops.fetch --league wbb --season 2027 [--refresh]

Writes data/<league>/raw/{pbp,player_box,team_box,schedule,teams}_<season>.parquet.
Season convention: 2027 == the 2026-27 season.

`teams_<season>.parquet` (the D1 reference set) is derived from the schedule: a team
is D1 when its conference ever plays a conference game (non-D1 opponents never do),
plus any team that was D1 the season before and is still on the schedule.
"""
from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
GENDER = {"wbb": "womens", "mbb": "mens"}
FILES = {
    "pbp": ("pbp", "play_by_play_{y}"),
    "player_box": ("player_boxscores", "player_box_{y}"),
    "team_box": ("team_boxscores", "team_box_{y}"),
    "schedule": ("schedules", "{league}_schedule_{y}"),
}
# nice-to-have extracts: shot locations and roster bios (height, class year). The
# pipeline runs without them; the features that need them are skipped.
OPTIONAL = {
    "shots": ("shots", "shots_{y}"),
    "rosters": ("rosters", "rosters_{y}"),
}


def raw_dir(league: str) -> Path:
    return ROOT / "data" / league / "raw"


def url_for(league: str, kind: str, season: int) -> str:
    tag, name = {**FILES, **OPTIONAL}[kind]
    name = name.format(y=season, league=league)
    return f"{BASE}/espn_{GENDER[league]}_college_basketball_{tag}/{name}.parquet"


def download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(".part")
    req = urllib.request.Request(url, headers={"User-Agent": "cbb-rapm/1.0"})
    with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:  # noqa: S310
        shutil.copyfileobj(r, f)
    tmp.replace(dest)


def _team_frame(sched: pd.DataFrame) -> pd.DataFrame:
    sides = []
    for side in ("home", "away"):
        cols = {f"{side}_id": "team_id", f"{side}_display_name": "display_name",
                f"{side}_short_display_name": "short_name", f"{side}_abbreviation": "abbreviation",
                f"{side}_location": "location", f"{side}_name": "mascot",
                f"{side}_logo": "logo", f"{side}_color": "color",
                f"{side}_alternate_color": "alt_color",
                f"{side}_conference_id": "conference_id"}
        df = sched[[c for c in cols if c in sched.columns]].rename(columns=cols)
        df["date"] = sched["date"]
        sides.append(df)
    t = pd.concat(sides, ignore_index=True)
    t["team_id"] = pd.to_numeric(t["team_id"], errors="coerce")
    return t.dropna(subset=["team_id"]).astype({"team_id": int})


def build_teams(league: str, season: int) -> pd.DataFrame:
    sched = pd.read_parquet(raw_dir(league) / f"schedule_{season}.parquet")
    conf_games = sched[sched["conference_competition"].fillna(False).astype(bool)]
    d1_confs = set(conf_games["home_conference_id"].dropna()) | set(
        conf_games["away_conference_id"].dropna())
    # conference names come from the conference-game group labels
    names = {}
    for cid, grp in conf_games.groupby("home_conference_id"):
        if "groups_short_name" in grp and grp["groups_short_name"].notna().any():
            names[cid] = grp["groups_short_name"].mode().iloc[0]
        elif "groups_name" in grp and grp["groups_name"].notna().any():
            names[cid] = grp["groups_name"].mode().iloc[0]

    t = _team_frame(sched).sort_values("date")
    conf_mode = t.dropna(subset=["conference_id"]).groupby("team_id")["conference_id"].agg(
        lambda s: s.mode().iloc[0])
    last = t.groupby("team_id").last().drop(columns=["conference_id", "date"])
    last["conference_id"] = conf_mode
    d1 = set(conf_mode[conf_mode.isin(d1_confs)].index)

    prev = raw_dir(league) / f"teams_{season - 1}.parquet"
    if prev.exists():
        d1 |= set(pd.read_parquet(prev)["team_id"].astype(int)) & set(last.index)

    out = last.loc[sorted(d1)].reset_index()
    out["conference"] = out["conference_id"].map(names).fillna("")
    out["season"] = season
    return out


def fetch(league: str, season: int, refresh: bool = False) -> None:
    d = raw_dir(league)
    d.mkdir(parents=True, exist_ok=True)
    for kind in FILES:
        dest = d / f"{kind}_{season}.parquet"
        # pbp/box/schedule change nightly during a season; refresh re-pulls them
        if dest.exists() and not refresh:
            print(f"[skip] {dest.relative_to(ROOT)} exists")
            continue
        url = url_for(league, kind, season)
        print(f"[get] {url}")
        download(url, dest)
    for kind in OPTIONAL:
        dest = d / f"{kind}_{season}.parquet"
        if dest.exists() and not refresh:
            continue
        try:
            download(url_for(league, kind, season), dest)
            print(f"[get] {kind}_{season}")
        except Exception as e:  # noqa: BLE001
            print(f"[warn] optional {kind}_{season} not downloaded: {e}")
    teams = build_teams(league, season)
    teams.to_parquet(d / f"teams_{season}.parquet")
    print(f"[ok] {len(teams)} D1 teams for {league} {season}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", choices=list(GENDER), required=True)
    ap.add_argument("--season", type=int, required=True, action="append")
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    for s in sorted(a.season):
        fetch(a.league, s, a.refresh)


if __name__ == "__main__":
    main()
