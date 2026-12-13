"""Free external men's team-rating archives, 2010-2027, for use as model priors.

Three sources, none of them paid, none of them kenpom.com itself:

1. **Massey composite** (`massey`) — Kenneth Massey's "College Basketball Ranking
   Composite", the weekly side-by-side of ~40-70 independent rating systems
   (Pomeroy, Sagarin, Torvik, Colley, KRACH, BPI, RPI, LRMC, ...). The live site
   is behind a Cloudflare managed JS challenge on every path, and Massey retired
   the fixed-width composite in July 2023 ("After a good 28 year (1996-2023) run,
   the format of this page has been changed"), so this module reads the weekly
   archive files `masseyratings.com/cb/arch/compare<season>-<week>.htm` out of the
   Internet Archive instead. Those are frozen, fully crawled (weeks 0-20 for every
   season 2003-2023), and cost no load on Massey's server.
   Coverage therefore stops at season 2023; see docs/reports/ratings.md.

2. **Torvik snapshots** (`torvik`) — `sportsdataverse/hoopR-mbb-data` commits
   barttorvik.com's own `<season>_team_results.csv` under `torvik/` because
   Torvik's CDN 403s datacenter IPs (the same wall `hoops.scrape.torvik` hits).
   Seasons 2014-2027, real ratings (adjoe/adjde/barthag/wab/adjt), with a
   `manifest.json` recording each file's fetch time and sha256 — so freshness is
   knowable rather than guessed.

3. **KenPom archive** (`kenpom`) — `sportsdataverse/hoopR-kp-data` is **not a
   public KenPom mirror**. It 404s because it is private, and sportsdataverse
   publishes none of its contents on purpose; their own
   `hoopR-mbb-data/python/mbb_data_build/kenpom.py` says so outright: "KenPom's
   per-team pages are a paid feed, captured into the private hoopR-kp-data
   checkout ... Only the ids and the join keys leave that repo; the KenPom stats
   never do." So there is nothing there to download, now or later.
   What this module uses instead:
   - `thadhutch/sports-quant`, which commits full season-end KenPom tables
     (AdjEM/AdjO/AdjD/AdjT/Luck/SOS + ranks) for 2017-2026 and pre-tournament
     tables for the 68-team fields of 2011-2016. A third-party scrape with no
     license, so every row carries `source_repo`/`source_commit`/`unofficial`;
     treat it as a convenience prior, not a citable feed.
   - `sportsdataverse/sdv-reference-data`'s `mbb_kenpom_teams.csv`, the KenPom
     name -> ESPN team id crosswalk (the "join keys" that *are* published), which
     is what makes the above joinable to our ESPN-keyed tables.
   - the Massey composite's `POM` column, an independent and precisely dated
     check: KenPom's *rank* for every team, every week, 2010-2023.

Season convention: season N == the (N-1)-N season, so 2027 == 2026-27.

    cd src && python3 -m hoops.scrape.ratings all
    cd src && python3 -m hoops.scrape.ratings massey --start 2010 --end 2023
    cd src && python3 -m hoops.scrape.ratings coverage

Everything is cached by `base.Client` under data/raw/{wayback,github}/ and every
writer is idempotent: re-running rebuilds identical parquet from the cache with
no network traffic. `--refresh` forces re-fetching.
"""
from __future__ import annotations

import argparse
import csv
import html as _html
import io
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .base import ROOT, Client

OUT = ROOT / "data" / "mbb" / "raw" / "ratings"

# ------------------------------------------------------------------ Massey
WAYBACK_CDX = "http://web.archive.org/cdx/search/cdx"
MASSEY_ARCH = "masseyratings.com/cb/arch/"
# Massey retired the fixed-width composite in July 2023; nothing after this.
MASSEY_LAST_SEASON = 2023

# ------------------------------------------------------------------ GitHub
GH_API = "https://api.github.com/repos"
GH_RAW = "https://raw.githubusercontent.com"

TORVIK_REPO = "sportsdataverse/hoopR-mbb-data"
TORVIK_DIR = "torvik"
TORVIK_FIRST_SEASON = 2014

XWALK_REPO = "sportsdataverse/sdv-reference-data"
XWALK_FILE = "curated/mbb_kenpom_teams.csv"

KENPOM_REPO = "thadhutch/sports-quant"
KENPOM_SEASON_FILE = "data/march-madness/kenpom/kenpom_data.csv"
KENPOM_TOURNEY_FILES = {  # season -> path (68-team field only)
    s: f"data/march-madness/kenpom/historical/kenpom_{s}_pretourney.csv"
    for s in range(2011, 2017)
}


# ----------------------------------------------------------------- helpers

def _clients() -> tuple[Client, Client]:
    """(wayback, github). Both hosts serve no robots.txt, so nothing is blocked."""
    return Client("wayback", min_interval=1.5), Client("github", min_interval=1.5)


def _retry(fn, *args, tries: int = 5, wait: float = 4.0, **kw):
    """Call `fn`, retrying transient failures with linear backoff.

    web.archive.org rate-limits the CDX index and the replay servers hard
    (503/429/read timeouts come in bursts), so a plain `get` fails maybe one
    request in ten even at a 1.5 s interval. Cached responses never reach here.
    """
    last: Exception | None = None
    for attempt in range(tries):
        try:
            return fn(*args, **kw)
        except Exception as e:  # noqa: BLE001
            code = getattr(getattr(e, "response", None), "status_code", None)
            if code is not None and code not in (429, 500, 502, 503, 504):
                raise
            last = e
            if attempt < tries - 1:
                time.sleep(wait * (attempt + 1))
    raise last  # type: ignore[misc]


def _snake(name: str) -> str:
    """'Proj. Con W' -> 'proj_con_w'; 'WAB Rk' -> 'wab_rk'."""
    s = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip().lower())
    return s.strip("_") or "col"


def _dedupe(cols: list[str]) -> list[str]:
    """Torvik's CSV header repeats 'rank'; keep the first, suffix the rest."""
    seen: dict[str, int] = {}
    out = []
    for c in cols:
        if c in seen:
            seen[c] += 1
            out.append(f"{c}_{seen[c]}")
        else:
            seen[c] = 0
            out.append(c)
    return out


def _write(df: pd.DataFrame, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    df.to_parquet(path, index=False)
    print(f"  wrote {path.relative_to(ROOT)}  {len(df):,} rows x {df.shape[1]} cols")
    return path


# ============================================================ Massey composite

def wayback_index(refresh: bool = False) -> dict[tuple[int, int], str]:
    """{(season, week): wayback_timestamp} for every archived Massey composite.

    One CDX query over the `cb/arch/` prefix, collapsed to one capture per URL.
    The arch files never change once written, so the earliest capture is fine.
    """
    wb, _ = _clients()
    raw = _retry(
        wb.get, WAYBACK_CDX,
        {"url": MASSEY_ARCH, "matchType": "prefix", "output": "json",
         "filter": "statuscode:200", "collapse": "urlkey", "limit": 5000},
        cache_key="massey_arch_cdx", ext="json", refresh=refresh,
    )
    rows = json.loads(raw)[1:]
    idx: dict[tuple[int, int], str] = {}
    for row in rows:
        ts, url = row[1], row[2]
        m = re.search(r"/cb/arch/compare(\d{4})-(\d+)\.htm$", url)
        if m:
            idx[(int(m.group(1)), int(m.group(2)))] = ts
    return idx


# The "through games of <weekday>, <date> (N Rankings)" caption. It sat in an
# <h4> until ~2021 and in a bare <b> after, so match the text, not the tag.
_HDR_DATE = re.compile(
    r"(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day,\s*"
    r"([A-Z][a-z]+\s+\d{1,2},\s*\d{4})")
_HDR_N = re.compile(r"\((\d+)\s*Rankings?\)", re.I)
_PRE = re.compile(r"<pre>(.*?)</pre>", re.S | re.I)
_ANCHOR = re.compile(r"<a\s[^>]*href=[\"']?([^\"'>\s]+)[\"']?[^>]*>(.*?)</a>", re.S | re.I)
_CODE = re.compile(r"^[A-Z0-9]{2,3}$")  # 7OT, ACU, SP, DC, D1A ...
_ID_LABELS = ("Rank", "Team", "Conf", "Record", "Conference")
# the identity label run, as it appears on the abbreviation line
_ID_RE = re.compile(r"\bRank,?\s+(?:Team|Conference)\b")
_STATS = {"mean": "massey_mean", "median": "massey_median",
          "st.dev": "massey_stdev", "stdev": "massey_stdev"}


def _spans(line: str) -> list[tuple[int, int, str]]:
    """Token (start, end, text) triples for a fixed-width header line."""
    return [(m.start(), m.end(), m.group()) for m in re.finditer(r"\S+", line)]


#: a numeric column's digits sit in the 3 characters ending one before the end
#: of its header token; the character at the token end is always blank padding.
_FIELD_W = 3
#: the Mean/Median/St.Dev values are floats and need six ('106.34', '-0.70')
_STAT_W = 6


def _header_groups(line: str):
    """Split a composite header line into value columns and identity blocks.

    The composite lays panels of five rating systems side by side and repeats a
    `Rank, Team, Conf, Record` (later just `Rank, Team`) identity block between
    panels so a wide row stays readable; `Mean Median St.Dev` closes the line.
    Returns ``(systems, stats, identity)``:

    - `systems`  [(code, field_start, field_stop)] — rank columns
    - `stats`    [(key,  field_start, field_stop)] — Massey's own mean/median/sd
    - `identity` [(field_start, field_stop)]       — rank + team + conf + record

    All spans are *field* spans, not token spans. Getting this wrong is subtle
    and silent: bound the identity block at the next token's start instead of
    its field's start and the hundreds digit of the neighbouring system's rank
    leaks onto the end of the team text, which breaks the record for exactly
    those teams whose neighbour is ranked 100+.
    """
    toks = _spans(line)
    kinds: list[tuple[str, str, int, int]] = []  # (kind, key, start, stop)
    for k, (start, end, text) in enumerate(toks):
        word = text.rstrip(",")
        stat = _STATS.get(text.lower().rstrip("."))
        if word in _ID_LABELS:
            kinds.append(("id", word, start, end))
        elif stat:
            kinds.append(("stat", stat, max(0, end - _STAT_W), end + 1))
        elif _CODE.match(text):
            kinds.append(("sys", text, max(0, end - _FIELD_W), end + 1))

    systems = [(key, a, b) for kind, key, a, b in kinds if kind == "sys"]
    stats = [(key, a, b) for kind, key, a, b in kinds if kind == "stat"]

    # an identity block is a run of labels; it owns every column between the
    # field that ends before it and the field that starts after it
    identity: list[tuple[int, int]] = []
    value_spans = [(a, b) for kind, _k, a, b in kinds if kind != "id"]
    i = 0
    while i < len(kinds):
        if kinds[i][0] != "id":
            i += 1
            continue
        j = i
        while j < len(kinds) and kinds[j][0] == "id":
            j += 1
        lo, hi = kinds[i][2], kinds[j - 1][3]
        left = max((b for a, b in value_spans if b <= lo), default=0)
        right = min((a for a, b in value_spans if a >= hi), default=10_000)
        identity.append((left, right))
        i = j
    return systems, stats, identity


_TAIL_STATS = re.compile(r"(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$")


def _row_anchors(line: str, rank: int, identity: list[tuple[int, int]],
                 tail_delta: int, tail_at: int) -> list[tuple[int, int]]:
    """Measured character drift for one data row, as [(position, delta)].

    Massey pads the repeated team alias to a fixed width, but an alias too long
    for its slot ("N Kentucky" where "N Colo" fits) overflows and shoves
    everything to its right — cumulatively, once per repeat. Only a handful of
    teams per decade do it, and the damage is silent: ranks land one column
    over. Every repeated identity block restates the team's consensus rank,
    which is an exact anchor to re-measure the drift against; `tail_delta`
    anchors whatever sits past the last of them. A column takes the delta of
    the first anchor at or beyond it, and `delta == 0` on a well-behaved row.
    """
    anchors: list[tuple[int, int]] = []
    for a, b in identity[1:]:
        for d in (0, *(s * k for k in range(1, 13) for s in (1, -1))):
            m = re.match(r"^\s*(\d+)\s", line[a + d:b + d])
            if m and int(m.group(1)) == rank:
                anchors.append((a, d))
                break
    anchors.append((tail_at, tail_delta))
    return anchors


def _shift(anchors: list[tuple[int, int]], start: int, stop: int) -> slice:
    """`slice(start, stop)` moved by the drift of the first anchor beyond it."""
    for pos, delta in anchors:
        if pos >= start:
            return slice(start + delta, stop + delta)
    if anchors:  # past the last anchor: carry its drift forward
        delta = anchors[-1][1]
        return slice(start + delta, stop + delta)
    return slice(start, stop)


def _system_names(name_lines: list[str], systems: list[tuple[str, int, int]]
                  ) -> dict[str, str]:
    """Map 3-letter code -> full system name using the header's name grid.

    The names sit in a 5-row grid whose columns start at the same character
    offsets as the groups of five codes on the abbreviation line, so a code's
    name is the grid cell at (its index within its panel, its panel's column).
    """
    # column start offsets present in the name grid
    cols: dict[int, list[str]] = {}
    for line in name_lines:
        for start, end, _ in [(m.start(), m.end(), m.group())
                              for m in re.finditer(r"\S+(?: \S+)*", line)]:
            cols.setdefault(start, []).append(line[start:end])
    starts = sorted(cols)
    out: dict[str, str] = {}
    # group codes into runs of consecutive panels (gap > 4 chars starts a panel)
    panels: list[list[tuple[str, int, int]]] = []
    for code, s, e in systems:
        if panels and s - panels[-1][-1][2] <= 2:
            panels[-1].append((code, s, e))
        else:
            panels.append([(code, s, e)])
    for panel in panels:
        col_start = min(
            starts, key=lambda c: abs(c - panel[0][1]), default=None)
        if col_start is None or abs(col_start - panel[0][1]) > 6:
            continue
        names = cols[col_start]
        for k, (code, _s, _e) in enumerate(panel):
            if k < len(names):
                out[code] = names[k].strip()
    return out


def parse_composite(html: str) -> dict:
    """Parse one Massey composite page into {as_of, n_systems, systems, teams}.

    `teams` is a DataFrame: team, conf, record, consensus_rank, then one int
    column per system code. `systems` is a DataFrame: code, name, url.
    """
    m = _PRE.search(html)
    if not m:
        raise ValueError("no <pre> block — not a fixed-width composite page")
    pre = m.group(1)

    # link targets, keyed by the visible system name, before tags are stripped
    urls = {_html.unescape(re.sub(r"<[^>]+>", "", label)).strip(): href
            for href, label in _ANCHOR.findall(pre)}

    text = _html.unescape(re.sub(r"<[^>]+>", "", pre))
    lines = text.split("\n")

    # The abbreviation line is the first line that is *both* a run of system
    # codes and an identity label. A plain substring test is not enough: the
    # name grid above it carries "TeamRankings Pred", which contains both
    # "Team" and "Rank".
    hdr_i = header = None
    systems: list[tuple[str, int, int]] = []
    stats: list[tuple[str, int, int]] = []
    identity: list[tuple[int, int]] = []
    for i, line in enumerate(lines):
        if not _ID_RE.search(line):
            continue
        s, st, ident = _header_groups(line)
        if len(s) >= 5 and ident:
            hdr_i, header, systems, stats, identity = i, line, s, st, ident
            break
    if hdr_i is None or header is None:
        raise ValueError("no system/identity header line")
    names = _system_names([l for l in lines[:hdr_i] if l.strip()], systems)
    id_slice = slice(*identity[0])

    # Collect the per-team rows first; the trailing Mean/Median/St.Dev are read
    # off the end of each line rather than from header offsets, because the
    # right-edge convention moves by a character between eras. The modal end
    # position over all rows is this page's baseline; a row that ends elsewhere
    # is a drifted row (see _row_anchors).
    body: list[str] = []
    for line in lines[hdr_i + 1:]:
        if not line.strip():
            continue
        if _ID_RE.search(line):
            if "Conference" in line:
                break  # the per-conference table follows the per-team one
            continue  # the header repeats every 12 rows
        body.append(line)
    tails = {line: _TAIL_STATS.search(line) for line in body}
    ends = Counter(m.end(1) for m in tails.values() if m)
    baseline = ends.most_common(1)[0][0] if ends else 0
    tail_at = stats[0][1] if stats else 10_000

    rows = []
    for line in body:
        ident = line[id_slice].strip()
        im = re.match(r"^(\d+)\s+(.*?)\s*$", ident)
        if not im:
            continue
        rank = int(im.group(1))
        rest = im.group(2)
        # 'Kansas           B12    27-4' -> name / conf / record. Anchor on the
        # record and read right-to-left: a 16-char team name ("Northern
        # Arizona") fills its column, leaving only one space before the conf.
        rm = re.match(r"^(.+?)\s+(\S+)\s+(\d+-\d+)$", rest)
        if rm:
            team, conf, record = rm.group(1).strip(), rm.group(2), rm.group(3)
        else:
            rm = re.match(r"^(.*?)\s{2,}(\S+)$", rest)
            team, conf, record = (
                (rm.group(1).strip(), rm.group(2), None) if rm
                else (rest.strip(), None, None))
        row: dict = {"team": team, "conf": conf, "record": record,
                     "consensus_rank": rank}
        tm = tails[line]
        anchors = _row_anchors(line, rank, identity,
                               tm.end(1) - baseline if tm else 0, tail_at)
        for code, a, b in systems:
            val = line[_shift(anchors, a, b)].strip()
            # ranks start at 1, so a 0 is a truncated read, never a datum
            row[code] = int(val) if val.isdigit() and val != "0" else None
        for key, group in zip([k for k, _a, _b in stats], (1, 2, 3)):
            row[key] = float(tm.group(group)) if tm else None
        rows.append(row)

    # look only above the table — the caption is the one prose date on the page
    caption = html[:_PRE.search(html).start()]
    dm, nm = _HDR_DATE.search(caption), _HDR_N.search(caption)
    as_of = n_sys = None
    if dm:
        try:
            as_of = datetime.strptime(
                re.sub(r"\s+", " ", dm.group(1)), "%B %d, %Y").date()
        except ValueError:
            as_of = None
    if nm:
        n_sys = int(nm.group(1))

    sys_df = pd.DataFrame(
        [{"code": c, "name": names.get(c), "url": urls.get(names.get(c, ""))}
         for c, _s, _e in systems])
    return {"as_of": as_of, "n_systems": n_sys or len(systems),
            "systems": sys_df, "teams": pd.DataFrame(rows)}


def massey_composite(start: int = 2010, end: int = MASSEY_LAST_SEASON,
                     refresh: bool = False) -> dict[int, pd.DataFrame]:
    """Weekly Massey composites for `start`..`end`, written per season.

    Writes massey_composite_<season>.parquet (wide: one row per team-week, one
    column per system code), plus the cross-season massey_consensus.parquet and
    massey_systems.parquet.
    """
    end = min(end, MASSEY_LAST_SEASON)
    wb, _ = _clients()
    idx = wayback_index(refresh=refresh)
    per_season: dict[int, pd.DataFrame] = {}
    consensus, systems = [], []

    for season in range(start, end + 1):
        weeks = sorted(w for s, w in idx if s == season)
        if not weeks:
            print(f"massey {season}: no archived weeks")
            continue
        frames = []
        for week in weeks:
            ts = idx[(season, week)]
            url = (f"https://web.archive.org/web/{ts}id_/"
                   f"http://masseyratings.com/cb/arch/compare{season}-{week}.htm")
            try:
                page = _retry(wb.get_text, url,
                              cache_key=f"massey_{season}_{week}",
                              refresh=refresh)
                parsed = parse_composite(page)
            except Exception as e:  # noqa: BLE001 — one bad week must not stop a season
                print(f"  [skip] {season} wk{week}: {type(e).__name__} {e}")
                continue
            t = parsed["teams"]
            if t.empty:
                print(f"  [skip] {season} wk{week}: no rows")
                continue
            t.insert(0, "week", week)
            t.insert(0, "as_of", parsed["as_of"])
            t.insert(0, "season", season)
            t["n_systems"] = parsed["n_systems"]
            # nullable ints keep the schema stable across weeks whose member
            # set differs (a listed system can also rank nobody)
            for col in t.columns:
                if col.isupper() or col[0].isdigit():
                    t[col] = t[col].astype("Int64")
            frames.append(t)
            s = parsed["systems"].copy()
            s["season"], s["week"] = season, week
            systems.append(s)
        if not frames:
            continue
        df = pd.concat(frames, ignore_index=True)
        ident = ["season", "as_of", "week", "team", "conf", "record",
                 "consensus_rank", "massey_mean", "massey_median",
                 "massey_stdev", "n_ranked", "n_systems"]
        # week 0 is the preseason composite and carries no date, so the column
        # has to be a real nullable datetime rather than object
        df["as_of"] = pd.to_datetime(df["as_of"], errors="coerce")
        codes = sorted(c for c in df.columns if c not in ident)
        ranks = df[codes].apply(pd.to_numeric, errors="coerce")
        # how many member systems actually ranked this team (polls stop at 25)
        df["n_ranked"] = ranks.notna().sum(axis=1).astype("int16")
        df = df.reindex(columns=ident + codes)
        _write(df, f"massey_composite_{season}.parquet")
        per_season[season] = df
        consensus.append(df[ident])

    if consensus:
        _write(pd.concat(consensus, ignore_index=True), "massey_consensus.parquet")
    if systems:
        sys_all = pd.concat(systems, ignore_index=True)
        # The name grid resolves only where a panel's columns line up with it,
        # which is roughly 40% of week-rows; a code's name and link are stable,
        # so fill every week from wherever that code did resolve.
        for col in ("name", "url"):
            known = (sys_all.dropna(subset=[col]).drop_duplicates("code")
                     .set_index("code")[col])
            sys_all[col] = sys_all[col].fillna(sys_all["code"].map(known))
        sys_all = sys_all[["season", "week", "code", "name", "url"]]
        _write(sys_all, "massey_systems.parquet")
    return per_season


# ================================================================== Torvik

def _gh_commit(repo: str, client: Client, refresh: bool = False) -> str:
    """Current HEAD sha of `repo`, recorded on every row for provenance."""
    try:
        d = client.get_json(f"{GH_API}/{repo}/commits?per_page=1",
                            cache_key=f"{repo.replace('/', '_')}_head",
                            refresh=refresh)
        return d[0]["sha"][:12]
    except Exception:  # noqa: BLE001
        return "unknown"


def _read_torvik_csv(body: bytes) -> pd.DataFrame:
    """Read one `<season>_team_results.csv`, repairing Torvik's header bug.

    In the 2014-2021 files the last two column names are emitted as one quoted
    field, `"Fun Rk, adjt"`, so the header has 44 names for 45 data columns.
    Left alone, pandas quietly promotes the first data column to the index and
    every column from `Conf Win%` rightward is shifted by one — `rank` then
    holds team names. Splitting any header name that contains a comma restores
    the real 45-name schema for every season.
    """
    text = body.decode("utf-8-sig", "replace")
    head = next(csv.reader(io.StringIO(text)))
    names = _dedupe([_snake(part) for field in head for part in field.split(",")])
    return pd.read_csv(io.StringIO(text), header=0, names=names)


def torvik_snapshots(start: int = TORVIK_FIRST_SEASON, end: int = 2027,
                     refresh: bool = False) -> pd.DataFrame:
    """Bart Torvik team ratings from the hoopR-mbb-data snapshot directory.

    Writes torvik_team_results_<season>.parquet per season plus the combined
    torvik_team_results.parquet. Each row carries `source_fetched_at` from the
    repo's manifest.json — the snapshot's real asof, not today's date.
    """
    _, gh = _clients()
    branch = "main"
    manifest = json.loads(gh.get(
        f"{GH_RAW}/{TORVIK_REPO}/{branch}/{TORVIK_DIR}/manifest.json",
        cache_key="torvik_manifest", ext="json", refresh=refresh))
    commit = _gh_commit(TORVIK_REPO, gh, refresh=refresh)

    frames = []
    for season in range(max(start, TORVIK_FIRST_SEASON), end + 1):
        fname = f"{season}_team_results.csv"
        meta = manifest.get(fname)
        if meta is None:
            print(f"torvik {season}: not in snapshot manifest")
            continue
        body = gh.get(f"{GH_RAW}/{TORVIK_REPO}/{branch}/{TORVIK_DIR}/{fname}",
                      cache_key=f"torvik_{season}", ext="csv", refresh=refresh)
        df = _read_torvik_csv(body)
        df.insert(0, "season", season)
        df["source_fetched_at"] = meta.get("fetched_at_utc")
        df["source_sha256"] = meta.get("sha256", "")[:12]
        df["source_repo"] = TORVIK_REPO
        df["source_commit"] = commit
        _write(df, f"torvik_team_results_{season}.parquet")
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    allf = pd.concat(frames, ignore_index=True)
    _write(allf, "torvik_team_results.parquet")
    return allf


# ================================================================== KenPom

# The 2011 pre-tournament file and the 2012-2016 ones use different headers for
# the same quantities; this folds both onto one schema.
_KP_TOURNEY_RENAME = {
    "rk_adjem": "kenpom_rank", "rank": "kenpom_rank",       # consensus rank
    "pure_text": "team", "name_seed": "team_seed",          # 2011 team labels
    "conference": "conf", "w_l": "record",
    "adjem1": "sos_adjem", "r_adjem1": "rk_sos_adjem",      # 2011 SOS
    "adjem2": "ncsos_adjem", "r_adjem2": "rk_ncsos_adjem",  # 2011 non-con SOS
    "oppo": "sos_adjo", "r_oppo": "rk_sos_adjo",
    "oppd": "sos_adjd", "r_oppd": "rk_sos_adjd",
    "r_adjo": "rk_adjo", "r_adjd": "rk_adjd", "r_adjt": "rk_adjt",
    "r_luck": "rk_luck",
}


def kenpom_team_crosswalk(refresh: bool = False) -> pd.DataFrame:
    """KenPom team name -> ESPN team id, from sdv-reference-data.

    The one piece of KenPom plumbing sportsdataverse does publish. It is what
    makes `kenpom_ratings.parquet` joinable to our ESPN-keyed tables, and the
    `first_year`/`last_year` columns say when each mapping is valid.
    """
    _, gh = _clients()
    body = gh.get(f"{GH_RAW}/{XWALK_REPO}/main/{XWALK_FILE}",
                  cache_key="kenpom_team_crosswalk", ext="csv", refresh=refresh)
    df = pd.read_csv(io.BytesIO(body))
    df.columns = [_snake(c) for c in df.columns]
    df["source_repo"] = XWALK_REPO
    _write(df, "kenpom_team_crosswalk.parquet")
    return df


def kenpom_archive(refresh: bool = False) -> dict[str, pd.DataFrame]:
    """Season-end KenPom tables from the thadhutch/sports-quant mirror.

    Writes kenpom_ratings.parquet (full D1 tables, 2017-2026) and
    kenpom_tournament_teams.parquet (pre-tournament tables for the 2011-2016
    68-team fields). Unofficial third-party scrape — see module docstring.
    """
    _, gh = _clients()
    branch = "master"
    commit = _gh_commit(KENPOM_REPO, gh, refresh=refresh)
    out: dict[str, pd.DataFrame] = {}

    body = gh.get(f"{GH_RAW}/{KENPOM_REPO}/{branch}/{KENPOM_SEASON_FILE}",
                  cache_key="kenpom_seasons", ext="csv", refresh=refresh)
    df = pd.read_csv(io.BytesIO(body))
    df.columns = _dedupe([_snake(c) for c in df.columns])
    df = df.rename(columns={"year": "season", "w_l": "record",
                            "conference": "conf", "rank": "kenpom_rank"})
    df.insert(0, "season", df.pop("season"))
    df["source_repo"] = KENPOM_REPO
    df["source_commit"] = commit
    df["unofficial"] = True
    df = df.sort_values(["season", "kenpom_rank"], ignore_index=True)
    _write(df, "kenpom_ratings.parquet")
    out["ratings"] = df

    frames = []
    for season, path in KENPOM_TOURNEY_FILES.items():
        try:
            body = gh.get(f"{GH_RAW}/{KENPOM_REPO}/{branch}/{path}",
                          cache_key=f"kenpom_tourney_{season}", ext="csv",
                          refresh=refresh)
            t = pd.read_csv(io.BytesIO(body))
        except Exception as e:  # noqa: BLE001
            print(f"  [skip] kenpom tourney {season}: {e}")
            continue
        t.columns = _dedupe([_snake(c) for c in t.columns])
        t = t.rename(columns=_KP_TOURNEY_RENAME)
        if "seed" not in t and "team_seed" in t:
            # 2011's only seed carrier is the label "Ohio St. 1"
            t["seed"] = (t["team_seed"].astype(str)
                         .str.extract(r"(\d+)$")[0].astype("Int64"))
        if "adjem" in t and pd.to_numeric(t["adjem"], errors="coerce").max() < 1.5:
            # The 2011 file's "AdjEM" column is really KenPom's Pyth (a win
            # percentage, 0-1) — that era's site led with Pyth, not AdjEM.
            t["pyth"] = t.pop("adjem")
        t.insert(0, "season", season)
        frames.append(t)
    if frames:
        tf = pd.concat(frames, ignore_index=True)
        lead = [c for c in ("season", "team", "seed", "conf", "record",
                            "kenpom_rank", "adjem", "adjo", "adjd", "adjt",
                            "luck", "sos_adjem") if c in tf.columns]
        tf = tf[lead + [c for c in tf.columns if c not in lead]]
        tf["source_repo"] = KENPOM_REPO
        tf["source_commit"] = commit
        tf["unofficial"] = True
        _write(tf, "kenpom_tournament_teams.parquet")
        out["tournament_teams"] = tf

    out["crosswalk"] = kenpom_team_crosswalk(refresh=refresh)
    return out


# ================================================================ coverage

def coverage() -> pd.DataFrame:
    """What is on disk, per source per season — the table the report quotes."""
    rows = []
    for path in sorted(OUT.glob("*.parquet")):
        df = pd.read_parquet(path)
        seasons = sorted(df["season"].dropna().unique()) if "season" in df else []
        rows.append({
            "file": path.name,
            "rows": len(df),
            "cols": df.shape[1],
            "seasons": f"{int(seasons[0])}-{int(seasons[-1])}" if seasons else "",
            "n_seasons": len(seasons),
            "mb": round(path.stat().st_size / 1e6, 2),
        })
    cov = pd.DataFrame(rows)
    if not cov.empty:
        print(cov.to_string(index=False))
    else:
        print(f"nothing in {OUT}")
    return cov


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", type=int, default=2010)
    ap.add_argument("--end", type=int, default=2027)
    ap.add_argument("--refresh", action="store_true",
                    help="re-fetch instead of reading data/raw caches")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("massey", help="Massey composite weeklies (2010-2023)")
    sub.add_parser("torvik", help="Torvik team_results snapshots (2014-2027)")
    sub.add_parser("kenpom", help="KenPom season tables (unofficial mirror)")
    sub.add_parser("all", help="all three sources")
    sub.add_parser("coverage", help="summarize data/mbb/raw/ratings/")
    sub.add_parser("index", help="print archived Massey weeks per season")
    a = ap.parse_args()

    if a.cmd in ("massey", "all"):
        print("== massey composite")
        massey_composite(a.start, a.end, refresh=a.refresh)
    if a.cmd in ("torvik", "all"):
        print("== torvik snapshots")
        torvik_snapshots(a.start, a.end, refresh=a.refresh)
    if a.cmd in ("kenpom", "all"):
        print("== kenpom archive")
        kenpom_archive(refresh=a.refresh)
    if a.cmd == "index":
        idx = wayback_index(refresh=a.refresh)
        for season in sorted({s for s, _w in idx}):
            weeks = sorted(w for s, w in idx if s == season)
            print(f"{season}: {len(weeks):2d} weeks {weeks}")
    if a.cmd in ("coverage", "all"):
        print("== coverage")
        coverage()
    print(f"\ndone {datetime.now(timezone.utc).isoformat(timespec='seconds')}")


if __name__ == "__main__":
    main()
