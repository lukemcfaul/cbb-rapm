"""Men's recruiting, transfer portal and NBA draft history.

ACCESS (solved 2026-12-11)
-------------------------
**247sports.com is hard-blocked.** Every path (rankings, portal, robots.txt)
answers HTTP 200 with a 3 KB Fastly "Client Challenge" shell that solves a
JavaScript proof-of-work before the real document is served. Unlike the
Akamai interstitial that `hoops.scrape.ncaa` defeats, there is no cheap
arithmetic answer to replay — the challenge bundle is a compiled WASM blob.
Swapping in the macOS `curl` transport does not help: the challenge is
served to a perfect Chrome header set too, so this is not a TLS-fingerprint
block.

**On3, however, serves plain `requests` fine** — and it is the better
source for player depth. It 403s `curl` but answers a `requests` session
with a Chrome UA, which is the opposite of the stats.ncaa.org situation, so
test both transports before concluding a host is blocked. See `harvest_on3`.

**The Wayback Machine is the way in, and is arguably the better source
anyway.** 247Sports' per-class ranking pages are server-rendered and
immutable once a class signs, so an archived capture *is* the final
ranking. `WaybackClient` below queries the CDX index for a URL, then
replays the newest HTTP-200 capture through the `id_` ("identity", no
Wayback banner or URL rewriting) modifier and walks backwards through
older captures until one parses.

Two Wayback quirks the client handles:
- `id_` returns the *original* response bytes, so a capture stored
  gzip-encoded comes back gzipped — it is inflated here.
- the replay URL must use the capture's own `original` spelling; 247Sports
  changed its path casing over the years (``/Season/2024-Basketball/
  CompositeTeamRankings/`` vs the modern lowercase), and asking for the
  wrong case yields a 0-byte redirect.

SITE MAP (all via Wayback)
--------------------------
- ``/season/<class>-basketball/compositeteamrankings/`` — team composite,
  50 teams per page. Only page 1 is archived (``?Page=2`` was never
  crawled); ``?Conference=<slug>`` variants *are* archived and would give
  full coverage at ~30 extra fetches per class if that is ever wanted.
- ``/season/<class>-basketball/compositerecruitrankings/`` — player
  composite, 50 players per page, same page-1-only caveat.
- ``/season/<class>-basketball/transferportaltop/`` — the *ranked* portal
  view, ~250 players in one document. This is the portal workhorse.
- ``/season/<class>-basketball/transferportal/`` — the "Latest" portal
  view, only the ~25 most recent entries as of the capture date. Used as a
  fallback for years with no ranked capture; several captures are unioned
  and de-duplicated on player id.

ON3 (live, no Wayback)
----------------------
``https://on3.com/db/rankings/industry-player/basketball/<class>/?page=<n>``
is a Next.js app that ships the entire ranking as JSON in
``__NEXT_DATA__`` — 7 pages of 50, ~300 players per class, versus the 50 we
can recover from 247 via Wayback. Each player's ``ratings`` array carries
one entry per service with **that service's own player URL**, which yields a
free ESPN-id / 247-id / Rivals-id crosswalk. This is the recommended source
for player-level work.

``https://on3.com/db/rankings/industry-team/basketball/<class>/`` is the
team equivalent and is even better value: **191 teams in a single fetch**
(its own pagination reports ``limit: 200, pageCount: 1``) against 50 per
archived 247 page, live, and covering 2010 — the one class 247 has retired.
It also gives the school name three ways (``Duke Blue Devils`` / ``Duke`` /
``DUKE``), which is the crosswalk material the 247 and draft files lack.

NBA draft comes from Wikipedia's ``<year>_NBA_draft`` pages, which serve
fine over plain `requests` and carry one wikitable with Rnd/Pick/Player/
Pos/Nationality/Team/School columns for both rounds.

USAGE
-----
    cd src && python3 -m hoops.scrape.recruiting probe
    cd src && python3 -m hoops.scrape.recruiting teams   --classes 2010-2027
    cd src && python3 -m hoops.scrape.recruiting players --classes 2010-2027
    cd src && python3 -m hoops.scrape.recruiting portal  --classes 2019-2027
    cd src && python3 -m hoops.scrape.recruiting on3     --classes 2010-2027
    cd src && python3 -m hoops.scrape.recruiting on3-teams --classes 2010-2027
    cd src && python3 -m hoops.scrape.recruiting draft   --years 2010-2026
    cd src && python3 -m hoops.scrape.recruiting all

Every fetch (CDX query included) is disk-cached under data/raw/wayback/,
data/raw/on3/ and data/raw/wikipedia/, so a re-run costs no network traffic;
pass --refresh to force. Outputs land in data/mbb/raw/recruiting/.
"""
from __future__ import annotations

import argparse
import gzip
import html as _html
import json
import re
import subprocess
import time
from pathlib import Path

import pandas as pd

from .base import BROWSER_UA, ROOT, Client

OUT = ROOT / "data" / "mbb" / "raw" / "recruiting"
S247 = "247sports.com"
WB = "http://web.archive.org"
CDX = "http://web.archive.org/cdx/search/cdx"

# Chrome's header set, as in hoops.scrape.ncaa.
_UA_HEADERS = [
    "-H", f"User-Agent: {BROWSER_UA}",
    "-H", "Accept-Language: en-US,en;q=0.9",
    "-H", 'sec-ch-ua: "Google Chrome";v="131", "Chromium";v="131", "Not_A Brand";v="24"',
    "-H", "sec-ch-ua-mobile: ?0",
    "-H", 'sec-ch-ua-platform: "macOS"',
    "-H", ("Accept: text/html,application/xhtml+xml,application/xml;q=0.9,"
           "image/avif,image/webp,*/*;q=0.8"),
]


class NoCapture(RuntimeError):
    """No Wayback capture of this URL parsed into rows."""


# ------------------------------------------------------------- HTML helpers
# bs4/lxml are not installed, so parsing is stdlib regex over the markup.
# This stripper is quote-aware: Wikipedia embeds whole JSON blobs (with '>'
# characters) inside data-mw attributes, which a naive <[^>]+> would shred.
_TAG = re.compile(r"""<[a-zA-Z/!][^>"']*(?:(?:"[^"]*"|'[^']*')[^>"']*)*>""")
_SUP = re.compile(r"(?is)<sup\b.*?</sup>")
_COMMENT = re.compile(r"(?s)<!--.*?-->")


def _text(fragment: str) -> str:
    """Tag-stripped, whitespace-collapsed, entity-decoded text."""
    clean = _COMMENT.sub("", _SUP.sub(" ", fragment))
    return re.sub(r"\s+", " ", _html.unescape(_TAG.sub(" ", clean))).strip()


def _div(fragment: str, cls: str) -> str | None:
    """Text of the first ``<div class="...cls...">`` in a fragment.

    `cls` must be a whole class token, not a substring: a loose match would
    make ``team`` hit ``team-image-block`` (an images-only div) and silently
    drop the row.

    Depth-aware: walks forward counting nested <div> opens/closes so that a
    container div (e.g. ``rating``, which wraps star spans and a rank block)
    returns its whole subtree rather than stopping at the first </div>.
    """
    m = re.search(rf'<div[^>]*\bclass="(?:[^"]*\s)?{re.escape(cls)}(?:\s[^"]*)?"[^>]*>',
                  fragment)
    if not m:
        return None
    depth, pos = 1, m.end()
    for tok in re.finditer(r"(?i)<div\b|</div>", fragment[m.end():]):
        depth += 1 if tok.group(0).lower().startswith("<div") else -1
        if depth == 0:
            pos = m.end() + tok.start()
            break
    else:
        pos = len(fragment)
    return _text(fragment[m.end():pos])


def _num(s: str | None) -> float | None:
    if not s:
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
    return float(m.group(0)) if m else None


def _int(s: str | None) -> int | None:
    v = _num(s)
    return int(v) if v is not None else None


def _items(body: str, marker: str) -> list[str]:
    """Split a list body into per-row fragments on a `<li class="marker">`."""
    parts = re.split(rf'<li class="{re.escape(marker)}[^"]*"[^>]*>', body)
    return parts[1:]


def _college_from_href(frag: str) -> str | None:
    """Team name from a ``/college/<slug>/`` link's sibling img alt, else slug."""
    alt = re.search(r'<img[^>]*\balt="([^"]+)"[^>]*class="logo', frag) \
        or re.search(r'<img[^>]*class="logo[^"]*"[^>]*\balt="([^"]+)"', frag) \
        or re.search(r'<img[^>]*\balt="([^"]+)"', frag)
    if alt:
        return _html.unescape(alt.group(1)).strip()
    slug = re.search(r"/college/([a-z0-9-]+)/", frag)
    return slug.group(1).replace("-", " ").title() if slug else None


# ------------------------------------------------------------- the client

class WaybackClient(Client):
    """`Client` with a curl transport plus a Wayback CDX/replay front end.

    Inherits the disk cache, the per-host throttle and `_manifest.jsonl`;
    only the network call is replaced, because `requests` cannot reach
    247Sports directly (see the module docstring) and Wayback replays of
    those pages come back gzip-encoded under the `id_` modifier.
    """

    def __init__(self, source: str = "wayback", min_interval: float = 1.5,
                 timeout: float = 90.0):
        super().__init__(source, min_interval=min_interval, timeout=timeout,
                         browser=True)

    # -- raw curl -------------------------------------------------------
    def _curl(self, url: str) -> tuple[bytes, str]:
        cmd = (["curl", "-s", "-L", "--compressed",
                "--max-time", str(int(self.timeout)),
                "-w", "\n@@CODE=%{http_code}"] + _UA_HEADERS + [url])
        out = subprocess.run(cmd, capture_output=True).stdout
        if b"\n@@CODE=" not in out:
            return out, "000"
        body, _, code = out.rpartition(b"\n@@CODE=")
        return body, code.decode().strip()

    def fetch(self, url: str, *, cache_key: str, ext: str = "html",
              refresh: bool = False, tries: int = 3) -> str:
        """Cached GET through curl; gzip bodies are inflated.

        Wayback fails transiently in two ways that both look fatal on one
        attempt: CDX queries over a busy index time out (curl exits with no
        status, logged as `000`), and replays rate-limit with `429`. Both
        recover on a retry after a backoff, so the whole harvest no longer
        loses a class year to one slow index query.
        """
        path = self._cache_path(url, None, cache_key, ext)
        if path.exists() and not refresh:
            return path.read_text(errors="replace")
        host = re.sub(r"^https?://([^/]+).*", r"\1", url)
        text, code = "", "000"
        for attempt in range(tries):
            if attempt:
                time.sleep(5 * attempt)  # 5s, 10s — 429s need real cool-off
            self._throttle(host, None)
            self.requests_made += 1
            body, code = self._curl(url)
            if body[:2] == b"\x1f\x8b":
                try:
                    body = gzip.decompress(body)
                except OSError:
                    pass
            text = body.decode("utf-8", "replace")
            self._log(path.stem, url, code)
            if code == "200" and len(text) >= 500:
                break
            if code not in ("000", "429", "503", "502", "504"):
                break  # a real 404/redirect: more attempts will not help
        if code != "200" or len(text) < 500:
            raise NoCapture(f"{url} -> HTTP {code} ({len(text)} bytes)")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_text(text)
        tmp.replace(path)
        return text

    # -- CDX ------------------------------------------------------------
    def captures(self, url: str, *, cache_key: str, refresh: bool = False,
                 limit: int = 200) -> list[dict]:
        """Every HTTP-200 capture of `url`, oldest first, one per digest."""
        q = (f"{CDX}?url={url}&output=json&filter=statuscode:200"
             f"&collapse=digest&limit={limit}")
        try:
            raw = self.fetch(q, cache_key=cache_key, ext="json", refresh=refresh)
        except NoCapture:
            return []
        try:
            rows = json.loads(raw)
        except json.JSONDecodeError:
            return []
        if not rows:
            return []
        return [dict(zip(rows[0], r)) for r in rows[1:]]

    def archived(self, url: str, *, key: str, parse, refresh: bool = False,
                 tries: int = 4, newest_first: bool = True) -> pd.DataFrame:
        """Replay captures of `url` until `parse` yields a non-empty frame.

        Rankings are immutable once a class signs, so the newest capture is
        the final ranking; older captures are the fallback when a late
        capture turns out to be a redirect or a soft-404.
        """
        caps = self.captures(url, cache_key=f"cdx_{key}", refresh=refresh)
        if not caps:
            raise NoCapture(f"no captures of {url}")
        order = list(reversed(caps)) if newest_first else caps
        last_err = None
        for cap in order[:tries]:
            ts, original = cap["timestamp"], cap["original"]
            try:
                body = self.fetch(f"{WB}/web/{ts}id_/{original}",
                                  cache_key=f"{key}_{ts}", refresh=refresh)
            except NoCapture as exc:
                last_err = exc
                continue
            df = parse(body)
            if not df.empty:
                df["source_url"] = original
                df["capture_ts"] = ts
                return df
            last_err = NoCapture(f"{ts} parsed to 0 rows")
        raise NoCapture(f"{url}: {last_err}")


# --------------------------------------------------------- team rankings

def parse_team_rankings(body: str, class_year: int | None = None) -> pd.DataFrame:
    """247Sports composite TEAM rankings -> one row per team.

    Columns: class_year, rank, rank_other, team, commits, avg_rating,
    five_stars, four_stars, three_stars, points.

    Only the modern (2018+) markup is parsed, on purpose. Captures older
    than that use a `ul.metrics-list` layout whose numbers are on 247's
    retired ~100-120 rating scale and do not agree with the composite — see
    the 2010 note in docs/reports/recruiting.md.
    """
    recs = []
    for frag in _items(body, "rankings-page__list-item"):
        frag = frag.split("</li>")[0] if "</li>" in frag[:40] else frag
        # teams without a 247 team page render the name as plain text in
        # <div class="team"> instead of an anchor, so fall back to that
        name = re.search(r'class="rankings-page__name-link"[^>]*>([^<]+)', frag)
        team = _html.unescape(name.group(1)).strip() if name else _div(frag, "team")
        if not team:
            continue
        rank_col = _div(frag, "rank-column") or ""
        stars = re.search(r'<ul class="star-commits-list">(.*?)</ul>', frag, re.S)
        star_vals: list[int | None] = [None, None, None]
        if stars:
            # one <li> per tier, in 5/4/3 order; the count is the trailing <div>
            tiers = re.findall(r"(?is)<li>(.*?)</li>", stars.group(1))
            for i, tier in enumerate(tiers[:3]):
                counts = re.findall(r"(?is)<div[^>]*>\s*(\d+)\s*</div>", tier)
                star_vals[i] = int(counts[0]) if counts else None
        recs.append({
            "class_year": class_year,
            "rank": _int(rank_col.split(" ")[0] if rank_col else None),
            "rank_other": _int(rank_col.split(" ")[1]) if len(rank_col.split(" ")) > 1
            else None,
            "team": team,
            "commits": _int(_div(frag, "total")),
            "avg_rating": _num(_div(frag, "avg")),
            "five_stars": star_vals[0],
            "four_stars": star_vals[1],
            "three_stars": star_vals[2],
            "points": _num(_div(frag, "points")),
        })
    return pd.DataFrame(recs)


# ------------------------------------------------------- player rankings

def parse_player_rankings(body: str, class_year: int | None = None) -> pd.DataFrame:
    """247Sports composite PLAYER rankings -> one row per recruit.

    Columns: class_year, rank, rank_other, player, player_id, position,
    height, weight, rating, stars, hometown (the raw "School (City, ST)"
    meta string), school, city, state, committed_to, pos_rank, state_rank.
    """
    recs = []
    for frag in _items(body, "rankings-page__list-item"):
        link = re.search(r'class="rankings-page__name-link"[^>]*href="([^"]*)"[^>]*>'
                         r'([^<]+)', frag)
        if not link:
            continue
        # older captures use "/Player/Ben-Simmons-23590" (CamelCase slug, no
        # trailing slash); modern ones "/player/cooper-flagg-46129443/"
        pid = re.search(r"(?i)/player/[a-z0-9.'-]*?-(\d+)/?", link.group(1))
        meta = re.search(r'<span class="meta">(.*?)</span>', frag, re.S)
        meta_txt = _text(meta.group(1)) if meta else ""
        # "Montverde Academy (Montverde, FL)"
        loc = re.search(r"^(.*?)\s*\(([^,()]+),\s*([A-Z]{2})\)\s*$", meta_txt)
        metrics = (_div(frag, "metrics") or "").split("/")
        rank_col = (_div(frag, "rank-column") or "").split(" ")
        rating_blk = _div(frag, "rating") or ""
        score = re.search(r'<span class="score">\s*([\d.]+)', frag)
        status = re.search(r'<div class="status">(.*?)(?:</div>\s*</div>|$)', frag, re.S)
        recs.append({
            "class_year": class_year,
            "rank": _int(rank_col[0] if rank_col else None),
            "rank_other": _int(rank_col[1]) if len(rank_col) > 1 else None,
            "player": _html.unescape(link.group(2)).strip(),
            "player_id": pid.group(1) if pid else None,
            "position": _div(frag, "position"),
            "height": metrics[0].strip() if metrics else None,
            "weight": _int(metrics[1]) if len(metrics) > 1 else None,
            "rating": _num(score.group(1)) if score else _num(rating_blk),
            "stars": len(re.findall(r"icon-starsolid yellow", frag)),
            "hometown": meta_txt or None,
            "school": loc.group(1).strip() if loc else (meta_txt or None),
            "city": loc.group(2).strip() if loc else None,
            "state": loc.group(3) if loc else None,
            "committed_to": _college_from_href(status.group(1)) if status else None,
            "pos_rank": _int(re.search(r'class="posrank"[^>]*>(\d+)', frag).group(1))
            if re.search(r'class="posrank"[^>]*>(\d+)', frag) else None,
            "state_rank": _int(re.search(r'class="sttrank"[^>]*>(\d+)', frag).group(1))
            if re.search(r'class="sttrank"[^>]*>(\d+)', frag) else None,
        })
    return pd.DataFrame(recs)


# -------------------------------------------------------- transfer portal

def parse_portal(body: str, class_year: int | None = None) -> pd.DataFrame:
    """247Sports transfer portal (ranked or latest view) -> one row per player.

    Columns: class_year, rank, player, player_id, position, height, weight,
    rating, stars, status, status_date, from_school, to_school, update_date.

    `from_school` is the ``logo source`` crest (the team being left) and
    `to_school` the ``li.destination`` crest (the commitment, or the leading
    Crystal Ball prediction when the player is still uncommitted).
    """
    recs = []
    # the "Latest" view groups rows under an "MM/DD/YY Updates" header
    groups = re.split(r'<section class="transfer-group">', body)
    for group in groups[1:]:
        day = re.search(r"<h2>(\d{2}/\d{2}/\d{2}) Updates</h2>", group)
        update_date = day.group(1) if day else None
        for frag in _items(group, "transfer-player"):
            link = re.search(r'<h3><a href="([^"]*)"[^>]*>([^<]+)</a>', frag)
            if not link:
                continue
            pid = re.search(r"(?i)/player/[a-z0-9.'-]*?-(\d+)/", link.group(1))
            bio = (_div(frag, "bio") or "").split("/")
            # the star block holds only <svg> children, so the first </div>
            # really is its close; gold stars are fill="#FBD032", empty "#DDD"
            stars_blk = re.search(r'<div class="starContainer[^"]*">(.*?)</div>',
                                  frag, re.S)
            star_src = stars_blk.group(1) if stars_blk else frag[:6000]
            pred = re.search(r'<div class="transfer-prediction[^"]*">(.*?)</div>\s*</li>',
                             frag, re.S) or re.search(
                r'<div class="transfer-prediction[^"]*">(.*)$', frag, re.S)
            pred_html = pred.group(1) if pred else ""
            dest = re.search(r'<li class="destination">(.*?)</li>', pred_html, re.S)
            src_logo = re.search(r'<img[^>]*\balt="([^"]+)"[^>]*class="logo source',
                                 pred_html)
            rank = re.search(r'<div class="playerRank"><span>(\d+)</span>', frag)
            recs.append({
                "class_year": class_year,
                "rank": _int(rank.group(1)) if rank else None,
                "player": _html.unescape(link.group(2)).strip(),
                "player_id": pid.group(1) if pid else None,
                "position": _div(frag, "position"),
                "height": bio[0].strip() if bio else None,
                "weight": _int(bio[1]) if len(bio) > 1 else None,
                "rating": _num(_div(frag, "rating")),
                "stars": star_src.count('fill="#FBD032"'),
                "status": _div(frag, "status"),
                "status_date": _div(frag, "statusDate") or None,
                "from_school": _html.unescape(src_logo.group(1)).strip()
                if src_logo else None,
                "to_school": _college_from_href(dest.group(1)) if dest else None,
                "update_date": update_date,
            })
    df = pd.DataFrame(recs)
    if not df.empty:
        df = df.drop_duplicates(subset=["player_id", "player"], keep="first")
    return df.reset_index(drop=True)


# ------------------------------------------------------------------- On3

ON3 = "https://on3.com/db/rankings/industry-player/basketball"


def on3_url(class_year: int, page: int = 1) -> str:
    return f"{ON3}/{class_year}/" + (f"?page={page}" if page > 1 else "")


def _on3_json(body: str) -> dict:
    """The Next.js `__NEXT_DATA__` payload embedded in an On3 page."""
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', body, re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return {}


def parse_on3_players(body: str, class_year: int | None = None) -> pd.DataFrame:
    """On3 industry player rankings -> one row per recruit, plus cross-site ids.

    On3 is a Next.js app that ships the whole ranking as JSON in
    `__NEXT_DATA__`, so there is no HTML parsing here at all — and the JSON
    carries far more than the rendered table: 306 players per class across 7
    pages, and for each player a `ratings` array with one entry per service
    (`Industry`, `Consensus`, `On3`, `247`, `Espn`, `Rivals`) whose `link`
    field holds **that service's own player URL**. That yields a ready-made
    247-id / ESPN-id / Rivals-id crosswalk per player, which is the single
    most useful thing in this module for joining recruiting to rosters.
    """
    data = _on3_json(body)
    players = (data.get("props", {}).get("pageProps", {})
               .get("playerData", {}).get("list", []))
    recs = []
    for p in players:
        person = p.get("person") or {}
        rating = person.get("rating") or {}
        by_type = {r.get("type"): r for r in (p.get("ratings") or [])}
        industry = by_type.get("Industry", {})

        def _idfrom(svc: str, rx: str) -> str | None:
            link = (by_type.get(svc) or {}).get("link") or ""
            m = re.search(rx, link)
            return m.group(1) if m else None

        college = p.get("collegeTeam") or {}
        recs.append({
            "class_year": class_year or person.get("classYear"),
            # `consensusOverallRank` is the industry rank and matches the list
            # order in every class; `overallRank` is On3's own proprietary
            # rank and is null for every class before 2022, so it must not be
            # the primary `rank` column.
            "rank": p.get("consensusOverallRank"),
            "on3_rank": p.get("overallRank"),
            "player": person.get("name"),
            "on3_key": str(person["key"]) if person.get("key") is not None else None,
            "slug": person.get("slug"),
            "position": p.get("positionAbbreviation") or person.get("positionAbbreviation"),
            "height": person.get("formattedHeight"),
            "weight": person.get("weight"),
            "high_school": person.get("highSchoolName"),
            "hometown": person.get("homeTownName"),
            "state": p.get("stateAbbreviation"),
            "stars": industry.get("stars") or rating.get("consensusStars"),
            "rating": industry.get("rating") or rating.get("consensusRating"),
            "pos_rank": p.get("consensusPositionRank") or p.get("positionRank"),
            "state_rank": p.get("consensusStateRank") or p.get("stateRank"),
            "committed_to": college.get("name") if isinstance(college, dict) else None,
            "nil_value": p.get("nilValue"),
            # cross-site ids, straight out of each service's own player URL
            "id_247": _idfrom("247", r"/player/[^/]*?-(\d+)/?"),
            "espn_id": _idfrom("Espn", r"/id/(\d+)"),
            "rivals_id": _idfrom("Rivals", r"-(\d+)/?$"),
        })
    return pd.DataFrame(recs)


def parse_on3_teams(body: str, class_year: int | None = None) -> pd.DataFrame:
    """On3 industry TEAM rankings -> one row per team.

    Far better than the 247 team composite we can reach through Wayback:
    **191 teams arrive in a single fetch** (the payload's own pagination says
    `limit: 200, pageCount: 1`), against 50 per archived 247 page, and it is
    live so the in-progress class is current. It also ships the school name
    three ways — `Duke Blue Devils` / `Duke` / `DUKE` — which is exactly the
    crosswalk material the 247 and draft files lack.
    """
    data = _on3_json(body)
    teams = (data.get("props", {}).get("pageProps", {})
             .get("teamData", {}).get("list", []))
    recs = []
    for t in teams:
        org = t.get("organization") or {}
        recs.append({
            "class_year": class_year or t.get("year"),
            # same asymmetry as the player endpoint: the consensus/industry
            # rank tracks the list order and is populated for all 18 classes,
            # while On3's own `overallRank` is a different (and for old
            # classes nonsensical) number -- it put 2010 Kentucky at 43.
            "rank": t.get("overallConsensusRank"),
            "on3_rank": t.get("overallRank"),
            "team": org.get("name"),
            "team_full": org.get("fullName"),
            "team_abbr": org.get("abbreviation"),
            "on3_org_key": str(org["key"]) if org.get("key") is not None else None,
            "slug": org.get("urlSlug") or org.get("slug"),
            "commits": t.get("commits"),
            "five_stars": t.get("consensusFiveStars"),
            "four_stars": t.get("consensusFourStars"),
            "three_stars": t.get("consensusThreeStars"),
            "avg_rating": t.get("appliedAverageConsensusRating"),
            "total_rating": t.get("appliedTotalConsensusRating"),
            "points": t.get("dispayConsensusScore"),
            "conference_rank": t.get("conferenceConsensusRank")
            or t.get("conferenceRank"),
            "avg_nil_value": t.get("averageNilValue"),
        })
    return pd.DataFrame(recs)


def harvest_on3_teams(classes: list[int], refresh: bool = False,
                      max_pages: int = 5) -> dict:
    """On3 industry TEAM rankings per class — live, paginated 200 at a time.

    Most classes fit in one page but the deeper ones do not (2010 has 286
    teams, 2013 has 290), and a class that stops at exactly 200 is the
    tell-tale of an unread second page — so the page count is read from the
    payload rather than assumed.
    """
    client = Client("on3", browser=True)
    out: dict[int, int] = {}
    for year in classes:
        path = OUT / f"on3_team_rankings_{year}.parquet"
        if _skip(path, refresh):
            out[year] = len(pd.read_parquet(path))
            print(f"[recruiting] on3-teams {year}: {out[year]} rows (cached)")
            continue
        base = f"https://on3.com/db/rankings/industry-team/basketball/{year}/"
        frames, pages = [], max_pages
        for page in range(1, max_pages + 1):
            if page > pages:
                break
            url = base + (f"?page={page}" if page > 1 else "")
            try:
                body = client.get_text(url, cache_key=f"on3_team_{year}"
                                       + (f"_p{page}" if page > 1 else ""),
                                       refresh=refresh)
            except Exception as exc:  # noqa: BLE001 - report and continue
                print(f"[recruiting] on3-teams {year} p{page}: "
                      f"{type(exc).__name__} {exc}")
                break
            pag = (_on3_json(body).get("props", {}).get("pageProps", {})
                   .get("teamData", {}).get("pagination") or {})
            pages = min(max_pages, pag.get("pageCount") or 1)
            df = parse_on3_teams(body, year)
            if df.empty:
                break
            frames.append(df)
        if not frames:
            print(f"[recruiting] on3-teams {year}: no rows")
            out[year] = 0
            continue
        allt = pd.concat(frames, ignore_index=True) \
                 .drop_duplicates(subset=["on3_org_key"]).reset_index(drop=True)
        out[year] = _write(path, allt)
        print(f"[recruiting] on3-teams {year}: {out[year]} rows -> {path.name}")
    print("[recruiting] " + json.dumps({"on3_teams": out}))
    return out


def harvest_on3(classes: list[int], refresh: bool = False,
                max_pages: int = 15) -> dict:
    """On3 industry rankings per class — all pages, live (no Wayback needed).

    `max_pages` is only a safety stop; the real page count comes from the
    payload's own `pagination.pageCount`. Keep it comfortably above the
    largest class (2026 has 405 players over 9 pages) or classes get
    silently truncated at a suspiciously round multiple of 50.
    """
    client = Client("on3", browser=True)
    out: dict[int, int] = {}
    for year in classes:
        path = OUT / f"on3_player_rankings_{year}.parquet"
        if _skip(path, refresh):
            out[year] = len(pd.read_parquet(path))
            print(f"[recruiting] on3 {year}: {out[year]} rows (cached)")
            continue
        frames, pages = [], max_pages
        for page in range(1, max_pages + 1):
            if page > pages:
                break
            try:
                body = client.get_text(on3_url(year, page),
                                       cache_key=f"on3_{year}_p{page}",
                                       refresh=refresh)
            except Exception as exc:  # noqa: BLE001 - report and continue
                print(f"[recruiting] on3 {year} p{page}: {type(exc).__name__} {exc}")
                break
            pag = (_on3_json(body).get("props", {}).get("pageProps", {})
                   .get("playerData", {}).get("pagination") or {})
            pages = min(max_pages, pag.get("pageCount") or max_pages)
            df = parse_on3_players(body, year)
            if df.empty:
                break
            df["page"] = page
            frames.append(df)
        if not frames:
            print(f"[recruiting] on3 {year}: no rows")
            out[year] = 0
            continue
        allp = pd.concat(frames, ignore_index=True) \
                 .drop_duplicates(subset=["on3_key"]).reset_index(drop=True)
        out[year] = _write(path, allp)
        print(f"[recruiting] on3 {year}: {out[year]} rows -> {path.name}")
    print("[recruiting] " + json.dumps({"on3": out}))
    return out


# ------------------------------------------------------------- NBA draft

def parse_draft(body: str, year: int) -> pd.DataFrame:
    """A Wikipedia "<year> NBA draft" page -> one row per selection.

    Columns: year, round, pick, player, position, nationality, nba_team,
    school, school_class.
    """
    best: list[list[str]] = []
    for m in re.finditer(r"<table[^>]*wikitable[^>]*>", body):
        end = body.find("</table>", m.start())
        frag = body[m.start():end if end > 0 else len(body)]
        rows = [[_text(c) for c in
                 re.findall(r"(?is)<t[dh][^>]*>(.*?)</t[dh]>", tr)]
                for tr in re.findall(r"(?is)<tr[^>]*>(.*?)</tr>", frag)]
        rows = [r for r in rows if r]
        if len(rows) < 20:
            continue
        head = " ".join(rows[0]).lower()
        if "pick" in head and ("rnd" in head or "round" in head) and "player" in head:
            if len(rows) > len(best):
                best = rows
    if not best:
        return pd.DataFrame()
    recs = []
    for row in best[1:]:
        if len(row) < 6 or not row[1].strip().isdigit():
            continue
        # columns: Rnd | Pick | Player | Pos | Nationality | Team | School
        school_raw = row[6] if len(row) > 6 else ""
        # "Kentucky (Fr.)" -> class "Fr."; the trailing period is required so
        # that an international club's "(France)" is not read as a class year
        cls = re.search(r"\(\s*((?:R-|RS )?(?:Fr|So|Jr|Sr|Gr)\.)\s*\)", school_raw)
        school = re.sub(r"\s*\([^)]*\)\s*$", "", school_raw).strip()
        recs.append({
            "year": year,
            "round": _int(row[0]),
            "pick": _int(row[1]),
            "player": re.sub(r"[#~*^]+$", "", row[2]).strip(),
            "position": row[3],
            "nationality": row[4],
            "nba_team": re.sub(r"\s*\(from [^)]*\)", "", row[5]).strip(),
            "school": school or None,
            "school_class": cls.group(1).strip() if cls else None,
        })
    return pd.DataFrame(recs)


# ---------------------------------------------------------------- harvest

def _write(path: Path, df: pd.DataFrame) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return len(df)


def _skip(path: Path, refresh: bool) -> bool:
    return path.exists() and not refresh


def harvest_rankings(kind: str, classes: list[int], refresh: bool = False) -> dict:
    """Team or player composite rankings for each class year."""
    page = {"teams": "compositeteamrankings", "players": "compositerecruitrankings"}[kind]
    parser = {"teams": parse_team_rankings, "players": parse_player_rankings}[kind]
    stem = {"teams": "team_rankings", "players": "player_rankings"}[kind]
    client = WaybackClient()
    out: dict[int, int] = {}
    for year in classes:
        path = OUT / f"{stem}_{year}.parquet"
        if _skip(path, refresh):
            out[year] = len(pd.read_parquet(path))
            print(f"[recruiting] {kind} {year}: {out[year]} rows (cached)")
            continue
        url = f"{S247}/season/{year}-basketball/{page}/"
        try:
            df = client.archived(url, key=f"{stem}_{year}",
                                 parse=lambda b, y=year: parser(b, y),
                                 refresh=refresh)
        except NoCapture as exc:
            print(f"[recruiting] {kind} {year}: BLOCKED/MISSING ({exc})")
            out[year] = 0
            continue
        out[year] = _write(path, df)
        print(f"[recruiting] {kind} {year}: {out[year]} rows -> {path.name}")
    print("[recruiting] " + json.dumps({kind: out}))
    return out


def harvest_portal(classes: list[int], refresh: bool = False,
                   latest_snaps: int = 3) -> dict:
    """Portal entries per year: the ranked view, plus unioned Latest captures.

    The ranked view (``transferportaltop``) carries ~250 players in one
    document and is tried first. The Latest view only holds the ~25 most
    recent entries per capture, so several captures are unioned to widen
    coverage for years with no ranked capture.
    """
    client = WaybackClient()
    out: dict[int, int] = {}
    for year in classes:
        path = OUT / f"portal_{year}.parquet"
        if _skip(path, refresh):
            out[year] = len(pd.read_parquet(path))
            print(f"[recruiting] portal {year}: {out[year]} rows (cached)")
            continue
        frames = []
        try:
            frames.append(client.archived(
                f"{S247}/season/{year}-basketball/transferportaltop/",
                key=f"portal_top_{year}",
                parse=lambda b, y=year: parse_portal(b, y), refresh=refresh))
        except NoCapture as exc:
            print(f"[recruiting] portal {year}: no ranked capture ({exc})")
        # widen with the Latest view: several captures, unioned
        url = f"{S247}/season/{year}-basketball/transferportal/"
        caps = client.captures(url, cache_key=f"cdx_portal_{year}", refresh=refresh)
        for cap in list(reversed(caps))[:latest_snaps]:
            try:
                body = client.fetch(f"{WB}/web/{cap['timestamp']}id_/{cap['original']}",
                                    cache_key=f"portal_{year}_{cap['timestamp']}",
                                    refresh=refresh)
            except NoCapture:
                continue
            df = parse_portal(body, year)
            if not df.empty:
                df["source_url"] = cap["original"]
                df["capture_ts"] = cap["timestamp"]
                frames.append(df)
        if not frames:
            print(f"[recruiting] portal {year}: nothing captured")
            out[year] = 0
            continue
        allp = pd.concat(frames, ignore_index=True)
        # keep the ranked row when a player appears in both views
        allp = allp.sort_values("rank", na_position="last")
        allp = allp.drop_duplicates(subset=["player_id", "player"], keep="first")
        out[year] = _write(path, allp.reset_index(drop=True))
        print(f"[recruiting] portal {year}: {out[year]} rows -> {path.name}")
    print("[recruiting] " + json.dumps({"portal": out}))
    return out


def harvest_draft(years: list[int], refresh: bool = False) -> dict:
    """NBA draft selections from Wikipedia, all years into one parquet."""
    client = Client("wikipedia", browser=True)
    path = OUT / "nba_draft.parquet"
    have = pd.read_parquet(path) if path.exists() and not refresh else pd.DataFrame()
    frames = [have] if not have.empty else []
    done = set(have["year"]) if not have.empty else set()
    out: dict[int, int] = {int(y): int((have["year"] == y).sum()) for y in done}
    for year in years:
        if year in done:
            print(f"[recruiting] draft {year}: {out[year]} picks (cached)")
            continue
        url = f"https://en.wikipedia.org/wiki/{year}_NBA_draft"
        try:
            body = client.get_text(url, cache_key=f"nba_draft_{year}",
                                   refresh=refresh)
        except Exception as exc:  # noqa: BLE001 - report and continue
            print(f"[recruiting] draft {year}: fetch failed ({exc})")
            out[year] = 0
            continue
        df = parse_draft(body, year)
        if df.empty:
            print(f"[recruiting] draft {year}: no draft table parsed")
            out[year] = 0
            continue
        frames.append(df)
        out[year] = len(df)
        print(f"[recruiting] draft {year}: {len(df)} picks")
    if frames:
        all_df = pd.concat(frames, ignore_index=True)
        all_df = all_df.drop_duplicates(subset=["year", "round", "pick"]) \
                   .sort_values(["year", "pick"]).reset_index(drop=True)
        _write(path, all_df)
        print(f"[recruiting] wrote {path} ({len(all_df)} picks)")
    print("[recruiting] " + json.dumps({"draft": out}))
    return out


# ---------------------------------------------------------------------- CLI

def probe() -> None:
    """Report which hosts serve us directly and which need Wayback."""
    print("--- direct access ---")
    direct = Client("probe", browser=True)
    for url in (f"https://{S247}/season/2024-basketball/compositeteamrankings/",
                "https://on3.com/db/rankings/industry-player/basketball/2024/",
                "https://en.wikipedia.org/wiki/2024_NBA_draft"):
        try:
            body = direct.get_text(url, cache_key=f"probe_{abs(hash(url))%10**8}",
                                   refresh=True)
            blocked = "Client Challenge" in body[:3000]
            print(f"  {'BLOCKED (JS challenge)' if blocked else 'OK'} "
                  f"({len(body)} bytes)  {url}")
        except Exception as exc:  # noqa: BLE001
            print(f"  BLOCKED ({type(exc).__name__}: {str(exc)[:70]})  {url}")
    print("--- wayback ---")
    wb = WaybackClient()
    for page in ("compositeteamrankings", "compositerecruitrankings",
                 "transferportaltop"):
        url = f"{S247}/season/2024-basketball/{page}/"
        caps = wb.captures(url, cache_key=f"cdx_probe_{page}", refresh=True)
        print(f"  {len(caps):4d} captures  {page}"
              + (f"  (newest {caps[-1]['timestamp']})" if caps else ""))


def _years(spec: str) -> list[int]:
    if "-" in spec:
        lo, hi = spec.split("-")
        return list(range(int(lo), int(hi) + 1))
    return [int(y) for y in spec.split(",")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("probe", help="check access to each source")
    for name, default in (("teams", "2010-2027"), ("players", "2010-2027"),
                          ("portal", "2019-2027"), ("on3", "2010-2027"),
                          ("on3-teams", "2010-2027")):
        p = sub.add_parser(name, help=f"harvest {name}")
        p.add_argument("--classes", default=default)
        p.add_argument("--refresh", action="store_true")
    p = sub.add_parser("draft", help="harvest NBA draft history")
    p.add_argument("--years", default="2010-2026")
    p.add_argument("--refresh", action="store_true")
    p = sub.add_parser("all", help="teams + players + portal + on3 + draft")
    p.add_argument("--refresh", action="store_true")

    args = ap.parse_args()
    if args.cmd == "probe":
        probe()
    elif args.cmd in ("teams", "players"):
        harvest_rankings(args.cmd, _years(args.classes), args.refresh)
    elif args.cmd == "on3":
        harvest_on3(_years(args.classes), args.refresh)
    elif args.cmd == "on3-teams":
        harvest_on3_teams(_years(args.classes), args.refresh)
    elif args.cmd == "portal":
        harvest_portal(_years(args.classes), args.refresh)
    elif args.cmd == "draft":
        harvest_draft(_years(args.years), args.refresh)
    else:
        harvest_rankings("teams", _years("2010-2027"), args.refresh)
        harvest_rankings("players", _years("2010-2027"), args.refresh)
        harvest_portal(_years("2019-2027"), args.refresh)
        harvest_on3(_years("2010-2027"), args.refresh)
        harvest_on3_teams(_years("2010-2027"), args.refresh)
        harvest_draft(_years("2010-2026"), args.refresh)


if __name__ == "__main__":
    main()
