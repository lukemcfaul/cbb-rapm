"""NCAA official stats (stats.ncaa.org) — resumable harvester for MBB/WBB.

ACCESS (solved 2026-12-11)
-------------------------
stats.ncaa.org sits behind Akamai Bot Manager. Three things block a naive
client, and all three are handled here:

1. **TLS/HTTP2 fingerprint.** `requests` (OpenSSL + HTTP/1.1) gets a hard
   Akamai 403 "Access Denied" on *every* path, including /robots.txt, no
   matter what headers it sends. macOS `curl` (SecureTransport + HTTP/2)
   with a full Chrome header set gets through. So the transport here is a
   `curl` subprocess; `NcaaClient` subclasses `Client` so caching, the
   per-host throttle and the `_manifest.jsonl` log are unchanged.
2. **A terms-of-service gate.** The app redirects to `/stats_terms` until
   the session POSTs the acceptance form (utf8 / authenticity_token /
   nonce / terms_accepted) and picks up a `stats_terms_accepted` cookie.
   `bootstrap()` does that once per cookie jar and re-does it on demand.
3. **An Akamai interstitial challenge** served instead of the page: a
   `bm-verify` token plus a trivial proof-of-work (`var i = <ts>` and
   `Number("a" + "b")`, answer `i + int(ab)`), POSTed back to
   `/_sec/verify?provider=interstitial`. `_solve_challenge()` answers it.

Hammering the site re-trips the bot score and every path starts returning
403; `get()` recovers by backing off and re-bootstrapping a fresh session.
Keep `min_interval` at 2s or above. Owner-approved personal use: the
browser UA and the robots skip come from `Client(..., browser=True)`.

SITE MAP
--------
- ``/contests/livestream_scoreboards?sport_code=MBB&academic_year=<Y>
  &division=<D>&game_date=MM/DD/YYYY`` — one day's games for a division.
  Season/sport/division pickers also expose ``/season_divisions/<id>/
  livestream_scoreboards``. Seasons go back to 1996-97.
- ``/contests/<contest_id>/box_score``        team totals + game leaders
- ``/contests/<contest_id>/individual_stats`` player box, with per-period splits
- ``/contests/<contest_id>/team_stats``       team stat comparison
- ``/contests/<contest_id>/play_by_play``     one table per period
- ``/contests/<contest_id>/officials``        referee names
- ``/teams/<team_id>``, ``/players/<player_id>``

SUBSTITUTIONS — the reason this source matters
----------------------------------------------
Official NCAA play-by-play contains substitution events in BOTH eras, which
ESPN's does not before 2025-02-12:

- 2025+ feed:    ``Micah Handlogten, substitution in`` / ``substitution out``
- legacy feed:   ``MOODY,AANEN Enters Game`` / ``SEALES,CORTEZ Leaves Game``

Verified present in sampled games from seasons 2026, 2019, 2015 and 2011.
`parse_pbp` normalizes both into ``event_type`` SUB_IN / SUB_OUT so lineup
reconstruction can run on one schema across all seasons.

USAGE
-----
    cd src && python3 -m hoops.scrape.ncaa probe
    cd src && python3 -m hoops.scrape.ncaa harvest --season 2026 --max-games 200
    cd src && python3 -m hoops.scrape.ncaa harvest --season 2019 --tabs pbp
    cd src && python3 -m hoops.scrape.ncaa games --season 2026   # game list only

Per-contest pages exist from season 2009 onward; 2008 and earlier scoreboards
carry teams and scores but no /contests/<id>/ links.

`harvest` is idempotent and resumable: contest ids already present in the
season's parquet files are skipped, and every fetch is disk-cached under
data/raw/ncaa/, so a re-run costs no network traffic.
"""
from __future__ import annotations

import argparse
import html as _html
import json
import os
import re
import subprocess
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from .base import BROWSER_UA, RAW, ROOT, Client

HOST = "https://stats.ncaa.org"
SPORT_CODE = {"wbb": "WBB", "mbb": "MBB"}
OUT_DIR = {"mbb": ROOT / "data" / "mbb" / "raw" / "ncaa",
           "wbb": ROOT / "data" / "wbb" / "raw" / "ncaa"}

# Chrome's own header set. Akamai 403s a Chrome UA that omits the Sec-Fetch-*
# / sec-ch-ua / Upgrade-Insecure-Requests block, so send all of it.
_UA_HEADERS = [
    "-H", f"User-Agent: {BROWSER_UA}",
    "-H", "Accept-Language: en-US,en;q=0.9",
    "-H", 'sec-ch-ua: "Google Chrome";v="131", "Chromium";v="131", "Not_A Brand";v="24"',
    "-H", "sec-ch-ua-mobile: ?0",
    "-H", 'sec-ch-ua-platform: "macOS"',
]
_DOC_HEADERS = [
    "-H", ("Accept: text/html,application/xhtml+xml,application/xml;q=0.9,"
           "image/avif,image/webp,image/apng,*/*;q=0.8,"
           "application/signed-exchange;v=b3;q=0.7"),
    "-H", "Sec-Fetch-Dest: document",
    "-H", "Sec-Fetch-Mode: navigate",
    "-H", "Sec-Fetch-User: ?1",
    "-H", "Upgrade-Insecure-Requests: 1",
]


class NcaaBlocked(RuntimeError):
    """Akamai refused the request and re-bootstrapping did not recover."""


# --------------------------------------------------------------- transport

class NcaaClient(Client):
    """`Client` with a curl transport, a cookie jar and Akamai handling.

    Inherits the disk cache, the per-host throttle and `_manifest.jsonl`
    from `Client`; only the actual network call is replaced, because
    python-requests cannot get past the edge (see module docstring).
    """

    def __init__(self, source: str = "ncaa", min_interval: float = 2.0,
                 timeout: float = 45.0):
        super().__init__(source, min_interval=min_interval, timeout=timeout,
                         browser=True)
        self.jar = self.dir / "_cookies.txt"
        self.jar.parent.mkdir(parents=True, exist_ok=True)
        self._booted = False

    # -- raw curl -------------------------------------------------------
    def _curl(self, extra: list[str], follow: bool = True) -> tuple[str, str]:
        cmd = ["curl", "-s", "--compressed", "--max-time", str(int(self.timeout)),
               "-c", str(self.jar), "-b", str(self.jar), "-w", "\n@@CODE=%{http_code}"]
        if follow:
            cmd.append("-L")
        cmd += _UA_HEADERS + extra
        out = subprocess.run(cmd, capture_output=True, text=True).stdout
        if "@@CODE=" not in out:
            return out, "000"
        return out.rsplit("\n@@CODE=", 1)[0], out.rsplit("@@CODE=", 1)[-1].strip()

    def _fetch_doc(self, url: str, referer: str | None) -> tuple[str, str]:
        self._throttle("stats.ncaa.org", None)
        extra = _DOC_HEADERS + ["-H", f"Sec-Fetch-Site: {'same-origin' if referer else 'none'}"]
        if referer:
            extra += ["-H", f"Referer: {referer}"]
        self.requests_made += 1
        return self._curl(extra + [url])

    # -- Akamai interstitial -------------------------------------------
    @staticmethod
    def _is_challenge(body: str) -> bool:
        head = body[:4000]
        return "bm-verify" in head and "akamai_validation" in head

    def _solve_challenge(self, body: str) -> bool:
        """Answer the interstitial proof-of-work; True if Akamai accepted."""
        tok = re.search(r'"bm-verify":\s*"([^"]+)"', body)
        seed = re.search(r"var i = (\d+);", body)
        halves = re.findall(r'Number\("(\d+)"\s*\+\s*"(\d+)"\)', body)
        if not (tok and seed and halves):
            return False
        pow_ = int(seed.group(1)) + int(halves[0][0] + halves[0][1])
        payload = json.dumps({"bm-verify": tok.group(1), "pow": pow_})
        self._throttle("stats.ncaa.org", None)
        self.requests_made += 1
        _, code = self._curl([
            "-X", "POST", "-H", "Content-Type: application/json", "-H", "Accept: */*",
            "-H", "Sec-Fetch-Dest: empty", "-H", "Sec-Fetch-Mode: cors",
            "-H", "Sec-Fetch-Site: same-origin",
            "-H", f"Origin: {HOST}", "-H", f"Referer: {HOST}/",
            "--data-binary", payload,
            f"{HOST}/_sec/verify?provider=interstitial"])
        return code == "200"

    # -- terms gate -----------------------------------------------------
    def bootstrap(self, verbose: bool = True) -> bool:
        """Start a fresh session and accept the stats terms of service.

        The acceptance nonce is single-use and the first POST often bounces,
        so retry until the `stats_terms_accepted` cookie shows up.
        """
        if self.jar.exists():
            os.remove(self.jar)
        for attempt in range(5):
            body, code = self._fetch_doc(f"{HOST}/stats_terms", None)
            if self._is_challenge(body):
                self._solve_challenge(body)
                body, code = self._fetch_doc(f"{HOST}/stats_terms", None)
            if code != "200":
                if verbose:
                    print(f"[ncaa] bootstrap {attempt + 1}/5: terms page HTTP {code}")
                time.sleep(5 * (attempt + 1))
                continue
            form = re.search(r'<form action="/stats_terms".*?</form>', body, re.S)
            if not form:
                self._booted = True
                return True  # already accepted for this session
            fields: dict[str, str] = {}
            for tag in re.findall(r"<input\b[^>]*>", form.group(0)):
                name = re.search(r'name="([^"]+)"', tag)
                val = re.search(r'value="([^"]*)"', tag)
                if name:
                    fields[name.group(1)] = _html.unescape(val.group(1) if val else "")
            args = ["-X", "POST",
                    "-H", "Accept: text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                    "-H", "Content-Type: application/x-www-form-urlencoded",
                    "-H", "Sec-Fetch-Dest: document", "-H", "Sec-Fetch-Mode: navigate",
                    "-H", "Sec-Fetch-Site: same-origin", "-H", "Sec-Fetch-User: ?1",
                    "-H", "Upgrade-Insecure-Requests: 1",
                    "-H", f"Origin: {HOST}", "-H", f"Referer: {HOST}/stats_terms"]
            for key, val in fields.items():
                args += ["--data-urlencode", f"{key}={val}"]
            self._throttle("stats.ncaa.org", None)
            self.requests_made += 1
            self._curl(args + [f"{HOST}/stats_terms"], follow=False)
            if "stats_terms_accepted" in self.jar.read_text():
                if verbose:
                    print(f"[ncaa] session ready (terms accepted, attempt {attempt + 1})")
                self._booted = True
                return True
            time.sleep(5 * (attempt + 1))
        return False

    # -- public fetch ---------------------------------------------------
    def get(self, url: str, params: dict | None = None, *, cache_key: str | None = None,
            ext: str = "html", refresh: bool = False, headers: dict | None = None,
            referer: str | None = f"{HOST}/", tries: int = 4) -> bytes:
        """Cached GET through curl, solving challenges and re-booting as needed."""
        path = self._cache_path(url, params, cache_key, ext)
        if path.exists() and not refresh:
            return path.read_bytes()
        if not self._booted:
            self.bootstrap()

        body, code = "", "000"
        for attempt in range(tries):
            body, code = self._fetch_doc(url, referer)
            if self._is_challenge(body):
                self._solve_challenge(body)
                time.sleep(2.0)
                continue
            if code == "200" and "/stats_terms" not in body[:400]:
                break
            if code == "403" or "Access Denied" in body[:220]:
                # bot score tripped; cool off and take a brand-new session
                time.sleep(6 * (attempt + 1))
                self.bootstrap(verbose=False)
                time.sleep(2.0)
                continue
            if '<form action="/stats_terms"' in body:
                self.bootstrap(verbose=False)
                continue
            break

        self._log(path.stem, url, code)
        if code != "200" or self._is_challenge(body):
            raise NcaaBlocked(f"{url} -> HTTP {code} after {tries} attempts")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_text(body)
        tmp.replace(path)
        return body.encode("utf-8")

    def get_text(self, url: str, params: dict | None = None, **kw) -> str:
        return self.get(url, params, **kw).decode("utf-8", "replace")


# ------------------------------------------------------------- HTML helpers
# bs4/lxml are not installed in this environment, so parsing is stdlib regex
# over the (very regular, server-rendered Rails) markup.

_TAG = re.compile(r"<[^>]+>")
_SCRIPT = re.compile(r"(?is)<(script|style).*?</\1>")


def _text(fragment: str) -> str:
    """Tag-stripped, whitespace-collapsed, entity-decoded text."""
    return re.sub(r"\s+", " ", _html.unescape(_TAG.sub(" ", fragment))).strip()


def _rows(table_html: str) -> list[list[str]]:
    """Every <tr> of a table fragment as a list of cell strings."""
    out = []
    for tr in re.findall(r"(?is)<tr\b[^>]*>(.*?)</tr>", table_html):
        cells = [_text(c) for c in re.findall(r"(?is)<t[dh]\b[^>]*>(.*?)</t[dh]>", tr)]
        if cells:
            out.append(cells)
    return out


def _table_after(body: str, pos: int) -> str:
    """The table fragment that starts at/after `pos`."""
    end = body.find("</table>", pos)
    return body[pos:end if end > 0 else len(body)]


# ------------------------------------------------------------- scoreboards

def scoreboard_url(league: str, season: int, game_day: date, division: int = 1) -> str:
    return (f"{HOST}/contests/livestream_scoreboards?utf8=%E2%9C%93"
            f"&sport_code={SPORT_CODE[league]}&academic_year={season}"
            f"&division={division}&game_date={game_day:%m}%2F{game_day:%d}%2F{game_day:%Y}")


def parse_scoreboard(body: str, game_day: date) -> list[dict]:
    """One dict per game card: contest id, teams, scores, attendance, tipoff."""
    games = []
    for card in re.split(r'<div class="card m-2"', body)[1:]:
        card = card.split('<div class="col-md-auto p-0">')[0]
        cid = re.search(r'id="contest_(\d+)"', card)
        if not cid:
            continue
        tip = re.search(r"(\d{2}/\d{2}/\d{4})\s+(\d{1,2}:\d{2}\s*[AP]M)", card)
        att = re.search(r"Attend:\s*([\d,]+)", card)
        teams = re.findall(r'<td valign="middle" class="([^"]*)" nowrap>\s*'
                           r'<a[^>]*href="/teams/(\d+)"[^>]*>\s*([^<(]*?)\s*(?:\(([^)]*)\))?\s*</a>',
                           card)
        scores = [s.strip() for s in
                  re.findall(r'class="totalcol">\s*<div[^>]*>\s*([\d]+)\s*</div>', card)]
        if len(teams) < 2:
            continue
        rec = {
            "contest_id": int(cid.group(1)),
            "date": game_day.isoformat(),
            "tipoff": f"{tip.group(1)} {tip.group(2)}" if tip else None,
            "attendance": int(att.group(1).replace(",", "")) if att else None,
            "away_team_id": int(teams[0][1]), "away_team": teams[0][2].strip(),
            "away_record": teams[0][3] or None,
            "home_team_id": int(teams[1][1]), "home_team": teams[1][2].strip(),
            "home_record": teams[1][3] or None,
            "away_score": int(scores[0]) if len(scores) > 0 else None,
            "home_score": int(scores[1]) if len(scores) > 1 else None,
            "home_winner": "winner_background" in teams[1][0],
        }
        games.append(rec)
    return games


def season_dates(season: int) -> list[date]:
    """Every plausible game day of a season (Nov 1 .. Apr 10)."""
    start, end = date(season - 1, 11, 1), date(season, 4, 10)
    end = min(end, date.today())
    days, cur = [], start
    while cur <= end:
        days.append(cur)
        cur += timedelta(days=1)
    return days


def game_list(client: NcaaClient, league: str, season: int, division: int = 1,
              days: list[date] | None = None, refresh: bool = False) -> pd.DataFrame:
    """Walk a season's scoreboards day by day into a games DataFrame."""
    rows: list[dict] = []
    for day in (days if days is not None else season_dates(season)):
        key = f"sb_{league}_d{division}_{season}_{day:%Y%m%d}"
        try:
            body = client.get_text(scoreboard_url(league, season, day, division),
                                   cache_key=key, refresh=refresh)
        except NcaaBlocked as exc:
            print(f"[ncaa] scoreboard {day}: {exc}")
            continue
        found = parse_scoreboard(body, day)
        rows.extend(found)
        print(f"[ncaa] {day}: {len(found)} games (total {len(rows)})")
    df = pd.DataFrame(rows)
    if not df.empty:
        df["season"], df["division"], df["league"] = season, division, league
        df = df.drop_duplicates("contest_id").reset_index(drop=True)
    return df


# ------------------------------------------------------- contest page parts

def parse_contest_header(body: str) -> dict:
    """Date/venue/attendance/team ids shared by every contest tab."""
    head = body[:30000]
    tip = re.search(r"(\d{2}/\d{2}/\d{4})\s+(\d{1,2}:\d{2}\s*[AP]M)", head)
    att = re.search(r"Attendance:\s*([\d,]+)", head)
    # the line between the tipoff and the attendance line is the venue
    venue = None
    for cell in re.findall(r"(?is)<td[^>]*>(.*?)</td>", head):
        txt = _text(cell)
        if txt and "Attendance" not in txt and not re.match(r"\d{2}/\d{2}/\d{4}", txt) \
                and ("(" in txt or "," in txt) and len(txt) < 120 \
                and not re.search(r"\d+-\d+", txt) and "Box Score" not in txt:
            venue = txt
            break
    team_ids = [int(t) for t in dict.fromkeys(re.findall(r'href="/teams/(\d+)"', head))]
    return {
        "tipoff": f"{tip.group(1)} {tip.group(2)}" if tip else None,
        "venue": venue,
        "attendance": int(att.group(1).replace(",", "")) if att else None,
        "away_team_id": team_ids[0] if team_ids else None,
        "home_team_id": team_ids[1] if len(team_ids) > 1 else None,
    }


def parse_officials(body: str, contest_id: int) -> pd.DataFrame:
    """The Officials tab: one row per referee."""
    names: list[str] = []
    for pos in [m.start() for m in re.finditer(r"(?is)<table[^>]*>", body)]:
        rows = _rows(_table_after(body, pos))
        if rows and rows[0] and rows[0][0].strip().lower() == "official":
            names = [r[0] for r in rows[1:] if r and r[0]]
            break
    meta = parse_contest_header(body)
    return pd.DataFrame([{"contest_id": contest_id, "official_no": i + 1,
                          "official": n, "venue": meta["venue"],
                          "attendance": meta["attendance"]}
                         for i, n in enumerate(names)])


_BOX_RENAME = {"#": "jersey", "Name": "player", "P": "pos", "MP": "minutes",
               "FGM": "fgm", "FGA": "fga", "FG%": "fg_pct", "3FG": "fg3m",
               "3FGA": "fg3a", "FT": "ftm", "FTA": "fta", "PTS": "pts",
               "ORebs": "oreb", "DRebs": "dreb", "TotReb": "reb",
               "Tot Reb": "reb", "AST": "ast", "TO": "tov", "STL": "stl",
               "BLK": "blk", "Fouls": "pf", "DQ": "dq", "TechFouls": "tech",
               "Tech Fouls": "tech", "Bench": "bench"}


def parse_box(body: str, contest_id: int) -> pd.DataFrame:
    """The Individual Stats tab -> tidy player box rows.

    Column sets differ by era (2019 has no FG%/Bench), so columns are taken
    from each table's own header row. Per-period split rows (blank jersey,
    name == "1st Half") are dropped; the team "Totals" row is kept with
    ``is_team=True``.
    """
    meta = parse_contest_header(body)
    sides = {0: ("away", meta["away_team_id"]), 1: ("home", meta["home_team_id"])}
    frames = []
    pattern = r'<table[^>]*id="competitor_(\d+)_year_stat_category_0_data_table"[^>]*>'
    for idx, m in enumerate(re.finditer(pattern, body)):
        rows = _rows(_table_after(body, m.end()))
        if not rows:
            continue
        header = [_BOX_RENAME.get(h, h.strip().lower()) for h in rows[0]]
        side, team_id = sides.get(idx, (f"side{idx}", None))
        recs = []
        for row in rows[1:]:
            if len(row) < len(header):
                row = row + [""] * (len(header) - len(row))
            rec = dict(zip(header, row[:len(header)]))
            name = (rec.get("player") or "").strip()
            if not name or re.match(r"^(1st|2nd|3rd|4th)\s|OT$|^Half$", name):
                continue  # per-period split row
            rec["is_team"] = name.lower() in ("totals", "team", "total")
            rec["contest_id"] = contest_id
            rec["competitor_id"] = int(m.group(1))
            rec["team_side"] = side
            rec["team_id"] = team_id
            recs.append(rec)
        frames.append(pd.DataFrame(recs))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# --------------------------------------------------------------- play by play

# legacy feed (pre-2025): "MOODY,AANEN Enters Game"
# modern feed (2025+):    "Micah Handlogten, substitution in"
_SUB_IN = re.compile(r"(?i)\b(?:enters game|substitution in)\b")
_SUB_OUT = re.compile(r"(?i)\b(?:leaves game|substitution out)\b")

_EVENT_RULES: list[tuple[str, re.Pattern]] = [
    ("SUB_IN", _SUB_IN),
    ("SUB_OUT", _SUB_OUT),
    ("FREE_THROW", re.compile(r"(?i)\bfree ?throw\b")),
    ("MADE_SHOT", re.compile(r"(?i)\bmade\b|;\s*made\b")),
    ("MISSED_SHOT", re.compile(r"(?i)\bmissed\b")),
    ("REBOUND", re.compile(r"(?i)\brebound\b")),
    ("ASSIST", re.compile(r"(?i)\bassist\b")),
    ("STEAL", re.compile(r"(?i)\bsteal\b")),
    ("BLOCK", re.compile(r"(?i)\bblock\b")),
    ("TURNOVER", re.compile(r"(?i)\bturnover\b|\bbadpass\b|\blostball\b")),
    ("FOUL", re.compile(r"(?i)\bfoul\b")),
    ("TIMEOUT", re.compile(r"(?i)\btimeout\b")),
    ("JUMPBALL", re.compile(r"(?i)\bjumpball\b")),
    ("PERIOD", re.compile(r"(?i)\b(period start|period end|game start|game end|"
                          r"end of|start of)\b")),
]

_PERIOD_LABEL = re.compile(r"(?i)(1st Half|2nd Half|1st Quarter|2nd Quarter|"
                           r"3rd Quarter|4th Quarter|\d+(?:st|nd|rd|th) OT|OT\d*)")


def _classify(action: str) -> str:
    for label, rx in _EVENT_RULES:
        if rx.search(action):
            return label
    return "OTHER"


# legacy names are upper-case "LAST,FIRST" (the comma sits *inside* the name),
# so the action text is whatever follows the last all-caps token.
_LEGACY_ACTOR = re.compile(r"^([A-Z][A-Z.'\-]*(?:\s[A-Z][A-Z.'\-]*)*,"
                           r"\s*[A-Z][A-Z.'\-]*(?:\s[A-Z][A-Z.'\-]*)*)\s+(\S.*)$")


def _split_actor(action: str) -> tuple[str | None, str]:
    """Pull the player name off the front of an action string.

    modern: ``Micah Handlogten, substitution in`` -> ("Micah Handlogten", rest)
    legacy: ``MOODY,AANEN Enters Game``           -> ("MOODY,AANEN", rest)
    """
    if "," not in action:
        return None, action.strip()
    legacy = _LEGACY_ACTOR.match(action)
    if legacy:
        return legacy.group(1).strip(), legacy.group(2).strip()
    head, _, tail = action.partition(",")
    if tail.strip() and re.fullmatch(r"[A-Za-z.'\- ]{2,40}", head.strip()):
        return head.strip(), tail.strip()
    return None, action.strip()


def _clock_seconds(clock: str) -> float | None:
    """Seconds remaining in the period. Handles 19:40 and 19:57:00 (mm:ss:cs)."""
    parts = (clock or "").strip().split(":")
    if len(parts) < 2 or not all(p.isdigit() for p in parts[:2]):
        return None
    secs = int(parts[0]) * 60 + int(parts[1])
    if len(parts) > 2 and parts[2].isdigit():
        secs += int(parts[2]) / 100.0
    return float(secs)


def parse_pbp(body: str, contest_id: int) -> pd.DataFrame:
    """The Play By Play tab -> one tidy row per event, both feed eras.

    Columns: contest_id, period, period_label, clock, team_side, team,
    player, action, event_type, away_score, home_score, event_idx.
    """
    recs: list[dict] = []
    period = 0
    for m in re.finditer(r'(?is)<table class="table" align="center">', body):
        preceding = _text(_SCRIPT.sub(" ", body[max(0, m.start() - 500):m.start()]))
        label_hits = _PERIOD_LABEL.findall(preceding)
        label = label_hits[-1] if label_hits else None
        rows = _rows(_table_after(body, m.end()))
        if not rows:
            continue
        header = rows[0]
        if len(header) < 4 or header[0].strip().lower() != "time":
            continue
        period += 1
        away_name, home_name = header[1].strip(), header[3].strip()
        for row in rows[1:]:
            if len(row) == 2:  # game-level event, e.g. "jumpball startperiod"
                clock, action, side, team, score = row[0], row[1], None, None, ""
            elif len(row) >= 4:
                clock, score = row[0], row[2]
                if row[1]:
                    side, team, action = "away", away_name, row[1]
                elif row[3]:
                    side, team, action = "home", home_name, row[3]
                else:
                    continue
            else:
                continue
            if not action:
                continue
            away_pts = home_pts = None
            sm = re.match(r"^\s*(\d+)\s*-\s*(\d+)\s*$", score or "")
            if sm:
                away_pts, home_pts = int(sm.group(1)), int(sm.group(2))
            player, rest = _split_actor(action)
            # team rebounds/timeouts are logged under a pseudo-player ("Team,
            # rebound offensive team;"). Leave them as events but with no actor,
            # or they show up as a sixth man in lineup reconstruction.
            is_team_event = bool(player) and (
                player.strip().lower() in ("team", "teams")
                or (team and player.strip().lower() == team.strip().lower()))
            if is_team_event:
                player = None
            recs.append({
                "is_team_event": is_team_event,
                "contest_id": contest_id, "period": period, "period_label": label,
                "clock": clock, "clock_sec": _clock_seconds(clock),
                "team_side": side, "team": team,
                "player": player, "action": action, "action_detail": rest,
                "event_type": _classify(action),
                "away_score": away_pts, "home_score": home_pts,
            })
    df = pd.DataFrame(recs)
    if not df.empty:
        df["event_idx"] = range(len(df))
    return df


# ------------------------------------------------------------------ harvest

def _read(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def _merge_write(path: Path, new: pd.DataFrame, key: str = "contest_id") -> int:
    """Append `new` to an existing parquet, de-duplicating on contest_id."""
    if new.empty:
        return len(_read(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    old = _read(path)
    if not old.empty:
        new = new[~new[key].isin(set(old[key]))] if key in new else new
        combined = pd.concat([old, new], ignore_index=True)
    else:
        combined = new
    combined.to_parquet(path, index=False)
    return len(combined)


def harvest(league: str, season: int, division: int = 1, max_games: int | None = None,
            batch: int = 20, refresh: bool = False,
            days: list[date] | None = None, tabs: str = "all") -> dict:
    """Fetch game list + per-game box/pbp/officials; write parquet batches.

    Resumable: contest ids already in pbp_<season>.parquet are skipped.

    `tabs="pbp"` fetches only play_by_play — one request per game instead of
    three, which is ~3x faster and the right mode for a historical backfill
    where only substitutions/lineups are wanted.
    """
    want_box = want_off = tabs == "all"
    out = OUT_DIR[league]
    out.mkdir(parents=True, exist_ok=True)
    p_games = out / f"games_{season}.parquet"
    p_pbp = out / f"pbp_{season}.parquet"
    p_box = out / f"box_{season}.parquet"
    p_off = out / f"officials_{season}.parquet"

    client = NcaaClient()
    t0 = time.monotonic()

    games = _read(p_games)
    if games.empty or refresh:
        games = game_list(client, league, season, division, days=days, refresh=refresh)
        if not games.empty:
            _merge_write(p_games, games)
    print(f"[ncaa] season {season}: {len(games)} games in the list")
    if games.empty:
        return {"games": 0}

    done = set(_read(p_pbp).get("contest_id", pd.Series(dtype="int64")))
    todo = [int(c) for c in games["contest_id"] if int(c) not in done]
    if max_games:
        todo = todo[:max_games]
    print(f"[ncaa] {len(done)} contests already harvested; fetching {len(todo)}")

    pbp_buf, box_buf, off_buf = [], [], []
    ok = failed = 0
    for i, cid in enumerate(todo, 1):
        try:
            pbp_html = client.get_text(f"{HOST}/contests/{cid}/play_by_play",
                                       cache_key=f"pbp_{cid}", refresh=refresh,
                                       referer=f"{HOST}/contests/{cid}/box_score")
            box_html = client.get_text(f"{HOST}/contests/{cid}/individual_stats",
                                       cache_key=f"ind_{cid}", refresh=refresh,
                                       referer=f"{HOST}/contests/{cid}/box_score"
                                       ) if want_box else ""
            off_html = client.get_text(f"{HOST}/contests/{cid}/officials",
                                       cache_key=f"off_{cid}", refresh=refresh,
                                       referer=f"{HOST}/contests/{cid}/box_score"
                                       ) if want_off else ""
        except NcaaBlocked as exc:
            print(f"[ncaa] contest {cid}: {exc}")
            failed += 1
            continue
        pbp = parse_pbp(pbp_html, cid)
        if pbp.empty:
            print(f"[ncaa] contest {cid}: no pbp rows parsed")
            failed += 1
            continue
        pbp_buf.append(pbp)
        if box_html:
            box_buf.append(parse_box(box_html, cid))
        if off_html:
            off_buf.append(parse_officials(off_html, cid))
        ok += 1
        subs = int((pbp["event_type"].isin(["SUB_IN", "SUB_OUT"])).sum())
        print(f"[ncaa] {i}/{len(todo)} contest {cid}: {len(pbp)} pbp rows, {subs} subs")
        if len(pbp_buf) >= batch:
            _flush(p_pbp, p_box, p_off, pbp_buf, box_buf, off_buf)
    _flush(p_pbp, p_box, p_off, pbp_buf, box_buf, off_buf)

    elapsed = time.monotonic() - t0
    stats = {"games_listed": len(games), "harvested": ok, "failed": failed,
             "live_requests": client.requests_made, "seconds": round(elapsed, 1),
             "sec_per_game": round(elapsed / ok, 2) if ok else None,
             "pbp_rows": len(_read(p_pbp)), "box_rows": len(_read(p_box)),
             "official_rows": len(_read(p_off))}
    print("[ncaa] " + json.dumps(stats))
    return stats


def _flush(p_pbp, p_box, p_off, pbp_buf, box_buf, off_buf) -> None:
    if not pbp_buf:
        return
    _merge_write(p_pbp, pd.concat(pbp_buf, ignore_index=True))
    if any(not b.empty for b in box_buf):
        _merge_write(p_box, pd.concat([b for b in box_buf if not b.empty],
                                      ignore_index=True))
    if any(not b.empty for b in off_buf):
        _merge_write(p_off, pd.concat([b for b in off_buf if not b.empty],
                                      ignore_index=True))
    pbp_buf.clear(), box_buf.clear(), off_buf.clear()
    print("[ncaa] batch written")


# ---------------------------------------------------------------------- CLI

def probe() -> bool:
    """Bootstrap a session and fetch one page; True if stats.ncaa.org serves us."""
    client = NcaaClient()
    if not client.bootstrap():
        print("stats.ncaa.org: could not accept the terms gate — BLOCKED")
        return False
    try:
        body = client.get_text(f"{HOST}/contests/livestream_scoreboards",
                               cache_key="probe_scoreboard", refresh=True)
    except NcaaBlocked as exc:
        print(f"stats.ncaa.org: BLOCKED ({exc})")
        return False
    seasons = re.findall(r">(\d{4}-\d{2})<", body)
    print(f"stats.ncaa.org: OK ({len(body)} bytes); seasons offered: "
          f"{seasons[0] if seasons else '?'} .. {seasons[-1] if seasons else '?'}")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("probe", help="check access to stats.ncaa.org")

    for name in ("games", "harvest"):
        p = sub.add_parser(name, help=f"{name} for one season")
        p.add_argument("--league", default="mbb", choices=["mbb", "wbb"])
        p.add_argument("--season", type=int, required=True,
                       help="season-ending year (2026 == 2025-26)")
        p.add_argument("--division", type=int, default=1)
        p.add_argument("--start", help="first game day MM/DD/YYYY")
        p.add_argument("--end", help="last game day MM/DD/YYYY")
        p.add_argument("--refresh", action="store_true", help="ignore the disk cache")
        if name == "harvest":
            p.add_argument("--max-games", type=int, default=None)
            p.add_argument("--batch", type=int, default=20)
            p.add_argument("--tabs", default="all", choices=["all", "pbp"],
                           help="'pbp' fetches play_by_play only — 1 request "
                                "per game instead of 3 (~3x faster backfill)")

    args = ap.parse_args()
    if args.cmd == "probe":
        probe()
        return

    days = None
    if getattr(args, "start", None) or getattr(args, "end", None):
        all_days = season_dates(args.season)
        lo = datetime.strptime(args.start, "%m/%d/%Y").date() if args.start else all_days[0]
        hi = datetime.strptime(args.end, "%m/%d/%Y").date() if args.end else all_days[-1]
        days = [d for d in all_days if lo <= d <= hi]

    if args.cmd == "games":
        client = NcaaClient()
        df = game_list(client, args.league, args.season, args.division, days,
                       refresh=args.refresh)
        path = OUT_DIR[args.league] / f"games_{args.season}.parquet"
        total = _merge_write(path, df)
        print(f"[ncaa] wrote {path} ({total} rows)")
    else:
        harvest(args.league, args.season, args.division, args.max_games,
                args.batch, args.refresh, days, args.tabs)


if __name__ == "__main__":
    main()
