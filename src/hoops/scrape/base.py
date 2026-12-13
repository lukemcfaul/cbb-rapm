"""Common plumbing for all scrapers: session, rate limiter, robots.txt, cache.

Every source module builds a `Client("<source>")` and fetches through it:

    c = Client("espn")
    data = c.get_json(url, cache_key="wbb_teams_p1")

Guarantees:
- robots.txt is fetched (and cached a week under data/raw/_robots/) before the
  first request to a host; disallowed paths raise RobotsDisallowed. The matcher
  implements RFC 9309 / Google semantics (``*`` and ``$`` wildcards, longest
  match wins, Allow beats Disallow on ties) — stdlib robotparser gets wildcards
  wrong, so we roll our own. A 4xx robots.txt means "no restrictions" (RFC 9309);
  5xx/network failure is treated as full disallow.
- >= `min_interval` seconds between requests to the same host (raised to the
  robots Crawl-delay when that is larger).
- a descriptive User-Agent that identifies the project and a contact address.
- every response body is cached under data/raw/<source>/<cache_key>; re-runs
  read the cache and never re-fetch (pass refresh=True to force). A
  _manifest.jsonl per source records key -> url/status/time.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[3]  # repo root
RAW = ROOT / "data" / "raw"
USER_AGENT = "FloorTime/1.0 (github.com/lukemcfaul/cbb-rapm; luke.mcfaul@gmail.com)"
BROWSER_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
              "AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/131.0.0.0 Safari/537.36")
AGENT_TOKEN = "floortime"  # token matched against robots.txt User-agent lines
ROBOTS_TTL = 7 * 24 * 3600  # re-fetch a host's robots.txt after a week


def load_env() -> None:
    """Load KEY=VALUE lines from <repo>/.env into os.environ (no overrides)."""
    path = ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), val.strip())


load_env()


class RobotsDisallowed(Exception):
    """Raised when robots.txt forbids fetching a URL; the caller must skip it."""


# ---------------------------------------------------------------- robots.txt

def _match(pattern: str, path: str) -> bool:
    """RFC 9309 path match: '*' is a wildcard, trailing '$' anchors the end."""
    anchored = pattern.endswith("$")
    if anchored:
        pattern = pattern[:-1]
    rx = ".*".join(re.escape(p) for p in pattern.split("*"))
    return re.match(rx + (r"\Z" if anchored else ""), path) is not None


@dataclass
class _Robots:
    rules: list[tuple[bool, str]] = field(default_factory=list)  # (allow, pattern)
    crawl_delay: float | None = None
    deny_all: bool = False  # robots.txt unavailable (5xx) -> be safe, fetch nothing

    def allowed(self, path: str) -> bool:
        if self.deny_all:
            return False
        best: tuple[int, bool] | None = None  # (pattern length, allow)
        for allow, pat in self.rules:
            if pat and _match(pat, path):
                key = (len(pat), allow)
                if best is None or key > best:
                    best = key
        return best[1] if best else True


def _parse_robots(text: str) -> _Robots:
    """Keep the most specific applicable group: ours by token, else '*'."""
    groups: dict[str, _Robots] = {}
    agents: list[str] = []
    collecting = False  # just saw User-agent lines; next directive closes the header
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, _, val = line.partition(":")
        key, val = key.strip().lower(), val.strip()
        if key == "user-agent":
            if not collecting:
                agents, collecting = [], True
            agents.append(val.lower())
            continue
        collecting = False
        if key not in ("allow", "disallow", "crawl-delay"):
            continue
        for a in agents:
            g = groups.setdefault(a, _Robots())
            if key == "crawl-delay":
                try:
                    g.crawl_delay = float(val)
                except ValueError:
                    pass
            elif val:  # empty Disallow == allow everything; skip
                g.rules.append((key == "allow", val))
            elif key == "allow":
                pass
    for a, g in groups.items():
        if a != "*" and AGENT_TOKEN in a:
            return g
    return groups.get("*", _Robots())


# -------------------------------------------------------------------- client

class Client:
    """Rate-limited, robots-respecting, caching HTTP client for one source.

    Parameters
    ----------
    source : str
        Cache namespace; responses land in data/raw/<source>/.
    min_interval : float
        Minimum seconds between requests to the same host (floor 1.5; raised
        further by the host's robots.txt Crawl-delay).
    browser : bool
        Personal-use mode: send a normal browser User-Agent and skip the
        robots.txt check (the per-host throttle still applies). Default off so
        existing callers keep identifying themselves and honoring robots.
    """

    _last_hit: dict[str, float] = {}      # host -> monotonic time, shared
    _robots_mem: dict[str, _Robots] = {}  # host -> parsed rules, shared

    def __init__(self, source: str, min_interval: float = 1.5,
                 timeout: float = 30.0, check_robots: bool = True,
                 browser: bool = False):
        self.source = source
        self.dir = RAW / source
        self.min_interval = max(1.5, min_interval)
        self.timeout = timeout
        self.check_robots = check_robots and not browser
        self.session = requests.Session()
        self.session.headers["User-Agent"] = BROWSER_UA if browser else USER_AGENT
        self.requests_made = 0  # live (non-cache) fetches this process

    # -- robots ---------------------------------------------------------
    def _robots_for(self, host: str) -> _Robots:
        if host in self._robots_mem:
            return self._robots_mem[host]
        cache = RAW / "_robots" / f"{host}.json"
        if cache.exists() and time.time() - cache.stat().st_mtime < ROBOTS_TTL:
            d = json.loads(cache.read_text())
            r = _Robots([(a, p) for a, p in d["rules"]], d["crawl_delay"], d["deny_all"])
        else:
            r = self._fetch_robots(host)
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(
                {"rules": r.rules, "crawl_delay": r.crawl_delay, "deny_all": r.deny_all}))
        self._robots_mem[host] = r
        return r

    def _fetch_robots(self, host: str) -> _Robots:
        self._throttle(host, None)
        try:
            resp = self.session.get(f"https://{host}/robots.txt", timeout=self.timeout)
            self.requests_made += 1
        except requests.RequestException as e:
            print(f"[robots] {host}: unreachable ({e}); treating as full disallow")
            return _Robots(deny_all=True)
        if resp.status_code >= 500:
            print(f"[robots] {host}: HTTP {resp.status_code}; treating as full disallow")
            return _Robots(deny_all=True)
        if resp.status_code >= 400:  # no robots.txt served -> no restrictions
            return _Robots()
        return _parse_robots(resp.text)

    # -- throttle -------------------------------------------------------
    def _throttle(self, host: str, robots: _Robots | None) -> None:
        interval = self.min_interval
        if robots and robots.crawl_delay:
            interval = max(interval, robots.crawl_delay)
        wait = self._last_hit.get(host, -1e9) + interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last_hit[host] = time.monotonic()

    # -- cache ----------------------------------------------------------
    def _cache_path(self, url: str, params: dict | None, cache_key: str | None,
                    ext: str) -> Path:
        if cache_key is None:
            h = hashlib.sha1((url + json.dumps(params or {}, sort_keys=True)).encode())
            cache_key = h.hexdigest()[:16]
        return self.dir / f"{cache_key}.{ext.lstrip('.')}"

    def _log(self, key: str, url: str, status: int | str) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        with open(self.dir / "_manifest.jsonl", "a") as f:
            f.write(json.dumps({"key": key, "url": url, "status": status,
                                "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
                    + "\n")

    # -- fetch ----------------------------------------------------------
    def get(self, url: str, params: dict | None = None, *, cache_key: str | None = None,
            ext: str = "json", refresh: bool = False, headers: dict | None = None) -> bytes:
        """GET `url`, honoring robots + rate limit, caching the body.

        Returns the response body. Raises RobotsDisallowed or
        requests.HTTPError on a non-200. Cached bodies are returned without
        any network traffic unless refresh=True.
        """
        path = self._cache_path(url, params, cache_key, ext)
        if path.exists() and not refresh:
            return path.read_bytes()

        parts = urllib.parse.urlsplit(url)
        host = parts.netloc
        if params:
            qs = urllib.parse.urlencode(params, doseq=True)
            full_path = parts.path + "?" + (parts.query + "&" + qs if parts.query else qs)
        else:
            full_path = parts.path + ("?" + parts.query if parts.query else "")

        robots = self._robots_for(host) if self.check_robots else None
        if robots and not robots.allowed(full_path):
            raise RobotsDisallowed(f"{host} robots.txt disallows {full_path}")

        self._throttle(host, robots)
        resp = self.session.get(url, params=params, timeout=self.timeout,
                                headers=headers or {})
        self.requests_made += 1
        self._log(path.stem, resp.url.split("apiKey=")[0], resp.status_code)
        resp.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(resp.content)
        tmp.replace(path)
        return resp.content

    def get_json(self, url: str, params: dict | None = None, **kw):
        """`get` + json.loads."""
        return json.loads(self.get(url, params, ext=kw.pop("ext", "json"), **kw))

    def get_text(self, url: str, params: dict | None = None, **kw) -> str:
        """`get` decoded as UTF-8 text."""
        return self.get(url, params, ext=kw.pop("ext", "html"), **kw).decode(
            "utf-8", "replace")
