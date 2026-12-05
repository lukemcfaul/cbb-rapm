"""Transfer-portal tracker.

ESPN/wehoop does not expose transfer-portal activity, so this module scrapes
the (well-maintained, public) WBB Blog season transfer list and joins each
outgoing player to our RAPM ratings by name. The blog renders one section per
school with "IN"/"OUT" lists; an OUT entry means the player entered the portal,
so OUT players are exactly "players who entered the transfer portal".

The page is paginated (~23 pages). We cache the raw HTML under
data/raw/transfers_pages_<season>/ so the site can be rebuilt offline; the build
itself never hits the network. Refresh the cache explicitly with:

    python -m wbbrapm.transfers --season 2026 [--force]
"""
from __future__ import annotations

import argparse
import html as ihtml
import json
import re
import unicodedata
import urllib.request
from collections import defaultdict
from pathlib import Path

import pandas as pd

from .config import RAW_DIR, SITE_DIR, SeasonPaths

# wehoop's 2026 == the 2025-26 season; map a season year to the blog's slug.
TRANSFERS_URL = {
    2026: "https://wbbblog.com/womens-basketball-transfers-d-i-2025-26/",
    2025: "https://wbbblog.com/womens-basketball-transfers-d-i-2024-25/",
    2024: "https://wbbblog.com/womens-basketball-transfers-d-i-2023-24/",
}
_UA = "Mozilla/5.0 (compatible; wbbrapm-transfers/1.0)"


def _cache_dir(season: int) -> Path:
    return RAW_DIR / f"transfers_pages_{season}"


def _strip(s: str) -> str:
    s = re.sub(r"<[^>]+>", "", s)
    return ihtml.unescape(s).replace("\xa0", " ").strip()


def _norm(name: str) -> str:
    """Loose key for joining blog names to ratings names (accent/punct-insensitive)."""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = re.sub(r"[.'’]", "", s)
    s = re.sub(r"[^a-z ]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def _get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310 (trusted public URL)
        return r.read().decode("utf-8", "replace")


def _page_url(base: str, n: int) -> str:
    return base if n == 1 else f"{base.rstrip('/')}/{n}/"


def fetch(season: int, force: bool = False) -> Path:
    """Download every paginated page of the season's transfer list into the cache."""
    base = TRANSFERS_URL.get(season)
    if base is None:
        raise SystemExit(f"[transfers] no source URL configured for season {season}")
    cdir = _cache_dir(season)
    if cdir.exists() and any(cdir.iterdir()) and not force:
        print(f"[transfers] cache present at {cdir}, skipping fetch (use --force to refresh)")
        return cdir
    cdir.mkdir(parents=True, exist_ok=True)
    page1 = _get(base)
    # discover the highest page number from the pagination links
    nums = [int(m) for m in re.findall(rf"{re.escape(base.rstrip('/'))}/(\d+)/", page1)]
    last = max(nums) if nums else 1
    (cdir / "page_1.html").write_text(page1)
    print(f"[transfers] {last} pages to fetch ...")
    for n in range(2, last + 1):
        (cdir / f"page_{n}.html").write_text(_get(_page_url(base, n)))
    print(f"[transfers] cached {last} pages -> {cdir}")
    return cdir


def _parse_page(html: str) -> list[dict]:
    """Pull OUT (entered-portal) players out of one page's per-school sections."""
    out: list[dict] = []
    for section in re.split(r"<h2>", html)[1:]:
        head, _, body = section.partition("</h2>")
        school = _strip(head)
        if not school or school.lower() == "stats" or "transfer" in school.lower():
            continue
        body = re.split(r"<hr", body, maxsplit=1)[0]  # stop before the next region
        m = re.search(r'underline;">OUT</span>', body)
        if not m:
            continue
        for line in re.split(r"<br\s*/?>", body[m.end():]):
            nm = re.search(r"<strong>•\s*(.*?)</strong>", line)
            if not nm:
                continue
            player = _strip(nm.group(1))
            if not player:
                continue
            # committed players show "→ Destination" (often a link); the 2025-26
            # stats follow in {curly braces}, so cut there before stripping tags.
            tail = line[nm.end():]
            apos = tail.find("→")
            dest = _strip(tail[apos + len("→"):].split("{", 1)[0]).rstrip(" ,") if apos != -1 else ""
            out.append({"player": player, "old_team": school, "new_team": dest or "Uncommitted"})
    return out


def parse(season: int) -> list[dict]:
    cdir = _cache_dir(season)
    if not cdir.exists():
        return []
    pages = sorted(cdir.glob("page_*.html"),
                   key=lambda p: int(re.search(r"page_(\d+)", p.name).group(1)))
    transfers: list[dict] = []
    for p in pages:
        transfers += _parse_page(p.read_text())
    return transfers


def _match_ratings(transfers: list[dict], ratings: pd.DataFrame) -> None:
    """Attach athlete_id + RAPM in place by joining on normalized player name."""
    idx: dict[str, list] = defaultdict(list)
    for row in ratings.itertuples(index=False):
        idx[_norm(row.name)].append(row)
    for t in transfers:
        cands = idx.get(_norm(t["player"]), [])
        if not cands:
            t["athlete_id"] = None
            t["rapm"] = None
            continue
        # most ambiguous names resolve to the higher-minutes player
        best = max(cands, key=lambda r: (r.minutes if pd.notna(r.minutes) else 0))
        t["athlete_id"] = int(best.athlete_id)
        t["rapm"] = None if pd.isna(best.rapm) else round(float(best.rapm), 2)


def build_transfers_data(season: int, ratings: pd.DataFrame) -> int:
    """Write site/data/transfers_<season>.js. Returns the number of transfers."""
    transfers = parse(season)
    if transfers:
        _match_ratings(transfers, ratings)
        # rated players first (best RAPM on top), then unrated alphabetically
        transfers.sort(key=lambda t: (t["rapm"] is None, -(t["rapm"] or 0), t["player"]))
    (SITE_DIR / "data").mkdir(parents=True, exist_ok=True)
    payload = {"season": season, "transfers": transfers}
    (SITE_DIR / "data" / f"transfers_{season}.js").write_text(
        "window.WBB_TRANSFERS = " + json.dumps(payload) + ";"
    )
    return len(transfers)


def main() -> None:
    ap = argparse.ArgumentParser(description="Refresh the transfer-portal cache.")
    ap.add_argument("--season", type=int, default=2026)
    ap.add_argument("--force", action="store_true", help="re-download even if cached")
    args = ap.parse_args()
    fetch(args.season, force=args.force)
    transfers = parse(args.season)
    ratings = pd.read_parquet(SeasonPaths(args.season).ratings)
    _match_ratings(transfers, ratings)
    linked = sum(1 for t in transfers if t["athlete_id"] is not None)
    print(f"[transfers] parsed {len(transfers)} OUT transfers, "
          f"{linked} linked to ratings ({100 * linked // max(len(transfers), 1)}%)")


if __name__ == "__main__":
    main()
