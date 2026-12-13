"""Canonical TEAM and PLAYER id crosswalks across every harvested source.

ESPN team id is the spine: every other source's team key resolves to an
``espn_team_id``.  The builder is deterministic and rebuildable --- it reads
only ``data/mbb/raw/`` and writes ``data/mbb/raw/crosswalk/``.

Run
---
    cd src && python3 -m hoops.crosswalk build          # teams + players
    cd src && python3 -m hoops.crosswalk teams          # teams only
    cd src && python3 -m hoops.crosswalk players        # players only
    cd src && python3 -m hoops.crosswalk report         # per-source match rates
    cd src && python3 -m hoops.crosswalk audit --n 25   # random verified sample
    cd src && python3 -m hoops.crosswalk conflicts      # must print empty

Method
------
1. Normalize names to a punctuation-free, space-free canonical key with an
   abbreviation expander (``st`` -> saint/state by position, directional and
   state abbreviations, ``cs``/``csu`` -> ``cal state``, camel-case splitting
   for the space-stripped SBRO strings, HTML unescaping for NCAA).
2. Exact key match against the ESPN name index (display name / short name /
   location / abbreviation / slug / nickname-stripped forms, across every
   historical spelling back to the 2003 standings).
3. ``team_aliases.json`` manual overrides for the stubborn tail.
4. (date, score) game evidence against the ESPN schedule for NCAA / SBRO /
   Torvik, which settles those three deterministically and double-confirms
   1,262 keys that the name index also resolved.
5. ``difflib`` fuzzy matching *only* as a candidate generator, never as
   evidence: it can confirm a thin unanimous vote, it can never assign an id
   on string similarity alone.

Precedence is alias > strong game evidence > exact name > thin-but-unanimous
evidence.  Evidence outranks spelling because spelling is sometimes wrong: the
NCAA feed has a team named plainly ``Miami`` whose ``(OH)`` leaked into the
record column, and only its games reveal that it is Miami (OH), not Miami (FL).
``conflicts()`` exists to surface that class of disagreement.
"""

from __future__ import annotations

import argparse
import difflib
import glob
import html
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------
# paths
# --------------------------------------------------------------------------

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
RAW = ROOT / "data" / "mbb" / "raw"
OUT = RAW / "crosswalk"
ALIAS_PATH = _HERE.parent / "team_aliases.json"

TEAM_COLUMNS = [
    "source",
    "source_id",
    "source_name",
    "espn_team_id",
    "season_first",
    "season_last",
    "match_method",
    "confidence",
]
PLAYER_COLUMNS = [
    "source",
    "source_id",
    "source_alt_id",
    "source_name",
    "espn_player_id",
    "espn_team_id",
    "season",
    "match_method",
    "confidence",
]

# --------------------------------------------------------------------------
# name normalization
# --------------------------------------------------------------------------

# token-level expansions applied after splitting
_TOKEN_MAP = {
    "n": "north",
    "no": "north",
    "nor": "north",
    "northern": "north",
    "s": "south",
    "so": "south",
    "sou": "south",
    "southern": "south",
    "e": "east",
    "ea": "east",
    "eastern": "east",
    "w": "west",
    "wes": "west",
    "western": "west",
    "c": "central",
    "cent": "central",
    "ctrl": "central",
    "nw": "northwest",
    "ne": "northeast",
    "sw": "southwest",
    "se": "southeast",
    "mt": "mount",
    "ft": "fort",
    "intl": "international",
    "int": "international",
    # "Cal", "UC" and "California" are one word as far as joining goes; the
    # rewrite is symmetric so ESPN's "UC Irvine" and On3's
    # "University of California-Irvine" land on the same key
    "cal": "california",
    "uc": "california",
    # state / region abbreviations --- NCAA and Massey lean on these heavily.
    # Applied symmetrically to both sides, so a collapse that is "wrong" in
    # isolation (``La Salle`` -> ``louisianasalle``) is still a correct join
    # key; only *cross-team* collisions matter and those are detected.
    "ala": "alabama",
    "ariz": "arizona",
    "ark": "arkansas",
    "calif": "california",
    "colo": "colorado",
    "conn": "connecticut",
    "del": "delaware",
    "fla": "florida",
    "fl": "florida",
    "ga": "georgia",
    "ill": "illinois",
    "il": "illinois",
    "ind": "indiana",
    "kan": "kansas",
    "ky": "kentucky",
    "la": "louisiana",
    "mass": "massachusetts",
    "ma": "massachusetts",
    "md": "maryland",
    "mich": "michigan",
    "minn": "minnesota",
    "miss": "mississippi",
    "mo": "missouri",
    "mont": "montana",
    "neb": "nebraska",
    "nebr": "nebraska",
    "nev": "nevada",
    "okla": "oklahoma",
    "ore": "oregon",
    "tenn": "tennessee",
    "tn": "tennessee",
    "tex": "texas",
    "tx": "texas",
    "wash": "washington",
    "wis": "wisconsin",
    "wi": "wisconsin",
    "wyo": "wyoming",
    "caro": "carolina",
    "val": "valley",
    "chr": "christian",
    "bap": "baptist",
    "co": "county",
}

# tokens that carry no discriminating information
_DROP_TOKENS = {
    "university",
    "universidad",
    "univ",
    "u",
    "the",
    "of",
    "at",
    "and",
}

# multi-word rewrites applied to the lowered, de-punctuated string *before*
# tokenizing.  Order matters: longest/most specific first.
_PHRASE_REWRITES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bcal st(?:ate)?\b"), "cal state"),
    (re.compile(r"\bcalifornia st(?:ate)?\b"), "cal state"),
    (re.compile(r"\bcsu\b"), "cal state"),
    (re.compile(r"\bcs\b(?= )"), "cal state"),
    (re.compile(r"\bcal state (?:univ )?"), "cal state "),
    # Carolina abbreviations: UNC / NC / N.C. all mean "north carolina", which
    # keeps NC State (152) distinct from North Carolina (153) because the
    # trailing "State" survives.
    (re.compile(r"\bn c\b"), "north carolina"),
    (re.compile(r"\bnc\b"), "north carolina"),
    (re.compile(r"\bunc\b"), "north carolina"),
    (re.compile(r"\bsc upstate\b"), "south carolina upstate"),
    (re.compile(r"\bscar upstate\b"), "south carolina upstate"),
    (re.compile(r"\busc upstate\b"), "south carolina upstate"),
    (re.compile(r"\bumass\b"), "massachusetts"),
    (re.compile(r"\bn mexico\b"), "new mexico"),
    (re.compile(r"\bn hampshire\b"), "new hampshire"),
    (re.compile(r"\bst peters\b"), "saint peters"),
    (re.compile(r"\bst josephs\b"), "saint josephs"),
    (re.compile(r"\bst johns\b"), "saint johns"),
    (re.compile(r"\bst marys\b"), "saint marys"),
    (re.compile(r"\bst francis\b"), "saint francis"),
    (re.compile(r"\bst bonaventure\b"), "saint bonaventure"),
    (re.compile(r"\bst louis\b"), "saint louis"),
    (re.compile(r"\bst thomas\b"), "saint thomas"),
    (re.compile(r"\bst joseph\b"), "saint joseph"),
]

_CAMEL_1 = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_CAMEL_2 = re.compile(r"(?<=[A-Z])(?=[A-Z][a-z])")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def strip_accents(text: str) -> str:
    """NFKD-fold and drop combining marks."""
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def _pre(raw: str) -> str:
    """HTML-unescape, accent-fold, camel-split, lowercase, de-punctuate."""
    s = html.unescape(str(raw))
    s = strip_accents(s)
    s = s.replace("&", " and ")
    # the apostrophe must vanish *without* a word break: "St. John's" -> johns
    s = re.sub(r"[‘’'`]", "", s)
    s = _CAMEL_2.sub(" ", _CAMEL_1.sub(" ", s))
    s = s.lower()
    s = _NON_ALNUM.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def normalize_team(raw: str | None) -> str:
    """Canonical, space-free team key.

    ``Ohio State`` / ``OhioState`` / ``Ohio St.`` all collapse to ``ohiostate``;
    ``Alabama A&M`` / ``AlabamaAM`` / ``Alabama A&amp;M`` to ``alabamaam``.
    """
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    s = _pre(raw)
    if not s:
        return ""
    for pat, rep in _PHRASE_REWRITES:
        s = pat.sub(rep, s)
    s = re.sub(r"\s+", " ", s).strip()
    toks = s.split(" ")
    out: list[str] = []
    for i, t in enumerate(toks):
        if t == "st":
            # trailing "St" means State; anywhere else it means Saint
            t = "state" if i == len(toks) - 1 else "saint"
        elif t == "ste":
            t = "saint"
        elif t in _TOKEN_MAP:
            t = _TOKEN_MAP[t]
        if t in _DROP_TOKENS:
            # never drop the only token ("The Citadel" -> citadel is fine,
            # but a bare "U" would vanish entirely)
            if len(toks) > 1:
                continue
        out.append(t)
    return "".join(out)


# mascot words that are safe to strip from a trailing position when the head
# of the string already matches an ESPN location.  Used only by the
# nickname-stripping variant generator, never by normalize_team itself.
def strip_trailing_mascot(name: str, mascots: set[str]) -> list[str]:
    """Prefixes of ``name`` with a trailing run of mascot words removed.

    Only strips words that are known ESPN mascot words, so ``Arizona State``
    keeps its ``State`` while ``Alabama Crimson Tide`` yields ``Alabama``.
    """
    words = str(name).split()
    out = []
    for k in range(1, min(5, len(words))):
        tail = [_mascot_key(w) for w in words[len(words) - k:]]
        if all(w and w in mascots for w in tail):
            out.append(" ".join(words[: len(words) - k]))
    return out


def _mascot_key(word: str) -> str:
    """Fold a single word for mascot comparison (apostrophes, accents, case)."""
    w = strip_accents(html.unescape(str(word))).lower()
    return re.sub(r"[^a-z0-9]", "", w)


# --------------------------------------------------------------------------
# ESPN spine
# --------------------------------------------------------------------------


class EspnSpine:
    """ESPN team universe + normalized-name index."""

    def __init__(self) -> None:
        self.teams = self._load_teams()
        self.d1_seasons = self._load_d1_seasons()
        self.universe = self._load_universe()
        self.mascots = {
            _mascot_key(w)
            for m in self.teams["mascot"].dropna().unique()
            for w in str(m).split()
        } - {""}
        self.index, self.ambiguous = self._build_index()
        self.universe_index = self._build_universe_index()

    # -- loaders ----------------------------------------------------------
    @staticmethod
    def _load_teams() -> pd.DataFrame:
        frames = []
        for f in sorted(glob.glob(str(RAW / "teams_*.parquet"))):
            d = pd.read_parquet(f)
            frames.append(d[["team_id", "display_name", "short_name",
                             "abbreviation", "location", "mascot",
                             "conference", "season"]])
        api = pd.read_parquet(RAW / "espn_api" / "teams.parquet")
        api = api[["team_id", "display_name", "short_name", "abbreviation",
                   "location", "mascot", "conference", "slug"]].copy()
        api["season"] = 9999
        frames.append(api)
        # ESPN standings carry historical display names back to 2003
        for f in sorted(glob.glob(str(RAW / "espn_api" / "standings_*.parquet"))):
            d = pd.read_parquet(f, columns=["team_id", "team", "season"])
            d = d.dropna(subset=["team_id"])
            d = d.rename(columns={"team": "display_name"})
            d["season"] = d["season"].astype(int) - 10000  # keep agg "last" on real rows
            frames.append(d)
        all_t = pd.concat(frames, ignore_index=True)
        all_t["team_id"] = all_t["team_id"].astype("int64")
        agg = (
            all_t.sort_values("season")
            .groupby("team_id")
            .agg(
                display_name=("display_name", "last"),
                short_name=("short_name", "last"),
                abbreviation=("abbreviation", "last"),
                location=("location", "last"),
                mascot=("mascot", "last"),
                conference=("conference", "last"),
                slug=("slug", "last") if "slug" in all_t else ("display_name", "last"),
            )
            .reset_index()
        )
        # every historical spelling, for the name index
        spellings: dict[int, set[str]] = defaultdict(set)
        for col in ("display_name", "short_name", "location", "abbreviation", "slug"):
            if col not in all_t.columns:
                continue
            for tid, v in zip(all_t["team_id"], all_t[col]):
                if isinstance(v, str) and v:
                    spellings[int(tid)].add(v)
        agg["spellings"] = agg["team_id"].map(lambda t: sorted(spellings[t]))
        return agg

    @staticmethod
    def _load_d1_seasons() -> dict[int, set[int]]:
        """season -> set of ESPN team ids that were D1 that season."""
        out: dict[int, set[int]] = {}
        for f in sorted(glob.glob(str(RAW / "teams_*.parquet"))):
            season = int(re.search(r"teams_(\d{4})", f).group(1))
            d = pd.read_parquet(f, columns=["team_id"])
            out[season] = set(d["team_id"].astype("int64"))
        # ESPN standings fill the pre-2010 seasons that teams_*.parquet lacks
        for f in sorted(glob.glob(str(RAW / "espn_api" / "standings_*.parquet"))):
            season = int(re.search(r"standings_(\d{4})", f).group(1))
            if season in out:
                continue
            d = pd.read_parquet(f, columns=["team_id"])
            out[season] = set(d["team_id"].dropna().astype("int64"))
        return out

    @staticmethod
    def _load_universe() -> pd.DataFrame:
        """Every ESPN team id ever seen in a schedule, D1 or not."""
        rows: dict[int, dict] = {}
        for f in sorted(glob.glob(str(RAW / "schedule_*.parquet"))):
            d = pd.read_parquet(
                f,
                columns=["season", "home_id", "home_location", "home_display_name",
                         "away_id", "away_location", "away_display_name"],
            )
            for side in ("home", "away"):
                sub = d[[f"{side}_id", f"{side}_location", f"{side}_display_name"]]
                for tid, loc, dn in sub.itertuples(index=False):
                    try:
                        tid = int(tid)
                    except (TypeError, ValueError):
                        continue
                    if tid <= 0:
                        continue
                    rows.setdefault(tid, {"team_id": tid, "location": loc,
                                          "display_name": dn})
        return pd.DataFrame(rows.values())

    # -- index ------------------------------------------------------------
    def _build_index(self) -> tuple[dict[str, int], dict[str, set[int]]]:
        buckets: dict[str, set[int]] = defaultdict(set)
        for row in self.teams.itertuples(index=False):
            variants = set(row.spellings)
            variants.add(row.display_name)
            if isinstance(row.display_name, str) and isinstance(row.location, str):
                if row.display_name.startswith(row.location):
                    variants.add(row.location)
            for v in list(variants):
                if not isinstance(v, str):
                    continue
                for head in strip_trailing_mascot(v, self.mascots):
                    variants.add(head)
            for v in variants:
                k = normalize_team(v)
                if k:
                    buckets[k].add(int(row.team_id))
        index = {k: next(iter(v)) for k, v in buckets.items() if len(v) == 1}
        ambiguous = {k: v for k, v in buckets.items() if len(v) > 1}
        return index, ambiguous

    def _build_universe_index(self) -> dict[str, int]:
        buckets: dict[str, set[int]] = defaultdict(set)
        for row in self.universe.itertuples(index=False):
            for v in (row.location, row.display_name):
                if not isinstance(v, str):
                    continue
                cands = {v, *strip_trailing_mascot(v, self.mascots)}
                for c in cands:
                    k = normalize_team(c)
                    if k:
                        buckets[k].add(int(row.team_id))
        return {k: next(iter(v)) for k, v in buckets.items() if len(v) == 1}

    # -- lookup -----------------------------------------------------------
    def lookup(self, name: str) -> int | None:
        hit = self.index.get(normalize_team(name))
        if hit is not None:
            return hit
        # sources that append a nickname ("Colorado St Rams", "Duke Blue
        # Devils"): peel known mascot words off the tail and retry
        for head in strip_trailing_mascot(str(name), self.mascots):
            hit = self.index.get(normalize_team(head))
            if hit is not None:
                return hit
        return None

    def lookup_universe(self, name: str) -> int | None:
        hit = self.lookup(name)
        if hit is not None:
            return hit
        k = normalize_team(name)
        hit = self.universe_index.get(k)
        if hit is not None:
            return hit
        for head in strip_trailing_mascot(str(name), self.mascots):
            hit = self.universe_index.get(normalize_team(head))
            if hit is not None:
                return hit
        return None

    def is_d1(self, team_id: int, season: int | None = None) -> bool:
        if season is not None and season in self.d1_seasons:
            return team_id in self.d1_seasons[season]
        return any(team_id in s for s in self.d1_seasons.values())

    def candidates(self, name: str, n: int = 6, cutoff: float = 0.72) -> list[int]:
        """Fuzzy candidate *generator* -- never an accepted match on its own."""
        k = normalize_team(name)
        if not k:
            return []
        keys = difflib.get_close_matches(k, list(self.index), n=n, cutoff=cutoff)
        return [self.index[x] for x in keys]

    def name_of(self, team_id: int) -> str:
        hit = self.teams[self.teams.team_id == team_id]
        if len(hit):
            return str(hit.iloc[0].display_name)
        hit = self.universe[self.universe.team_id == team_id]
        if len(hit):
            return str(hit.iloc[0].display_name)
        return f"<espn {team_id}>"


# --------------------------------------------------------------------------
# alias overrides
# --------------------------------------------------------------------------


def load_aliases() -> dict:
    if ALIAS_PATH.exists():
        with open(ALIAS_PATH) as fh:
            return json.load(fh)
    return {}


class Aliases:
    """Manual overrides, keyed by source then normalized name."""

    def __init__(self) -> None:
        raw = load_aliases()
        self.global_: dict[str, int | None] = {
            normalize_team(k): v for k, v in raw.get("_global", {}).items()
        }
        self.by_source: dict[str, dict[str, int | None]] = {
            src: {normalize_team(k): v for k, v in tbl.items()}
            for src, tbl in raw.items()
            if not src.startswith("_")
        }
        self.non_d1: set[str] = {
            normalize_team(k) for k in raw.get("_non_d1", [])
        }
        #: programs that really were D1 but have no ESPN team id at all
        #: (defunct before ESPN's coverage starts) --- excluded, not failed
        self.no_espn: set[str] = {
            normalize_team(k) for k in raw.get("_no_espn_id", [])
        }
        self.notes: dict = raw.get("_notes", {})

    def get(self, source: str, name: str,
            mascots: set[str] | None = None) -> tuple[int | None, str | bool]:
        """Return (espn_team_id, declaration) -- declaration is False when the
        name is not in the table, else "alias" / "non_d1" / "no_espn_id".

        Tries the name as given, then with trailing mascot words peeled off,
        so one alias entry covers ``Grambling St.`` and On3's
        ``Grambling State Tigers`` alike.
        """
        forms = [name]
        if mascots:
            forms += strip_trailing_mascot(str(name), mascots)
        tbl = self.by_source.get(source, {})
        for form in forms:
            k = normalize_team(form)
            if not k:
                continue
            if k in tbl:
                return tbl[k], ("non_d1" if tbl[k] is None else "alias")
            if k in self.global_:
                v = self.global_[k]
                return v, ("non_d1" if v is None else "alias")
            if k in self.non_d1:
                return None, "non_d1"
            if k in self.no_espn:
                return None, "no_espn_id"
        return None, False


# --------------------------------------------------------------------------
# (date, score) evidence index --- the deterministic verifier
# --------------------------------------------------------------------------


def espn_game_index() -> pd.DataFrame:
    """ESPN games as (date, score_hi, score_lo) -> the two team ids."""
    frames = []
    for f in sorted(glob.glob(str(RAW / "schedule_*.parquet"))):
        d = pd.read_parquet(
            f,
            columns=["season", "game_date", "home_id", "away_id",
                     "home_score", "away_score"],
        )
        d = d.dropna(subset=["home_score", "away_score", "game_date"])
        frames.append(d)
    g = pd.concat(frames, ignore_index=True)
    g["game_date"] = pd.to_datetime(g["game_date"]).dt.date
    g["home_id"] = pd.to_numeric(g["home_id"], errors="coerce")
    g["away_id"] = pd.to_numeric(g["away_id"], errors="coerce")
    g = g.dropna(subset=["home_id", "away_id"])
    g["home_id"] = g["home_id"].astype("int64")
    g["away_id"] = g["away_id"].astype("int64")
    g["home_score"] = g["home_score"].astype(float).astype("int64")
    g["away_score"] = g["away_score"].astype(float).astype("int64")
    return g


class GameEvidence:
    """Vote-counting matcher.

    A source team key wins an ESPN team id only when its *games* line up with
    that id by (date, unordered score pair).  Orientation inside the matched
    game is settled by which side carries which score, so a source's home/away
    convention never matters.  Keys whose (date, score pair) is not unique in
    the ESPN schedule are skipped rather than guessed.
    """

    def __init__(self, games: pd.DataFrame | None = None) -> None:
        self.games = espn_game_index() if games is None else games
        self._idx: dict[tuple, list[tuple[int, int, int, int]]] = defaultdict(list)
        for r in self.games.itertuples(index=False):
            key = (r.game_date, min(r.home_score, r.away_score),
                   max(r.home_score, r.away_score))
            self._idx[key].append((r.home_id, r.home_score, r.away_id, r.away_score))

    def tally(self, rows) -> dict[object, Counter]:
        """rows = iterable of (date, key_a, score_a, key_b, score_b)."""
        votes: dict[object, Counter] = defaultdict(Counter)
        for date, ka, sa, kb, sb in rows:
            if sa == sb or date is None:
                continue
            hits = self._idx.get((date, min(sa, sb), max(sa, sb)), [])
            if len(hits) != 1:
                continue  # ambiguous evidence -> no vote
            hid, hsc, aid, _asc = hits[0]
            if hsc == sa:
                votes[ka][hid] += 1
                votes[kb][aid] += 1
            else:
                votes[ka][aid] += 1
                votes[kb][hid] += 1
        return votes



# --------------------------------------------------------------------------
# resolution
# --------------------------------------------------------------------------

def _vote_winner(counter: Counter) -> tuple[int | None, int, float]:
    if not counter:
        return None, 0, 0.0
    top, cnt = counter.most_common(1)[0]
    return top, cnt, cnt / sum(counter.values())


def resolve(spine: EspnSpine, aliases: Aliases, source: str, key: str,
            name: str, votes: Counter | None) -> tuple[int | None, str, str]:
    """Combine manual alias, exact name and (date, score) votes.

    Returns ``(espn_team_id, match_method, confidence)``.  ``espn_team_id`` is
    None when nothing resolved, or when the key is a declared non-D1 team.
    """
    votes = votes or Counter()
    top, cnt, share = _vote_winner(votes)
    strong = top is not None and ((cnt >= 3 and share >= 0.8) or
                                  (cnt >= 2 and share == 1.0))
    aid, declared = aliases.get(source, key, spine.mascots)
    if declared:
        if aid is None:
            return None, declared, "high"   # non_d1 / no_espn_id
        return aid, "alias", "high"
    exact = spine.lookup_universe(name)
    if exact is not None and top is not None:
        if exact == top:
            return exact, "exact_name+games", "high"
        # evidence beats spelling --- this is how the NCAA "Miami" (= Miami OH,
        # its "(OH)" having leaked into the record column) trap gets caught
        if strong:
            return top, "games", "high"
        if share == 1.0:
            return top, "games_over_name", "medium"
        return exact, "exact_name", "high"
    if exact is not None:
        return exact, "exact_name", "high"
    if strong:
        return top, "games", "high"
    if top is not None:
        # unanimous but thin: accept only if a fuzzy candidate agrees
        if share == 1.0 and top in spine.candidates(name, n=5, cutoff=0.60):
            return top, "fuzzy+games", "high"
        if share == 1.0:
            return top, "games_weak", "medium"
    return None, "unmatched", "none"


# --------------------------------------------------------------------------
# emit helper
# --------------------------------------------------------------------------


class TeamRows:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, source, source_id, source_name, espn_team_id,
            season_first, season_last, match_method, confidence):
        self.rows.append(
            {
                "source": source,
                "source_id": None if source_id is None else str(source_id),
                "source_name": None if source_name is None else str(source_name),
                "espn_team_id": None if espn_team_id is None else int(espn_team_id),
                "season_first": None if season_first is None else int(season_first),
                "season_last": None if season_last is None else int(season_last),
                "match_method": match_method,
                "confidence": confidence,
            }
        )

    def frame(self) -> pd.DataFrame:
        df = pd.DataFrame(self.rows, columns=TEAM_COLUMNS)
        df["espn_team_id"] = df["espn_team_id"].astype("Int64")
        df["season_first"] = df["season_first"].astype("Int64")
        df["season_last"] = df["season_last"].astype("Int64")
        return df


def _season_of(path: str) -> int:
    return int(re.search(r"(\d{4})\.parquet$", path).group(1))


def _emit(out: TeamRows, spine: EspnSpine, aliases: Aliases, source: str,
          keys: dict, votes: dict[object, Counter] | None = None) -> None:
    """``keys`` maps source_key -> {"id":…, "name":…, "seasons": set[int]}."""
    votes = votes or {}
    for key, meta in sorted(keys.items(), key=lambda kv: str(kv[0])):
        seasons = meta.get("seasons") or set()
        tid, method, conf = resolve(
            spine, aliases, source, meta.get("alias_key", meta["name"]),
            meta["name"], votes.get(key),
        )
        out.add(source, meta.get("id"), meta["name"], tid,
                min(seasons) if seasons else None,
                max(seasons) if seasons else None, method, conf)


# --------------------------------------------------------------------------
# TEAM builders, one per source
# --------------------------------------------------------------------------


def build_espn(out: TeamRows, spine: EspnSpine, aliases: Aliases, ev) -> None:
    """The spine itself, so the file is self-describing."""
    seasons = defaultdict(set)
    for season, ids in spine.d1_seasons.items():
        for t in ids:
            seasons[t].add(season)
    for row in spine.teams.itertuples(index=False):
        s = seasons.get(int(row.team_id), set())
        out.add("espn", int(row.team_id), row.display_name, int(row.team_id),
                min(s) if s else None, max(s) if s else None, "source_id", "high")


def build_torvik(out: TeamRows, spine: EspnSpine, aliases: Aliases,
                 ev: GameEvidence) -> None:
    keys: dict[str, dict] = {}
    pats = ["torvik/team_results_*.parquet", "torvik/rosters_*.parquet"]
    for pat in pats:
        for f in sorted(glob.glob(str(RAW / pat))):
            season = _season_of(f)
            for t in pd.read_parquet(f, columns=["team"]).team.dropna().unique():
                if not str(t).strip():
                    continue
                keys.setdefault(t, {"id": None, "name": t, "seasons": set()})
                keys[t]["seasons"].add(season)
    rows = []
    for f in sorted(glob.glob(str(RAW / "torvik" / "schedule_*.parquet"))):
        d = pd.read_parquet(f, columns=["game_date", "team1", "t1pts",
                                        "team2", "t2pts"]).dropna()
        d["game_date"] = pd.to_datetime(d["game_date"]).dt.date
        for r in d.itertuples(index=False):
            rows.append((r.game_date, r.team1, int(r.t1pts), r.team2, int(r.t2pts)))
    _emit(out, spine, aliases, "torvik", keys, ev.tally(rows))


def build_ncaa(out: TeamRows, spine: EspnSpine, aliases: Aliases,
               ev: GameEvidence) -> None:
    """NCAA team ids are era-specific namespaces, so key on the id."""
    keys: dict[int, dict] = {}
    names: dict[int, Counter] = defaultdict(Counter)
    rows = []
    for f in sorted(glob.glob(str(RAW / "ncaa" / "games_*.parquet"))):
        d = pd.read_parquet(f)
        d = d.dropna(subset=["away_score", "home_score", "date"])
        d["d"] = pd.to_datetime(d["date"]).dt.date
        for r in d.itertuples(index=False):
            for tid, nm in ((int(r.away_team_id), r.away_team),
                            (int(r.home_team_id), r.home_team)):
                keys.setdefault(tid, {"id": tid, "name": "", "seasons": set()})
                keys[tid]["seasons"].add(int(r.season))
                names[tid][html.unescape(str(nm))] += 1
            rows.append((r.d, int(r.away_team_id), int(r.away_score),
                         int(r.home_team_id), int(r.home_score)))
    for tid in keys:
        keys[tid]["name"] = names[tid].most_common(1)[0][0]
    _emit(out, spine, aliases, "ncaa", keys, ev.tally(rows))


def build_massey(out: TeamRows, spine: EspnSpine, aliases: Aliases, ev) -> None:
    """Massey names, resolved by spelling only.

    Massey has no game table and no team id, so there is no (date, score)
    evidence here.  Its W-L record is *not* a usable verifier --- end-of-season
    records are shared by dozens of teams, so a record "match" is coincidence
    (an earlier version voted on records and put Boston College, Northern Iowa
    and Tennessee Tech on the wrong ids).  Verification is therefore done
    out-of-band, by conference agreement, in ``audit()``.
    """
    m = pd.read_parquet(RAW / "ratings" / "massey_consensus.parquet",
                        columns=["season", "team", "conf"])
    m["clean"] = m["team"].map(clean_massey_name)
    keys: dict[str, dict] = {}
    for t, season in zip(m["clean"], m["season"]):
        keys.setdefault(t, {"id": None, "name": t, "seasons": set()})
        keys[t]["seasons"].add(int(season))
    _emit(out, spine, aliases, "massey", keys)


def clean_massey_name(raw) -> str:
    """Undo Massey's fixed-width padding artefacts (a stray trailing ``I``)."""
    s = re.sub(r"\s+", " ", str(raw)).strip()
    return re.sub(r"\s+I$", "", s).strip()


def build_kenpom(out: TeamRows, spine: EspnSpine, aliases: Aliases, ev) -> None:
    """Reuse hoopR's published kenpom->ESPN crosswalk, but verify it.

    Each of its 398 rows is re-derived independently by name; where both
    methods resolve they agree 100%, so the 29 rows only the crosswalk can
    place (``Morris Brown``, ``Birmingham Southern``, ``Southwest Texas St.``)
    are taken on its authority.  A ``source_id_conflict`` row would mean the
    published crosswalk and our normalizer disagree --- there are none.
    """
    kp = pd.read_parquet(RAW / "ratings" / "kenpom_team_crosswalk.parquet")
    for r in kp.itertuples(index=False):
        tid = int(r.espn_team_id)
        mine = spine.lookup(r.kenpom_team)
        if mine == tid:
            method, conf = "source_id+exact_name", "high"
        elif mine is None:
            method, conf = "source_id", "high"
        else:
            method, conf = "source_id_conflict", "medium"
        out.add("kenpom", None, r.kenpom_team, tid,
                int(r.first_year), int(r.last_year), method, conf)
    # the unofficial ratings table reuses kenpom spellings; anything it adds
    # beyond the crosswalk is resolved by name
    known = {normalize_team(x) for x in kp.kenpom_team}
    kr = pd.read_parquet(RAW / "ratings" / "kenpom_ratings.parquet",
                         columns=["season", "team"])
    extra: dict[str, dict] = {}
    for t, season in zip(kr["team"], kr["season"]):
        if normalize_team(t) in known:
            continue
        extra.setdefault(t, {"id": None, "name": t, "seasons": set()})
        extra[t]["seasons"].add(int(season))
    _emit(out, spine, aliases, "kenpom", extra)


def build_cbbd(out: TeamRows, spine: EspnSpine, aliases: Aliases, ev) -> None:
    """CBBD ships ESPN's id in ``sourceId`` --- a free, exact crosswalk."""
    cb = pd.read_parquet(RAW / "cbbd" / "teams.parquet")
    cb["sid"] = pd.to_numeric(cb["sourceId"], errors="coerce")
    seasons: dict[int, set[int]] = defaultdict(set)
    dirf = RAW / "cbbd" / "teams_directory.parquet"
    if dirf.exists():
        dd = pd.read_parquet(dirf)
        for r in dd.itertuples(index=False):
            seasons[int(r.id)].add(int(r.season))
    for f in sorted(glob.glob(str(RAW / "cbbd" / "ratings_*.parquet"))):
        d = pd.read_parquet(f, columns=["season", "teamId"])
        for tid, season in zip(d["teamId"], d["season"]):
            seasons[int(tid)].add(int(season))
    for r in cb.itertuples(index=False):
        tid = int(r.id)
        s = seasons.get(tid, set())
        espn = None if pd.isna(r.sid) else int(r.sid)
        name = r.school
        if espn is None:
            espn, method, conf = resolve(spine, aliases, "cbbd", name, name, None)
        else:
            method = ("source_id+exact_name" if spine.lookup(name) == espn
                      else "source_id")
            conf = "high"
        out.add("cbbd", tid, name, espn,
                min(s) if s else None, max(s) if s else None, method, conf)


def build_sbro(out: TeamRows, spine: EspnSpine, aliases: Aliases,
               ev: GameEvidence) -> None:
    keys: dict[str, dict] = {}
    rows = []
    for f in sorted(glob.glob(str(RAW / "lines" / "sbro_*.parquet"))):
        d = pd.read_parquet(f, columns=["season", "date", "road_team",
                                        "home_team", "road_score", "home_score"])
        for r in d.itertuples(index=False):
            for nm in (r.road_team, r.home_team):
                if not isinstance(nm, str):
                    continue
                keys.setdefault(nm, {"id": None, "name": nm, "seasons": set()})
                keys[nm]["seasons"].add(int(r.season))
            if pd.isna(r.road_score) or pd.isna(r.home_score) or pd.isna(r.date):
                continue
            rows.append((pd.Timestamp(r.date).date(), r.road_team,
                         int(r.road_score), r.home_team, int(r.home_score)))
    _emit(out, spine, aliases, "sbro", keys, ev.tally(rows))


def build_theodds(out: TeamRows, spine: EspnSpine, aliases: Aliases,
                  ev: GameEvidence) -> None:
    t = pd.read_parquet(RAW / "lines" / "theodds_current.parquet")
    keys: dict[str, dict] = {}
    season = 2027
    for nm in set(t["home_team"].dropna()) | set(t["away_team"].dropna()):
        keys[nm] = {"id": None, "name": nm, "seasons": {season}}
    _emit(out, spine, aliases, "theodds", keys)


def _recruit_team_keys(files: str, col: str, season_col: str) -> dict[str, dict]:
    keys: dict[str, dict] = {}
    for f in sorted(glob.glob(files)):
        d = pd.read_parquet(f)
        if col not in d.columns:
            continue
        for nm, season in zip(d[col], d[season_col]):
            if not isinstance(nm, str) or not nm.strip():
                continue
            keys.setdefault(nm, {"id": None, "name": nm, "seasons": set()})
            keys[nm]["seasons"].add(int(season))
    return keys


def build_recruiting(out: TeamRows, spine: EspnSpine, aliases: Aliases, ev) -> None:
    rec = str(RAW / "recruiting")
    # On3: team rankings carry an org key; commits carry the long name
    keys: dict[str, dict] = {}
    for f in sorted(glob.glob(f"{rec}/on3_team_rankings_*.parquet")):
        d = pd.read_parquet(f)
        for r in d.itertuples(index=False):
            nm = r.team_full if isinstance(r.team_full, str) else r.team
            keys.setdefault(nm, {"id": str(r.on3_org_key), "name": nm,
                                 "seasons": set()})
            keys[nm]["seasons"].add(int(r.class_year))
    _emit(out, spine, aliases, "on3_team", keys)

    _emit(out, spine, aliases, "on3_commit",
          _recruit_team_keys(f"{rec}/on3_player_rankings_*.parquet",
                             "committed_to", "class_year"))
    _emit(out, spine, aliases, "247_team",
          _recruit_team_keys(f"{rec}/team_rankings_*.parquet",
                             "team", "class_year"))
    _emit(out, spine, aliases, "247_commit",
          _recruit_team_keys(f"{rec}/player_rankings_*.parquet",
                             "committed_to", "class_year"))
    portal: dict[str, dict] = {}
    for col in ("from_school", "to_school"):
        for nm, meta in _recruit_team_keys(f"{rec}/portal_*.parquet", col,
                                           "class_year").items():
            portal.setdefault(nm, {"id": None, "name": nm, "seasons": set()})
            portal[nm]["seasons"] |= meta["seasons"]
    _emit(out, spine, aliases, "247_portal", portal)

    draft = pd.read_parquet(RAW / "recruiting" / "nba_draft.parquet")
    dk: dict[str, dict] = {}
    for nm, yr in zip(draft["school"], draft["year"]):
        if not isinstance(nm, str) or not nm.strip():
            continue
        dk.setdefault(nm, {"id": None, "name": nm, "seasons": set()})
        dk[nm]["seasons"].add(int(yr))
    _emit(out, spine, aliases, "nba_draft_school", dk)


TEAM_BUILDERS = {
    "espn": build_espn,
    "torvik": build_torvik,
    "ncaa": build_ncaa,
    "massey": build_massey,
    "kenpom": build_kenpom,
    "cbbd": build_cbbd,
    "sbro": build_sbro,
    "theodds": build_theodds,
    "recruiting": build_recruiting,
}


def build_teams(verbose: bool = True) -> pd.DataFrame:
    spine = EspnSpine()
    aliases = Aliases()
    ev = GameEvidence()
    out = TeamRows()
    for name, fn in TEAM_BUILDERS.items():
        fn(out, spine, aliases, ev)
        if verbose:
            print(f"  [teams] {name:12} rows={len(out.rows)}", file=sys.stderr)
    df = out.frame()
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "teams.parquet", index=False)
    return df


def team_map(df: pd.DataFrame | None = None) -> dict[tuple[str, str], int]:
    """(source, source_key) -> espn_team_id, for the player joins."""
    if df is None:
        df = pd.read_parquet(OUT / "teams.parquet")
    out: dict[tuple[str, str], int] = {}
    for r in df.dropna(subset=["espn_team_id"]).itertuples(index=False):
        tid = int(r.espn_team_id)
        if r.source_name:
            out[(r.source, normalize_team(r.source_name))] = tid
        if r.source_id:
            out[(r.source, str(r.source_id))] = tid
    return out


# --------------------------------------------------------------------------
# player names
# --------------------------------------------------------------------------

_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def normalize_player(raw: str | None) -> str:
    """``MOODY,AANEN`` / ``Aanen Moody`` / ``Kevin McCullar Jr.`` -> comparable.

    Legacy NCAA play-by-play writes ``LAST,FIRST`` upper case while every
    other source writes a display name, so a comma flips the halves.  Returns
    ``"first last"`` with accents, punctuation and generational suffixes gone.
    """
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    s = strip_accents(html.unescape(str(raw)))
    s = re.sub(r"[‘’'`.]", "", s)
    if "," in s:
        last, _, first = s.partition(",")
        s = f"{first} {last}"
    s = re.sub(r"[^A-Za-z0-9 ]+", " ", s).lower()
    toks = [t for t in s.split() if t and t not in _SUFFIXES]
    return " ".join(toks)


class PlayerRows:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, source, source_id, source_name, espn_player_id, espn_team_id,
            season, match_method, confidence, source_alt_id=None):
        self.rows.append(
            {
                "source": source,
                "source_id": None if source_id is None else str(source_id),
                "source_alt_id": (None if source_alt_id is None
                                  else str(source_alt_id)),
                "source_name": None if source_name is None else str(source_name),
                "espn_player_id": (None if espn_player_id is None
                                   else int(espn_player_id)),
                "espn_team_id": None if espn_team_id is None else int(espn_team_id),
                "season": None if season is None else int(season),
                "match_method": match_method,
                "confidence": confidence,
            }
        )

    def frame(self) -> pd.DataFrame:
        df = pd.DataFrame(self.rows, columns=PLAYER_COLUMNS)
        for c in ("espn_player_id", "espn_team_id", "season"):
            df[c] = df[c].astype("Int64")
        return df


def espn_player_index() -> dict[tuple[int, int, str], set[int]]:
    """(season, espn_team_id, normalized name) -> espn athlete ids."""
    idx: dict[tuple[int, int, str], set[int]] = defaultdict(set)
    for f in sorted(glob.glob(str(RAW / "player_box_*.parquet"))):
        d = pd.read_parquet(f, columns=["season", "athlete_id",
                                        "athlete_display_name", "team_id"])
        d = d.dropna(subset=["athlete_id", "team_id"])
        d = d.drop_duplicates(["season", "athlete_id", "team_id"])
        for r in d.itertuples(index=False):
            idx[(int(r.season), int(r.team_id),
                 normalize_player(r.athlete_display_name))].add(int(r.athlete_id))
    for f in sorted(glob.glob(str(RAW / "rosters_*.parquet"))):
        d = pd.read_parquet(f, columns=["season", "team_id", "athlete_id",
                                        "display_name"])
        d = d.dropna(subset=["athlete_id", "team_id"])
        for r in d.itertuples(index=False):
            idx[(int(r.season), int(r.team_id),
                 normalize_player(r.display_name))].add(int(r.athlete_id))
    return idx


def _join_players(out: PlayerRows, source: str, records, pidx, *,
                  method: str = "season_team_name") -> dict[str, int]:
    """``records`` = iterable of (source_id, name, season, espn_team_id[, alt])."""
    stats = Counter()
    for rec in records:
        sid, name, season, tid = rec[:4]
        alt = rec[4] if len(rec) > 4 else None
        stats["total"] += 1
        if tid is None or season is None:
            out.add(source, sid, name, None, tid, season, "no_team", "none", alt)
            stats["no_team"] += 1
            continue
        hits = pidx.get((int(season), int(tid), normalize_player(name)), set())
        if len(hits) == 1:
            out.add(source, sid, name, next(iter(hits)), tid, season,
                    method, "high", alt)
            stats["matched"] += 1
        elif len(hits) > 1:
            out.add(source, sid, name, None, tid, season, "ambiguous_name",
                    "none", alt)
            stats["ambiguous"] += 1
        else:
            out.add(source, sid, name, None, tid, season, "unmatched", "none",
                    alt)
            stats["unmatched"] += 1
    return stats


def build_players_torvik(out: PlayerRows, pidx, tmap) -> None:
    for f in sorted(glob.glob(str(RAW / "torvik" / "rosters_*.parquet"))):
        season = _season_of(f)
        d = pd.read_parquet(f, columns=["player_id", "player_name", "team"])
        recs = ((r.player_id, r.player_name, season,
                 tmap.get(("torvik", normalize_team(r.team))))
                for r in d.itertuples(index=False))
        _join_players(out, "torvik", recs, pidx)


def build_players_on3(out: PlayerRows, pidx, tmap) -> None:
    """On3 embeds each service's own player id --- no name matching needed.

    ``espn_id`` is ESPN's *recruiting-database* id, a different namespace from
    the athlete ids in ESPN's box scores (only 161 of 4,177 collide, by
    coincidence), so it is emitted under its own source label.
    """
    for f in sorted(glob.glob(str(RAW / "recruiting" /
                                  "on3_player_rankings_*.parquet"))):
        d = pd.read_parquet(f)
        for r in d.itertuples(index=False):
            tid = tmap.get(("on3_commit", normalize_team(r.committed_to)))
            season = int(r.class_year)
            eid = None
            if isinstance(r.espn_id, str) and r.espn_id.strip().isdigit():
                eid = int(r.espn_id)
            elif isinstance(r.espn_id, (int,)) and not pd.isna(r.espn_id):
                eid = int(r.espn_id)
            out.add("on3_recruit", r.on3_key, r.player, eid, tid, season,
                    "embedded_espn_recruiting_id" if eid else "no_espn_id",
                    "high" if eid else "none", r.id_247)
        # the same players, joined to ESPN *athlete* ids by name on the team
        # they committed to, in their freshman season (class_year + 1)
        recs = ((r.on3_key, r.player, int(r.class_year) + 1,
                 tmap.get(("on3_commit", normalize_team(r.committed_to))))
                for r in d.itertuples(index=False))
        _join_players(out, "on3_recruit_athlete", recs, pidx,
                      method="commit_team_name")


def build_players_247(out: PlayerRows, pidx, tmap) -> None:
    rec = RAW / "recruiting"
    for f in sorted(glob.glob(str(rec / "player_rankings_*.parquet"))):
        d = pd.read_parquet(f)
        recs = ((r.player_id, r.player, int(r.class_year) + 1,
                 tmap.get(("247_commit", normalize_team(r.committed_to))))
                for r in d.itertuples(index=False))
        _join_players(out, "247_recruit", recs, pidx, method="commit_team_name")
    for f in sorted(glob.glob(str(rec / "portal_*.parquet"))):
        d = pd.read_parquet(f)
        recs = ((r.player_id, r.player, int(r.class_year),
                 tmap.get(("247_portal", normalize_team(r.from_school))))
                for r in d.itertuples(index=False))
        _join_players(out, "247_portal", recs, pidx, method="from_team_name")


def build_players_cbbd(out: PlayerRows, pidx, tmap) -> None:
    """CBBD player keys.

    ``recruiting_players`` / ``portal`` carry ``sourceId``, which is the **247
    composite** player id (verified: Cooper Flagg = 46129443 in both), *not* an
    ESPN id --- so those rows are emitted as a cbbd<->247 bridge.  The lineup
    and substitution samples carry only CBBD's own ``athleteId``, which is
    mapped by (season, team, name).
    """
    def _cbbd_team(v):
        if pd.isna(v):
            return None
        return tmap.get(("cbbd", str(int(v))))

    for f in sorted(glob.glob(str(RAW / "cbbd" /
                                  "recruiting_players_*.parquet"))):
        d = pd.read_parquet(f)
        recs = ((r.athleteId, r.name, int(r.year) + 1,
                 _cbbd_team(r.committedTo_id), r.sourceId)
                for r in d.itertuples(index=False))
        _join_players(out, "cbbd_recruit", recs, pidx,
                      method="commit_team_name")
    for f in sorted(glob.glob(str(RAW / "cbbd" / "portal_*.parquet"))):
        d = pd.read_parquet(f)
        recs = ((r.id, f"{r.firstName} {r.lastName}", int(r.year),
                 _cbbd_team(r.origin_id), r.sourceId)
                for r in d.itertuples(index=False))
        _join_players(out, "cbbd_portal", recs, pidx,
                      method="from_team_name")
    subs = RAW / "cbbd" / "subs_sample.parquet"
    if subs.exists():
        d = pd.read_parquet(subs).drop_duplicates(
            ["athleteId", "teamId", "probe_season"])
        recs = ((r.athleteId, r.athlete, int(r.probe_season),
                 _cbbd_team(r.teamId))
                for r in d.itertuples(index=False)
                if not pd.isna(r.probe_season))
        _join_players(out, "cbbd_athlete", recs, pidx)


def build_players_ncaa(out: PlayerRows, pidx, tmap) -> None:
    """NCAA box-score players for the sampled seasons (2026, 2019)."""
    for f in sorted(glob.glob(str(RAW / "ncaa" / "box_*.parquet"))):
        season = _season_of(f)
        d = pd.read_parquet(f, columns=["player", "team_id", "is_team",
                                        "jersey"])
        # drop the pseudo-players: the "TEAM" rebound row (is_team) and the
        # team-totals row, which carries the team name and a blank jersey
        d = d[~d["is_team"].fillna(False)]
        d = d[d["jersey"].fillna("").astype(str).str.strip() != ""]
        d = d.drop_duplicates(["player", "team_id"])
        recs = ((None, r.player, season, tmap.get(("ncaa", str(int(r.team_id)))))
                for r in d.itertuples(index=False))
        _join_players(out, "ncaa", recs, pidx)


PLAYER_BUILDERS = {
    "torvik": build_players_torvik,
    "on3": build_players_on3,
    "247": build_players_247,
    "cbbd": build_players_cbbd,
    "ncaa": build_players_ncaa,
}


def build_players(verbose: bool = True) -> pd.DataFrame:
    tmap = team_map()
    pidx = espn_player_index()
    if verbose:
        print(f"  [players] espn index keys={len(pidx)}", file=sys.stderr)
    out = PlayerRows()
    for name, fn in PLAYER_BUILDERS.items():
        fn(out, pidx, tmap)
        if verbose:
            print(f"  [players] {name:10} rows={len(out.rows)}", file=sys.stderr)
    df = out.frame()
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "players.parquet", index=False)
    return df


# --------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------

#: methods that mean "this key is deliberately not a D1 ESPN team"
EXCLUDED = {"non_d1", "no_espn_id"}


def team_report(df: pd.DataFrame | None = None) -> str:
    if df is None:
        df = pd.read_parquet(OUT / "teams.parquet")
    lines = ["| source | keys | matched | excluded (non-D1) | unmatched | rate |",
             "|---|---|---|---|---|---|"]
    for src in df["source"].unique():
        s = df[df["source"] == src]
        excl = int(s["match_method"].isin(EXCLUDED).sum())
        matched = int(s["espn_team_id"].notna().sum())
        unmatched = len(s) - matched - excl
        denom = len(s) - excl
        rate = f"{matched / denom:.1%}" if denom else "--"
        lines.append(f"| {src} | {len(s)} | {matched} | {excl} | "
                     f"{unmatched} | {rate} |")
    out = ["### team keys by source", *lines, "",
           "### team match methods", "| source | method | n |", "|---|---|---|"]
    for (src, meth), n in df.groupby(["source", "match_method"]).size().items():
        out.append(f"| {src} | {meth} | {n} |")
    return "\n".join(out)


def team_season_report(df: pd.DataFrame | None = None) -> str:
    """Match rate weighted by team-SEASON rows, which is the real quality bar."""
    if df is None:
        df = pd.read_parquet(OUT / "teams.parquet")
    rows = []
    for src in df["source"].unique():
        s = df[df["source"] == src].dropna(subset=["season_first"])
        tot = matched = 0
        for r in s.itertuples(index=False):
            n = int(r.season_last) - int(r.season_first) + 1
            if r.match_method in EXCLUDED:
                continue
            tot += n
            if not pd.isna(r.espn_team_id):
                matched += n
        rows.append((src, tot, matched))
    out = ["| source | team-season spans | matched | rate |", "|---|---|---|---|"]
    for src, tot, matched in rows:
        out.append(f"| {src} | {tot} | {matched} | "
                   f"{matched / tot:.2%} |" if tot else f"| {src} | 0 | 0 | -- |")
    return "\n".join(out)


def player_report(df: pd.DataFrame | None = None) -> str:
    if df is None:
        df = pd.read_parquet(OUT / "players.parquet")
    lines = ["| source | rows | matched | rate | rate on joinable rows | "
             "top non-match reason |",
             "|---|---|---|---|---|---|"]
    for src in df["source"].unique():
        s = df[df["source"] == src]
        matched = int(s["espn_player_id"].notna().sum())
        # rows whose team never resolved cannot be joined at all; excluding
        # them gives the rate the join itself is responsible for
        joinable = s[s["match_method"] != "no_team"]
        jr = (f"{matched / len(joinable):.1%}" if len(joinable) else "--")
        bad = s[s["espn_player_id"].isna()]["match_method"].value_counts()
        reason = f"{bad.index[0]} ({bad.iloc[0]})" if len(bad) else "--"
        lines.append(f"| {src} | {len(s)} | {matched} | "
                     f"{matched / len(s):.1%} | {jr} | {reason} |")
    out = ["### player rows by source", *lines, "",
           "### torvik <-> espn by season",
           "| season | roster rows | matched | rate |", "|---|---|---|---|"]
    t = df[df["source"] == "torvik"]
    for season, g in t.groupby("season"):
        m = int(g["espn_player_id"].notna().sum())
        out.append(f"| {int(season)} | {len(g)} | {m} | {m / len(g):.1%} |")
    return "\n".join(out)


def _audit_games(spine: EspnSpine, ev: GameEvidence, source: str,
                 rows: list[tuple], xwalk: dict[str, int], n: int,
                 rng) -> list[str]:
    """Pick n source teams and show one (date, score)-verified game each."""
    by_team: dict[str, list[tuple]] = defaultdict(list)
    for date, ka, sa, kb, sb in rows:
        by_team[ka].append((date, sa, kb, sb))
        by_team[kb].append((date, sb, ka, sa))
    keys = sorted(k for k in by_team if k in xwalk)
    picks = rng.sample(keys, min(n, len(keys)))
    out = ["| source team | -> ESPN team | verified game (date, score) | ESPN opponent |",
           "|---|---|---|---|"]
    for k in picks:
        tid = xwalk[k]
        shown = None
        for date, mine, opp_key, theirs in by_team[k]:
            hits = ev._idx.get((date, min(mine, theirs), max(mine, theirs)), [])
            if len(hits) != 1:
                continue
            hid, hsc, aid, _a = hits[0]
            me, you = (hid, aid) if hsc == mine else (aid, hid)
            if me != tid:
                shown = (date, mine, theirs, f"**MISMATCH -> {spine.name_of(me)}**")
                break
            shown = (date, mine, theirs, spine.name_of(you))
            break
        if shown is None:
            out.append(f"| {k} | {spine.name_of(tid)} | (no unique game) | -- |")
        else:
            d, m, t, opp = shown
            out.append(f"| {k} | {spine.name_of(tid)} | {d} {m}-{t} | {opp} |")
    return out


def audit(n: int = 25, seed: int = 11) -> str:
    """Random verified sample per source --- the zero-wrong-matches check."""
    import random

    rng = random.Random(seed)
    spine = EspnSpine()
    ev = GameEvidence()
    df = pd.read_parquet(OUT / "teams.parquet")
    chunks: list[str] = []

    def xw(src):
        s = df[(df.source == src) & df.espn_team_id.notna()]
        return {r.source_name: int(r.espn_team_id) for r in s.itertuples(index=False)}

    # --- torvik ---------------------------------------------------------
    rows = []
    for f in sorted(glob.glob(str(RAW / "torvik" / "schedule_*.parquet"))):
        d = pd.read_parquet(f, columns=["game_date", "team1", "t1pts",
                                        "team2", "t2pts"]).dropna()
        d["game_date"] = pd.to_datetime(d["game_date"]).dt.date
        rows += [(r.game_date, r.team1, int(r.t1pts), r.team2, int(r.t2pts))
                 for r in d.itertuples(index=False)]
    chunks.append("#### torvik (verified by date + score vs ESPN schedule)")
    chunks += _audit_games(spine, ev, "torvik", rows, xw("torvik"), n, rng)

    # --- sbro -----------------------------------------------------------
    rows = []
    for f in sorted(glob.glob(str(RAW / "lines" / "sbro_*.parquet"))):
        d = pd.read_parquet(f, columns=["date", "road_team", "home_team",
                                        "road_score", "home_score"]).dropna()
        rows += [(pd.Timestamp(r.date).date(), r.road_team, int(r.road_score),
                  r.home_team, int(r.home_score))
                 for r in d.itertuples(index=False)]
    chunks.append("\n#### sbro (verified by date + score vs ESPN schedule)")
    chunks += _audit_games(spine, ev, "sbro", rows, xw("sbro"), n, rng)

    # --- ncaa (key on the ncaa team id, not its name) -------------------
    rows = []
    for f in sorted(glob.glob(str(RAW / "ncaa" / "games_*.parquet"))):
        d = pd.read_parquet(f).dropna(subset=["away_score", "home_score"])
        d["d"] = pd.to_datetime(d["date"]).dt.date
        rows += [(r.d, str(int(r.away_team_id)), int(r.away_score),
                  str(int(r.home_team_id)), int(r.home_score))
                 for r in d.itertuples(index=False)]
    s = df[(df.source == "ncaa") & df.espn_team_id.notna()]
    ncaa_xw = {str(r.source_id): int(r.espn_team_id)
               for r in s.itertuples(index=False)}
    ncaa_nm = {str(r.source_id): r.source_name for r in s.itertuples(index=False)}
    chunks.append("\n#### ncaa (verified by date + score vs ESPN schedule)")
    lines = _audit_games(spine, ev, "ncaa", rows, ncaa_xw, n, rng)
    chunks.append(lines[0])
    chunks.append(lines[1])
    for ln in lines[2:]:
        key = ln.split("|")[1].strip()
        chunks.append(ln.replace(f"| {key} |", f"| {key} ({ncaa_nm.get(key)}) |", 1))

    # --- conference-verified sources ------------------------------------
    conf = _espn_conf_by_season()
    for src, src_conf in (("massey", _massey_conf()),
                          ("kenpom", _kenpom_conf()),
                          ("cbbd", _cbbd_conf())):
        s = df[(df.source == src) & df.espn_team_id.notna()]
        keys = sorted({r.source_name for r in s.itertuples(index=False)
                       if r.source_name in src_conf})
        picks = rng.sample(keys, min(n, len(keys)))
        chunks.append(f"\n#### {src} (verified by conference agreement)")
        chunks.append("| source team | source conf | -> ESPN team | ESPN conf | ok |")
        chunks.append("|---|---|---|---|---|")
        lookup = {r.source_name: int(r.espn_team_id)
                  for r in s.itertuples(index=False)}
        for k in picks:
            tid = lookup[k]
            season, sc = src_conf[k]
            ec = conf.get((season, tid)) or conf.get((season - 1, tid)) or "?"
            ok = "yes" if _conf_agrees(sc, ec) else "CHECK"
            chunks.append(f"| {k} | {sc} | {spine.name_of(tid)} | {ec} | {ok} |")

    # --- theodds: the resolved pair must be a real ESPN game ------------
    chunks.append("\n#### theodds (verified: both sides form a real ESPN game)")
    chunks += _audit_theodds(spine, df, n, rng)

    # --- recruiting: a commit must show up on that ESPN roster ----------
    chunks.append("\n#### on3_commit / 247_commit (verified: a committed recruit "
                  "later appears in that ESPN team's box scores)")
    chunks += _audit_commits(spine, n, rng)
    return "\n".join(chunks)


def conflicts() -> str:
    """Every place the accepted id disagrees with the (date,score) evidence.

    A clean run prints only the NCAA ``Miami`` row, where the evidence is
    right and the name is wrong.  Anything else here is a bug or a bad alias.
    """
    spine = EspnSpine()
    aliases = Aliases()
    ev = GameEvidence()
    df = pd.read_parquet(OUT / "teams.parquet")
    out = ["| source | key | accepted | method | evidence says | votes |",
           "|---|---|---|---|---|---|"]

    def check(source, rows, keyed_by_id=False):
        votes = ev.tally(rows)
        s = df[df.source == source]
        acc = {}
        for r in s.itertuples(index=False):
            k = str(r.source_id) if keyed_by_id else r.source_name
            acc[k] = (r.espn_team_id, r.match_method, r.source_name)
        for k, c in votes.items():
            top, cnt, share = _vote_winner(c)
            if k not in acc or top is None:
                continue
            got, meth, nm = acc[k]
            if pd.isna(got) or int(got) == top:
                continue
            out.append(f"| {source} | {nm} | {spine.name_of(int(got))} | {meth} "
                       f"| {spine.name_of(top)} | {cnt}/{sum(c.values())} |")

    rows = []
    for f in sorted(glob.glob(str(RAW / "torvik" / "schedule_*.parquet"))):
        d = pd.read_parquet(f, columns=["game_date", "team1", "t1pts",
                                        "team2", "t2pts"]).dropna()
        d["game_date"] = pd.to_datetime(d["game_date"]).dt.date
        rows += [(r.game_date, r.team1, int(r.t1pts), r.team2, int(r.t2pts))
                 for r in d.itertuples(index=False)]
    check("torvik", rows)

    rows = []
    for f in sorted(glob.glob(str(RAW / "lines" / "sbro_*.parquet"))):
        d = pd.read_parquet(f, columns=["date", "road_team", "home_team",
                                        "road_score", "home_score"]).dropna()
        rows += [(pd.Timestamp(r.date).date(), r.road_team, int(r.road_score),
                  r.home_team, int(r.home_score))
                 for r in d.itertuples(index=False)]
    check("sbro", rows)

    rows = []
    for f in sorted(glob.glob(str(RAW / "ncaa" / "games_*.parquet"))):
        d = pd.read_parquet(f).dropna(subset=["away_score", "home_score"])
        d["d"] = pd.to_datetime(d["date"]).dt.date
        rows += [(r.d, str(int(r.away_team_id)), int(r.away_score),
                  str(int(r.home_team_id)), int(r.home_score))
                 for r in d.itertuples(index=False)]
    check("ncaa", rows, keyed_by_id=True)
    return "\n".join(out)


def _conf_key(s: str) -> str:
    k = re.sub(r"[^a-z0-9]", "", strip_accents(str(s)).lower())
    k = re.sub(r"(conference|league|association)$", "", k)
    return _CONF_ALIAS.get(k, k)


def _conf_agrees(a: str, b: str) -> bool:
    ka, kb = _conf_key(a), _conf_key(b)
    if not ka or not kb:
        return False
    return ka == kb or ka in kb or kb in ka


#: every conference spelling seen across the sources -> one canonical token
_CONF_ALIAS = {
    "b12": "big12", "bigtwelve": "big12",
    "b10": "big10", "bigten": "big10", "bigtenc": "big10",
    "be": "bigeast", "bigeast": "bigeast",
    "atlanticcoast": "acc", "southeastern": "sec",
    "p12": "pac12", "p10": "pac10", "pac10": "pac10",
    "mwc": "mwest", "mountainwest": "mwest", "mw": "mwest",
    "missourivalley": "mvc", "mvc": "mvc",
    "westcoast": "wcc", "wcc": "wcc",
    "atlantic10": "a10", "a10": "a10",
    "amer": "american", "americanathletic": "american", "aac": "american",
    "cusa": "cusa", "conferenceusa": "cusa",
    "mac": "midam", "midamerican": "midam", "midam": "midam",
    "sbc": "sunbelt", "sb": "sunbelt", "sunbelt": "sunbelt",
    "caa": "caa", "colonialathletic": "caa", "coastalathletic": "caa",
    "colonial": "caa",
    "horz": "horizon", "hl": "horizon", "horizon": "horizon",
    "slc": "southland", "slnd": "southland", "sl": "summit",
    "southland": "southland",
    "soco": "southern", "socon": "southern", "sc": "southern",
    "southern": "southern",
    "bsky": "bigsky", "bigsky": "bigsky",
    "bw": "bigwest", "bwc": "bigwest", "bigwest": "bigwest",
    "bsth": "bigsouth", "bigsouth": "bigsouth", "bs": "bigsouth",
    "ivy": "ivy",
    "pat": "patriot", "pl": "patriot", "patriot": "patriot",
    "sum": "summit", "summit": "summit",
    "asun": "asun", "atlanticsun": "asun", "a-sun": "asun",
    "ae": "amereast", "aec": "amereast", "americaeast": "amereast",
    "ameast": "amereast", "amereast": "amereast",
    "uac": "uac", "wac": "wac",
    "gwc": "gwest", "ind": "independent", "independents": "independent",
}


def _espn_conf_by_season() -> dict[tuple[int, int], str]:
    out: dict[tuple[int, int], str] = {}
    for f in sorted(glob.glob(str(RAW / "teams_*.parquet"))):
        d = pd.read_parquet(f, columns=["team_id", "conference", "season"])
        for r in d.itertuples(index=False):
            out[(int(r.season), int(r.team_id))] = str(r.conference)
    for f in sorted(glob.glob(str(RAW / "espn_api" / "standings_*.parquet"))):
        d = pd.read_parquet(f, columns=["team_id", "conference", "season"])
        d = d.dropna(subset=["team_id"])
        for r in d.itertuples(index=False):
            out.setdefault((int(r.season), int(r.team_id)), str(r.conference))
    return out


def _massey_conf() -> dict[str, tuple[int, str]]:
    m = pd.read_parquet(RAW / "ratings" / "massey_consensus.parquet",
                        columns=["season", "team", "conf"]).dropna()
    m["clean"] = m["team"].map(clean_massey_name)
    g = m.sort_values("season").groupby("clean").last()
    return {k: (int(r.season), str(r.conf)) for k, r in g.iterrows()}


def _kenpom_conf() -> dict[str, tuple[int, str]]:
    k = pd.read_parquet(RAW / "ratings" / "kenpom_ratings.parquet",
                        columns=["season", "team", "conf"]).dropna()
    g = k.sort_values("season").groupby("team").last()
    return {k_: (int(r.season), str(r.conf)) for k_, r in g.iterrows()}


def _cbbd_conf() -> dict[str, tuple[int, str]]:
    out: dict[str, tuple[int, str]] = {}
    for f in sorted(glob.glob(str(RAW / "cbbd" / "ratings_*.parquet"))):
        d = pd.read_parquet(f, columns=["season", "team", "conference"]).dropna()
        for r in d.itertuples(index=False):
            out[str(r.team)] = (int(r.season), str(r.conference))
    return out


def _audit_theodds(spine: EspnSpine, df: pd.DataFrame, n: int, rng) -> list[str]:
    t = pd.read_parquet(RAW / "lines" / "theodds_current.parquet")
    xw = {r.source_name: int(r.espn_team_id)
          for r in df[(df.source == "theodds") & df.espn_team_id.notna()]
          .itertuples(index=False)}
    sched = []
    for f in sorted(glob.glob(str(RAW / "schedule_202*.parquet"))):
        d = pd.read_parquet(f, columns=["game_date", "home_id", "away_id"])
        d["game_date"] = pd.to_datetime(d["game_date"]).dt.date
        sched.append(d)
    sc = pd.concat(sched, ignore_index=True)
    pairs = set()
    for r in sc.itertuples(index=False):
        try:
            pairs.add((r.game_date, frozenset({int(r.home_id), int(r.away_id)})))
        except (TypeError, ValueError):
            pass
    games = t.drop_duplicates("game_id")[["home_team", "away_team",
                                          "commence_time"]]
    games = games[games.home_team.isin(xw) & games.away_team.isin(xw)]
    picks = games.sample(min(n, len(games)), random_state=7)
    out = ["| odds matchup | -> ESPN ids | ESPN game on that date? |",
           "|---|---|---|"]
    for r in picks.itertuples(index=False):
        h, a = xw[r.home_team], xw[r.away_team]
        d0 = pd.Timestamp(r.commence_time).tz_convert("US/Eastern").date()
        hit = any((d, frozenset({h, a})) in pairs
                  for d in (d0, d0 - pd.Timedelta(days=1).to_pytimedelta(),
                            d0 + pd.Timedelta(days=1).to_pytimedelta()))
        out.append(f"| {r.away_team} @ {r.home_team} | "
                   f"{spine.name_of(a)} @ {spine.name_of(h)} | "
                   f"{'yes' if hit else 'CHECK'} |")
    return out


def _audit_commits(spine: EspnSpine, n: int, rng) -> list[str]:
    p = pd.read_parquet(OUT / "players.parquet")
    out = ["| source | commit team | -> ESPN team | recruits matched on that roster |",
           "|---|---|---|---|"]
    tm = pd.read_parquet(OUT / "teams.parquet")
    for src, psrc in (("on3_commit", "on3_recruit_athlete"),
                      ("247_commit", "247_recruit")):
        sub = p[(p.source == psrc) & p.espn_team_id.notna()]
        agg = sub.groupby("espn_team_id").agg(
            n=("espn_player_id", "size"),
            hit=("espn_player_id", lambda s: int(s.notna().sum())))
        names = {int(r.espn_team_id): r.source_name
                 for r in tm[(tm.source == src) & tm.espn_team_id.notna()]
                 .itertuples(index=False)}
        keys = [t for t in agg.index if int(t) in names]
        picks = rng.sample(list(keys), min(n, len(keys)))
        for t in picks:
            r = agg.loc[t]
            out.append(f"| {src} | {names[int(t)]} | {spine.name_of(int(t))} | "
                       f"{int(r.hit)}/{int(r.n)} |")
    return out


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hoops.crosswalk", description=__doc__)
    ap.add_argument("command", nargs="?", default="build",
                    choices=["build", "teams", "players", "report", "audit",
                             "conflicts"])
    ap.add_argument("--n", type=int, default=25, help="audit sample size")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args(argv)

    if args.command in ("build", "teams"):
        t = build_teams()
        print(f"teams.parquet: {len(t):,} rows -> {OUT / 'teams.parquet'}")
    if args.command in ("build", "players"):
        p = build_players()
        print(f"players.parquet: {len(p):,} rows -> {OUT / 'players.parquet'}")
    if args.command == "report":
        print(team_report())
        print()
        print("### team-season coverage")
        print(team_season_report())
        print()
        print(player_report())
    if args.command == "audit":
        print(audit(args.n, args.seed))
    if args.command == "conflicts":
        print(conflicts())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
