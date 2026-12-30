"""OpenAlex works (CC0) -> venue papers (journals, conference proceedings) not covered by arXiv.

- Budget: every API call draws on a daily budget. Without a key it is $0.10/day shared by everyone on
  your network's IP; a free key (OPENALEX_API_KEY, from https://openalex.org/settings/api) gives $1/day.
  A search page costs $0.001, so a full run (12 queries x <= 3 pages) costs at most ~$0.036.
- Paging uses page=N (cursor paging needs a key).
- Politeness: requests are sequential, >= 1 s apart; every page is cached by URL (without the key),
  so a rerun over the same window makes 0 API calls.
- Overlap with arXiv: works that carry an arXiv id, or whose title matches an arXiv record, are skipped.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import date
from pathlib import Path

import yaml

from preflight import corpus as corpus_mod
from preflight.config import CACHE_DIR
from preflight.corpus import EvidenceRecord, content_hash, now_iso
from preflight.sources.arxiv import RateLimiter, paper_text, run_paper_cascade
from preflight.sources.curated import CURATED_DIR

SOURCE_NAME = "OpenAlex"
BASE = "https://api.openalex.org/works"
PER_PAGE = 100
MIN_INTERVAL = 1.0
QUERIES_PATH = CURATED_DIR / "openalex_queries.yaml"
OPENALEX_CACHE = CACHE_DIR / "openalex"
VENUE_FILTER = "has_abstract:true,primary_location.source.type:journal|conference"
SELECT = "id,doi,display_name,publication_date,type,ids,primary_location,abstract_inverted_index"


class BudgetExhausted(RuntimeError):
    """OpenAlex refused the call because today's API budget is used up."""


# ---------- Queries / URLs ----------

def load_queries(path: Path = QUERIES_PATH) -> dict:
    cfg = yaml.safe_load(path.read_text())
    ids = [q["id"] for q in cfg["queries"]]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate query ids in openalex_queries.yaml")
    bad = [q["id"] for q in cfg["queries"] if "," in q["q"]]
    if bad:
        raise ValueError(f"queries must not contain commas (they separate filters): {bad}")
    return cfg


def works_filter(q: str, since: str, until: str) -> str:
    return (f"title_and_abstract.search:{q},from_publication_date:{since},to_publication_date:{until},"
            f"{VENUE_FILTER}")


def page_url(q: str, since: str, until: str, page: int = 1, per_page: int = PER_PAGE) -> str:
    """The cache key: never contains the API key.

    Uses numbered pages, not cursor=: OpenAlex requires a key for cursor paging, while page=N works without
    one for the first 10,000 results (we never need more than max_results_per_query).
    """
    params = urllib.parse.urlencode({"filter": works_filter(q, since, until), "per_page": per_page,
                                     "select": SELECT, "page": page})
    return f"{BASE}?{params}"


# ---------- Parsing ----------

def reconstruct_abstract(inverted: dict[str, list[int]] | None) -> str:
    """OpenAlex ships abstracts as {word: [positions]}; rebuild the plain text."""
    if not inverted:
        return ""
    pos = {i: w for w, idxs in inverted.items() for i in idxs}
    return " ".join(pos[i] for i in sorted(pos))


def parse_page(body: bytes) -> tuple[list[dict], str | None, int]:
    """(works, next_cursor, total count)."""
    d = json.loads(body)
    if "results" not in d:
        raise ValueError(f"unexpected OpenAlex response: {str(d)[:200]}")
    out = []
    for w in d["results"]:
        loc = w.get("primary_location") or {}
        src = loc.get("source") or {}
        ids = w.get("ids") or {}
        arxiv = ids.get("arxiv") or ""
        out.append({
            "openalex_id": (w.get("id") or "").rsplit("/", 1)[-1],
            "title": " ".join((w.get("display_name") or "").split()),
            "abstract": " ".join(reconstruct_abstract(w.get("abstract_inverted_index")).split()),
            "date": (w.get("publication_date") or "")[:10],
            "doi": w.get("doi") or "",
            "venue": src.get("display_name") or "",
            "venue_type": src.get("type") or "",
            "arxiv_id": re.sub(r"v\d+$", "", arxiv.rsplit("/abs/", 1)[-1]) if arxiv else "",
        })
    meta = d.get("meta") or {}
    return out, meta.get("next_cursor"), int(meta.get("count") or 0)


# ---------- Client ----------

def _http_get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "agent-preflight/0.1 (research tool)"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.read()
    except urllib.error.HTTPError as e:
        if e.code in (402, 429):
            raise BudgetExhausted("OpenAlex daily API budget is used up; rerun tomorrow (cached pages are kept) "
                                  "or set OPENALEX_API_KEY in .env for a $1/day budget.") from e
        raise


class OpenAlexClient:
    """Sequential, rate-limited, cached. `api_calls` counts real HTTP requests."""

    def __init__(self, cache_dir: Path = OPENALEX_CACHE, limiter: RateLimiter | None = None,
                 fetch: Callable[[str], bytes] = _http_get, api_key: str | None = None):
        self.cache_dir, self.fetch = cache_dir, fetch
        self.limiter = limiter or RateLimiter(MIN_INTERVAL)
        self.api_key = api_key if api_key is not None else os.getenv("OPENALEX_API_KEY", "").strip()
        self.api_calls = 0

    def _cache_path(self, url: str) -> Path:
        import hashlib

        return self.cache_dir / (hashlib.sha256(url.encode()).hexdigest()[:24] + ".json")

    def get(self, url: str) -> bytes:
        path = self._cache_path(url)
        if path.exists():
            return path.read_bytes()
        full = f"{url}&api_key={urllib.parse.quote(self.api_key)}" if self.api_key else url
        self.limiter.wait()
        try:
            self.api_calls += 1
            body = self.fetch(full)
        finally:
            self.limiter.done()
        parse_page(body)                                   # don't cache a broken response
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        return body

    def search(self, q: str, since: str, until: str, max_results: int) -> list[dict]:
        """Numbered pages for one query, up to max_results (stops early on a short page)."""
        out: list[dict] = []
        page = 1
        while len(out) < max_results:
            works, _, total = parse_page(self.get(page_url(q, since, until, page)))
            out += works
            if len(works) < PER_PAGE or page * PER_PAGE >= total:
                break
            page += 1
        return out[:max_results]


# ---------- Records ----------

def to_record(w: dict, fetched_at: str | None = None) -> EvidenceRecord:
    page = f"https://openalex.org/{w['openalex_id']}"
    url = w["doi"] or page
    text = paper_text(w["title"], w["abstract"])
    return EvidenceRecord(
        evidence_id=f"openalex:{w['openalex_id']}", source="openalex", kind="research_demo", collection="research",
        title=w["title"], text=text, date=w["date"], url=url, license="CC0-1.0",
        content_hash=content_hash(w["title"], text), fetched_at=fetched_at or now_iso(),
        extra={"source_name": SOURCE_NAME, "permalink": url, "incident_type": "research", "venue": w["venue"],
               "venue_type": w["venue_type"], "openalex_url": page},
    )


def norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def arxiv_duplicates(works: list[dict], arxiv_records: list[EvidenceRecord]) -> dict[str, str]:
    """{openalex evidence id: reason} for works already covered by arXiv (by arXiv id or identical title)."""
    titles = {norm_title(r.title): r.evidence_id for r in arxiv_records}
    out = {}
    for w in works:
        eid = f"openalex:{w['openalex_id']}"
        if w["arxiv_id"]:
            out[eid] = f"duplicate_of:arxiv:{w['arxiv_id']}"
        elif norm_title(w["title"]) in titles:
            out[eid] = f"duplicate_of:{titles[norm_title(w['title'])]}"
    return out


# ---------- Ingest ----------

def run_ingest(*, since: str, until: str | None = None, max_label: int = 1500, labeller, client: OpenAlexClient,
               cache_dir: Path = CACHE_DIR, queries_path: Path = QUERIES_PATH, fresh: bool = False) -> dict:
    """Every query (deduped across queries) → drop arXiv overlap → shared paper cascade. Returns the funnel."""
    until = until or date.today().isoformat()
    cfg = load_queries(queries_path)
    seen: dict[str, dict] = {}
    per_query: dict[str, int] = {}
    for q in cfg["queries"]:
        works = client.search(q["q"], since, until, int(cfg.get("max_results_per_query", 300)))
        per_query[q["id"]] = len(works)
        for w in works:
            if w["openalex_id"] and w["title"] and w["abstract"]:
                seen.setdefault(w["openalex_id"], w)
    works = list(seen.values())
    dups = arxiv_duplicates(works, corpus_mod.load_records(cache_dir / "arxiv_records.jsonl"))
    f = run_paper_cascade([to_record(w) for w in works], records_path=cache_dir / "openalex_records.jsonl",
                          cache_dir=cache_dir, labeller=labeller, max_label=max_label, duplicates=dups, fresh=fresh)
    return {"window": f"{since}..{until}", "per_query": per_query, "api_calls": client.api_calls,
            "keyed": bool(client.api_key), **f}
