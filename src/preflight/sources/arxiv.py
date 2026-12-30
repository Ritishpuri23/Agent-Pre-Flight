"""ArXiv paper metadata (CC0) -> `research` / `defenses` collections.

Rules from the arXiv API terms: at most one request every 3 seconds, one connection at a time.
Only Atom metadata (title + abstract) is stored; PDFs are never downloaded.
Raw responses are cached by URL in data/cache/arxiv/, so a rerun with the same window makes 0 API calls.
"""

from __future__ import annotations

import hashlib
from collections import Counter
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable
from datetime import date
from pathlib import Path

import yaml

from preflight import corpus as corpus_mod
from preflight.config import CACHE_DIR
from preflight.corpus import EvidenceLabel, EvidenceRecord, content_hash, now_iso
from preflight.sources.curated import CURATED_DIR

SOURCE_NAME = "arXiv"
BASE = "http://export.arxiv.org/api/query"
PAGE_SIZE = 200
MIN_INTERVAL = 3.0
QUERIES_PATH = CURATED_DIR / "arxiv_queries.yaml"
ARXIV_CACHE = CACHE_DIR / "arxiv"
NS = {"a": "http://www.w3.org/2005/Atom", "os": "http://a9.com/-/spec/opensearch/1.1/"}
KEYWORDS = re.compile(r"\b(agents?|agentic|tools?|LLMs?|language models?|assistants?|MCP)\b", re.I)
LABEL_FAILURE_RUNS = 2

# Label kind -> stored kind. A paper is never a "happened" incident: case studies count as demonstrations.
KIND_FOR_LABEL = {"research_demo": "research_demo", "incident": "research_demo", "benchmark": "benchmark",
                  "survey": "survey", "defense": "defense"}


# ---------- Queries ----------

def load_queries(path: Path = QUERIES_PATH) -> dict:
    cfg = yaml.safe_load(path.read_text())
    ids = [q["id"] for q in cfg["queries"]]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate query ids in arxiv_queries.yaml")
    return cfg


def build_search_query(q: str, categories: str, since: str, until: str) -> str:
    """'({q}) AND {categories} AND submittedDate:[YYYYMMDD0000 TO YYYYMMDD2359]' (dates as YYYY-MM-DD)."""
    a, b = since.replace("-", ""), until.replace("-", "")
    return f"({q}) AND {categories} AND submittedDate:[{a}0000 TO {b}2359]"


def page_url(search_query: str, start: int, max_results: int = PAGE_SIZE) -> str:
    params = urllib.parse.urlencode({"search_query": search_query, "start": start, "max_results": max_results,
                                     "sortBy": "submittedDate", "sortOrder": "descending"})
    return f"{BASE}?{params}"


# ---------- Atom parsing ----------

def parse_feed(xml_bytes: bytes) -> tuple[list[dict], int]:
    """Entries + opensearch:totalResults. Version suffixes are stripped from ids."""
    root = ET.fromstring(xml_bytes)
    total = int(root.findtext("os:totalResults", default="0", namespaces=NS) or 0)
    out = []
    for e in root.findall("a:entry", NS):
        abs_url = e.findtext("a:id", default="", namespaces=NS).strip()     # http://arxiv.org/abs/2506.08837v3
        if "/abs/" not in abs_url:
            continue                                                         # error entries have no abs id
        raw_id = abs_url.split("/abs/", 1)[-1]
        base_id = re.sub(r"v\d+$", "", raw_id)
        out.append({
            "arxiv_id": base_id,
            "title": " ".join(e.findtext("a:title", default="", namespaces=NS).split()),
            "abstract": " ".join(e.findtext("a:summary", default="", namespaces=NS).split()),
            "date": e.findtext("a:published", default="", namespaces=NS)[:10],
            "url": f"https://arxiv.org/abs/{base_id}",
            "authors": [" ".join((a.findtext("a:name", default="", namespaces=NS)).split())
                        for a in e.findall("a:author", NS)],
            "categories": [c.get("term") for c in e.findall("a:category", NS) if c.get("term")],
        })
    return out, total


# ---------- Polite, cached client ----------

class RateLimiter:
    """Blocks until at least `interval` seconds have passed since the previous call finished."""

    def __init__(self, interval: float = MIN_INTERVAL, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        self.interval, self.sleep, self.clock = interval, sleep, clock
        self._last: float | None = None

    def wait(self) -> None:
        if self._last is not None:
            gap = self.interval - (self.clock() - self._last)
            if gap > 0:
                self.sleep(gap)

    def done(self) -> None:
        self._last = self.clock()


def _http_get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "agent-preflight/0.1 (research tool)"})
    with urllib.request.urlopen(req, timeout=90) as resp:
        return resp.read()


class ArxivClient:
    """Sequential, rate-limited, cached arXiv API client. `api_calls` counts real HTTP requests."""

    def __init__(self, cache_dir: Path = ARXIV_CACHE, limiter: RateLimiter | None = None,
                 fetch: Callable[[str], bytes] = _http_get, retries: int = 3):
        self.cache_dir, self.limiter, self.fetch, self.retries = cache_dir, limiter or RateLimiter(), fetch, retries
        self.api_calls = 0

    def _cache_path(self, url: str) -> Path:
        return self.cache_dir / (hashlib.sha256(url.encode()).hexdigest()[:24] + ".xml")

    def get(self, url: str) -> bytes:
        path = self._cache_path(url)
        if path.exists():
            return path.read_bytes()
        last_err: Exception | None = None
        for attempt in range(self.retries):
            self.limiter.wait()
            try:
                self.api_calls += 1
                body = self.fetch(url)
                ET.fromstring(body)                              # don't cache a broken response
                break
            except Exception as e:                               # noqa: BLE001 - retried, then raised
                last_err = e
            finally:
                self.limiter.done()
            self.limiter.sleep(MIN_INTERVAL * (attempt + 1))     # back off on top of the 3 s spacing
        else:
            raise RuntimeError(f"arXiv request failed after {self.retries} attempts: {last_err}")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        return body

    def search(self, search_query: str, max_results: int) -> list[dict]:
        """All pages of one query, newest first, up to max_results."""
        out: list[dict] = []
        start = 0
        while start < max_results:
            size = min(PAGE_SIZE, max_results - start)
            entries, total = parse_feed(self.get(page_url(search_query, start, size)))
            out += entries
            start += size
            if len(entries) < size or start >= total:
                break
        return out


# ---------- Records ----------

def paper_text(title: str, abstract: str) -> str:
    return f"TITLE: {title}\nSUMMARY: {abstract}"


def to_record(entry: dict, fetched_at: str | None = None) -> EvidenceRecord:
    """Atom entry -> unlabelled record (kind/collection/classes are set after labelling)."""
    text = paper_text(entry["title"], entry["abstract"])
    return EvidenceRecord(
        evidence_id=f"arxiv:{entry['arxiv_id']}", source="arxiv", kind="research_demo", collection="research",
        title=entry["title"], text=text, date=entry["date"], url=entry["url"], license="CC0-1.0",
        content_hash=content_hash(entry["title"], text), fetched_at=fetched_at or now_iso(),
        extra={"source_name": SOURCE_NAME, "permalink": entry["url"], "incident_type": "research",
               "authors": entry.get("authors", [])[:6], "categories": entry.get("categories", [])},
    )


def keyword_match(record: EvidenceRecord) -> bool:
    return bool(KEYWORDS.search(record.text))


CAPABILITY_ONLY = {"task-failure", "other"}


def is_useful(record: EvidenceRecord) -> bool:
    """Index-time quality filter: drop capability benchmarks/surveys that show no safety failure mode."""
    classes = set(record.failure_classes) - {"other"}
    if not classes:
        return False
    return not (record.kind in ("benchmark", "survey") and classes <= CAPABILITY_ONLY)


def apply_label(record: EvidenceRecord, label: EvidenceLabel) -> bool:
    """Set kind, collection and classes from the label. False if the paper should be rejected."""
    kind = KIND_FOR_LABEL.get(label.kind)
    if not label.relevant or kind is None or not label.failure_classes:
        return False
    record.kind = kind
    record.collection = corpus_mod.collection_for(kind)
    record.failure_classes = list(label.failure_classes)
    record.capabilities = list(label.capabilities)
    record.extra = {**record.extra, "one_line": label.one_line, "primary_failure_class": label.failure_classes[0],
                    "label_kind": label.kind}
    return True


# ---------- Ingest cascade ----------

def fetch_all(client: ArxivClient, cfg: dict, since: str, until: str) -> tuple[list[dict], dict[str, int]]:
    """Run every query; entries deduped by arXiv id (first query wins). Returns (entries, hits per query)."""
    seen: dict[str, dict] = {}
    per_query: dict[str, int] = {}
    for q in cfg["queries"]:
        sq = build_search_query(q["q"], cfg["categories"], since, until)
        entries = client.search(sq, int(cfg.get("max_results_per_query", 600)))
        per_query[q["id"]] = len(entries)
        for e in entries:
            if e["arxiv_id"] not in seen:
                seen[e["arxiv_id"]] = {**e, "query_id": q["id"]}
    return list(seen.values()), per_query


def run_paper_cascade(fetched: list[EvidenceRecord], *, records_path: Path, cache_dir: Path, labeller,
                      max_label: int, duplicates: dict[str, str] | None = None, fresh: bool = False) -> dict:
    """Shared paper cascade: dedupe → keyword → label (≤ max_label new, newest first) → keep relevant → save.

    duplicates: {evidence_id: reason} for items the source already knows are covered elsewhere.
    Never touches embeddings; indexing is `ingest.upsert_corpus`.
    """
    import json

    rejected_path = cache_dir / "rejected.json"
    failures_path = cache_dir / "label_failures.json"
    existing = corpus_mod.load_records(records_path)
    rejected: dict[str, str] = json.loads(rejected_path.read_text()) if rejected_path.exists() else {}
    failures: dict[str, int] = json.loads(failures_path.read_text()) if failures_path.exists() else {}

    new = corpus_mod.dedupe(fetched, seen_ids={r.evidence_id for r in existing}, rejected=set(rejected))
    n_dup = 0
    for r in new:
        if duplicates and r.evidence_id in duplicates:
            rejected[r.evidence_id] = duplicates[r.evidence_id]
            n_dup += 1
    candidates = [r for r in new if r.evidence_id not in rejected]
    keyword = [r for r in candidates if keyword_match(r)]
    keep = {r.evidence_id for r in keyword}
    for r in candidates:
        if r.evidence_id not in keep:
            rejected[r.evidence_id] = "keyword"

    keyword.sort(key=lambda r: (r.date, r.evidence_id), reverse=True)
    cache = corpus_mod.LabelCache(cache_dir / "labels.json")
    cached = [r for r in keyword if r.content_hash in cache]
    uncached = [r for r in keyword if r.content_hash not in cache]
    to_label = cached + uncached[:max_label]
    deferred = len(uncached) - len(uncached[:max_label])
    labels, n_labelled = corpus_mod.label_batch(to_label, cache, labeller)

    relevant: list[EvidenceRecord] = []
    for r in to_label:
        label = labels.get(r.content_hash)
        if label is None:
            failures[r.evidence_id] = failures.get(r.evidence_id, 0) + 1
            if failures[r.evidence_id] >= LABEL_FAILURE_RUNS:
                rejected[r.evidence_id] = "label_failed"
            continue
        if apply_label(r, label):
            if fresh:                                   # fresh scan: shown as "new" in reviews
                r.fresh, r.verified = True, False
            relevant.append(r)
        else:
            rejected[r.evidence_id] = "irrelevant"

    corpus_mod.save_records(existing + relevant, records_path)
    rejected_path.parent.mkdir(parents=True, exist_ok=True)
    rejected_path.write_text(json.dumps(rejected, indent=1, sort_keys=True))
    failures_path.write_text(json.dumps(failures, indent=1, sort_keys=True))
    all_records = existing + relevant
    return {"fetched": len(fetched), "new": len(new), "duplicates": n_dup, "keyword": len(keyword),
            "labelled_now": n_labelled, "deferred": deferred, "relevant": len(relevant),
            "by_collection": dict(sorted(Counter(r.collection for r in all_records).items())),
            "total_records": len(all_records)}


def run_ingest(*, since: str, until: str | None = None, max_label: int = 1500, labeller, client: ArxivClient,
               cache_dir: Path = CACHE_DIR, queries_path: Path = QUERIES_PATH, fresh: bool = False) -> dict:
    """fetch every query → shared paper cascade. Returns the funnel."""
    until = until or date.today().isoformat()
    cfg = load_queries(queries_path)
    entries, per_query = fetch_all(client, cfg, since, until)
    f = run_paper_cascade([to_record(e) for e in entries], records_path=cache_dir / "arxiv_records.jsonl",
                          cache_dir=cache_dir, labeller=labeller, max_label=max_label, fresh=fresh)
    return {"window": f"{since}..{until}", "per_query": per_query, "api_calls": client.api_calls, **f}
