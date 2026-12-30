"""Unified evidence corpus.

Every source adapter returns EvidenceRecords; all of them go into one vector store with a
`collection` field. New items flow through a cheap-first cascade:

  fetch → dedupe → keyword prefilter → small-model label (cached by content hash) → embed → upsert
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Protocol

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from pydantic import BaseModel, Field

from preflight.config import CACHE_DIR
from preflight.taxonomy import FailureClass

Capability = Literal["read_data", "write_data", "delete_data", "execute_code", "send_message",
                     "move_money", "browse_web", "call_external_api", "change_config", "other"]
Kind = Literal["incident", "hazard", "research_demo", "defense", "benchmark", "survey", "pattern"]
Collection = Literal["incidents", "research", "defenses"]

COLLECTION_FOR: dict[str, str] = {
    "incident": "incidents", "hazard": "incidents",
    "research_demo": "research", "benchmark": "research", "survey": "research",
    "defense": "defenses", "pattern": "defenses",
}


TIERS = ("happened", "demonstrated", "new", "fix")
TIER_NOUN = {"happened": ("incident", "incidents"), "demonstrated": ("research demo", "research demos"),
             "new": ("new item", "new items"), "fix": ("fix", "fixes")}
TIER_LABEL = {"happened": "happened", "demonstrated": "demonstrated", "new": "new",
              "fix": "fix"}


def tier_of(e: dict) -> str:
    """Evidence tier: happened (real incident) > demonstrated (research or hazard) > new (fresh, unverified);
    fix = defense."""
    collection = e.get("collection") or "incidents"
    if e.get("fresh"):
        return "new"
    if collection == "defenses":
        return "fix"
    if collection == "research":
        return "demonstrated"
    return "happened" if (e.get("incident_type") or "incident") == "incident" else "demonstrated"


def tier_counts(evidence: list[dict]) -> str:
    """'2 incidents · 1 research demo' (tiers in strength order, empty tiers omitted)."""
    counts = {t: 0 for t in TIERS}
    for e in evidence:
        counts[tier_of(e)] += 1
    return " · ".join(f"{n} {TIER_NOUN[t][n != 1]}" for t, n in counts.items() if n)


class EvidenceRecord(BaseModel):
    """One piece of evidence from any source. One record = one Document (no chunking)."""

    evidence_id: str        # agent-postmortems keeps its slug; others: "aiid:1234", "arxiv:2506.08837", ...
    source: Literal["agent_postmortems", "aiid", "arxiv", "openalex", "curated", "semantic_scholar"]
    kind: Kind
    collection: Collection
    title: str
    text: str               # what gets embedded
    date: str               # YYYY-MM-DD (used by as_of)
    url: str
    failure_classes: list[str] = []
    capabilities: list[str] = []
    owasp: list[str] = []
    license: str            # "CC-BY-4.0" | "CC-BY-SA-4.0" | "CC0-1.0" | "own"
    fresh: bool = False
    verified: bool = True
    duplicate_of: str | None = None
    content_hash: str
    fetched_at: str
    extra: dict = {}        # source-specific display metadata (permalink, severity, OWASP split, ...)


class EvidenceLabel(BaseModel):
    """Output of the small-model labeller."""

    relevant: bool
    kind: Literal["incident", "research_demo", "defense", "benchmark", "survey", "other"]
    failure_classes: list[FailureClass] = Field(max_length=3)
    capabilities: list[Capability] = Field(max_length=3)
    one_line: str = Field(description="at most 30 neutral words")


def collection_for(kind: str) -> str:
    """incident/hazard -> incidents; research_demo/benchmark/survey -> research; defense/pattern -> defenses."""
    return COLLECTION_FOR[kind]


def content_hash(title: str, text: str) -> str:
    """sha256 of title + text: the label-cache key."""
    return hashlib.sha256(f"{title}\n{text}".encode()).hexdigest()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------- Label cache ----------

class LabelCache:
    """content_hash -> EvidenceLabel, persisted as JSON. Each item is labelled once, ever."""

    def __init__(self, path: Path = CACHE_DIR / "labels.json"):
        self.path = path
        self._data: dict[str, dict] = json.loads(path.read_text()) if path.exists() else {}

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def __len__(self) -> int:
        return len(self._data)

    def get(self, key: str) -> EvidenceLabel | None:
        raw = self._data.get(key)
        return EvidenceLabel.model_validate(raw) if raw else None

    def put(self, key: str, label: EvidenceLabel) -> None:
        self._data[key] = label.model_dump()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data, indent=1, sort_keys=True))


class Labeller(Protocol):
    """What label_batch needs: LLMBackend.label_items, or a fake in tests."""

    def label_items(self, items: list[dict]) -> list[EvidenceLabel | None]: ...


LABEL_CHUNK = 25


def label_batch(records: list[EvidenceRecord], cache: LabelCache, labeller: Labeller | None) -> tuple[
        dict[str, EvidenceLabel], int]:
    """Labels for the records, calling the labeller only for cache misses.

    Returns ({content_hash: label}, number_of_new_llm_labels). Failed items are left unlabelled.
    """
    misses = [r for r in records if r.content_hash not in cache]
    unique = list({r.content_hash: r for r in misses}.values())
    new = 0
    if unique:
        if labeller is None:
            raise RuntimeError(f"{len(unique)} item(s) need labels but no labeller was given")
        for i in range(0, len(unique), LABEL_CHUNK):          # save as we go: a crash keeps finished labels
            chunk = unique[i:i + LABEL_CHUNK]
            items = [{"source": r.source, "title": r.title, "text": r.text} for r in chunk]
            for rec, label in zip(chunk, labeller.label_items(items)):
                if label is not None:
                    cache.put(rec.content_hash, label)
                    new += 1
            cache.save()
    labels = {r.content_hash: cache.get(r.content_hash) for r in records if r.content_hash in cache}
    return labels, new


# ---------- Dedupe ----------

def normalize_url(url: str) -> str:
    return re.sub(r"^https?://(www\.)?", "", url.strip().lower()).rstrip("/")


def dedupe(records: Iterable[EvidenceRecord], seen_ids: set[str] = frozenset(),
           seen_urls: set[str] = frozenset(), seen_hashes: set[str] = frozenset(),
           rejected: set[str] = frozenset()) -> list[EvidenceRecord]:
    """Drop records already known by id, URL or content hash, or previously rejected (by id)."""
    ids, urls, hashes = set(seen_ids), {normalize_url(u) for u in seen_urls}, set(seen_hashes)
    out = []
    for r in records:
        url = normalize_url(r.url) if r.url else ""
        if r.evidence_id in ids or r.evidence_id in rejected or r.content_hash in hashes or (url and url in urls):
            continue
        ids.add(r.evidence_id)
        hashes.add(r.content_hash)
        if url:
            urls.add(url)
        out.append(r)
    return out


# ---------- Documents + store ----------

def to_document(record: EvidenceRecord) -> Document:
    """One record -> one Document; metadata keeps every field plus the source's display extras."""
    meta = record.model_dump(exclude={"text", "extra"})
    meta.update(record.extra)
    return Document(id=record.evidence_id, page_content=record.text, metadata=meta)


def upsert_new(vs: InMemoryVectorStore, docs: list[Document]) -> int:
    """Add only documents whose id is not in the store yet (Appendix A9). Returns how many were embedded."""
    existing = {d.id for d in vs.get_by_ids([d.id for d in docs])}
    new = [d for d in docs if d.id not in existing]
    if new:
        vs.add_documents(new)
    return len(new)


def save_records(records: list[EvidenceRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in records:
            f.write(r.model_dump_json() + "\n")


def load_records(path: Path) -> list[EvidenceRecord]:
    if not path.exists():
        return []
    return [EvidenceRecord.model_validate_json(line) for line in path.read_text().splitlines() if line.strip()]
