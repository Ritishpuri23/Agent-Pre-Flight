"""Hybrid retrieval: dense (vector) + sparse (BM25), fused with Reciprocal Rank Fusion."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from pydantic import BaseModel, model_validator
from rank_bm25 import BM25Okapi

RRF_K = 60
CANDIDATES = 30
SNIPPET_CHARS = 400
_TOKEN = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")


class Hit(BaseModel):
    """One retrieved evidence item: metadata, fused score and a short snippet.

    `incident_id` and `all_classes` mirror `evidence_id` and `failure_classes` (v1 names kept
    so the graph, codegen, UI and evals read hits the same way for every source).
    """

    evidence_id: str
    source: str = "agent_postmortems"
    source_name: str = "agent-postmortems"
    kind: str = "incident"
    collection: str = "incidents"
    title: str
    date: str
    url: str
    permalink: str = ""
    failure_classes: list[str] = []
    primary_failure_class: str = "other"
    incident_type: str = "incident"
    severity: str = "unknown"
    reversibility: str = "unknown"
    attack_vector: str = "unknown"
    owasp_llm: list[str] = []
    owasp_agentic: list[str] = []
    related_incidents: list[str] = []
    fresh: bool = False
    verified: bool = True
    score: float
    snippet: str
    content: str = ""   # full page_content, used to format evidence for the LLM
    incident_id: str = ""
    all_classes: list[str] = []

    @model_validator(mode="after")
    def _aliases(self):
        self.incident_id = self.evidence_id
        self.all_classes = list(self.failure_classes)
        if not self.permalink:
            self.permalink = self.url
        if self.primary_failure_class == "other" and self.failure_classes:
            self.primary_failure_class = self.failure_classes[0]
        return self


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens; keeps hyphenated/underscored terms like 'send_email' whole."""
    return _TOKEN.findall(text.lower())


def rrf_fuse(rankings: Iterable[Sequence[str]], k: int = RRF_K) -> dict[str, float]:
    """Reciprocal Rank Fusion: score(id) = sum over rankings of 1 / (k + rank), rank from 1."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return scores


def top_ids(scores: dict[str, float], n: int) -> list[str]:
    """Highest scores first; ties broken by id so the order is deterministic."""
    return sorted(scores, key=lambda i: (-scores[i], i))[:n]


def make_snippet(page_content: str, limit: int = SNIPPET_CHARS) -> str:
    """Trigger + root cause (or the summary, for sources without them), cut to `limit` characters."""
    fields = {}
    for line in page_content.splitlines():
        key, _, value = line.partition(": ")
        fields[key] = value
    if fields.get("TRIGGER") or fields.get("ROOT CAUSE"):
        text = f"Trigger: {fields.get('TRIGGER', '')} Root cause: {fields.get('ROOT CAUSE', '')}".strip()
    else:
        text = f"Summary: {fields.get('SUMMARY', page_content)}".strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def make_filter(*, collection: str | None = None, exclude: Iterable[str] = frozenset(),
                classes: set[str] | None = None, as_of: str | None = None,
                include_fresh: bool = False, fresh_only: bool = False,
                kinds: set[str] | None = None) -> Callable[[Document], bool]:
    """Appendix A10. Used for both the dense search and the BM25 candidate list."""
    exclude = set(exclude)
    classes = set(classes) if classes is not None else None

    def keep(doc: Document) -> bool:
        m = doc.metadata
        if collection and m.get("collection", "incidents") != collection:
            return False
        if m["evidence_id"] in exclude:
            return False
        if as_of and m["date"] >= as_of:            # ISO dates compare correctly as strings
            return False
        if m.get("fresh") and not (include_fresh or fresh_only):
            return False
        if fresh_only and not m.get("fresh"):
            return False
        if m.get("duplicate_of"):
            return False
        if kinds is not None and m.get("kind") not in kinds:
            return False
        return classes is None or bool(set(m["failure_classes"]) & classes)
    return keep


class HybridRetriever:
    """Dense + BM25 search over evidence Documents, fused with RRF."""

    def __init__(self, vectorstore: InMemoryVectorStore, docs: list[Document], manifest: dict | None = None):
        """Wrap an already-populated vector store and the same docs (for BM25)."""
        self.vs = vectorstore
        self.docs = docs
        self.manifest = manifest or {}
        self.by_id: dict[str, Document] = {d.metadata["evidence_id"]: d for d in docs}
        self._bm25 = BM25Okapi([tokenize(d.page_content) for d in docs])

    @classmethod
    def load(cls, index_dir: Path | None = None, embeddings: tuple[Embeddings, str] | None = None,
             corpus: str | None = None) -> "HybridRetriever":
        """Load a saved index (raises if the embedding model changed)."""
        from preflight.ingest import load_index

        vs, docs, manifest = load_index(index_dir, embeddings, corpus)
        return cls(vs, docs, manifest)

    @classmethod
    def from_documents(cls, docs: list[Document], embeddings: Embeddings) -> "HybridRetriever":
        """Build an in-memory retriever directly (used by tests)."""
        vs = InMemoryVectorStore(embeddings)
        vs.add_documents(docs)
        return cls(vs, docs)

    def dense_ids(self, query: str, keep: Callable[[Document], bool], n: int = CANDIDATES) -> list[str]:
        """Top-n ids by embedding similarity, after filtering."""
        return [d.metadata["evidence_id"] for d in self.vs.similarity_search(query, k=n, filter=keep)]

    def sparse_ids(self, query: str, keep: Callable[[Document], bool], n: int = CANDIDATES) -> list[str]:
        """Top-n ids by BM25 score, after filtering; zero-score docs are dropped."""
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(self.docs)),
                       key=lambda i: (-scores[i], self.docs[i].metadata["evidence_id"]))
        return [self.docs[i].metadata["evidence_id"] for i in order
                if scores[i] > 0 and keep(self.docs[i])][:n]

    def search(self, query: str, k: int = 5, exclude: Iterable[str] = frozenset(),
               classes: set[str] | None = None, *, collection: str | None = None, as_of: str | None = None,
               include_fresh: bool = False, fresh_only: bool = False, kinds: set[str] | None = None) -> list[Hit]:
        """Hybrid search: dense top 30 + BM25 top 30, RRF-fused, top k returned."""
        keep = make_filter(collection=collection, exclude=exclude, classes=classes, as_of=as_of,
                           include_fresh=include_fresh, fresh_only=fresh_only, kinds=kinds)
        scores = rrf_fuse([self.dense_ids(query, keep), self.sparse_ids(query, keep)])
        return [self._to_hit(i, scores[i]) for i in top_ids(scores, k)]

    def near_duplicates(self, text: str, threshold: float = 0.92) -> dict[str, float]:
        """Ids of stored evidence whose embedding has cosine > threshold with `text` (same event, other id)."""
        import numpy as np

        q = np.asarray(self.vs.embedding.embed_query(text), dtype=float)
        ids = list(self.vs.store)
        if not ids:
            return {}
        m = np.asarray([self.vs.store[i]["vector"] for i in ids], dtype=float)
        sims = m @ q / (np.linalg.norm(m, axis=1) * np.linalg.norm(q) + 1e-12)
        return {self.vs.store[i]["metadata"]["evidence_id"]: round(float(s), 3)
                for i, s in zip(ids, sims) if s > threshold}

    def _to_hit(self, evidence_id: str, score: float) -> Hit:
        """Build a Hit from a stored document."""
        doc = self.by_id[evidence_id]
        return Hit(**doc.metadata, score=score, snippet=make_snippet(doc.page_content), content=doc.page_content)
