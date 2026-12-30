"""Fetch the agent-postmortems corpus, validate it, and build the search index.

Corpora:
- v1:   agent-postmortems (145 docs without autonomous-misuse)            -> data/index/
- v1_5: v1 + relevant, non-duplicate AI Incident Database items          -> data/index/v1_5/

An index is three files: vectors.json (InMemoryVectorStore.dump), docs.jsonl (BM25 + lookup)
and manifest.json (versions, embedding model, counts per source and collection).
"""

from __future__ import annotations

import json
import os
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

from preflight import corpus as corpus_mod
from preflight.config import CACHE_DIR, CORPUS_URL_TEMPLATE, CORPUS_VERSION, INDEX_DIR, RAW_DIR
from preflight.sources import agent_postmortems
from preflight.taxonomy import MISUSE_CLASS

REQUIRED_FIELDS: tuple[str, ...] = (
    "incident_id", "title", "summary", "date", "incident_type", "severity", "system",
    "primary_failure_class", "failure_classes", "attack_vector", "trigger", "root_cause",
    "contributing_factors", "prevention", "blast_radius", "sources",
)
CORPORA = ("v1", "v1_5", "v2")
AIID_RECORDS = CACHE_DIR / "aiid_records.jsonl"
ARXIV_RECORDS = CACHE_DIR / "arxiv_records.jsonl"
OPENALEX_RECORDS = CACHE_DIR / "openalex_records.jsonl"
POSTMORTEMS_FRESH = CACHE_DIR / "postmortems_fresh.jsonl"   # agent-postmortems items newer than the pinned export
CORPUS_SOURCES = {
    "v1": "swarmproof/agent-postmortems",
    "v1_5": "agent-postmortems + AI Incident Database (agent subset)",
    "v2": "agent-postmortems + AI Incident Database + arXiv + OpenAlex + curated patterns",
}


class CorpusError(ValueError):
    """The downloaded corpus is malformed."""


class IndexMismatchError(RuntimeError):
    """The saved index was built with a different embedding model."""


def index_dir_for(corpus: str | None = None) -> Path:
    """data/index for v1 (unchanged from v1), data/index/<corpus> otherwise. Default: PREFLIGHT_CORPUS or v1."""
    corpus = corpus or os.getenv("PREFLIGHT_CORPUS", "").strip() or "v1"
    if corpus not in CORPORA:
        raise ValueError(f"corpus must be one of {CORPORA}, got {corpus!r}")
    return INDEX_DIR if corpus == "v1" else INDEX_DIR / corpus


# ---------- Fetch + validate ----------

def validate_corpus(envelope: dict) -> list[dict]:
    """Check the envelope count and required fields; return the incident list."""
    incidents = envelope.get("incidents")
    if not isinstance(incidents, list):
        raise CorpusError("envelope has no 'incidents' list")
    if envelope.get("count") != len(incidents):
        raise CorpusError(f"count={envelope.get('count')} but {len(incidents)} incidents present")
    for rec in incidents:
        missing = [f for f in REQUIRED_FIELDS if f not in rec]
        if missing:
            raise CorpusError(f"{rec.get('incident_id', '?')}: missing {missing}")
    return incidents


def fetch(version: str = CORPUS_VERSION, dest: Path = RAW_DIR / "incidents.json") -> int:
    """Download the pinned corpus export, validate it, save it and return the incident count."""
    url = CORPUS_URL_TEMPLATE.format(version=version)
    with urllib.request.urlopen(url, timeout=60) as resp:
        raw = resp.read()
    incidents = validate_corpus(json.loads(raw))
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw)
    dest.with_suffix(".version").write_text(version)
    return len(incidents)


def load_raw(path: Path = RAW_DIR / "incidents.json") -> dict:
    """Load the saved corpus envelope."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `preflight fetch-data` first")
    return json.loads(path.read_text())


def _corpus_version(raw_path: Path) -> str:
    """The release recorded by fetch() next to the raw file, else the pinned default."""
    marker = raw_path.with_suffix(".version")
    return marker.read_text().strip() if marker.exists() else CORPUS_VERSION


# ---------- Records -> Documents ----------

def to_document(rec: dict) -> Document:
    """One agent-postmortems incident -> one Document (EvidenceRecord metadata names)."""
    return corpus_mod.to_document(agent_postmortems.to_record(rec))


def select_documents(incidents: list[dict], include_misuse: bool = False) -> tuple[list[Document], int]:
    """Convert records to Documents; drop autonomous-misuse unless asked. Returns (docs, n_excluded)."""
    keep = [r for r in incidents if include_misuse or r["primary_failure_class"] != MISUSE_CLASS]
    return [to_document(r) for r in keep], len(incidents) - len(keep)


def aiid_documents(records_path: Path = AIID_RECORDS, include_misuse: bool = False) -> list[Document]:
    """Relevant, non-duplicate AIID records saved by `preflight ingest-aiid` (misuse dropped as for v1)."""
    return [corpus_mod.to_document(r) for r in corpus_mod.load_records(records_path)
            if (r.verified or r.fresh) and not r.duplicate_of and r.failure_classes
            and (include_misuse or r.failure_classes[0] != MISUSE_CLASS)]


def arxiv_documents(records_path: Path = ARXIV_RECORDS) -> list[Document]:
    """Relevant papers saved by `preflight ingest-arxiv` / `ingest-openalex` (research + defenses)."""
    from preflight.sources.arxiv import is_useful

    return [corpus_mod.to_document(r) for r in corpus_mod.load_records(records_path)
            if (r.verified or r.fresh) and not r.duplicate_of and is_useful(r)]


def pattern_documents() -> list[Document]:
    """The hand-written safer-design patterns (defenses collection)."""
    from preflight.sources.curated import pattern_records

    return [corpus_mod.to_document(r) for r in pattern_records()]


def extra_documents(corpus: str, include_misuse: bool = False, aiid_records: Path = AIID_RECORDS,
                    arxiv_records: Path = ARXIV_RECORDS, openalex_records: Path | None = None) -> list[Document]:
    """Documents a corpus adds on top of agent-postmortems."""
    docs: list[Document] = []
    openalex_records = openalex_records or (arxiv_records.parent / OPENALEX_RECORDS.name)
    if corpus in ("v1_5", "v2"):
        docs += aiid_documents(aiid_records, include_misuse)
    if corpus == "v2":
        docs += arxiv_documents(arxiv_records) + arxiv_documents(openalex_records) + pattern_documents()
        fresh_pm = arxiv_records.parent / POSTMORTEMS_FRESH.name
        docs += [corpus_mod.to_document(r) for r in corpus_mod.load_records(fresh_pm)
                 if (r.verified or r.fresh) and (include_misuse or r.extra.get("primary_failure_class") != MISUSE_CLASS)]
    return docs


# ---------- Index write / build / load ----------

def docs_from_store(vs: InMemoryVectorStore) -> list[Document]:
    """Every document in a store, sorted by id (deterministic docs.jsonl)."""
    return sorted((Document(id=i, page_content=v["text"], metadata=v["metadata"]) for i, v in vs.store.items()),
                  key=lambda d: d.id)


def counts(docs: list[Document]) -> dict:
    return {"by_source": dict(sorted(Counter(d.metadata["source"] for d in docs).items())),
            "by_collection": dict(sorted(Counter(d.metadata["collection"] for d in docs).items()))}


def write_index(vs: InMemoryVectorStore, index_dir: Path, manifest: dict) -> dict:
    """Persist vectors.json, docs.jsonl and manifest.json (doc counts recomputed from the store)."""
    docs = docs_from_store(vs)
    index_dir.mkdir(parents=True, exist_ok=True)
    vs.dump(str(index_dir / "vectors.json"))
    with (index_dir / "docs.jsonl").open("w") as f:
        for d in docs:
            f.write(json.dumps({"id": d.id, "page_content": d.page_content, "metadata": d.metadata}) + "\n")
    manifest = {**manifest, "doc_count": len(docs), **counts(docs),
                "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (index_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def build_index(
    include_misuse: bool = False,
    force: bool = False,
    *,
    corpus: str = "v1",
    raw_path: Path = RAW_DIR / "incidents.json",
    index_dir: Path | None = None,
    embeddings: tuple[Embeddings, str] | None = None,
    aiid_records: Path = AIID_RECORDS,
    arxiv_records: Path = ARXIV_RECORDS,
) -> dict:
    """Embed the chosen corpus and write the index. Returns the manifest.

    Skips work (returns the existing manifest) if an index exists and `force` is False.
    """
    index_dir = index_dir or index_dir_for(corpus)
    manifest_path = index_dir / "manifest.json"
    if manifest_path.exists() and not force:
        manifest = json.loads(manifest_path.read_text())
        manifest["skipped"] = True
        return manifest

    incidents = validate_corpus(load_raw(raw_path))
    docs, n_excluded = select_documents(incidents, include_misuse)
    docs += extra_documents(corpus, include_misuse, aiid_records, arxiv_records)

    if embeddings is None:
        from preflight.config import get_embeddings

        embeddings = get_embeddings()
    emb, emb_name = embeddings
    vs = InMemoryVectorStore(emb)
    vs.add_documents(docs)
    return write_index(vs, index_dir, {
        "corpus": corpus,
        "corpus_source": CORPUS_SOURCES[corpus],
        "corpus_version": _corpus_version(raw_path),
        "excluded_misuse": n_excluded,
        "include_misuse": include_misuse,
        "embeddings": emb_name,
    })


def upsert_corpus(corpus: str, seed: str, *, embeddings: tuple[Embeddings, str] | None = None,
                  index_dir: Path | None = None, seed_dir: Path | None = None,
                  aiid_records: Path = AIID_RECORDS, arxiv_records: Path = ARXIV_RECORDS) -> dict:
    """Bring `corpus`'s index up to date by embedding only documents it does not hold yet (Appendix A9).

    The first time, the store is seeded from `seed`'s saved vectors, so nothing already embedded is
    embedded again. Returns the manifest plus "upserted" (how many documents were embedded now).
    """
    index_dir = index_dir or index_dir_for(corpus)
    seed_dir = seed_dir or index_dir_for(seed)
    if embeddings is None:
        from preflight.config import get_embeddings

        embeddings = get_embeddings()
    start_dir = index_dir if (index_dir / "manifest.json").exists() else seed_dir
    vs, _, base = load_index(start_dir, embeddings)
    include_misuse = bool(base.get("include_misuse"))
    docs = extra_documents(corpus, include_misuse, aiid_records, arxiv_records)
    wanted = {d.id for d in docs}
    managed = {"v1_5": {"aiid"}, "v2": {"aiid", "arxiv", "openalex", "curated"}}.get(corpus, set())
    stale = [i for i, v in vs.store.items() if v["metadata"].get("source") in managed and i not in wanted]
    if stale:                                   # e.g. items a newer filter or duplicate marking excludes
        vs.delete(stale)
    upserted = corpus_mod.upsert_new(vs, docs)
    manifest = write_index(vs, index_dir, {
        **{k: base.get(k) for k in ("corpus_version", "excluded_misuse", "include_misuse", "embeddings",
                                    "aiid_snapshot")},
        "corpus": corpus, "corpus_source": CORPUS_SOURCES[corpus]})
    return {**manifest, "upserted": upserted, "removed": len(stale)}


def load_docs(index_dir: Path = INDEX_DIR) -> list[Document]:
    """Read docs.jsonl back into Documents (order preserved)."""
    docs = []
    with (index_dir / "docs.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            docs.append(Document(id=row["id"], page_content=row["page_content"], metadata=row["metadata"]))
    return docs


def load_index(
    index_dir: Path | None = None,
    embeddings: tuple[Embeddings, str] | None = None,
    corpus: str | None = None,
) -> tuple[InMemoryVectorStore, list[Document], dict]:
    """Load (vector store, docs, manifest); refuse if the embedding model changed."""
    index_dir = index_dir or index_dir_for(corpus)
    manifest_path = index_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"no index at {index_dir}; run `preflight build-index`")
    manifest = json.loads(manifest_path.read_text())
    from preflight.config import embeddings_name, get_embeddings

    emb_name = embeddings[1] if embeddings else embeddings_name()
    if manifest["embeddings"] != emb_name:
        raise IndexMismatchError(
            f"index was built with {manifest['embeddings']} but .env selects {emb_name}; "
            "rebuild the index with `preflight build-index --force`"
        )
    docs = load_docs(index_dir)
    if docs and "evidence_id" not in docs[0].metadata:
        raise IndexMismatchError("index uses the old v1 metadata format; rebuild with `preflight build-index --force`")
    emb = embeddings[0] if embeddings else get_embeddings()[0]
    vs = InMemoryVectorStore.load(str(index_dir / "vectors.json"), emb)
    return vs, docs, manifest
