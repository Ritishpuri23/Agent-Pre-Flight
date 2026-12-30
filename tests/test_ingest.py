"""Record -> Document, misuse exclusion, index build/load with a fake embedding."""

import copy
import json
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from preflight import ingest

FIXTURE = Path(__file__).parent / "fixtures" / "incidents_sample.json"
METADATA_KEYS = {
    # EvidenceRecord fields
    "evidence_id", "source", "kind", "collection", "title", "date", "url", "failure_classes", "capabilities",
    "owasp", "license", "fresh", "verified", "duplicate_of", "content_hash", "fetched_at",
    # agent-postmortems display extras
    "source_name", "permalink", "primary_failure_class", "incident_type", "severity", "reversibility",
    "attack_vector", "owasp_llm", "owasp_agentic", "related_incidents",
}


@pytest.fixture
def envelope() -> dict:
    return json.loads(FIXTURE.read_text())


def _fake_emb(name: str = "fake:test"):
    return DeterministicFakeEmbedding(size=16), name


def test_validate_corpus_ok(envelope) -> None:
    assert len(ingest.validate_corpus(envelope)) == 4


def test_validate_corpus_bad_count(envelope) -> None:
    envelope["count"] = 99
    with pytest.raises(ingest.CorpusError, match="count"):
        ingest.validate_corpus(envelope)


def test_validate_corpus_missing_field(envelope) -> None:
    del envelope["incidents"][0]["root_cause"]
    with pytest.raises(ingest.CorpusError, match="root_cause"):
        ingest.validate_corpus(envelope)


def test_to_document_replit(envelope) -> None:
    rec = next(r for r in envelope["incidents"] if r["incident_id"] == "2025-replit-prod-db-deletion")
    doc = ingest.to_document(rec)
    assert doc.id == "2025-replit-prod-db-deletion"
    lines = doc.page_content.splitlines()
    assert [ln.split(":")[0] for ln in lines] == [
        "TITLE", "SUMMARY", "SYSTEM", "FAILURE CHAIN", "TRIGGER", "ROOT CAUSE", "PREVENTION"]
    assert "unsafe-action/data-deletion → excessive-agency/missing-approval-gate" in doc.page_content
    assert "tools=database, code-execution" in doc.page_content
    assert doc.metadata["failure_classes"] == ["unsafe-action", "excessive-agency", "hallucination"]
    assert (doc.metadata["source"], doc.metadata["kind"], doc.metadata["collection"]) == (
        "agent_postmortems", "incident", "incidents")
    assert doc.metadata["license"] == "CC-BY-4.0"
    assert doc.metadata["permalink"].endswith("/2025-replit-prod-db-deletion/")
    assert doc.metadata["url"].startswith("http")


def test_all_metadata_keys_present(envelope) -> None:
    for rec in envelope["incidents"]:
        assert set(ingest.to_document(rec).metadata) == METADATA_KEYS


def test_optional_fields_tolerated(envelope) -> None:
    rec = copy.deepcopy(envelope["incidents"][0])
    rec.pop("mappings", None)
    rec["related_incidents"] = None
    md = ingest.to_document(rec).metadata
    assert md["owasp_llm"] == [] and md["owasp_agentic"] == [] and md["related_incidents"] == []


def test_misuse_excluded_by_default(envelope) -> None:
    docs, excluded = ingest.select_documents(envelope["incidents"])
    assert excluded == 1
    assert all(d.metadata["primary_failure_class"] != "autonomous-misuse" for d in docs)
    docs_all, excluded_all = ingest.select_documents(envelope["incidents"], include_misuse=True)
    assert (len(docs_all), excluded_all) == (4, 0)


def test_build_and_load_index(tmp_path) -> None:
    idx = tmp_path / "index"
    m = ingest.build_index(raw_path=FIXTURE, index_dir=idx, embeddings=_fake_emb())
    assert (m["doc_count"], m["excluded_misuse"], m["embeddings"]) == (3, 1, "fake:test")
    assert {p.name for p in idx.iterdir()} == {"vectors.json", "docs.jsonl", "manifest.json"}

    vs, docs, manifest = ingest.load_index(idx, embeddings=_fake_emb())
    assert [d.id for d in docs] == [d.id for d in vs.get_by_ids([d.id for d in docs])]
    assert manifest["doc_count"] == 3

    again = ingest.build_index(raw_path=FIXTURE, index_dir=idx, embeddings=_fake_emb())
    assert again.get("skipped") is True


def test_load_index_rejects_other_embedding_model(tmp_path) -> None:
    idx = tmp_path / "index"
    ingest.build_index(raw_path=FIXTURE, index_dir=idx, embeddings=_fake_emb("fake:a"))
    with pytest.raises(ingest.IndexMismatchError, match="rebuild the index"):
        ingest.load_index(idx, embeddings=_fake_emb("fake:b"))
