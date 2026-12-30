"""Evidence records, label cache, AIID mapping, duplicates and the ingest cascade."""

import json
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from preflight import corpus, ingest
from preflight.corpus import EvidenceLabel, LabelCache, collection_for, content_hash, label_batch
from preflight.sources import aiid, agent_postmortems

FIX = Path(__file__).parent / "fixtures"
CSV = FIX / "aiid_incidents_sample.csv"


class CountingLabeller:
    """Fake labeller: everything mentioning 'agent' or 'chatbot' is relevant."""

    def __init__(self):
        self.calls = 0

    def label_items(self, items):
        self.calls += len(items)
        out = []
        for it in items:
            rel = "agent" in it["text"].lower() or "chatbot" in it["text"].lower()
            out.append(EvidenceLabel(relevant=rel, kind="incident",
                                     failure_classes=["unsafe-action"] if rel else [],
                                     capabilities=["execute_code"] if rel else [], one_line="x"))
        return out


def test_collection_mapping() -> None:
    assert [collection_for(k) for k in ("incident", "hazard", "research_demo", "survey", "pattern")] == [
        "incidents", "incidents", "research", "research", "defenses"]


def test_aiid_column_mapping() -> None:
    rows = aiid.read_rows(CSV)
    recs = [aiid.to_record(r) for r in rows]
    r = recs[1]
    assert (r.evidence_id, r.source, r.kind, r.collection, r.date) == ("aiid:1700", "aiid", "incident",
                                                                         "incidents", "2026-03-02")
    assert r.url == "https://incidentdatabase.ai/cite/1700" and r.license == "CC-BY-SA-4.0"
    assert r.title == "Coding Agent Removes User Files"
    assert "with shell access ran" in r.text                    # whitespace normalised
    assert "reports" not in r.text.lower()                       # report text is never used
    assert r.content_hash == content_hash(r.title, r.text)
    assert [aiid.keyword_match(x) for x in recs] == [True, True, False]


def test_label_cache_hit_does_not_call_backend(tmp_path) -> None:
    recs = [aiid.to_record(r) for r in aiid.read_rows(CSV)]
    cache = LabelCache(tmp_path / "labels.json")
    lab = CountingLabeller()
    labels, new = label_batch(recs, cache, lab)
    assert (lab.calls, new, len(labels)) == (3, 3, 3)
    again = LabelCache(tmp_path / "labels.json")                # reload from disk
    labels2, new2 = label_batch(recs, again, lab)
    assert (lab.calls, new2) == (3, 0) and labels2 == labels
    labels3, _ = label_batch(recs, again, None)                 # no labeller needed when all cached
    assert len(labels3) == 3


def test_external_ids_duplicates_are_marked() -> None:
    recs = [aiid.to_record(r) for r in aiid.read_rows(CSV)]
    xref = agent_postmortems.aiid_cross_refs([{"incident_id": "2023-chevrolet-dealer-chatbot-1usd",
                                               "external_ids": {"aiid": 622}}, {"incident_id": "x"}])
    assert xref == {622: "2023-chevrolet-dealer-chatbot-1usd"}
    assert aiid.mark_cross_ref_duplicates(recs, xref) == 1
    assert recs[0].duplicate_of == "2023-chevrolet-dealer-chatbot-1usd"


def test_dedupe_by_id_url_hash_and_rejected() -> None:
    recs = [aiid.to_record(r) for r in aiid.read_rows(CSV)]
    dup_url = recs[1].model_copy(update={"evidence_id": "aiid:9999"})
    out = corpus.dedupe(recs + [dup_url], seen_ids={"aiid:622"}, rejected={"aiid:1701"})
    assert [r.evidence_id for r in out] == ["aiid:1700"]


def test_ingest_cascade_is_idempotent(tmp_path) -> None:
    emb = (DeterministicFakeEmbedding(size=16), "fake:e")
    v1 = tmp_path / "index"
    ingest.build_index(raw_path=FIX / "incidents_sample.json", index_dir=v1, embeddings=emb)
    incidents = json.loads((FIX / "incidents_sample.json").read_text())["incidents"]
    incidents[0] = {**incidents[0], "external_ids": {"aiid": 622}}
    kw = dict(embeddings=emb, incidents=incidents, v1_index_dir=v1, v15_index_dir=tmp_path / "v15",
              cache_dir=tmp_path / "cache", csv_path=CSV)

    lab = CountingLabeller()
    f1 = aiid.run_ingest(None, labeller=lab, **kw)
    assert (f1["fetched"], f1["cross_ref_duplicates"], f1["keyword"], f1["relevant"], f1["upserted"]) == (
        3, 1, 1, 1, 1)
    assert lab.calls == 1
    manifest = json.loads((tmp_path / "v15" / "manifest.json").read_text())
    assert manifest["by_source"] == {"agent_postmortems": 3, "aiid": 1}

    f2 = aiid.run_ingest(None, labeller=lab, **kw)
    assert (f2["new"], f2["labelled_now"], f2["upserted"]) == (0, 0, 0) and lab.calls == 1

    from preflight.retrieval import HybridRetriever

    r = HybridRetriever.load(tmp_path / "v15", emb)
    hits = r.search("coding agent removed user files with shell access", k=4)
    assert "aiid:1700" in [h.evidence_id for h in hits]
    hit = next(h for h in hits if h.evidence_id == "aiid:1700")
    assert hit.source_name == "AI Incident Database" and hit.all_classes == ["unsafe-action"]
    assert hit.snippet.startswith("Summary: ")


def test_as_of_and_duplicate_filters(sample_docs) -> None:
    from preflight.retrieval import make_filter

    keep = make_filter(as_of="2024-01-01")
    dates = {d.metadata["evidence_id"]: d.metadata["date"] for d in sample_docs}
    kept = {i for i, d in zip(dates, sample_docs) if keep(d)}
    assert kept == {i for i, dt in dates.items() if dt < "2024-01-01"}
    dup = sample_docs[0].model_copy(update={"metadata": {**sample_docs[0].metadata, "duplicate_of": "x"}})
    assert make_filter()(dup) is False
    fresh = sample_docs[0].model_copy(update={"metadata": {**sample_docs[0].metadata, "fresh": True}})
    assert make_filter()(fresh) is False and make_filter(include_fresh=True)(fresh) is True


def test_accept_near_duplicates_and_misuse_excluded(tmp_path) -> None:
    from preflight.corpus import save_records

    recs = [aiid.to_record(r) for r in aiid.read_rows(CSV)]
    recs[0].failure_classes, recs[1].failure_classes = ["autonomous-misuse"], ["unsafe-action"]
    recs[2].failure_classes = ["hallucination"]
    path = tmp_path / "aiid_records.jsonl"
    save_records(recs, path)
    assert [d.id for d in ingest.aiid_documents(path)] == ["aiid:1700", "aiid:1701"]
    assert len(ingest.aiid_documents(path, include_misuse=True)) == 3

    csv_path = tmp_path / "near_duplicates.csv"
    csv_path.write_text('aiid:1701,2024-air-canada-chatbot-liability,0.909,"Title, with comma"\n')
    assert aiid.accept_near_duplicates(csv_path, path) == 1
    assert aiid.accept_near_duplicates(csv_path, path) == 0          # idempotent
    assert [d.id for d in ingest.aiid_documents(path)] == ["aiid:1700"]


def test_persistent_label_failures_are_rejected_after_two_runs(tmp_path) -> None:
    class Refuses(CountingLabeller):
        def label_items(self, items):
            self.calls += len(items)
            return [None] * len(items)

    emb = (DeterministicFakeEmbedding(size=16), "fake:e")
    v1 = tmp_path / "index"
    ingest.build_index(raw_path=FIX / "incidents_sample.json", index_dir=v1, embeddings=emb)
    incidents = json.loads((FIX / "incidents_sample.json").read_text())["incidents"]
    kw = dict(embeddings=emb, incidents=incidents, v1_index_dir=v1, v15_index_dir=tmp_path / "v15",
              cache_dir=tmp_path / "cache", csv_path=CSV)
    lab = Refuses()
    calls = []
    for _ in range(3):
        aiid.run_ingest(None, labeller=lab, **kw)
        calls.append(lab.calls)
    assert calls == [1, 2, 2]                                        # retried once, then rejected
    rejected = json.loads((tmp_path / "cache" / "rejected.json").read_text())
    assert rejected["aiid:1700"] == "label_failed"


def test_whole_batch_failure_is_systemic_not_per_item() -> None:
    from preflight.llm import LabellingUnavailable, raise_if_systemic

    raise_if_systemic([EvidenceLabel(relevant=False, kind="other", failure_classes=[], capabilities=[],
                                     one_line="x"), ValueError("refused")])          # one refusal: fine
    raise_if_systemic([ValueError("refused")])                                        # single item: fine
    with pytest.raises(LabellingUnavailable, match="OPENAI_API_KEY"):
        raise_if_systemic([PermissionError("401"), PermissionError("401")])
