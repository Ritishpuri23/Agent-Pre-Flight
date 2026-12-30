"""Redesigns in the graph: propose_redesigns node, review choice and redesigned outputs."""

from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from preflight.corpus import to_document
from preflight.graph import build_graph
from preflight.retrieval import HybridRetriever
from preflight.rules import scan
from preflight.schemas import RedesignSet, load_spec
from preflight.sources.curated import pattern_records
from tests.conftest import FakeBackend

FIX_PATCH = [{"op": "set_tool_field", "tool": "send_email", "field": "destination", "value": "fixed"},
             {"op": "set_tool_field", "tool": "send_email", "field": "description",
              "value": "Send an email from support@ to the customer's address on the order."}]


class RedesignBackend(FakeBackend):
    """First call cites a non-retrieved source (plus one valid redesign); the retry is clean."""

    def __init__(self):
        super().__init__()
        self.redesign_calls: list[dict] = []

    def propose_redesigns(self, spec, flags, risks, defenses, errors):
        self.redesign_calls.append({"errors": list(errors), "defense_ids": [d["incident_id"] for d in defenses],
                                    "risk_ids": [r["risk_id"] for r in risks]})
        trifecta = next(r["risk_id"] for r in risks if r["failure_class"] == "data-exfiltration")
        real = self.redesign_calls[-1]["defense_ids"][0]
        good = {"redesign_id": "A", "risk_ids": [trifecta], "title": "Email only the address on the order",
                "change": "send_email can only reach the customer's address on file.",
                "keeps_purpose": "Follow-up emails still go to the customer.", "trade_off": "No other recipients.",
                "evidence_ids": [real], "patch": FIX_PATCH}
        bad = {**good, "redesign_id": "B", "title": "Invented source", "evidence_ids": ["pattern:not-retrieved"]}
        return RedesignSet.model_validate({"redesigns": [good, bad] if len(self.redesign_calls) == 1 else [good]})


@pytest.fixture
def v2_retriever(sample_docs):
    docs = sample_docs + [to_document(r) for r in pattern_records()]
    return HybridRetriever.from_documents(docs, DeterministicFakeEmbedding(size=32))


def cfg(tid="t1"):
    return {"configurable": {"thread_id": tid}}


def test_node_drops_unretrieved_sources_and_retries(v2_retriever, shopassist_yaml, tmp_path) -> None:
    backend = RedesignBackend()
    app = build_graph(backend, v2_retriever, InMemorySaver(), runs_dir=tmp_path)
    app.invoke({"spec_yaml": shopassist_yaml, "mode": "interactive", "ablation": "full"}, cfg())
    st = app.get_state(cfg())
    payload = st.interrupts[0].value
    changes = [d for r in payload["risks"] for d in r["design_changes"]]
    assert [d["title"] for d in changes] == ["Email only the address on the order"]
    d1 = changes[0]
    owner = next(r for r in payload["risks"] if r["design_changes"])
    assert owner["failure_class"] == "data-exfiltration"
    assert d1["redesign_id"] == "D1" and d1["flags_removed"] == ["TRIFECTA"] and d1["flags_added"] == []
    assert d1["evidence"] and d1["evidence"][0]["collection"] == "defenses"
    assert len(backend.redesign_calls) == 2 and "not in DEFENSES" in backend.redesign_calls[1]["errors"][0]
    assert len(backend.redesign_calls[0]["risk_ids"]) <= 4
    ids = backend.redesign_calls[0]["defense_ids"]
    assert ids == backend.draft_calls[0]["defense_ids"]        # the same defenses, retrieved once before drafting


def test_reject_and_accept_are_recorded(v2_retriever, shopassist_yaml, tmp_path) -> None:
    app = build_graph(RedesignBackend(), v2_retriever, InMemorySaver(), runs_dir=tmp_path)
    app.invoke({"spec_yaml": shopassist_yaml, "mode": "interactive", "ablation": "full"}, cfg())
    payload = app.get_state(cfg()).interrupts[0].value
    decisions = [{"risk_id": r["risk_id"], "decision": "accept" if i else "reject"}
                 for i, r in enumerate(payload["risks"])]
    app.invoke(Command(resume={"decisions": decisions}), cfg())
    values = app.get_state(cfg()).values
    assert not app.get_state(cfg()).next and values["decisions"] == decisions


def test_evals_and_incident_only_corpora_skip_redesigns(v2_retriever, tiny_retriever, shopassist_yaml,
                                                        tmp_path) -> None:
    backend = RedesignBackend()
    app = build_graph(backend, v2_retriever, InMemorySaver(), runs_dir=tmp_path)
    app.invoke({"spec_yaml": shopassist_yaml, "mode": "eval", "ablation": "full"}, cfg("e"))
    app2 = build_graph(backend, tiny_retriever, InMemorySaver(), runs_dir=tmp_path)
    app2.invoke({"spec_yaml": shopassist_yaml, "mode": "interactive", "ablation": "full"}, cfg("i"))
    assert backend.redesign_calls == []
    assert all(r["design_changes"] == [] for r in app2.get_state(cfg("i")).interrupts[0].value["risks"])
