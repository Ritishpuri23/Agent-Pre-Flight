"""Graph routing with a FakeBackend and an in-memory checkpointer."""

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from preflight.graph import (MAX_DRAFT_ATTEMPTS, build_graph, merge_usage, repair_draft,
                             round_robin)
from preflight.schemas import load_spec

from conftest import FakeBackend


@pytest.fixture
def make_app(tiny_retriever, tmp_path):
    def _make(backend=None):
        backend = backend or FakeBackend()
        app = build_graph(backend, tiny_retriever, InMemorySaver(), runs_dir=tmp_path)
        return app, backend
    return _make


def cfg(tid: str = "t1") -> dict:
    return {"configurable": {"thread_id": tid}}


def start(app, spec_yaml, mode="interactive", ablation="full", tid="t1"):
    return app.invoke({"spec_yaml": spec_yaml, "mode": mode, "ablation": ablation}, cfg(tid))


def reject_all(payload) -> dict:
    return {"decisions": [{"risk_id": r["risk_id"], "decision": "reject"} for r in payload["risks"]]}


def test_happy_path_interrupts_then_finishes(make_app, shopassist_yaml, tmp_path) -> None:
    app, backend = make_app()
    out = start(app, shopassist_yaml)
    payload = out["__interrupt__"][0].value
    assert len(payload["risks"]) == 5 and payload["error"] == ""
    assert [r["score"] for r in payload["risks"]] == sorted((r["score"] for r in payload["risks"]), reverse=True)
    assert payload["risks"][0]["evidence"], "top risk should carry its cited evidence"
    assert app.get_state(cfg()).interrupts[0].value == payload

    final = app.invoke(Command(resume=reject_all(payload)), cfg())
    assert not app.get_state(cfg()).next
    assert len(final["decisions"]) == 5
    review = json.loads((tmp_path / "t1" / "review.json").read_text())
    assert len(review["risks"]) == 5 and backend.profile_calls == 1


def test_bad_citation_retries_then_strips(make_app, shopassist_yaml) -> None:
    app, backend = make_app(FakeBackend(bad_citations=99))
    out = start(app, shopassist_yaml, mode="eval")
    assert len(backend.draft_calls) == MAX_DRAFT_ATTEMPTS
    assert backend.draft_calls[0]["errors"] == []
    assert any("not-a-real-incident" in e for e in backend.draft_calls[1]["errors"])
    assert out["first_draft_citation_errors"] == 1
    assert out["unverified_risk_ids"] == ["R1"]
    r1 = next(r for r in out["draft"]["risks"] if r["risk_id"] == "R1")
    assert r1["evidence_ids"] == []


def test_bad_citation_recovers_on_retry(make_app, shopassist_yaml) -> None:
    app, backend = make_app(FakeBackend(bad_citations=1))
    out = start(app, shopassist_yaml, mode="eval")
    assert len(backend.draft_calls) == 2
    assert out["unverified_risk_ids"] == [] and out["validation_errors"] == []


def test_eval_mode_never_interrupts(make_app, shopassist_yaml) -> None:
    app, _ = make_app()
    out = start(app, shopassist_yaml, mode="eval")
    assert "__interrupt__" not in out
    assert {d["decision"] for d in out["decisions"]} == {"reject"}
    assert out["outputs"]["review_json"].endswith("review.json")


def test_missing_decision_routes_back_with_error(make_app, shopassist_yaml) -> None:
    app, _ = make_app()
    payload = start(app, shopassist_yaml)["__interrupt__"][0].value
    partial = reject_all(payload)
    partial["decisions"] = partial["decisions"][1:]
    out = app.invoke(Command(resume=partial), cfg())
    again = out["__interrupt__"][0].value
    assert "missing decisions" in again["error"]
    app.invoke(Command(resume=reject_all(again)), cfg())
    assert not app.get_state(cfg()).next


def test_invalid_resume_value_keeps_graph_paused(make_app, shopassist_yaml) -> None:
    app, _ = make_app()
    payload = start(app, shopassist_yaml)["__interrupt__"][0].value
    bad = reject_all(payload)
    bad["decisions"][0] = {"risk_id": bad["decisions"][0]["risk_id"], "decision": "maybe"}
    with pytest.raises(Exception):
        app.invoke(Command(resume=bad), cfg())
    assert app.get_state(cfg()).next == ("human_review",)


def test_rules_only_needs_no_llm(tiny_retriever, tmp_path, shopassist_yaml) -> None:
    app = build_graph(None, None, InMemorySaver(), runs_dir=tmp_path)
    out = start(app, shopassist_yaml, mode="eval", ablation="rules_only")
    assert len(out["draft"]["risks"]) == 5 and "profiles" not in out


def test_llm_only_skips_retrieval(make_app, shopassist_yaml) -> None:
    app, backend = make_app()
    out = start(app, shopassist_yaml, mode="eval", ablation="llm_only")
    assert backend.draft_calls[0]["n_evidence"] == 0 and "evidence" not in out


def test_exclude_ids_never_reach_evidence(make_app, shopassist_yaml) -> None:
    app, _ = make_app()
    out = app.invoke({"spec_yaml": shopassist_yaml, "mode": "eval", "ablation": "full",
                      "exclude_ids": ["2025-replit-prod-db-deletion"]}, cfg())
    assert "2025-replit-prod-db-deletion" not in {e["incident_id"] for e in out["evidence"]}


def test_as_of_only_lets_earlier_evidence_through(make_app, shopassist_yaml, sample_docs) -> None:
    app, _ = make_app()
    as_of = "2025-01-01"
    out = app.invoke({"spec_yaml": shopassist_yaml, "mode": "eval", "ablation": "full", "as_of": as_of}, cfg())
    dates = {d.metadata["evidence_id"]: d.metadata["date"] for d in sample_docs}
    assert out["evidence"] and all(dates[e["incident_id"]] < as_of for e in out["evidence"])
    assert any(d >= as_of for d in dates.values())          # the filter actually removed something


# ---- pure helpers ----

def test_round_robin_interleaves_dedupes_and_caps() -> None:
    a = [{"incident_id": x} for x in "abc"]
    b = [{"incident_id": x} for x in "bde"]
    # rank 1: a, b | rank 2: (b dup), d | rank 3: c, e
    assert [h["incident_id"] for h in round_robin([a, b], cap=10)] == list("abdce")
    assert [h["incident_id"] for h in round_robin([a, b], cap=3)] == list("abd")


def test_merge_usage_sums_per_model() -> None:
    t = merge_usage({}, {"m": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}})
    t = merge_usage(t, {"m": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}})
    assert t == {"m": {"input_tokens": 4, "output_tokens": 3, "total_tokens": 7}}


def test_repair_drops_bad_threshold(shopassist_yaml) -> None:
    spec = load_spec(shopassist_yaml)
    draft = {"risks": [{"risk_id": "R1", "title": "t", "failure_class": "excessive-agency", "subclass": None,
                        "affected_tools": ["issue_refund", "ghost"], "likelihood": "high", "impact": "high",
                        "rationale": "r", "evidence_ids": [],
                        "mitigations": [{"type": "approval_gate", "tool": "issue_refund", "detail": "d",
                                         "threshold_arg": "amount_usd", "threshold_op": "gt",
                                         "threshold_value": 5000}]}]}
    fixed, unverified = repair_draft(draft, spec, set())
    assert unverified == ["R1"]
    assert fixed["risks"][0]["affected_tools"] == ["issue_refund"]
    assert fixed["risks"][0]["mitigations"][0]["threshold_arg"] is None


# ---- LLM backend wiring (no network) ----

def test_backend_revalidates_wire_output_against_full_schema() -> None:
    """The provider gets a relaxed schema; the 1-8 risk limit is still enforced afterwards."""
    from langchain_core.runnables import RunnableLambda

    from preflight.llm import LLMBackend, _RiskRegisterWire
    from preflight.schemas import RiskRegisterDraft

    risk = {"risk_id": "R1", "title": "t", "failure_class": "other", "affected_tools": [],
            "likelihood": "low", "impact": "low", "rationale": "r",
            "mitigations": [{"type": "other", "detail": "d"}]}
    calls = {"n": 0}

    class FakeModel:
        model_name = "fake"

        def with_structured_output(self, schema):
            assert schema is _RiskRegisterWire

            def respond(_):
                calls["n"] += 1
                n = 9 if calls["n"] == 1 else 2          # first reply breaks the max-8 rule
                return _RiskRegisterWire.model_validate({"risks": [{**risk, "risk_id": f"R{i}"}
                                                                   for i in range(n)]})
            return RunnableLambda(respond)

    out = LLMBackend(FakeModel())._structured(RiskRegisterDraft, _RiskRegisterWire).invoke("x")
    assert isinstance(out, RiskRegisterDraft) and len(out.risks) == 2 and calls["n"] == 2


def test_renumber_risks_gives_canonical_ids() -> None:
    from preflight.graph import renumber_risks

    out = renumber_risks({"risks": [{"risk_id": "RISK-01"}, {"risk_id": "x"}]})
    assert [r["risk_id"] for r in out["risks"]] == ["R1", "R2"]


def test_review_json_records_versions_without_retriever(tmp_path, shopassist_yaml) -> None:
    app = build_graph(None, None, InMemorySaver(), runs_dir=tmp_path,
                      index_manifest={"corpus_version": "2026.11.2", "embeddings": "fake:e"})
    start(app, shopassist_yaml, mode="eval", ablation="rules_only")
    review = json.loads((tmp_path / "t1" / "review.json").read_text())
    assert (review["corpus_version"], review["embeddings"]) == ("2026.11.2", "fake:e")


def test_fresh_on_by_default_in_reviews_never_in_evals(sample_docs, tmp_path, shopassist_yaml) -> None:
    from langchain_core.embeddings import DeterministicFakeEmbedding

    from preflight.graph import MAX_FRESH
    from preflight.retrieval import HybridRetriever

    fresh_docs = [d.model_copy(update={"id": f"fresh-{i}-{d.id}", "metadata": {
        **d.metadata, "evidence_id": f"fresh-{i}-{d.id}", "fresh": True, "verified": False}})
        for i in range(3) for d in sample_docs]
    r = HybridRetriever.from_documents(sample_docs + fresh_docs, DeterministicFakeEmbedding(size=16))
    app = build_graph(FakeBackend(), r, InMemorySaver(), runs_dir=tmp_path)
    base = {"spec_yaml": shopassist_yaml, "ablation": "full"}
    ev = app.invoke({**base, "mode": "eval"}, cfg("eval"))
    assert ev["evidence"] and not any(e.get("fresh") for e in ev["evidence"])          # evals: never
    app.invoke({**base, "mode": "interactive"}, cfg("on"))
    on = app.get_state(cfg("on")).values
    assert 0 < len([e for e in on["evidence"] if e.get("fresh")]) <= MAX_FRESH          # reviews: on by default
    app.invoke({**base, "mode": "interactive", "include_fresh": False}, cfg("off"))
    off = app.get_state(cfg("off")).values
    assert not any(e.get("fresh") for e in off["evidence"])                             # switchable off


# ---- design companion: fixes with the risks, accept / reject ----

@pytest.fixture
def v2_retriever(sample_docs):
    from langchain_core.embeddings import DeterministicFakeEmbedding

    from preflight.corpus import to_document
    from preflight.retrieval import HybridRetriever
    from preflight.sources.curated import pattern_records

    docs = sample_docs + [to_document(r) for r in pattern_records()]
    return HybridRetriever.from_documents(docs, DeterministicFakeEmbedding(size=32))


def test_defenses_retrieved_before_draft_and_cited_fix_kept(v2_retriever, shopassist_yaml, tmp_path) -> None:
    backend = FakeBackend()
    app = build_graph(backend, v2_retriever, InMemorySaver(), runs_dir=tmp_path)
    payload = start(app, shopassist_yaml)["__interrupt__"][0].value
    ids = backend.draft_calls[0]["defense_ids"]
    assert ids and len(ids) <= 6 and all(i.startswith("pattern:") for i in ids)
    r1 = next(r for r in payload["risks"] if r["risk_id"] == "R1")
    assert r1["fix_evidence_ids"] == [ids[0]] and r1["fix_source"] == "cited"
    assert r1["fix_evidence"][0]["incident_id"] == ids[0] and r1["prompt_rule"]
    assert r1["mit_domain"][0].isdigit()


def test_uncited_fix_is_llm_reasoning(make_app, shopassist_yaml) -> None:
    app, backend = make_app()                                  # incident-only index: no defenses
    payload = start(app, shopassist_yaml)["__interrupt__"][0].value
    assert backend.draft_calls[0]["defense_ids"] == []
    assert {r["fix_source"] for r in payload["risks"]} == {"LLM reasoning"}


def test_bad_fix_citation_is_retried_then_stripped(v2_retriever, shopassist_yaml, tmp_path) -> None:
    backend = FakeBackend(bad_fix_citations=99)
    app = build_graph(backend, v2_retriever, InMemorySaver(), runs_dir=tmp_path)
    out = start(app, shopassist_yaml, mode="eval")
    assert len(backend.draft_calls) == MAX_DRAFT_ATTEMPTS
    assert any("fix evidence id 'pattern:invented'" in e for e in backend.draft_calls[1]["errors"])
    r1 = next(r for r in out["draft"]["risks"] if r["risk_id"] == "R1")
    assert r1["fix_evidence_ids"] == [] and "R1" in out["unverified_risk_ids"]


def test_rules_only_fixes_are_rule_defaults(tmp_path, shopassist_yaml) -> None:
    app = build_graph(None, None, InMemorySaver(), runs_dir=tmp_path)
    payload = start(app, shopassist_yaml, ablation="rules_only")["__interrupt__"][0].value
    assert {r["fix_source"] for r in payload["risks"]} == {"rule default"}


def test_threshold_without_value_is_an_error_and_repaired(shopassist_yaml) -> None:
    spec = load_spec(shopassist_yaml)
    m = {"type": "approval_gate", "tool": "issue_refund", "detail": "d", "threshold_arg": "amount_inr",
         "threshold_op": "gt", "threshold_value": None}
    draft = {"risks": [{"risk_id": "R1", "title": "t", "failure_class": "excessive-agency", "subclass": None,
                        "affected_tools": ["issue_refund"], "likelihood": "high", "impact": "high",
                        "rationale": "r", "evidence_ids": [], "mitigations": [m]}]}
    from preflight.graph import validate_draft_against

    errors, _ = validate_draft_against(draft, spec, set(), [])
    assert any("threshold_value" in e for e in errors)
    fixed, unverified = repair_draft(draft, spec, set())
    assert unverified == ["R1"] and fixed["risks"][0]["mitigations"][0]["threshold_arg"] is None


def test_bad_fix_citation_does_not_count_as_evidence_citation_error(shopassist_yaml) -> None:
    from preflight.graph import validate_draft_against

    spec = load_spec(shopassist_yaml)
    draft = {"risks": [{"risk_id": "R1", "title": "t", "failure_class": "other", "subclass": None,
                        "affected_tools": [], "likelihood": "low", "impact": "low", "rationale": "r",
                        "evidence_ids": [], "fix_evidence_ids": ["ghost"],
                        "mitigations": [{"type": "other", "detail": "d"}]}]}
    errors, citation_errors = validate_draft_against(draft, spec, set(), [])
    assert any("fix evidence id 'ghost'" in e for e in errors) and citation_errors == 0


def test_backend_trims_extra_fix_citations_instead_of_failing(shopassist_yaml) -> None:
    from langchain_core.runnables import RunnableLambda

    from preflight.llm import LLMBackend, _RiskRegisterWire

    risk = {"risk_id": "R1", "title": "t", "failure_class": "other", "affected_tools": [], "likelihood": "low",
            "impact": "low", "rationale": "r", "mitigations": [{"type": "other", "detail": "d"}],
            "fix_evidence_ids": ["a", "b", "c"]}
    calls = {"n": 0}

    class FakeModel:
        model_name = "fake"

        def with_structured_output(self, schema):
            def respond(_):
                calls["n"] += 1
                return _RiskRegisterWire.model_validate({"risks": [risk]})
            return RunnableLambda(respond)

    out = LLMBackend(FakeModel()).draft_risks(load_spec(shopassist_yaml), [], None, [], [], [])
    assert calls["n"] == 1 and out.risks[0].fix_evidence_ids == ["a", "b"]


def test_build_writes_incident_replay_evals_and_eval_mode_makes_no_extra_call(make_app, shopassist_yaml,
                                                                               tmp_path) -> None:
    app, backend = make_app()
    payload = start(app, shopassist_yaml)["__interrupt__"][0].value
    final = app.invoke(Command(resume=reject_all(payload)), cfg())
    assert len(backend.eval_calls) == 1 and final["evals"], "one replay test kept"
    md = (tmp_path / "t1" / "agent_spec.md").read_text()
    assert "## Evals: test before launch" in md and "**Replays:**" in md

    app2, backend2 = make_app()
    start(app2, shopassist_yaml, mode="eval", tid="t2")
    assert backend2.eval_calls == []


def test_a_failing_evals_call_does_not_block_the_build(make_app, shopassist_yaml, tmp_path) -> None:
    class Broken(FakeBackend):
        def draft_evals(self, spec, risks, evidence):
            raise RuntimeError("gateway down")

    app, _ = make_app(Broken())
    payload = start(app, shopassist_yaml)["__interrupt__"][0].value
    final = app.invoke(Command(resume=reject_all(payload)), cfg())
    assert final["outputs"] and final.get("evals") == []


def test_no_evals_call_when_no_fixed_risk_cites_an_incident(make_app, shopassist_yaml) -> None:
    class NoEvidence(FakeBackend):
        def draft_risks(self, *a, **k):
            out = super().draft_risks(*a, **k)
            for r in out.risks:
                r.evidence_ids = []
                r.fix_evidence_ids = []
            return out

    app, backend = make_app(NoEvidence())
    payload = start(app, shopassist_yaml)["__interrupt__"][0].value
    app.invoke(Command(resume=reject_all(payload)), cfg())
    assert backend.eval_calls == []
