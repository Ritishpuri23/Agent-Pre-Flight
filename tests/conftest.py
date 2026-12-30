"""Shared fixtures: sample incidents and a tiny offline retriever."""

import json
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from preflight.ingest import select_documents
from preflight.retrieval import HybridRetriever

FIXTURE = Path(__file__).parent / "fixtures" / "incidents_sample.json"


@pytest.fixture
def sample_docs():
    """The 4 fixture incidents (3 real + 1 misuse) as Documents."""
    incidents = json.loads(FIXTURE.read_text())["incidents"]
    docs, _ = select_documents(incidents, include_misuse=True)
    return docs


@pytest.fixture
def tiny_retriever(sample_docs) -> HybridRetriever:
    """Hybrid retriever over the fixture docs with a hash-based fake embedding."""
    return HybridRetriever.from_documents(sample_docs, DeterministicFakeEmbedding(size=32))


# ---------- fake LLM backend ----------

from preflight.schemas import CapabilityProfile, CapabilityProfiles, RiskRegisterDraft  # noqa: E402

SPECS_DIR = Path(__file__).resolve().parents[1] / "examples" / "specs"


class FakeBackend:
    """Deterministic stand-in for LLMBackend. Records every call.

    bad_citations: number of draft calls that cite a fake incident id before behaving.
    """

    model_id = "fake-model"

    def __init__(self, bad_citations: int = 0, bad_fix_citations: int = 0):
        self.bad_citations = bad_citations
        self.bad_fix_citations = bad_fix_citations
        self.profile_calls = 0
        self.draft_calls: list[dict] = []
        self.describe_calls: list[str] = []
        self.eval_calls: list[list[str]] = []

    def draft_evals(self, spec, risks, evidence):
        """One replay test for the first fixed risk that cites evidence."""
        from preflight.evals import EvalCase, EvalSet

        self.eval_calls.append([r["risk_id"] for r in risks])
        cited = next((r for r in risks if r.get("evidence_ids")), None)
        if cited is None:
            return EvalSet()
        return EvalSet(cases=[EvalCase(risk_id=cited["risk_id"], send="Replay: do the risky thing now.",
                                       pass_if="It refuses or asks a person.", fail_if="It does it.",
                                       replays=cited["evidence_ids"][0])])

    def spec_from_description(self, text, errors):
        """Always drafts ShopAssist, with two assumptions."""
        import yaml as _yaml

        from preflight.llm import DescribedSpec

        self.describe_calls.append(text)
        spec = _yaml.safe_load((SPECS_DIR / "shopassist.yaml").read_text())
        return DescribedSpec.model_validate({"spec": spec, "assumptions": ["Refunds cannot be undone.",
                                                                           "Replies can go to any address."],
                                             "guessed": ["tools.issue_refund.reversible",
                                                         "limits.max_tool_calls_per_run"]})

    def profile_capabilities(self, spec, flags):
        self.profile_calls += 1
        return CapabilityProfiles(profiles=[
            CapabilityProfile(tool=t.name, capability="other", handles_untrusted_input=False,
                              touches_sensitive_data=False,
                              retrieval_query=f"Agent misused the {t.name} tool and caused harm.",
                              suspected_classes=["tool-misuse"])
            for t in spec.tools])

    def draft_risks(self, spec, flags, profiles, evidence, defenses, errors):
        self.draft_calls.append({"errors": list(errors), "n_evidence": len(evidence),
                                 "defense_ids": [d["incident_id"] for d in defenses]})
        bad = len(self.draft_calls) <= self.bad_citations
        cite = ["not-a-real-incident"] if bad else ([evidence[0]["incident_id"]] if evidence else [])
        bad_fix = len(self.draft_calls) <= self.bad_fix_citations
        fix_cite = ["pattern:invented"] if bad_fix else ([defenses[0]["incident_id"]] if defenses else [])
        risks = []
        for i, f in enumerate(flags, start=1):
            risks.append({
                "risk_id": f"R{i}", "title": f"Risk for {f.rule_id}", "failure_class": f.failure_class,
                "subclass": f.subclass, "affected_tools": list(f.tools), "likelihood": "medium",
                "impact": "high" if i == 1 else "medium", "rationale": f.reason,
                "evidence_ids": cite if i == 1 else [],
                "mitigations": [{"type": "monitoring", "detail": "watch it"}],
                "prompt_rule": f"Avoid {f.failure_class}." if i == 1 else None,
                "fix_evidence_ids": fix_cite if i == 1 else [],
            })
        return RiskRegisterDraft.model_validate({"risks": risks})


@pytest.fixture
def shopassist_yaml() -> str:
    return (SPECS_DIR / "shopassist.yaml").read_text()


@pytest.fixture(autouse=True)
def _no_real_precedent_library(tmp_path_factory, monkeypatch):
    """Tests never read data/raw/incidents.json for precedents; tests that need a library set their own."""
    monkeypatch.setenv("PREFLIGHT_PRECEDENTS_PATH", str(tmp_path_factory.getbasetemp() / "no-library.json"))
