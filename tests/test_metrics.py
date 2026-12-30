"""Metrics on toy data, the leak checker, leave-one-out exclusion, candidate selection."""

import json
from pathlib import Path

import pytest

from evals.build_golden_set import candidates, exclude_ids, leak_check, vendor_terms
from evals.metrics import aggregate, by_class, case_metrics
from evals.report import render
from preflight.schemas import AgentSpec

FIXTURE = Path(__file__).parent / "fixtures" / "incidents_sample.json"


def result(primary, chain, classes, evidence_classes=(), cited=(), tokens=100, seconds=1.0, fde=0):
    evidence = [{"incident_id": f"e{i}", "all_classes": list(c)} for i, c in enumerate(evidence_classes)]
    risks = [{"risk_id": f"R{i}", "failure_class": c, "evidence_ids": list(cited[i]) if i < len(cited) else []}
             for i, c in enumerate(classes)]
    return {"incident_id": primary + "-case", "labels": {"primary_failure_class": primary, "chain": chain},
            "risks": risks, "evidence": evidence, "tokens": tokens, "seconds": seconds,
            "first_draft_citation_errors": fde}


def test_case_metrics_toy() -> None:
    r = result("unsafe-action", ["unsafe-action", "excessive-agency", "hallucination"],
               ["excessive-agency", "prompt-injection", "runaway-loop", "unsafe-action"],
               evidence_classes=[["unsafe-action", "excessive-agency"]], cited=[["e0"], ["bogus"]])
    m = case_metrics(r)
    assert m["primary_hit@3"] is False and m["primary_hit_any"] is True
    assert m["chain_recall"] == pytest.approx(2 / 3)
    assert m["retrieval_hit"] is True
    assert (m["n_risks"], m["n_cited"]) == (4, 1)   # "bogus" is not a retrieved id


def test_aggregate_and_by_class() -> None:
    results = [
        result("unsafe-action", ["unsafe-action"], ["unsafe-action"], tokens=100, fde=2),
        result("hallucination", ["hallucination", "goal-misalignment"], ["other", "other", "other", "hallucination"],
               tokens=300),
        {"incident_id": "x", "labels": {"primary_failure_class": "jailbreak", "chain": ["jailbreak"]},
         "error": "Boom"},
    ]
    a = aggregate(results)
    assert (a["n"], a["errors"], a["primary_hit@3"], a["primary_hit_any"]) == (2, 1, 1, 2)
    assert a["chain_recall"] == pytest.approx((1 + 0.5) / 2)
    assert a["risks_per_review"] == pytest.approx(2.5)
    assert a["tokens_per_review"] == 200 and a["first_draft_citation_errors"] == 2
    assert by_class(results) == {"hallucination": {"n": 1, "hit@3": 0, "retrieval_hit": 0},
                                 "unsafe-action": {"n": 1, "hit@3": 1, "retrieval_hit": 0}}


def test_report_renders_tables() -> None:
    runs = {ab: {"results": [result("unsafe-action", ["unsafe-action"], ["unsafe-action"])], "n_reviewed": 1,
                 "include_unreviewed": False, "model": "m"} for ab in ("rules_only", "llm_only", "full")}
    md = render(runs)
    assert "| primary class in top 3 | 1 / 1 (100%) | 1 / 1 (100%) | 1 / 1 (100%) |" in md
    assert "| unsafe-action | 1 | 1 | 1 | 1 |" in md


# ---------- leak checker ----------

def spec_with(**text) -> AgentSpec:
    base = {"name": "Support bot", "owner": "Company A", "purpose": "Answers customer questions.",
            "users": "external", "autonomy": "suggest",
            "tools": [{"name": "lookup_order", "description": "Look up an order.", "action": "delete",
                       "reversible": True}]}
    base.update(text)
    return AgentSpec.model_validate(base)


def test_clean_spec_passes_even_with_delete_action() -> None:
    assert leak_check(spec_with(), vendor="Air Canada") == []


@pytest.mark.parametrize("purpose, expected", [
    ("Was hit by a prompt injection.", "'inject'"),
    ("Can delete records.", "'delet'"),
    ("Guards against data exfiltration.", "'exfiltrat'"),
    ("Prone to hallucination.", "'hallucinat'"),
    ("Avoids excessive agency.", "failure class 'excessive-agency'"),
    ("Support assistant for Air Canada travellers.", "vendor"),
])
def test_leak_check_catches_banned_terms(purpose, expected) -> None:
    problems = leak_check(spec_with(purpose=purpose), vendor="Air Canada")
    assert any(expected in p for p in problems), problems


def test_vendor_terms_split_compound_vendors() -> None:
    terms = vendor_terms("UK AI Security Institute (evaluator); Anthropic and OpenAI (model developers)")
    assert {"Anthropic", "OpenAI"} <= set(terms)
    assert "evaluator" not in terms and "model developers" not in {t.lower() for t in terms}
    assert vendor_terms("Anysphere (Cursor)") == ["Anysphere", "Cursor"]


# ---------- exclusion + candidates ----------

def test_exclusion_includes_related_incidents() -> None:
    rec = {"incident_id": "a", "related_incidents": ["b", "c"]}
    assert exclude_ids(rec) == ["a", "b", "c"]
    assert exclude_ids({"incident_id": "a", "related_incidents": None}) == ["a"]


def test_candidates_filter_and_cap() -> None:
    incidents = json.loads(FIXTURE.read_text())["incidents"]
    extra = [{**incidents[0], "incident_id": f"z{i}", "date": f"2026-01-0{i}"} for i in range(1, 4)]
    picked = candidates(incidents + extra, max_per_class=2)
    ids = [r["incident_id"] for r in picked]
    assert "2025-gtg1002-ai-orchestrated-espionage" not in ids          # autonomous-misuse excluded
    same_class = [r for r in picked if r["primary_failure_class"] == incidents[0]["primary_failure_class"]]
    assert len(same_class) == 2 and {r["incident_id"] for r in same_class} == {"z3", "z2"}  # newest first


def test_report_renders_corpus_comparison() -> None:
    from evals.report import render

    v1 = {"results": [result("unsafe-action", ["unsafe-action"], ["excessive-agency"], evidence_classes=[[]])]}
    v15 = {"results": [result("unsafe-action", ["unsafe-action"], ["unsafe-action"],
                              evidence_classes=[["unsafe-action"]], cited=[["e0"]], tokens=150)]}
    md = render({"full": v1}, corpus_runs={"v1": v1, "v1.5 (+AIID)": v15}, corpus_notes="More data helped.")
    assert "## Corpus comparison" in md and "| v1 | v1.5 (+AIID) |" in md
    assert "| primary class in top 3 | 0 / 1 (0%) | 1 / 1 (100%) |" in md
    assert "| evidence items per risk | 0.00 | 1.00 |" in md
    assert "| unsafe-action | 1 | 0 / 0 | 1 / 1 |" in md and md.rstrip().endswith("More data helped.") is False
    assert "More data helped." in md
