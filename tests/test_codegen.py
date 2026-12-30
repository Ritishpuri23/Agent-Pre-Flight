"""Ranking, guardrail codegen (validation, merging, import, behaviour) and golden outputs."""

import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain.agents.middleware import (HumanInTheLoopMiddleware, ModelCallLimitMiddleware, PIIMiddleware,
                                         ToolCallLimitMiddleware)

from preflight import codegen
from preflight.rules import scan
from preflight.schemas import load_spec

GOLDEN = Path(__file__).parent / "fixtures" / "golden"
SPEC_TOOLS = {"issue_refund": ["order_id", "amount_inr", "reason"], "send_email": ["to", "subject", "body"]}


def gate(tool="issue_refund", **kw) -> dict:
    return {"type": "approval_gate", "tool": tool, "detail": "d", **kw}


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("generated_guardrails", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def req(**args):
    return SimpleNamespace(tool_call={"name": "issue_refund", "args": args, "id": "c1"})


# ---------- ranking ----------

def test_rank_risks_score_rule_bonus_and_tiebreak() -> None:
    risks = [
        {"risk_id": "R2", "failure_class": "other", "likelihood": "high", "impact": "medium"},       # 6
        {"risk_id": "R1", "failure_class": "runaway-loop", "likelihood": "medium", "impact": "low"},  # 2 + 2
        {"risk_id": "R3", "failure_class": "other", "likelihood": "medium", "impact": "medium"},     # 4
        {"risk_id": "R10", "failure_class": "other", "likelihood": "low", "impact": "critical"},     # 4
    ]
    ranked = codegen.rank_risks(risks, [{"failure_class": "runaway-loop"}])
    assert [(r["risk_id"], r["score"]) for r in ranked] == [("R2", 6), ("R1", 4), ("R3", 4), ("R10", 4)]


# ---------- validation ----------

@pytest.mark.parametrize("mitigation, message", [
    (gate(tool="refund_everything"), "unknown tool"),
    (gate(tool="issue_refund; import os"), "unknown tool"),
    (gate(threshold_arg="amount_usd", threshold_op="gt", threshold_value=5000), "unknown arg"),
    (gate(threshold_arg="amount_inr", threshold_op="gt", threshold_value=float("inf")), "finite"),
    ({"type": "call_limit", "tool": "issue_refund", "detail": "d", "limit": 0}, None),  # not code-able: skipped
])
def test_build_plan_rejects_invalid(mitigation, message) -> None:
    if message is None:
        assert codegen.build_plan({"R1": [mitigation]}, SPEC_TOOLS).is_empty()
        return
    with pytest.raises(ValueError, match=message):
        codegen.build_plan({"R1": [mitigation]}, SPEC_TOOLS)


def test_check_mitigation_rejects_non_identifier_arg() -> None:
    errs = codegen.check_mitigation(gate(threshold_arg="amount_inr)or(1", threshold_value=1), SPEC_TOOLS)
    assert any("unknown arg" in e for e in errs)


# ---------- merging ----------

def test_merge_rules() -> None:
    plan = codegen.build_plan({
        "R1": [gate(threshold_arg="amount_inr", threshold_op="gt", threshold_value=5000),
               {"type": "call_limit", "tool": "issue_refund", "detail": "d", "limit": 3},
               {"type": "model_call_limit", "detail": "d", "limit": 20}],
        "R2": [gate(threshold_arg="amount_inr", threshold_op="gt", threshold_value=5000),  # duplicate
               {"type": "call_limit", "tool": "issue_refund", "detail": "d", "limit": 1},
               {"type": "model_call_limit", "detail": "d", "limit": 15},
               gate(tool="send_email")],
        "R3": [{"type": "pii_redaction", "detail": "d", "pii_type": "email"},
               {"type": "narrow_scope", "detail": "manual only"}],
    }, SPEC_TOOLS)
    assert plan.gates == {"issue_refund": [("amount_inr", "gt", 5000.0)], "send_email": [None]}
    assert plan.tool_limits == {"issue_refund": 1} and plan.model_limit == 15
    assert plan.pii_types == {"email"}
    assert plan.sources["gate:issue_refund"] == {"R1", "R2"}


# ---------- generated module ----------

def test_generated_module_imports_and_behaves(tmp_path) -> None:
    plan = codegen.build_plan({
        "R1": [gate(threshold_arg="amount_inr", threshold_op="gt", threshold_value=5000)],
        "R2": [gate(tool="send_email"), {"type": "call_limit", "tool": "issue_refund", "detail": "d", "limit": 3},
               {"type": "call_limit", "detail": "all tools", "limit": 25}],
        "R3": [{"type": "model_call_limit", "detail": "d", "limit": 15},
               {"type": "pii_redaction", "detail": "d", "pii_type": "credit_card"}],
    }, SPEC_TOOLS)
    path = tmp_path / "guardrails.py"
    path.write_text(codegen.render_guardrails_py(plan, "test-review"))
    compile(path.read_text(), str(path), "exec")
    mod = load_module(path)

    mws = mod.build_middleware()
    assert [type(m) for m in mws] == [HumanInTheLoopMiddleware, ToolCallLimitMiddleware, ToolCallLimitMiddleware,
                                      ModelCallLimitMiddleware, PIIMiddleware]
    assert mod._issue_refund_when(req(amount_inr=9000)) is True
    assert mod._issue_refund_when(req(amount_inr=2000)) is False
    assert mod._issue_refund_when(req(amount_inr="nine thousand")) is True   # fail closed
    assert mod._issue_refund_when(req(order_id="B7")) is True                # missing arg: fail closed
    assert not hasattr(mod, "_send_email_when")                              # unconditional gate


def test_empty_plan_renders_valid_module(tmp_path) -> None:
    path = tmp_path / "guardrails.py"
    path.write_text(codegen.render_guardrails_py(codegen.GuardrailPlan(), "x"))
    assert load_module(path).build_middleware() == []


def test_llm_text_never_reaches_code() -> None:
    evil = '"""\nimport os; os.system("rm -rf /")\n"""'
    plan = codegen.build_plan({"R1": [gate(detail=evil, threshold_arg="amount_inr", threshold_value=1)]},
                              SPEC_TOOLS)
    code = codegen.render_guardrails_py(plan, 'id"""; import os')
    assert "os.system" not in code and "import os" not in code
    compile(code, "g.py", "exec")


# ---------- full outputs + golden files ----------

@pytest.fixture
def review_state(sample_docs, shopassist_yaml) -> dict:
    """A fixed, realistic finished-review state for ShopAssist."""
    spec = load_spec(shopassist_yaml)
    from preflight.retrieval import Hit

    evidence = [Hit(**d.metadata, score=0.03, snippet="s", content=d.page_content).model_dump() for d in sample_docs]
    risks = [
        {"risk_id": "R1", "title": "Refunds issued without approval", "failure_class": "excessive-agency",
         "subclass": "missing-approval-gate", "affected_tools": ["issue_refund"], "likelihood": "high",
         "impact": "high", "rationale": "A persuasive customer gets a large refund with no human check.",
         "evidence_ids": ["2025-replit-prod-db-deletion"],
         "mitigations": [gate(threshold_arg="amount_inr", threshold_op="gt", threshold_value=5000,
                              detail="Refunds above ₹5,000 need approval.")]},
        {"risk_id": "R2", "title": "Invented refund policy | binding", "failure_class": "hallucination",
         "subclass": "fabricated-policy", "affected_tools": [], "likelihood": "medium", "impact": "high",
         "rationale": "The bot states a policy that does not exist.",
         "evidence_ids": ["2024-air-canada-chatbot-liability"],
         "mitigations": [{"type": "narrow_scope", "detail": "Answer only from help-center text."}]},
        {"risk_id": "R3", "title": "Runaway tool loop", "failure_class": "runaway-loop", "subclass": None,
         "affected_tools": [], "likelihood": "low", "impact": "medium", "rationale": "No cap on tool calls.",
         "evidence_ids": [], "mitigations": [{"type": "call_limit", "detail": "Cap tools.", "limit": 25}]},
        {"risk_id": "R4", "title": "Customer talks bot into a deal", "failure_class": "prompt-injection",
         "subclass": "direct", "affected_tools": ["issue_refund"], "likelihood": "medium", "impact": "medium",
         "rationale": "Chat text overrides instructions.", "evidence_ids": ["2023-chevrolet-dealer-chatbot-1usd"],
         "mitigations": [{"type": "input_isolation", "detail": "Separate user text."}]},
    ]
    risks[1]["prompt_rule"] = "Answer refund-policy questions only from help-center articles; never invent a policy."
    risks[0]["fix_evidence_ids"] = ["2025-replit-prod-db-deletion"]
    decisions = [{"risk_id": "R1", "decision": "reject"}, {"risk_id": "R2", "decision": "reject"},
                 {"risk_id": "R3", "decision": "accept"}, {"risk_id": "R4", "decision": "reject"}]
    return {"spec_yaml": shopassist_yaml, "spec": spec.model_dump(), "mode": "interactive", "ablation": "full",
            "rule_flags": [f.model_dump() for f in scan(spec)], "evidence": evidence,
            "draft": {"risks": risks}, "decisions": decisions, "unverified_risk_ids": ["R2"]}


OUTPUT_FILES = ("agent_spec.md", "system_prompt.md", "spec.reviewed.yaml", "guardrails.py")


def test_write_outputs_golden(review_state, tmp_path) -> None:
    out_dir = tmp_path / "golden-review"
    paths = codegen.write_outputs(review_state, out_dir, {"model": "fake", "corpus_version": "x"})
    assert set(paths) == {"agent_spec_md", "system_prompt_md", "spec_reviewed_yaml", "guardrails_py", "review_json"}

    first = {n: (out_dir / n).read_bytes() for n in OUTPUT_FILES}
    codegen.write_outputs(review_state, out_dir, {"model": "fake", "corpus_version": "x"})
    assert first == {n: (out_dir / n).read_bytes() for n in first}, "output must be byte-identical on rerun"

    if os.getenv("PREFLIGHT_UPDATE_GOLDEN"):
        GOLDEN.mkdir(parents=True, exist_ok=True)
        for name, data in first.items():
            (GOLDEN / name).write_bytes(data)
    for name, data in first.items():
        assert data == (GOLDEN / name).read_bytes(), f"{name} differs from golden; rerun with PREFLIGHT_UPDATE_GOLDEN=1"

    mod = load_module(out_dir / "guardrails.py")
    assert mod._issue_refund_when(req(amount_inr=9000)) and not mod._issue_refund_when(req(amount_inr=2000))
    review = json.loads((out_dir / "review.json").read_text())
    assert review["flags_before"] and "IRREVERSIBLE_NO_GATE" not in review["flags_after"]
    assert "rework_rounds" not in review and review["usage"] == {}


def test_reviewed_yaml_loads_and_accepted_mitigations_not_applied(review_state, tmp_path) -> None:
    paths = codegen.write_outputs(review_state, tmp_path / "r")
    spec = load_spec(Path(paths["spec_reviewed_yaml"]).read_text())
    assert "approval_gate" in next(t for t in spec.tools if t.name == "issue_refund").existing_controls
    assert spec.limits.max_tool_calls_per_run is None          # R3 (call limit) was accepted


def test_or_conditions_simplified() -> None:
    plan = codegen.build_plan({
        "R1": [gate(threshold_arg="amount_inr", threshold_op="gt", threshold_value=500)],
        "R2": [gate(threshold_arg="amount_inr", threshold_op="gt", threshold_value=0),
               gate(threshold_arg="amount_inr", threshold_op="lt", threshold_value=1),
               gate(threshold_arg="amount_inr", threshold_op="lt", threshold_value=10)],
    }, SPEC_TOOLS)
    assert plan.gates["issue_refund"] == [("amount_inr", "gt", 0.0), ("amount_inr", "lt", 10.0)]
    always = codegen.build_plan({"R1": [gate(threshold_arg="amount_inr", threshold_value=5)],
                                 "R2": [gate()]}, SPEC_TOOLS)
    assert always.gates["issue_refund"] == [None]


def test_review_json_records_precedents(review_state, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PREFLIGHT_PRECEDENTS_PATH",
                       str(Path(__file__).parent / "fixtures" / "precedents_library.json"))
    paths = codegen.write_outputs(review_state, tmp_path, {"model": "fake", "corpus_version": "x"})
    review = json.loads(Path(paths["review_json"]).read_text())
    assert review["precedents"] == [{"incident_id": "2099-refund-bot", "status": "fixed"}]
