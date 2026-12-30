"""Applying a review's fixes to the spec: guardrail mitigations + design changes, conflicts skipped."""

from pathlib import Path

import pytest

from preflight.agent_spec import apply_fixes
from preflight.rules import scan
from preflight.schemas import load_spec

SPEC = load_spec((Path(__file__).resolve().parents[1] / "examples" / "specs" / "shopassist.yaml").read_text())


def risk(rid, mitigations, cls="excessive-agency"):
    return {"risk_id": rid, "title": f"Risk {rid}", "failure_class": cls, "affected_tools": [], "likelihood": "high",
            "impact": "high", "rationale": "r", "evidence_ids": [], "mitigations": mitigations}


def change(did, risk_ids, patch):
    return {"redesign_id": did, "risk_ids": risk_ids, "title": f"Change {did}", "change": "c", "keeps_purpose": "k",
            "trade_off": "t", "evidence_ids": ["pattern:x"], "patch": patch}


GATE = {"type": "approval_gate", "tool": "issue_refund", "detail": "approve refunds"}
FIXED = [{"op": "set_tool_field", "tool": "send_email", "field": "destination", "value": "fixed"}]


def test_reject_applies_gate_and_limit() -> None:
    risks = [risk("R1", [GATE, {"type": "call_limit", "limit": 10, "detail": "cap"}])]
    out = apply_fixes(SPEC, risks, [{"risk_id": "R1", "decision": "reject"}], [])
    tool = next(t for t in out.spec.tools if t.name == "issue_refund")
    assert "approval_gate" in tool.existing_controls and out.spec.limits.max_tool_calls_per_run == 10
    assert "IRREVERSIBLE_NO_GATE" in out.flags_before and "IRREVERSIBLE_NO_GATE" not in out.flags_after
    assert [r["risk_id"] for r in out.rejected] == ["R1"] and out.accepted == []


def test_accept_changes_nothing() -> None:
    risks = [risk("R1", [GATE])]
    out = apply_fixes(SPEC, risks, [{"risk_id": "R1", "decision": "accept"}], [change("D1", ["R1"], FIXED)])
    assert out.spec == SPEC and out.applied_changes == [] and out.flags_after == out.flags_before


def test_design_change_applied_if_any_linked_risk_rejected() -> None:
    risks = [risk("R1", [GATE]), risk("R2", [GATE], "data-exfiltration")]
    decisions = [{"risk_id": "R1", "decision": "accept"}, {"risk_id": "R2", "decision": "reject"}]
    out = apply_fixes(SPEC, risks, decisions, [change("D1", ["R1", "R2"], FIXED)])
    assert out.applied_changes == ["D1"] and "TRIFECTA" not in out.flags_after


def test_conflicting_design_change_skipped_with_reason() -> None:
    risks = [risk("R1", [GATE], "data-exfiltration")]
    d1 = change("D1", ["R1"], [{"op": "remove_tool", "tool": "send_email"}])
    d2 = change("D2", ["R1"], FIXED)
    out = apply_fixes(SPEC, risks, [{"risk_id": "R1", "decision": "reject"}], [d1, d2])
    assert out.applied_changes == ["D1"] and len(out.skipped) == 1
    assert out.skipped[0].startswith("D2 skipped:") and "send_email" in out.skipped[0]
    assert "send_email" not in {t.name for t in out.spec.tools}


def test_change_that_adds_a_flag_is_skipped() -> None:
    risks = [risk("R1", [GATE])]
    adds = change("D1", ["R1"], [{"op": "set_memory", "field": "persistent", "value": True},
                                 {"op": "set_memory", "field": "writes_from_user_content", "value": True}])
    out = apply_fixes(SPEC, risks, [{"risk_id": "R1", "decision": "reject"}], [adds])
    assert out.applied_changes == [] and "adds" in out.skipped[0]


def test_limit_never_raised() -> None:
    spec = SPEC.model_copy(update={"limits": SPEC.limits.model_copy(update={"max_tool_calls_per_run": 5})})
    out = apply_fixes(spec, [risk("R1", [{"type": "call_limit", "limit": 10, "detail": "cap"}])],
                      [{"risk_id": "R1", "decision": "reject"}], [])
    assert out.spec.limits.max_tool_calls_per_run == 5


def test_process_only_fix_leaves_yaml_alone() -> None:
    out = apply_fixes(SPEC, [risk("R1", [{"type": "other", "detail": "answer only from the help center"}])],
                      [{"risk_id": "R1", "decision": "reject"}], [])
    assert out.spec == SPEC and [r["risk_id"] for r in out.rejected] == ["R1"]
    assert out.flags_after == [f.rule_id for f in scan(SPEC)]


def test_design_change_that_raises_a_limit_is_skipped() -> None:
    spec = SPEC.model_copy(update={"limits": SPEC.limits.model_copy(update={"max_tool_calls_per_run": 5})})
    raise_limit = [{"op": "set_limit", "field": "max_tool_calls_per_run", "value": 50}, *FIXED]
    out = apply_fixes(spec, [risk("R1", [GATE])], [{"risk_id": "R1", "decision": "reject"}],
                      [change("D1", ["R1"], raise_limit)])
    assert out.spec.limits.max_tool_calls_per_run == 5 and out.applied_changes == []
    assert out.skipped and "raises" in out.skipped[0]


def test_per_tool_call_limit_does_not_become_a_run_limit() -> None:
    m = {"type": "call_limit", "tool": "issue_refund", "limit": 2, "detail": "cap refunds"}
    out = apply_fixes(SPEC, [risk("R1", [m])], [{"risk_id": "R1", "decision": "reject"}], [])
    assert out.spec.limits.max_tool_calls_per_run == SPEC.limits.max_tool_calls_per_run


def test_second_change_to_the_same_field_is_skipped_and_names_the_first() -> None:
    allow = [{"op": "set_tool_field", "tool": "send_email", "field": "destination", "value": "allowlist"}]
    risks = [risk("R1", [GATE]), risk("R2", [GATE])]
    dec = [{"risk_id": "R1", "decision": "reject"}, {"risk_id": "R2", "decision": "reject"}]
    out = apply_fixes(SPEC, risks, dec, [change("D1", ["R1"], FIXED), change("D2", ["R2"], allow)])
    assert out.applied_changes == ["D1"]
    assert next(t for t in out.spec.tools if t.name == "send_email").destination == "fixed"
    assert out.skipped == ["D2 skipped: conflicts with D1 (both change send_email.destination)"]


def test_skip_reason_names_the_change_that_removed_the_tool() -> None:
    remove = [{"op": "remove_tool", "tool": "send_email"}]
    limit = [{"op": "set_limit", "field": "max_tool_calls_per_run", "value": 10}]
    uses_email = [{"op": "set_tool_field", "tool": "send_email", "field": "destination", "value": "fixed"}]
    risks = [risk("R1", [GATE]), risk("R2", [GATE]), risk("R3", [GATE])]
    dec = [{"risk_id": r, "decision": "reject"} for r in ("R1", "R2", "R3")]
    out = apply_fixes(SPEC, risks, dec, [change("D1", ["R1"], remove), change("D2", ["R2"], limit),
                                         change("D3", ["R3"], uses_email)])
    assert out.applied_changes == ["D1", "D2"]
    assert out.skipped == ["D3 skipped: conflicts with D1 (both change send_email)"]
