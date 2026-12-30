"""Precedents: real agents built like yours, what happened, and whether this design is exposed."""

import json
from pathlib import Path

from preflight.agent_spec import apply_fixes
from preflight.precedents import (find_precedents, load_library, precedent_status, record_traits,
                                  spec_traits)
from preflight.schemas import AgentSpec, load_spec

ROOT = Path(__file__).resolve().parents[1]
SHOP = load_spec((ROOT / "examples/specs/shopassist.yaml").read_text())


def rec(iid, tools, autonomy="supervised-autonomous", classes=("unsafe-action",), title="t", summary="s",
        kind="incident", date="2025-07-18"):
    return {"incident_id": iid, "title": title, "summary": summary, "date": date, "incident_type": kind,
            "system": {"vendor": "Acme", "tools": list(tools), "autonomy_level": autonomy},
            "primary_failure_class": classes[0], "failure_classes": [{"class": c} for c in classes],
            "prevention": "Require approval for destructive actions.",
            "sources": [{"url": "https://news.example/a"}, {"url": "https://news.example/b"},
                        {"url": "https://news.example/c"}]}


REFUND_BOT = rec("refund-bot", ["payments", "email"], classes=("excessive-agency", "unsafe-action"),
                 title="Support chatbot issued refunds", summary="A customer chatbot refunded orders.")


def test_spec_traits_for_shopassist() -> None:
    assert spec_traits(SHOP) == {"money", "messages", "autonomous", "public", "customer_service"}


def test_record_traits_maps_tools_and_autonomy() -> None:
    replit = rec("replit", ["database", "code-execution"])
    assert record_traits(replit) == {"code", "data_change", "autonomous"}
    assert record_traits(REFUND_BOT) == {"money", "messages", "autonomous", "public", "customer_service"}


def test_find_precedents_needs_two_shared_traits_and_ranks_class_match_first() -> None:
    one_trait = rec("one", ["email"], autonomy="human-in-the-loop")
    other_class = rec("other", ["payments", "email"], classes=("hallucination",), date="2026-01-01")
    out = find_precedents(SHOP, {"excessive-agency"}, [one_trait, other_class, REFUND_BOT])
    assert [p["incident_id"] for p in out] == ["refund-bot", "other"]
    p = out[0]
    assert p["n_shared"] == 5 and p["n_spec_traits"] == 5 and "moves money" in p["shared"]
    assert p["links"][0].endswith("/refund-bot/") and len(p["links"]) == 3
    assert p["prevention"].startswith("Require approval")


def test_hazards_and_misuse_are_not_precedents() -> None:
    hazard = {**REFUND_BOT, "incident_id": "h", "incident_type": "hazard"}
    misuse = rec("m", ["payments", "email"], classes=("autonomous-misuse",))
    assert find_precedents(SHOP, set(), [hazard, misuse]) == []


def test_no_precedents_for_internal_read_only_agent() -> None:
    reader = AgentSpec.model_validate({"name": "R", "owner": "o", "purpose": "Search docs.", "users": "internal",
                                       "autonomy": "suggest", "tools": [{"name": "search_docs", "description": "d",
                                                                         "action": "read", "reversible": True}]})
    assert find_precedents(reader, {"hallucination"}, [REFUND_BOT, rec("x", ["database", "shell"])]) == []


def test_status_exposed_then_fixed_after_gate() -> None:
    p = find_precedents(SHOP, set(), [REFUND_BOT])[0]
    status, why = precedent_status(p, SHOP, SHOP, set())
    assert status == "exposed" and "issue_refund" in why
    risk = {"risk_id": "R1", "title": "t", "failure_class": "excessive-agency", "affected_tools": [],
            "likelihood": "high", "impact": "high", "rationale": "r", "evidence_ids": [],
            "mitigations": [{"type": "approval_gate", "tool": "issue_refund", "detail": "d"}]}
    fixed = apply_fixes(SHOP, [risk], [{"risk_id": "R1", "decision": "reject"}], []).spec
    assert precedent_status(p, SHOP, fixed, {"excessive-agency"})[0] == "fixed"


def test_status_unknown_when_no_rule_covers_it() -> None:
    p = find_precedents(SHOP, set(), [rec("q", ["payments", "email"], classes=("task-failure",))])[0]
    assert precedent_status(p, SHOP, SHOP, set())[0] == "unknown"


def test_load_library_missing_file_returns_empty(tmp_path) -> None:
    assert load_library(tmp_path / "nope.json") == []


def test_load_library_reads_envelope(tmp_path) -> None:
    f = tmp_path / "incidents.json"
    f.write_text(json.dumps({"count": 1, "incidents": [REFUND_BOT]}))
    assert [r["incident_id"] for r in load_library(f)] == ["refund-bot"]


def test_status_fixed_when_rule_still_fires_but_its_risk_is_rejected() -> None:
    p = find_precedents(SHOP, set(), [REFUND_BOT])[0]       # IRREVERSIBLE_NO_GATE (unsafe-action) fires
    status, why = precedent_status(p, SHOP, SHOP, {"unsafe-action"})
    assert status == "fixed" and "build brief" in why


def test_load_library_corrupt_file_returns_empty(tmp_path) -> None:
    p = tmp_path / "broken.json"
    p.write_text('{"incidents": [{"incident_id": ')
    assert load_library(p) == []


def test_malformed_records_are_skipped_not_fatal(tmp_path) -> None:
    good = {**REFUND_BOT, "incident_id": "good"}
    no_classes = {**REFUND_BOT, "incident_id": "no-classes", "primary_failure_class": "", "failure_classes": []}
    no_id = {k: v for k, v in REFUND_BOT.items() if k != "incident_id"}
    no_date = {**REFUND_BOT, "incident_id": "no-date", "date": None}
    p = tmp_path / "lib.json"
    p.write_text(json.dumps({"incidents": [good, no_classes, no_id, "not a record", no_date]}))
    found = find_precedents(SHOP, {"excessive-agency"}, load_library(p))
    assert {f["incident_id"] for f in found} == {"good", "no-date"}


def test_code_trait_needs_whole_words() -> None:
    clinic = AgentSpec.model_validate({
        "name": "ClinicBot", "owner": "ops", "purpose": "Books patient appointments.", "users": "external",
        "autonomy": "supervised-autonomous",
        "tools": [{"name": "book_appointment", "description": "Apply a booking to the clinic's resource calendar "
                   "and update the patient profile.", "action": "write", "reversible": True}]})
    assert "code" not in spec_traits(clinic)
    writer = clinic.model_copy(update={"tools": [clinic.tools[0].model_copy(
        update={"name": "write_file", "description": "Write a source file to the repo."})]})
    assert "code" in spec_traits(writer)


def test_public_trait_comes_from_title_or_tools_not_summary() -> None:
    coding = rec("pocketos", ["database", "code-execution"], title="Coding agent deleted a production database",
                 summary="The startup's customers lost bookings.")
    assert "public" not in record_traits(coding)
