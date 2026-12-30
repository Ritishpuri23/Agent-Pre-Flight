"""The single output: build brief, system prompt and reviewed YAML, consistent with each other."""

from pathlib import Path

import yaml

from preflight.agent_spec import apply_fixes
from preflight.render import render_agent_spec_md, render_build_brief, render_system_prompt
from preflight.schemas import AgentSpec, load_spec

from test_codegen import review_state  # noqa: F401  (fixture)

TRIFECTA_FIX = {"redesign_id": "D1", "risk_ids": ["R4"], "title": "Email only the address on the order",
                "change": "send_email can only reach the customer's address on file.", "keeps_purpose": "k",
                "trade_off": "No other recipients.", "evidence_ids": ["pattern:destination-allowlist"],
                "patch": [{"op": "set_tool_field", "tool": "send_email", "field": "destination", "value": "fixed"}]}


def fixed(state):
    return apply_fixes(AgentSpec.model_validate(state["spec"]), state["draft"]["risks"], state["decisions"],
                       state.get("redesigns", []))


def test_brief_lists_process_only_fix(review_state) -> None:
    brief = render_build_brief(review_state, fixed(review_state))
    assert "Answer only from help-center text." in brief             # R2: narrow_scope, brief-only
    assert "### Safeguards to implement" in brief and "### Accepted risks" in brief
    assert "Runaway tool loop" in brief.split("### Accepted risks")[1]


def test_all_accepted_output_is_valid(review_state) -> None:
    state = {**review_state, "decisions": [{"risk_id": r["risk_id"], "decision": "accept"}
                                           for r in review_state["draft"]["risks"]]}
    fix = fixed(state)
    md = render_agent_spec_md(state, fix, "r")
    assert "4 risks · 0 fixed · 4 accepted" in md
    assert "Safeguards to implement\n\nNone." in md
    for part in ("## 1. Build brief", "## 2. System prompt", "## 3. Agent spec (YAML)", "## Evidence"):
        assert part in md
    from preflight.render import _strip_strings

    assert load_spec(md.split("```yaml\n")[1].split("```")[0]).model_dump() == _strip_strings(fix.spec.model_dump())


def test_parts_agree(review_state) -> None:
    state = {**review_state, "redesigns": [TRIFECTA_FIX]}
    state["draft"] = {"risks": [dict(r) for r in state["draft"]["risks"]]}
    state["draft"]["risks"][3]["prompt_rule"] = "Only email the customer's address on the order."
    fix = fixed(state)
    md = render_agent_spec_md(state, fix, "r")
    assert fix.applied_changes == ["D1"]
    yaml_part = yaml.safe_load(md.split("```yaml\n")[1].split("```")[0])
    assert next(t for t in yaml_part["tools"] if t["name"] == "send_email")["destination"] == "fixed"
    assert "Email only the address on the order" in md.split("## 2. System prompt")[0]
    assert "Only email the customer's address on the order." in render_system_prompt(state, fix)
    assert "removed: TRIFECTA" in md


def test_system_prompt_without_rules_is_just_the_purpose(review_state) -> None:
    state = {**review_state, "decisions": [{"risk_id": r["risk_id"], "decision": "accept"}
                                           for r in review_state["draft"]["risks"]]}
    prompt = render_system_prompt(state, fixed(state))
    assert prompt.startswith("You are ShopAssist.") and "Rules:" not in prompt


def test_evidence_section_links_cited_items_with_tier(review_state) -> None:
    md = render_agent_spec_md(review_state, fixed(review_state), "r")
    ev = md.split("## Evidence")[1]
    assert "[happened]" in ev and "2024-air-canada-chatbot-liability" in ev


def test_safeguard_line_drops_detail_that_repeats_the_heading() -> None:
    from preflight.render import safeguard_line

    m = {"type": "approval_gate", "tool": "send_email", "detail": "Require human approval before send_email runs."}
    assert safeguard_line(m) == "Human approval before `send_email` runs"
    m2 = {"type": "approval_gate", "tool": "send_email", "detail": "Only for new recipients."}
    assert safeguard_line(m2) == "Human approval before `send_email` runs. Only for new recipients."


def test_spec_yaml_has_no_dangling_quote_from_trailing_newline() -> None:
    from preflight.agent_spec import FixResult
    from preflight.render import render_spec_yaml
    from preflight.schemas import load_spec

    spec = load_spec((Path(__file__).resolve().parents[1] / "examples/specs/shopassist.yaml").read_text())
    text = render_spec_yaml(FixResult(spec), "r1")
    assert "\n\n  '" not in text
    assert load_spec(text.split("\n", 1)[1]).purpose.strip() == spec.purpose.strip()


def test_safeguard_line_keeps_detail_that_adds_to_the_heading() -> None:
    from preflight.render import safeguard_line

    m = {"type": "approval_gate", "tool": "issue_refund",
         "detail": "Require human approval before issue_refund runs, and never refund more than the order total."}
    assert "never refund more than the order total" in safeguard_line(m)


def test_safeguard_line_names_the_tool_of_a_per_tool_limit() -> None:
    from preflight.render import safeguard_line

    assert "`issue_refund`" in safeguard_line({"type": "call_limit", "tool": "issue_refund", "limit": 2, "detail": ""})


def test_safeguard_line_survives_threshold_without_value() -> None:
    from preflight.render import safeguard_line

    m = {"type": "approval_gate", "tool": "issue_refund", "threshold_arg": "amount_inr", "threshold_value": None,
         "detail": "x"}
    assert safeguard_line(m).startswith("Human approval before `issue_refund` runs")


def test_brief_does_not_ask_for_safeguards_on_removed_tools_or_claim_removal() -> None:
    from preflight.agent_spec import apply_fixes
    from preflight.render import render_build_brief
    from preflight.schemas import load_spec

    spec = load_spec((Path(__file__).resolve().parents[1] / "examples/specs/shopassist.yaml").read_text())
    r = {"risk_id": "R1", "title": "T", "failure_class": "data-exfiltration", "affected_tools": [], "likelihood": "high",
         "impact": "high", "rationale": "r", "evidence_ids": [],
         "mitigations": [{"type": "approval_gate", "tool": "send_email", "detail": "approve emails"},
                         {"type": "remove_tool", "tool": "issue_refund", "detail": "drop refunds"}]}
    d = {"redesign_id": "D1", "risk_ids": ["R1"], "title": "No email", "change": "c", "keeps_purpose": "k",
         "trade_off": "t", "evidence_ids": [], "patch": [{"op": "remove_tool", "tool": "send_email"}]}
    fix = apply_fixes(spec, [r], [{"risk_id": "R1", "decision": "reject"}], [d])
    assert fix.applied_changes == ["D1"]
    brief = render_build_brief({"draft": {"risks": [r]}, "redesigns": [d]}, fix)
    safeguards = brief.split("### Safeguards to implement")[1].split("### Design changes")[0]
    assert "Human approval before `send_email`" not in safeguards
    assert "Remove `issue_refund`" not in safeguards and "Consider removing `issue_refund`" in safeguards


def test_md_safe_escapes_dollars_and_link_syntax() -> None:
    from preflight.render import md_safe

    assert md_safe("refunds over $500 or $1000") == r"refunds over \$500 or \$1000"
    assert md_safe("![x](http://e)") == r"\!\[x\](http://e)"
    assert md_safe("keep `issue_refund` code") == "keep `issue_refund` code"


LIBRARY = Path(__file__).parent / "fixtures" / "precedents_library.json"


def test_agent_spec_md_has_precedents_with_status(review_state, monkeypatch) -> None:
    monkeypatch.setenv("PREFLIGHT_PRECEDENTS_PATH", str(LIBRARY))
    md = render_agent_spec_md(review_state, fixed(review_state), "r")
    section = md.split("## Precedents")[1].split("## Evidence")[0]
    assert "Support chatbot issued refunds nobody approved" in section
    assert "Require human approval for refunds" in section and "https://news.example/refund-bot" in section
    assert "Fixed in this review" in section          # the golden decisions reject the refund risk


def test_agent_spec_md_without_library_has_no_precedents(review_state) -> None:
    assert "## Precedents" not in render_agent_spec_md(review_state, fixed(review_state), "r")


def test_agent_spec_has_owasp_section_for_the_reviewed_spec(review_state) -> None:
    md = render_agent_spec_md(review_state, fixed(review_state), "r")
    section = md.split("## OWASP Top 10 for LLM Applications (2025)", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("| LLM")]
    assert len(rows) == 10
    assert any(r.startswith("| LLM07 System Prompt Leakage") and "not answered" in r for r in rows)
