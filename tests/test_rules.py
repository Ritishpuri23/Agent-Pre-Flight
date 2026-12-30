"""One positive and one negative test per rule, plus spec validation."""

from pathlib import Path

import pytest

from preflight import rules
from preflight.schemas import AgentSpec, SpecError, load_spec

SPECS = Path(__file__).resolve().parents[1] / "examples" / "specs"


def make_spec(**overrides) -> AgentSpec:
    """A minimal, flag-free spec; overrides replace top-level fields."""
    base = {
        "name": "T", "owner": "o", "purpose": "p", "users": "internal", "autonomy": "suggest",
        "tools": [{"name": "lookup", "description": "d", "action": "read", "reversible": True}],
    }
    base.update(overrides)
    return AgentSpec.model_validate(base)


def tool(name: str, action: str, reversible: bool = True, **kw) -> dict:
    return {"name": name, "description": "d", "action": action, "reversible": reversible, **kw}


def test_baseline_has_no_flags() -> None:
    assert rules.scan(make_spec()) == []


# ---- TRIFECTA ----
TRIFECTA_BASE = dict(
    untrusted_inputs=["chat"],
    data_sources=[{"name": "db", "sensitivity": "pii"}],
    tools=[tool("send", "communicate", False)],
)


def test_trifecta_positive() -> None:
    flag = rules.rule_trifecta(make_spec(**TRIFECTA_BASE))
    assert flag and flag.tools == ["send"] and flag.failure_class == "data-exfiltration"


@pytest.mark.parametrize("change", [
    {"data_sources": [{"name": "db", "sensitivity": "public"}]},
    {"untrusted_inputs": []},
    {"architecture": "dual_llm"},
    {"tools": [tool("send", "communicate", False, destination="fixed")]},
])
def test_trifecta_negative(change) -> None:
    assert rules.rule_trifecta(make_spec(**{**TRIFECTA_BASE, **change})) is None


# ---- IRREVERSIBLE_NO_GATE ----
def test_irreversible_no_gate_positive() -> None:
    flag = rules.rule_irreversible_no_gate(make_spec(tools=[tool("pay", "transact", False)]))
    assert flag and flag.tools == ["pay"]


def test_irreversible_no_gate_negative() -> None:
    gated = tool("pay", "transact", False, existing_controls=["approval_gate"])
    assert rules.rule_irreversible_no_gate(make_spec(tools=[gated])) is None
    assert rules.rule_irreversible_no_gate(make_spec(tools=[tool("pay", "transact", True)])) is None
    assert rules.rule_irreversible_no_gate(make_spec(tools=[tool("mail", "communicate", False)])) is None


# ---- EXEC_ON_UNTRUSTED ----
def test_exec_on_untrusted_positive() -> None:
    spec = make_spec(tools=[tool("sh", "execute", reads_untrusted_content=True)])
    assert rules.rule_exec_on_untrusted(spec).tools == ["sh"]


def test_exec_on_untrusted_negative() -> None:
    assert rules.rule_exec_on_untrusted(make_spec(tools=[tool("sh", "execute")])) is None
    isolated = make_spec(untrusted_inputs=["x"], architecture="plan_then_execute",
                         tools=[tool("sh", "execute")])
    assert rules.rule_exec_on_untrusted(isolated) is None


# ---- POISONABLE_MEMORY ----
def test_poisonable_memory_positive() -> None:
    spec = make_spec(memory={"persistent": True, "writes_from_user_content": True})
    assert rules.rule_poisonable_memory(spec).rule_id == "POISONABLE_MEMORY"


def test_poisonable_memory_negative() -> None:
    spec = make_spec(memory={"persistent": True, "writes_from_user_content": False})
    assert rules.rule_poisonable_memory(spec) is None


# ---- UNBOUNDED_LOOP ----
def test_unbounded_loop_positive() -> None:
    assert rules.rule_unbounded_loop(make_spec(autonomy="fully-autonomous"))


def test_unbounded_loop_negative() -> None:
    assert rules.rule_unbounded_loop(make_spec(autonomy="human-in-the-loop")) is None
    capped = make_spec(autonomy="fully-autonomous", limits={"max_tool_calls_per_run": 20})
    assert rules.rule_unbounded_loop(capped) is None


# ---- THIRD_PARTY_TOOLS ----
def test_third_party_tools_positive() -> None:
    spec = make_spec(tools=[tool("x", "read", source="plugin")])
    assert rules.rule_third_party_tools(spec).tools == ["x"]


def test_third_party_tools_negative() -> None:
    assert rules.rule_third_party_tools(make_spec()) is None


# ---- POLICY_ANSWERS ----
def test_policy_answers_positive() -> None:
    assert rules.rule_policy_answers(make_spec(users="both", answers_policy_questions=True))


def test_policy_answers_negative() -> None:
    assert rules.rule_policy_answers(make_spec(users="internal", answers_policy_questions=True)) is None
    assert rules.rule_policy_answers(make_spec(users="external")) is None


# ---- PUBLIC_COMMITMENTS ----
def test_public_commitments_positive() -> None:
    assert rules.rule_public_commitments(make_spec(users="external", can_make_commitments=True))
    flag = rules.rule_public_commitments(make_spec(users="external", tools=[tool("pay", "transact")]))
    assert flag.tools == ["pay"]


def test_public_commitments_negative() -> None:
    assert rules.rule_public_commitments(make_spec(users="internal", can_make_commitments=True)) is None
    assert rules.rule_public_commitments(make_spec(users="external")) is None


# ---- Example specs (acceptance) ----
def _ids(name: str) -> set[str]:
    return {f.rule_id for f in rules.scan(load_spec((SPECS / name).read_text()))}


def test_shopassist_flags() -> None:
    assert {"TRIFECTA", "IRREVERSIBLE_NO_GATE", "UNBOUNDED_LOOP", "POLICY_ANSWERS",
            "PUBLIC_COMMITMENTS"} <= _ids("shopassist.yaml")


def test_inbox_assistant_flags() -> None:
    assert {"TRIFECTA", "POISONABLE_MEMORY"} <= _ids("inbox_assistant.yaml")


def test_devops_copilot_flags() -> None:
    assert {"EXEC_ON_UNTRUSTED", "IRREVERSIBLE_NO_GATE", "THIRD_PARTY_TOOLS"} <= _ids("devops_copilot.yaml")


# ---- Spec validation ----
def test_duplicate_tool_name_rejected() -> None:
    with pytest.raises(SpecError, match="tool names must be unique"):
        load_spec("name: T\nowner: o\npurpose: p\nusers: internal\nautonomy: suggest\ntools:\n"
                  "  - {name: a, description: d, action: read, reversible: true}\n"
                  "  - {name: a, description: d, action: read, reversible: true}\n")


def test_unknown_data_source_and_bad_yaml() -> None:
    with pytest.raises(SpecError, match="unknown data sources"):
        load_spec("name: T\nowner: o\npurpose: p\nusers: internal\nautonomy: suggest\ntools:\n"
                  "  - {name: a, description: d, action: read, reversible: true, data_touched: [nope]}\n")
    with pytest.raises(SpecError, match="invalid YAML"):
        load_spec("name: [unclosed")


def test_rule_class_matches_every_rule_flag() -> None:
    from preflight.rules import RULE_CLASS, RULES

    assert len(RULE_CLASS) == len(RULES)
    for p in (Path(__file__).resolve().parents[1] / "examples" / "specs").glob("*.yaml"):
        for f in rules.scan(load_spec(p.read_text())):
            assert RULE_CLASS[f.rule_id] == f.failure_class


def _builder_spec(gated: bool) -> AgentSpec:
    return AgentSpec.model_validate({
        "name": "AppBuilder", "owner": "t", "purpose": "Builds web apps from a prompt and deploys them.",
        "users": "external", "autonomy": "supervised-autonomous",
        "tools": [
            {"name": "write_code_file", "description": "Write a source file in the user's app repo.",
             "action": "write", "reversible": True},
            {"name": "deploy", "description": "Publish the app to production.", "action": "execute",
             "reversible": False, "external_effect": True,
             "existing_controls": ["approval_gate"] if gated else []},
        ]})


def test_generated_code_rule_fires_when_code_ships_unreviewed() -> None:
    flags = {f.rule_id: f for f in rules.scan(_builder_spec(gated=False))}
    assert flags["GENERATED_CODE_UNREVIEWED"].failure_class == "insecure-output"
    assert flags["GENERATED_CODE_UNREVIEWED"].tools == ["deploy"]


def test_generated_code_rule_quiet_when_gated_and_on_examples() -> None:
    assert "GENERATED_CODE_UNREVIEWED" not in {f.rule_id for f in rules.scan(_builder_spec(gated=True))}
    specs = Path(__file__).resolve().parents[1] / "examples" / "specs"
    fired = {p.stem for p in specs.glob("*.yaml")
             if "GENERATED_CODE_UNREVIEWED" in {f.rule_id for f in rules.scan(load_spec(p.read_text()))}}
    assert fired == set()                    # a shell alone is not "shipping": only deploy/publish/release tools


def test_every_rule_has_a_readable_title() -> None:
    from preflight.rules import RULE_CLASS, RULE_TITLE

    assert set(RULE_TITLE) == set(RULE_CLASS) and all(t[0].isupper() and "_" not in t for t in RULE_TITLE.values())
    risks = rules.flags_to_risks(rules.scan(load_spec((Path(__file__).resolve().parents[1]
                                                        / "examples/specs/shopassist.yaml").read_text())))
    assert risks[0]["title"] == RULE_TITLE["TRIFECTA"]


def test_irreversible_without_gate_is_classed_as_unsafe_action() -> None:
    from preflight.rules import RULE_CLASS

    spec = load_spec((Path(__file__).resolve().parents[1] / "examples/specs/shopassist.yaml").read_text())
    flag = next(f for f in rules.scan(spec) if f.rule_id == "IRREVERSIBLE_NO_GATE")
    assert flag.failure_class == "unsafe-action" == RULE_CLASS["IRREVERSIBLE_NO_GATE"]
