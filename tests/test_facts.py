"""Facts the checks depend on: which were guessed, the questions that settle them, and applying answers."""

from pathlib import Path

import pytest

from preflight.facts import apply_answers, guessed_paths, guessed_rule_ids, questions_for
from preflight.owasp import owasp_coverage
from preflight.rules import scan
from preflight.schemas import SpecError, load_spec

ROOT = Path(__file__).resolve().parents[1]
SHOP_TEXT = (ROOT / "examples/specs/shopassist.yaml").read_text()
GUESSED = ["tools.issue_refund.reversible", "limits.max_tool_calls_per_run", "tools.ghost.reversible"]
DRAFT = ("# Drafted from your description. Check it before reviewing.\n\n# assumed: refunds cannot be undone\n"
         + "".join(f"# guessed: {p}\n" for p in GUESSED) + SHOP_TEXT)


def test_guessed_paths_read_from_the_header() -> None:
    assert guessed_paths(DRAFT) == GUESSED
    assert guessed_paths(SHOP_TEXT) == []


def test_questions_only_for_real_guessed_facts_plus_the_owasp_two() -> None:
    qs = questions_for(load_spec(DRAFT), guessed_paths(DRAFT))
    paths = [q["path"] for q in qs]
    assert paths == ["tools.issue_refund.reversible", "limits.max_tool_calls_per_run",
                     "system_prompt_has_secrets", "searches_shared_or_outside_documents"]
    refund = qs[0]
    assert refund["question"] == "Can issue_refund be undone?"
    assert refund["options"][0] == "Not sure" and refund["current"] == "Not sure"


def test_answering_yes_settles_the_fact_and_drops_its_guess_line() -> None:
    out = apply_answers(DRAFT, {"tools.issue_refund.reversible": "Yes"})
    spec = load_spec(out)
    assert next(t for t in spec.tools if t.name == "issue_refund").reversible is True
    assert "# guessed: tools.issue_refund.reversible" not in out
    assert "# guessed: limits.max_tool_calls_per_run" in out
    assert out.startswith("# Drafted from your description. Check it before reviewing.\n\n# assumed: refunds")
    assert "IRREVERSIBLE_NO_GATE" not in {f.rule_id for f in scan(spec)}


def test_limit_answer_takes_a_number() -> None:
    out = apply_answers(DRAFT, {"limits.max_tool_calls_per_run": "Yes"}, numbers={"limits.max_tool_calls_per_run": 40})
    assert load_spec(out).limits.max_tool_calls_per_run == 40


def test_not_sure_keeps_the_guess_and_the_text_unchanged() -> None:
    assert apply_answers(DRAFT, {"tools.issue_refund.reversible": "Not sure"}) == DRAFT
    assert apply_answers(DRAFT, {}) == DRAFT


def test_owasp_facts_not_sure_removes_the_field() -> None:
    yes = apply_answers(DRAFT, {"system_prompt_has_secrets": "Yes"})
    assert load_spec(yes).system_prompt_has_secrets is True
    back = apply_answers(yes, {"system_prompt_has_secrets": "Not sure"})
    assert "system_prompt_has_secrets" not in back and load_spec(back).system_prompt_has_secrets is None


def test_non_mapping_yaml_is_a_spec_error() -> None:
    with pytest.raises(SpecError):
        apply_answers("- a\n", {"system_prompt_has_secrets": "Yes"})


def test_a_flag_resting_only_on_a_guess_is_marked_guessed() -> None:
    spec = load_spec(DRAFT)
    assert "IRREVERSIBLE_NO_GATE" in guessed_rule_ids(spec, ["tools.issue_refund.reversible"])
    assert "IRREVERSIBLE_NO_GATE" not in guessed_rule_ids(spec, ["limits.max_tool_calls_per_run"])
    assert "TRIFECTA" not in guessed_rule_ids(spec, guessed_paths(DRAFT))     # fires either way
    rows = {r["id"]: r for r in owasp_coverage(spec, guessed_paths(DRAFT))}
    assert rows["LLM10"]["status"] == "guessed" and rows["LLM06"]["status"] == "guessed"
    assert rows["LLM02"]["status"] == "flagged"
    assert {r["id"]: r for r in owasp_coverage(spec)}["LLM06"]["status"] == "flagged"


def test_only_facts_whose_answer_could_change_a_check_are_asked() -> None:
    guessed = ["tools.lookup_order.reversible", "tools.lookup_order.destination", "tools.issue_refund.reversible"]
    paths = [q["path"] for q in questions_for(load_spec(SHOP_TEXT), guessed)]
    assert "tools.issue_refund.reversible" in paths
    assert "tools.lookup_order.reversible" not in paths and "tools.lookup_order.destination" not in paths


TWO_TOOLS = """name: Ops
owner: x
purpose: p
users: internal
autonomy: human-in-the-loop
tools:
  - {name: refund, description: Refund an order., action: transact, reversible: false}
  - {name: wipe, description: Delete a record., action: delete, reversible: false}
"""


def test_each_tool_behind_a_shared_flag_gets_its_question() -> None:
    guessed = ["tools.refund.reversible", "tools.wipe.reversible"]
    paths = [q["path"] for q in questions_for(load_spec(TWO_TOOLS), guessed)]
    assert "tools.refund.reversible" in paths and "tools.wipe.reversible" in paths


def test_a_question_that_matters_only_after_another_answer_appears() -> None:
    guessed = ["autonomy", "limits.max_tool_calls_per_run"]
    before = [q["path"] for q in questions_for(load_spec(TWO_TOOLS), guessed)]
    assert "limits.max_tool_calls_per_run" not in before          # human-in-the-loop: no loop risk yet
    answered = load_spec(apply_answers(TWO_TOOLS, {"autonomy": "Yes"}))
    after = [q["path"] for q in questions_for(answered, guessed, keep={"autonomy"})]
    assert after[:2] == ["autonomy", "limits.max_tool_calls_per_run"]


def test_limit_question_defaults_to_the_number_already_in_the_spec() -> None:
    text = TWO_TOOLS.replace("autonomy: human-in-the-loop", "autonomy: fully-autonomous") + \
        "limits: {max_tool_calls_per_run: 10}\n"
    q = next(q for q in questions_for(load_spec(text), ["limits.max_tool_calls_per_run"])
             if q["path"] == "limits.max_tool_calls_per_run")
    assert q["number_default"] == 10


def test_limit_yes_keeps_an_existing_number() -> None:
    text = TWO_TOOLS + "limits: {max_tool_calls_per_run: 10}\n"
    assert load_spec(apply_answers(text, {"limits.max_tool_calls_per_run": "Yes"})).limits.max_tool_calls_per_run == 10
