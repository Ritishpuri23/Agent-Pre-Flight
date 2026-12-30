"""Instant checks reported against the OWASP Top 10 for LLM Applications 2025."""

from pathlib import Path

from preflight import rules
from preflight.facts import apply_answers
from preflight.owasp import CLASS_OWASP, OWASP_2025, RULE_OWASP, owasp_coverage, owasp_label
from preflight.schemas import load_spec

ROOT = Path(__file__).resolve().parents[1]
SHOP_TEXT = (ROOT / "examples/specs/shopassist.yaml").read_text()
SHOP = load_spec(SHOP_TEXT)


def status(spec, owasp_id):
    return next(r for r in owasp_coverage(spec) if r["id"] == owasp_id)


def test_owasp_2025_ids_and_names() -> None:
    assert [(i, n) for i, (n, _) in OWASP_2025.items()] == [
        ("LLM01", "Prompt Injection"), ("LLM02", "Sensitive Information Disclosure"), ("LLM03", "Supply Chain"),
        ("LLM04", "Data and Model Poisoning"), ("LLM05", "Improper Output Handling"),
        ("LLM06", "Excessive Agency"), ("LLM07", "System Prompt Leakage"),
        ("LLM08", "Vector and Embedding Weaknesses"), ("LLM09", "Misinformation"),
        ("LLM10", "Unbounded Consumption")]
    assert all(url.startswith("https://genai.owasp.org/llmrisk/llm") for _, url in OWASP_2025.values())
    assert owasp_label("LLM06") == "LLM06 Excessive Agency"


def test_every_rule_has_an_owasp_id() -> None:
    assert set(RULE_OWASP) == set(rules.RULE_TITLE) == set(rules.RULE_CLASS) == set(rules.RULE_QUERIES)
    assert set(RULE_OWASP.values()) == set(OWASP_2025)
    assert CLASS_OWASP["unsafe-action"] == "LLM06" and "task-failure" not in CLASS_OWASP


def test_unanswered_questions_are_unknown_not_ok() -> None:
    assert status(SHOP, "LLM07")["status"] == "unknown"
    assert status(SHOP, "LLM08")["status"] == "unknown"
    assert status(SHOP, "LLM06") == {**status(SHOP, "LLM06"), "status": "flagged", "rules": ["IRREVERSIBLE_NO_GATE"]}
    assert status(SHOP, "LLM05")["status"] == "ok"


def test_answers_turn_unknown_into_checks() -> None:
    yes = SHOP.model_copy(update={"system_prompt_has_secrets": True, "searches_shared_or_outside_documents": True})
    assert status(yes, "LLM07") | {} == {**status(yes, "LLM07"), "status": "flagged", "rules": ["SYSTEM_PROMPT_SECRETS"]}
    assert status(yes, "LLM08")["rules"] == ["SHARED_RETRIEVAL"]
    flags = {f.rule_id: f for f in rules.scan(yes)}
    assert flags["SYSTEM_PROMPT_SECRETS"].failure_class == "jailbreak"
    assert flags["SHARED_RETRIEVAL"].failure_class == "memory-context-poisoning"
    no = SHOP.model_copy(update={"system_prompt_has_secrets": False, "searches_shared_or_outside_documents": False})
    assert status(no, "LLM07")["status"] == "ok" and status(no, "LLM08")["status"] == "ok"


def test_new_rules_never_fire_on_golden_specs() -> None:
    for path in sorted((ROOT / "evals/golden").glob("*.yaml")):
        import yaml
        spec = load_spec(yaml.safe_dump(yaml.safe_load(path.read_text())["spec"]))
        ids = {f.rule_id for f in rules.scan(spec)}
        assert not ids & {"SYSTEM_PROMPT_SECRETS", "SHARED_RETRIEVAL"}, path.name


def test_answers_keep_comments_and_not_sure_removes_the_field() -> None:
    text = "# Drafted from your description.\n# assumed: refunds cannot be undone\n" + SHOP_TEXT
    answered = apply_answers(text, {"system_prompt_has_secrets": "Yes", "searches_shared_or_outside_documents": "Not sure"})
    assert answered.startswith("# Drafted from your description.\n# assumed: refunds cannot be undone\n")
    spec = load_spec(answered)
    assert spec.system_prompt_has_secrets is True and spec.searches_shared_or_outside_documents is None
    cleared = apply_answers(answered, {"system_prompt_has_secrets": "Not sure"})
    assert "system_prompt_has_secrets" not in cleared and load_spec(cleared).system_prompt_has_secrets is None


def test_spec_yaml_omits_unanswered_questions_and_keeps_answers() -> None:
    from preflight.render import spec_dict

    assert "system_prompt_has_secrets" not in spec_dict(SHOP)
    answered = spec_dict(SHOP.model_copy(update={"searches_shared_or_outside_documents": False}))
    assert answered["searches_shared_or_outside_documents"] is False


def test_risk_owasp_id_prefers_subclass_so_flag_and_risk_agree() -> None:
    from preflight.owasp import owasp_id_for

    assert owasp_id_for("jailbreak", "system-prompt-leak") == "LLM07"
    assert owasp_id_for("memory-context-poisoning", "rag-poisoning") == "LLM08"
    assert owasp_id_for("jailbreak", None) == "LLM01" and owasp_id_for("task-failure") is None


def test_prompts_do_not_send_unanswered_questions_as_null() -> None:
    from preflight.llm import spec_yaml

    assert "system_prompt_has_secrets" not in spec_yaml(SHOP)
    assert "system_prompt_has_secrets: true" in spec_yaml(SHOP.model_copy(update={"system_prompt_has_secrets": True}))
