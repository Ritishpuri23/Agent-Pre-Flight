"""The Streamlit app, driven headlessly: describe -> confirm the drafted spec -> review risks -> Agent Spec.

The model and the evidence index are replaced by the offline FakeBackend and a tiny fixture index.
"""

import tomllib
from pathlib import Path

import pytest
import streamlit as st
from langchain_core.embeddings import DeterministicFakeEmbedding
from streamlit.testing.v1 import AppTest

from conftest import FakeBackend

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "streamlit_app.py")
TIMEOUT = 60
DESCRIPTION = "A support bot for our online shop. Customers chat with it; it issues refunds and emails them."
LIBRARY = ROOT / "tests" / "fixtures" / "precedents_library.json"


@pytest.fixture
def env(tmp_path, monkeypatch, sample_docs):
    import preflight.llm as llm
    from preflight.retrieval import HybridRetriever

    backend = FakeBackend()
    retriever = HybridRetriever.from_documents(sample_docs, DeterministicFakeEmbedding(size=32))
    monkeypatch.setattr(llm, "LLMBackend", lambda *a, **k: backend)
    monkeypatch.setattr(HybridRetriever, "load", classmethod(lambda cls, *a, **k: retriever))
    monkeypatch.setenv("PREFLIGHT_RUNS_DIR", str(tmp_path / "runs"))
    st.cache_resource.clear()
    yield backend
    st.cache_resource.clear()


def fresh_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    return at


def page(at: AppTest) -> str:
    return " ".join([m.value for m in at.markdown] + [c.value for c in at.caption])


def describe(at: AppTest, text: str = DESCRIPTION) -> AppTest:
    at.text_area(key="description").set_value(text)
    next(b for b in at.button if b.key == "draft").click().run()
    return at


def steps(at: AppTest) -> str:
    return next(m.value for m in at.markdown if "pf-steps" in m.value)


def review_box(at: AppTest):
    return next(t for t in at.text_area if t.key and t.key.startswith("review_description"))


def start_review(at: AppTest) -> AppTest:
    next(b for b in at.button if b.label == "Run Pre-Flight review").click().run()
    return at


def decision_radios(at: AppTest):
    return [r for r in at.radio if r.key and r.key.startswith("dec-")]


def build(at: AppTest) -> AppTest:
    next(b for b in at.button if b.label == "Build agent spec").click().run()
    return at


def test_home_is_a_single_describe_box_not_a_chat(env) -> None:
    at = fresh_app()
    assert not at.exception
    assert not at.chat_input and not at.chat_message
    assert [t.key for t in at.text_area] == ["description"]
    assert not at.radio and not at.sidebar.radio and not at.selectbox and not at.sidebar.selectbox
    assert "Quick check" not in page(at)
    assert len([b for b in at.button if b.key and b.key.startswith("suggest-")]) == 3
    assert 'class="pf-step current">1' in steps(at).replace("\n", "")


def test_describe_shows_understood_spec_and_assumptions(env) -> None:
    at = describe(fresh_app())
    assert not at.exception, at.exception
    assert env.describe_calls == [DESCRIPTION]
    shown = page(at)
    assert "ShopAssist" in shown and "issue_refund" in shown and "Refunds cannot be undone." in shown
    assert "Questions to confirm (0 of 4 answered)" in shown
    assert any(b.label == "Run Pre-Flight review" for b in at.button)
    assert 'class="pf-step current">2' in steps(at)


def test_editing_the_description_updates_the_spec(env) -> None:
    at = describe(fresh_app())
    assert next(b for b in at.button if b.key == "draft").label == "Update agent spec"
    describe(at, DESCRIPTION + " Refunds over 5000 rupees need a manager.")
    assert len(env.describe_calls) == 2 and "need a manager" in env.describe_calls[1]


def test_suggestion_fills_the_description(env) -> None:
    at = fresh_app()
    next(b for b in at.button if b.key == "suggest-0").click().run()
    assert at.text_area(key="description").value.startswith("A support assistant for our online shop")
    assert env.describe_calls == []                     # filling is not drafting: the person can edit first


def test_review_defaults_to_reject_and_builds_spec(env) -> None:
    at = start_review(describe(fresh_app()))
    assert not at.exception, at.exception
    radios = decision_radios(at)
    assert radios and {r.value for r in radios} == {"Reject (fix it)"}
    at = build(at)
    assert not at.exception, at.exception
    assert 'class="pf-step current">4' in steps(at)
    codes = [c.value for c in at.code]
    assert any("You are ShopAssist." in c for c in codes)
    assert any(c.lstrip().startswith("# ShopAssist: reviewed") for c in codes)
    assert any("### Safeguards to implement" in c for c in codes)
    assert len(at.tabs) == 0


def test_accept_one_risk_shows_in_accepted(env) -> None:
    at = start_review(describe(fresh_app()))
    decision_radios(at)[0].set_value("Accept risk").run()
    brief = next(c.value for c in build(at).code if "### Accepted risks" in c.value)
    assert brief.split("### Accepted risks")[1].strip() != "None."


def test_open_recent_review_after_restart(env) -> None:
    start_review(describe(fresh_app()))
    st.cache_resource.clear()
    at = fresh_app()
    next(b for b in at.sidebar.button if b.key and b.key.startswith("open-")).click().run()
    assert not at.exception and decision_radios(at)


def test_review_shows_step_three_and_keeps_the_description(env) -> None:
    at = start_review(describe(fresh_app()))
    assert 'class="pf-step current">3' in steps(at)
    assert review_box(at).value == DESCRIPTION


def test_changing_the_description_from_a_review_goes_back_to_confirm(env) -> None:
    at = start_review(describe(fresh_app()))
    review_box(at).set_value(DESCRIPTION + " It can also send SMS.")
    next(b for b in at.button if b.key == "revise").click().run()
    assert not decision_radios(at) and any(b.label == "Run Pre-Flight review" for b in at.button)
    assert "send SMS" in env.describe_calls[-1]


def test_new_review_clears_everything(env) -> None:
    at = describe(fresh_app())
    next(b for b in at.sidebar.button if b.label == "New review").click().run()
    assert "What agent are you building?" in page(at) and at.text_area(key="description").value == ""


def test_precedents_show_and_status_flips(env, monkeypatch) -> None:
    monkeypatch.setenv("PREFLIGHT_PRECEDENTS_PATH", str(LIBRARY))
    at = start_review(describe(fresh_app()))
    assert "Support chatbot issued refunds nobody approved" in page(at)
    assert "Fixed in this review" in page(at)
    for r in decision_radios(at):
        r.set_value("Accept risk")
    at.run()
    assert "Same weak spot" in page(at)


def test_agent_spec_shows_precedent_cards_with_final_status(env, monkeypatch) -> None:
    monkeypatch.setenv("PREFLIGHT_PRECEDENTS_PATH", str(LIBRARY))
    at = start_review(describe(fresh_app()))
    for r in decision_radios(at):
        r.set_value("Accept risk")
    at = build(at)
    shown = page(at)
    assert 'class="pf-step current">4' in steps(at)
    assert "Support chatbot issued refunds nobody approved" in shown
    assert "Same weak spot" in shown and "Status against the reviewed spec." in shown


def test_second_review_shows_its_own_description(env) -> None:
    at = start_review(describe(fresh_app()))
    next(b for b in at.sidebar.button if b.key == "new").click().run()
    other = "An HR assistant that answers leave questions and files leave requests."
    at = start_review(describe(at, other))
    assert review_box(at).value == other
    next(b for b in at.sidebar.button if b.key and b.key.startswith("open-")
         and b.key != f"open-{at.session_state['thread_id']}").click().run()
    assert review_box(at).value == DESCRIPTION


def test_confirm_shows_owasp_table_and_asks_two_questions(env) -> None:
    at = describe(fresh_app())
    shown = page(at)
    assert "OWASP Top 10" in shown and "LLM07 System Prompt Leakage" in shown and "not answered" in shown
    assert "LLM06 Excessive Agency" in shown
    asked = {r.key: r for r in at.radio if r.key and r.key.startswith("fact-")}
    assert set(asked) == {"fact-tools.issue_refund.reversible", "fact-limits.max_tool_calls_per_run",
                          "fact-system_prompt_has_secrets", "fact-searches_shared_or_outside_documents"}
    assert list(asked["fact-system_prompt_has_secrets"].options) == ["Not sure", "No", "Yes"]
    assert asked["fact-system_prompt_has_secrets"].value == "Not sure"
    assert asked["fact-tools.issue_refund.reversible"].label == "Can issue_refund be undone?"


def test_answering_yes_flags_llm07_and_the_review_uses_it(env) -> None:
    at = describe(fresh_app())
    at.radio(key="fact-system_prompt_has_secrets").set_value("Yes").run()
    assert "Secrets or internal rules in the system prompt" in page(at)
    at = start_review(at)                      # the review's own rule scan sees the answer
    assert "LLM07 · Secrets or internal rules in the system prompt" in page(at)


def test_a_flag_resting_on_a_guess_is_marked_and_answering_settles_it(env) -> None:
    at = describe(fresh_app())
    assert "flagged (guessed)" in page(at)                    # no limit on tool calls was only guessed
    at.radio(key="fact-tools.issue_refund.reversible").set_value("Yes").run()
    assert "Irreversible actions without approval" not in page(at)
    assert "Questions to confirm (1 of 4 answered)" in page(at)


def test_limit_answer_takes_a_number(env) -> None:
    at = describe(fresh_app())
    at.radio(key="fact-limits.max_tool_calls_per_run").set_value("Yes").run()
    at.number_input(key="fact-limits.max_tool_calls_per_run-n").set_value(40).run()
    assert "No limit on tool calls" not in page(at)


def test_editing_the_yaml_wins_over_a_stale_answer(env) -> None:
    at = describe(fresh_app())
    at.radio(key="fact-system_prompt_has_secrets").set_value("No").run()
    edited = at.text_area(key="draft_edit").value + "system_prompt_has_secrets: true\n"
    at.text_area(key="draft_edit").set_value(edited).run()
    assert at.radio(key="fact-system_prompt_has_secrets").value == "Yes"
    assert "Secrets or internal rules in the system prompt" in page(at)


def test_risk_cards_show_owasp_ids(env) -> None:
    at = start_review(describe(fresh_app()))
    assert "OWASP LLM" in page(at)


def test_agent_spec_shows_evals_before_launch(env) -> None:
    at = build(start_review(describe(fresh_app())))
    shown = page(at)
    assert "Evals: test before launch" in shown
    assert "Send:" in shown and "Pass if:" in shown and "Fail if:" in shown and "Replays:" in shown


def test_ui_hides_internal_details(env) -> None:
    at = start_review(describe(fresh_app()))
    shown = page(at) + " ".join(m.value for m in at.sidebar.markdown) + " ".join(c.value for c in at.sidebar.caption)
    assert "shopassist-2" not in shown and "fake-model" not in shown and "Model:" not in shown
    assert "IRREVERSIBLE_NO_GATE" not in shown and "TRIFECTA" not in shown


def test_opening_another_review_clears_an_old_error(env) -> None:
    start_review(describe(fresh_app()))
    at = fresh_app()
    at.session_state["run_error"] = "RuntimeError: boom"
    next(b for b in at.sidebar.button if b.key and b.key.startswith("open-")).click().run()
    assert not any("boom" in e.value for e in at.error)


def test_config_hides_toolbar() -> None:
    cfg = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text())
    assert cfg["client"]["toolbarMode"] == "minimal"
