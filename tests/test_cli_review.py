"""The terminal review: one keypress per risk (Enter = reject = fix it); no promote step."""

from typer.testing import CliRunner

from preflight import review_cli
from preflight.cli import app
from preflight.corpus import TIER_LABEL

RISK = {"risk_id": "R1", "title": "t", "failure_class": "hallucination", "subclass": None, "affected_tools": [],
        "likelihood": "high", "impact": "high", "score": 9, "rationale": "r", "evidence": [], "evidence_ids": [],
        "mitigations": [{"type": "other", "detail": "answer from the help center"}], "fix_evidence": [],
        "fix_source": "LLM reasoning", "mit_domain": "3.1 False or misleading information", "design_changes": [],
        "prompt_rule": "Never invent a policy."}


def test_prompt_decision_default_is_reject(monkeypatch) -> None:
    monkeypatch.setattr(review_cli.Prompt, "ask", lambda *a, **k: k.get("default", ""))
    assert review_cli.prompt_decision(RISK).decision == "reject"
    monkeypatch.setattr(review_cli.Prompt, "ask", lambda *a, **k: "a")
    assert review_cli.prompt_decision(RISK).decision == "accept"


def test_collect_response_has_only_decisions(monkeypatch) -> None:
    monkeypatch.setattr(review_cli.Prompt, "ask", lambda *a, **k: k.get("default", ""))
    resp = review_cli.collect_response({"risks": [RISK], "rule_flags": [], "unverified": [], "error": ""})
    assert resp.model_dump() == {"decisions": [{"risk_id": "R1", "decision": "reject"}]}


def test_promote_command_removed() -> None:
    assert CliRunner().invoke(app, ["promote"]).exit_code == 2


def test_new_items_are_labelled_new() -> None:
    assert TIER_LABEL["new"] == "new"


def test_resume_after_crash_reloads_the_retriever(monkeypatch) -> None:
    """A crash at retrieve_defenses/draft_risks needs the retriever (and redesigns) back on resume."""
    calls = []

    class Snap:
        values, next, interrupts = {"x": 1}, ("retrieve_defenses",), ()

    class App:
        def get_state(self, cfg):
            return Snap()

    def fake_open_app(with_llm=True, with_retriever=True):
        calls.append(with_retriever)
        return App(), None

    monkeypatch.setattr(review_cli, "open_app", fake_open_app)
    monkeypatch.setattr(review_cli, "run_stream", lambda *a, **k: None)
    monkeypatch.setattr(review_cli, "review_loop", lambda *a, **k: None)
    review_cli.resume_review("t1")
    assert calls[-1] is True


def test_cli_prints_precedents(capsys) -> None:
    review_cli.render_precedents([{
        "title": "Support chatbot issued refunds", "vendor": "Acme", "date": "2099-01-01",
        "shared": ["moves money"], "n_shared": 1, "n_spec_traits": 2, "prevention": "Gate refunds.",
        "links": ["https://x.example/"], "status": "exposed", "why": "Same weak spot: issue_refund."}])
    out = capsys.readouterr().out
    assert "Support chatbot issued refunds" in out and "Same weak spot" in out and "Gate refunds." in out


def test_scan_reports_owasp_ids_and_unanswered_questions() -> None:
    from pathlib import Path

    spec = Path(__file__).resolve().parents[1] / "examples/specs/shopassist.yaml"
    out = CliRunner().invoke(app, ["scan", str(spec)], terminal_width=200).output
    assert "LLM06" in out and "LLM07" in out and "not answered" in out


def test_review_flags_table_shows_owasp_ids(capsys) -> None:
    review_cli.render_flags([{"rule_id": "IRREVERSIBLE_NO_GATE", "failure_class": "unsafe-action",
                              "subclass": None, "tools": ["issue_refund"]}])
    assert "LLM06" in capsys.readouterr().out


def test_scan_marks_flags_that_rest_on_guesses(tmp_path) -> None:
    from pathlib import Path

    shop = (Path(__file__).resolve().parents[1] / "examples/specs/shopassist.yaml").read_text()
    spec = tmp_path / "drafted.yaml"
    spec.write_text("# guessed: limits.max_tool_calls_per_run\n" + shop)
    out = CliRunner().invoke(app, ["scan", str(spec)], terminal_width=200).output
    assert "LLM10" in out and "(guessed)" in out
