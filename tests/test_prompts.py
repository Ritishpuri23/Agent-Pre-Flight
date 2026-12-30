"""The draft prompt carries the class boundaries that the backtest showed the model confusing."""

from preflight.llm import load_prompt


def test_draft_prompt_states_class_boundaries() -> None:
    section = load_prompt("draft").split("Choosing the failure class", 1)[1]
    for cls in ("unsafe-action", "excessive-agency", "insecure-output", "prompt-injection", "task-failure",
                "jailbreak"):
        assert cls in section


def test_draft_prompt_asks_for_purpose_specific_risks() -> None:
    assert "its own job" in load_prompt("draft")
