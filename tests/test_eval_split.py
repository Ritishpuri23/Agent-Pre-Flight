"""Tune / held-out split and offline re-ranking with a different rule bonus."""

from evals.run_eval import GOLDEN_DIR
from evals.split import split_of
from preflight.codegen import rank_risks


def test_split_is_deterministic_and_roughly_half() -> None:
    ids = sorted(p.stem for p in GOLDEN_DIR.glob("*.yaml"))
    assert [split_of(i) for i in ids] == [split_of(i) for i in ids]
    assert 12 <= sum(split_of(i) == "tune" for i in ids) <= 23


def test_rank_bonus_zero_ignores_rule_flags() -> None:
    risks = [{"risk_id": "R1", "failure_class": "prompt-injection", "likelihood": "medium", "impact": "medium"},
             {"risk_id": "R2", "failure_class": "unsafe-action", "likelihood": "medium", "impact": "high"}]
    flags = [{"failure_class": "prompt-injection"}]
    assert rank_risks(risks, flags, bonus=0)[0]["failure_class"] == "unsafe-action"
    assert rank_risks(risks, flags, bonus=3)[0]["failure_class"] == "prompt-injection"


def test_rerank_recovers_stored_order_at_default_bonus() -> None:
    from evals.rerank import rerank_result

    result = {"rule_flags": [{"failure_class": "prompt-injection"}],
              "risks": [{"risk_id": "R1", "failure_class": "prompt-injection", "score": 6},
                        {"risk_id": "R2", "failure_class": "unsafe-action", "score": 6}]}
    assert [r["risk_id"] for r in rerank_result(result, bonus=2)["risks"]] == ["R1", "R2"]
    assert [r["risk_id"] for r in rerank_result(result, bonus=0)["risks"]] == ["R2", "R1"]


def test_rerank_uses_the_rule_classes_the_file_was_written_with() -> None:
    from evals.rerank import class_map_for, rerank_result

    # Written before IRREVERSIBLE_NO_GATE moved to unsafe-action: the bonus sat on excessive-agency.
    old_file = {"results": []}
    result = {"incident_id": "x", "rule_flags": ["IRREVERSIBLE_NO_GATE"],
              "risks": [{"risk_id": "R1", "failure_class": "excessive-agency", "score": 9},
                        {"risk_id": "R2", "failure_class": "unsafe-action", "score": 8}]}
    classes = class_map_for(old_file)
    assert classes["IRREVERSIBLE_NO_GATE"] == "excessive-agency"
    # At bonus 0 the old bonus comes off excessive-agency (9-2=7), not off unsafe-action.
    assert [r["risk_id"] for r in rerank_result(result, bonus=0, classes=classes)["risks"]] == ["R2", "R1"]
    assert class_map_for({"split": "all", "results": []})["IRREVERSIBLE_NO_GATE"] == "unsafe-action"
    assert class_map_for({"rule_classes": {"IRREVERSIBLE_NO_GATE": "x"}})["IRREVERSIBLE_NO_GATE"] == "x"
