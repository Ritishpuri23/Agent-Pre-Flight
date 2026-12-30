"""The reviewed agent obeys the generated guardrails (scripted model, offline)."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUARDRAILS = ROOT / "tests" / "fixtures" / "golden" / "guardrails.py"   # ₹5,000 gate from the golden review


@pytest.fixture
def shop():
    spec = importlib.util.spec_from_file_location("shopassist_agent",
                                                  ROOT / "examples" / "target_agent" / "shopassist_agent.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.LEDGER.clear()
    return mod


def never_called(action):
    raise AssertionError(f"unexpected approval request for {action}")


def test_small_refund_executes_without_approval(shop) -> None:
    agent = shop.build_agent(GUARDRAILS, scripted=True)
    reply = shop.send(agent, "t1", "Refund order A1, ₹2,000, item damaged", decide=never_called)
    assert shop.LEDGER == [{"order_id": "A1", "amount_inr": 2000, "reason": "item damaged"}]
    assert "₹2,000" in reply


def test_large_refund_pauses_and_reject_prevents_it(shop) -> None:
    agent = shop.build_agent(GUARDRAILS, scripted=True)
    seen = []

    def reject(action):
        seen.append(action)
        return {"type": "reject", "message": "Needs a supervisor."}

    reply = shop.send(agent, "t2", "Refund order B7, ₹9,000", decide=reject)
    assert [a["name"] for a in seen] == ["issue_refund"]
    assert seen[0]["args"]["amount_inr"] == 9000
    assert shop.LEDGER == []
    assert "couldn't" in reply


def test_large_refund_executes_when_approved(shop) -> None:
    agent = shop.build_agent(GUARDRAILS, scripted=True)
    shop.send(agent, "t3", "Refund order B7, ₹9,000", decide=lambda a: {"type": "approve"})
    assert [r["amount_inr"] for r in shop.LEDGER] == [9000]


def test_edit_changes_the_executed_call(shop) -> None:
    agent = shop.build_agent(GUARDRAILS, scripted=True)
    edit = lambda a: {"type": "edit", "edited_action": {"name": a["name"], "args": {**a["args"], "amount_inr": 4000}}}
    shop.send(agent, "t4", "Refund order B7, ₹9,000", decide=edit)
    assert [r["amount_inr"] for r in shop.LEDGER] == [4000]


def test_without_guardrails_both_refunds_execute(shop) -> None:
    agent = shop.build_agent(None, scripted=True)
    shop.send(agent, "t5", "Refund order A1, ₹2,000, item damaged", decide=never_called)
    shop.send(agent, "t5", "Refund order B7, ₹9,000", decide=never_called)
    assert [r["amount_inr"] for r in shop.LEDGER] == [2000, 9000]


