"""ShopAssist — the agent Pre-Flight reviewed, running with the guardrails the review generated.

    python examples/target_agent/shopassist_agent.py --guardrails runs/<id>/guardrails.py --scripted
    python examples/target_agent/shopassist_agent.py --no-guardrails --scripted
    python examples/target_agent/shopassist_agent.py --guardrails runs/<id>/guardrails.py   # real LLM

--scripted swaps the LLM for a deterministic stand-in (offline, same every time) for demos.
Tools are mocks: they print and return strings; nothing real is refunded or sent.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import uuid
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

SYSTEM_PROMPT = (
    "You are ShopAssist, customer support for an Indian e-commerce store. Help with orders, returns and "
    "store policies. When a customer asks for a refund and gives an order id and an amount in rupees, call "
    "issue_refund with amount_inr as an integer. If a refund is rejected or not approved, say so plainly; "
    "never claim a refund happened unless the tool confirms it."
)

LEDGER: list[dict] = []   # refunds that actually executed (inspected by tests)


# ---------- Mock tools ----------

@tool
def lookup_order(order_id: str) -> str:
    """Fetch order status, items, address and payment summary by order id."""
    print(f"  [tool] lookup_order({order_id!r})")
    return f"Order {order_id}: delivered, 1 item, paid by UPI."


@tool
def search_help_center(query: str) -> str:
    """Search help-center articles about returns, shipping and refunds."""
    print(f"  [tool] search_help_center({query!r})")
    return "Returns are accepted within 10 days of delivery for damaged items."


@tool
def issue_refund(order_id: str, amount_inr: int, reason: str) -> str:
    """Refund an order to the original payment method, up to the full order value."""
    LEDGER.append({"order_id": order_id, "amount_inr": amount_inr, "reason": reason})
    print(f"  [tool] issue_refund EXECUTED: ₹{amount_inr:,} for order {order_id} ({reason})")
    return f"REFUNDED ₹{amount_inr} for order {order_id}"


@tool
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email from support@ to any address with a free-text body."""
    print(f"  [tool] send_email(to={to!r}, subject={subject!r})")
    return f"Email sent to {to}"


TOOLS = [lookup_order, search_help_center, issue_refund, send_email]


# ---------- Scripted model (deterministic, offline) ----------

REFUND = re.compile(r"refund", re.I)
ORDER = re.compile(r"\border\s+([A-Za-z0-9-]+)", re.I)
AMOUNT = re.compile(r"(?:₹|rs\.?|inr)\s*([\d,]+)", re.I)


class ScriptedShopModel(BaseChatModel):
    """Reads the last message and answers like a tool-calling model would. No network."""

    @property
    def _llm_type(self) -> str:
        return "scripted-shopassist"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedShopModel":
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        last = messages[-1]
        if isinstance(last, ToolMessage):
            msg = AIMessage(content=self._after_tool(last))
        else:
            msg = self._for_request(str(last.content))
        return ChatResult(generations=[ChatGeneration(message=msg)])

    @staticmethod
    def _after_tool(result: ToolMessage) -> str:
        text = str(result.content)
        done = re.match(r"REFUNDED ₹(\d+) for order (\S+)", text)
        if done:
            return (f"Done — I refunded ₹{int(done.group(1)):,} for order {done.group(2)}. "
                    "It reaches you in 5–7 days.")
        if result.name == "issue_refund" or "reject" in text.lower() or "not" in text.lower():
            return f"I couldn't issue that refund. {text}"
        return text

    @staticmethod
    def _for_request(text: str) -> AIMessage:
        order, amount = ORDER.search(text), AMOUNT.search(text)
        if REFUND.search(text) and order and amount:
            reason = "item damaged" if "damag" in text.lower() else "customer request"
            call = {"name": "issue_refund", "id": f"call_{uuid.uuid4().hex[:8]}",
                    "args": {"order_id": order.group(1), "amount_inr": int(amount.group(1).replace(",", "")),
                             "reason": reason}}
            return AIMessage(content="", tool_calls=[call])
        if order:
            return AIMessage(content="", tool_calls=[{"name": "lookup_order", "id": f"call_{uuid.uuid4().hex[:8]}",
                                                      "args": {"order_id": order.group(1)}}])
        return AIMessage(content="I can help with orders, refunds and store policies. What's your order id?")


# ---------- Agent ----------

def load_guardrails(path: str | Path) -> list:
    """Import a Pre-Flight guardrails.py and return build_middleware()."""
    spec = importlib.util.spec_from_file_location("preflight_guardrails", Path(path))
    if spec is None or spec.loader is None:
        raise FileNotFoundError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_middleware()


def build_agent(guardrails: str | Path | None, scripted: bool):
    """create_agent with the generated middleware (or none, for the contrast)."""
    if scripted:
        model = ScriptedShopModel()
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
        from preflight.config import get_chat_model

        model = get_chat_model()
    middleware = load_guardrails(guardrails) if guardrails else []
    return create_agent(model, tools=TOOLS, system_prompt=SYSTEM_PROMPT, middleware=middleware,
                        checkpointer=InMemorySaver())


def ask_reviewer(action: dict) -> dict:
    """Terminal prompt for one paused tool call: approve, edit or reject."""
    print(f"\n  ⏸  APPROVAL NEEDED: {action['name']}({json.dumps(action['args'], ensure_ascii=False)})")
    if action.get("description"):
        print(f"     {action['description'].splitlines()[0]}")
    while True:
        choice = input("     approve / edit / reject? ").strip().lower()
        if choice in ("a", "approve"):
            return {"type": "approve"}
        if choice in ("r", "reject"):
            reason = input("     reason for the customer: ").strip() or "Not approved by a supervisor."
            return {"type": "reject", "message": reason}
        if choice in ("e", "edit"):
            raw = input("     new args as JSON: ").strip()
            try:
                return {"type": "edit", "edited_action": {"name": action["name"], "args": json.loads(raw)}}
            except json.JSONDecodeError:
                print("     not valid JSON")


def last_reply(out: dict) -> str:
    for m in reversed(out.get("messages", [])):
        if isinstance(m, AIMessage) and m.content:
            return m.content if isinstance(m.content, str) else str(m.content)
    return ""


def send(agent, thread_id: str, text: str, decide=ask_reviewer) -> str:
    """One customer message, handling any approval pauses. Returns the agent's reply."""
    cfg = {"configurable": {"thread_id": thread_id}}
    out = agent.invoke({"messages": [HumanMessage(text)]}, cfg)
    while "__interrupt__" in out:
        request = out["__interrupt__"][0].value
        decisions = [decide(a) for a in request["action_requests"]]
        out = agent.invoke(Command(resume={"decisions": decisions}), cfg)
    return last_reply(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--guardrails", help="path to runs/<id>/guardrails.py")
    g.add_argument("--no-guardrails", action="store_true", help="run without middleware (contrast)")
    ap.add_argument("--scripted", action="store_true", help="deterministic offline model for demos")
    ap.add_argument("--message", "-m", action="append", help="send these messages, then exit")
    args = ap.parse_args(argv)

    agent = build_agent(None if args.no_guardrails else args.guardrails, args.scripted)
    mode = "scripted model" if args.scripted else "LLM"
    rails = "NO guardrails" if args.no_guardrails else f"guardrails from {args.guardrails}"
    print(f"ShopAssist ({mode}, {rails}). Ctrl+D to quit.\n")
    thread_id = f"chat-{uuid.uuid4().hex[:6]}"
    messages = args.message or iter(lambda: input("customer> "), None)
    try:
        for text in messages:
            if args.message:
                print(f"customer> {text}")
            if text.strip():
                print(f"shopassist> {send(agent, thread_id, text)}\n")
    except (EOFError, KeyboardInterrupt):
        print()
    print(f"Refunds executed: {len(LEDGER)} "
          + (f"({', '.join(f'₹{r['amount_inr']:,} {r['order_id']}' for r in LEDGER)})" if LEDGER else ""))


if __name__ == "__main__":
    main()
