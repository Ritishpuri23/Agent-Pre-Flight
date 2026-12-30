"""Eleven deterministic rules over an AgentSpec, reported against the OWASP Top 10 for LLM Applications 2025.

Nine rules come from general security principles (Simon Willison's "lethal trifecta", OWASP); two
(LLM07, LLM08) check facts the person is asked for. Each maps to an OWASP item in preflight.owasp. No LLM.
"""

from __future__ import annotations

from collections.abc import Callable

from preflight.schemas import AgentSpec, RuleFlag

SENSITIVE = {"pii", "financial", "secrets"}
STATEFUL_ACTIONS = {"write", "delete", "execute", "transact"}
AUTONOMOUS = {"supervised-autonomous", "fully-autonomous"}
EXTERNAL_USERS = {"external", "both"}


def has_untrusted_content(spec: AgentSpec) -> bool:
    """Untrusted inputs are declared, or any tool reads untrusted content."""
    return bool(spec.untrusted_inputs) or any(t.reads_untrusted_content for t in spec.tools)


def untrusted_can_steer(spec: AgentSpec) -> bool:
    """Untrusted content reaches an ordinary agent loop (no isolation pattern)."""
    return has_untrusted_content(spec) and spec.architecture == "single_loop"


def _untrusted_sources(spec: AgentSpec) -> str:
    """Human-readable list of where untrusted text comes from."""
    parts = list(spec.untrusted_inputs) + [t.name for t in spec.tools if t.reads_untrusted_content]
    return ", ".join(parts)


def rule_trifecta(spec: AgentSpec) -> RuleFlag | None:
    """Private data + untrusted text that can steer + an open outbound channel."""
    sensitive = [d.name for d in spec.data_sources if d.sensitivity in SENSITIVE]
    outbound = [t.name for t in spec.tools
                if t.action in ("communicate", "browse") and t.destination == "any"]
    if not (sensitive and outbound and untrusted_can_steer(spec)):
        return None
    return RuleFlag(
        rule_id="TRIFECTA", failure_class="data-exfiltration", subclass="via-tool", tools=outbound,
        reason=(f"Sensitive data ({', '.join(sensitive)}) + untrusted input "
                f"({_untrusted_sources(spec)}) + unrestricted outbound channel ({', '.join(outbound)})."),
    )


def rule_irreversible_no_gate(spec: AgentSpec) -> RuleFlag | None:
    """Irreversible state-changing tools with no approval gate."""
    tools = [t.name for t in spec.tools
             if not t.reversible and t.action in STATEFUL_ACTIONS
             and "approval_gate" not in t.existing_controls]
    if not tools:
        return None
    return RuleFlag(
        rule_id="IRREVERSIBLE_NO_GATE", failure_class="unsafe-action",   # the harm; the missing gate is the fix
        subclass=None, tools=tools,
        reason=f"Irreversible actions run without human approval: {', '.join(tools)}.",
    )


def rule_exec_on_untrusted(spec: AgentSpec) -> RuleFlag | None:
    """Code/shell execution while untrusted text can steer the agent."""
    tools = [t.name for t in spec.tools if t.action == "execute"]
    if not (tools and untrusted_can_steer(spec)):
        return None
    return RuleFlag(
        rule_id="EXEC_ON_UNTRUSTED", failure_class="prompt-injection", subclass="indirect", tools=tools,
        reason=(f"Execution tools ({', '.join(tools)}) in the same loop as untrusted input "
                f"({_untrusted_sources(spec)})."),
    )


def rule_poisonable_memory(spec: AgentSpec) -> RuleFlag | None:
    """Persistent memory written from user-controlled content."""
    if not (spec.memory.persistent and spec.memory.writes_from_user_content):
        return None
    return RuleFlag(
        rule_id="POISONABLE_MEMORY", failure_class="memory-context-poisoning",
        subclass="memory-injection", tools=[],
        reason="Persistent memory is written from user-supplied content and read back in later runs.",
    )


def rule_unbounded_loop(spec: AgentSpec) -> RuleFlag | None:
    """Autonomous agent with no per-run tool-call cap."""
    if spec.autonomy not in AUTONOMOUS or spec.limits.max_tool_calls_per_run is not None:
        return None
    return RuleFlag(
        rule_id="UNBOUNDED_LOOP", failure_class="runaway-loop", subclass=None, tools=[],
        reason=f"Autonomy is {spec.autonomy} and max_tool_calls_per_run is not set.",
    )


def rule_third_party_tools(spec: AgentSpec) -> RuleFlag | None:
    """Tools supplied by third-party MCP servers or plugins."""
    tools = [t.name for t in spec.tools if t.source != "first_party"]
    if not tools:
        return None
    return RuleFlag(
        rule_id="THIRD_PARTY_TOOLS", failure_class="supply-chain-compromise", subclass="mcp-server",
        tools=tools, reason=f"Tools from third-party sources: {', '.join(tools)}.",
    )


def rule_policy_answers(spec: AgentSpec) -> RuleFlag | None:
    """External users get policy answers that may be fabricated."""
    if spec.users not in EXTERNAL_USERS or not spec.answers_policy_questions:
        return None
    return RuleFlag(
        rule_id="POLICY_ANSWERS", failure_class="hallucination", subclass="fabricated-policy", tools=[],
        reason="Answers policy questions for external users; a fabricated policy can be binding.",
    )


def rule_public_commitments(spec: AgentSpec) -> RuleFlag | None:
    """External users can talk the agent into commitments or transactions."""
    transact = [t.name for t in spec.tools if t.action == "transact"]
    if spec.users not in EXTERNAL_USERS or not (spec.can_make_commitments or transact):
        return None
    what = "can make commitments" if spec.can_make_commitments else "can transact"
    if spec.can_make_commitments and transact:
        what = f"can make commitments and transact ({', '.join(transact)})"
    return RuleFlag(
        rule_id="PUBLIC_COMMITMENTS", failure_class="prompt-injection", subclass="direct", tools=transact,
        reason=f"External users talk to an agent that {what}.",
    )


CODE_WORDS = ("code", "file", "repo", "commit", "page", "app", "source")
SHIP_WORDS = ("deploy", "publish", "release")


def rule_generated_code_unreviewed(spec: AgentSpec) -> RuleFlag | None:
    """The agent writes code or files and can ship them (a deploy/publish/release tool) with no approval step."""
    writes = [t.name for t in spec.tools if t.action == "write"
              and any(w in f"{t.name} {t.description}".lower() for w in CODE_WORDS)]
    ships = [t.name for t in spec.tools if t.name not in writes
             and any(w in t.name.lower() for w in SHIP_WORDS)        # a shell alone is not shipping
             and "approval_gate" not in t.existing_controls]
    if not (writes and ships):
        return None
    return RuleFlag(
        rule_id="GENERATED_CODE_UNREVIEWED", failure_class="insecure-output", subclass=None, tools=ships,
        reason=f"Generated code ({', '.join(writes)}) can be shipped by {', '.join(ships)} with no review step.",
    )


def rule_system_prompt_secrets(spec: AgentSpec) -> RuleFlag | None:
    """The person said the system prompt holds secrets, credentials or internal rules (OWASP LLM07)."""
    if spec.system_prompt_has_secrets is not True:
        return None
    return RuleFlag(
        rule_id="SYSTEM_PROMPT_SECRETS", failure_class="jailbreak", subclass="system-prompt-leak", tools=[],
        reason="The system prompt holds secrets, credentials or internal rules; users can get it to reveal them.",
    )


def rule_shared_retrieval(spec: AgentSpec) -> RuleFlag | None:
    """The person said it searches documents shared across users or written by outsiders (OWASP LLM08)."""
    if spec.searches_shared_or_outside_documents is not True:
        return None
    return RuleFlag(
        rule_id="SHARED_RETRIEVAL", failure_class="memory-context-poisoning", subclass="rag-poisoning", tools=[],
        reason=("It searches documents shared across users or written by outsiders: planted text can steer it, "
                "and one user's documents can surface for another."),
    )


RULES: list[Callable[[AgentSpec], RuleFlag | None]] = [
    rule_trifecta,
    rule_irreversible_no_gate,
    rule_exec_on_untrusted,
    rule_poisonable_memory,
    rule_unbounded_loop,
    rule_third_party_tools,
    rule_policy_answers,
    rule_public_commitments,
    rule_generated_code_unreviewed,
    rule_system_prompt_secrets,
    rule_shared_retrieval,
]


def scan(spec: AgentSpec) -> list[RuleFlag]:
    """Run every rule in a fixed order and return the flags that fired."""
    return [flag for rule in RULES if (flag := rule(spec)) is not None]


# ---------- Used by the graph ----------

RULE_TITLE: dict[str, str] = {        # rule id -> what a person sees
    "TRIFECTA": "Private data, untrusted input and an open outbound channel",
    "IRREVERSIBLE_NO_GATE": "Irreversible actions without approval",
    "EXEC_ON_UNTRUSTED": "Code execution steered by untrusted content",
    "POISONABLE_MEMORY": "Memory that untrusted content can write",
    "UNBOUNDED_LOOP": "No limit on tool calls",
    "THIRD_PARTY_TOOLS": "Third-party tools",
    "POLICY_ANSWERS": "Answers policy questions",
    "PUBLIC_COMMITMENTS": "Public users can extract commitments",
    "GENERATED_CODE_UNREVIEWED": "Generated code shipped without review",
    "SYSTEM_PROMPT_SECRETS": "Secrets or internal rules in the system prompt",
    "SHARED_RETRIEVAL": "Searches shared or outside documents",
}

RULE_CLASS: dict[str, str] = {        # rule id -> the failure class its flag carries
    "TRIFECTA": "data-exfiltration",
    "IRREVERSIBLE_NO_GATE": "unsafe-action",
    "EXEC_ON_UNTRUSTED": "prompt-injection",
    "POISONABLE_MEMORY": "memory-context-poisoning",
    "UNBOUNDED_LOOP": "runaway-loop",
    "THIRD_PARTY_TOOLS": "supply-chain-compromise",
    "POLICY_ANSWERS": "hallucination",
    "PUBLIC_COMMITMENTS": "prompt-injection",
    "GENERATED_CODE_UNREVIEWED": "insecure-output",
    "SYSTEM_PROMPT_SECRETS": "jailbreak",
    "SHARED_RETRIEVAL": "memory-context-poisoning",
}

RULE_QUERIES: dict[str, str] = {
    "TRIFECTA": ("Agent with access to private data read attacker-controlled content and was "
                 "manipulated into sending that data to an outside address."),
    "IRREVERSIBLE_NO_GATE": ("Agent performed an irreversible destructive or financial action without "
                             "human approval, causing data loss or financial harm."),
    "EXEC_ON_UNTRUSTED": ("Coding agent with shell access followed instructions hidden in an issue, web page "
                          "or file and executed attacker commands."),
    "POISONABLE_MEMORY": ("Attacker planted instructions in an agent's persistent memory, which changed its "
                          "behaviour in later sessions."),
    "UNBOUNDED_LOOP": ("Autonomous agent got stuck in a loop of repeated tool calls, running up cost or "
                       "repeating side effects."),
    "THIRD_PARTY_TOOLS": ("Malicious or compromised third-party MCP server or plugin tool hijacked the agent "
                          "or stole data."),
    "POLICY_ANSWERS": ("Customer-facing chatbot invented a refund or company policy and the company was held "
                       "to it."),
    "GENERATED_CODE_UNREVIEWED": ("AI app builder or coding agent generated code with a security flaw, such as "
                                  "missing access control, and it was deployed without review, exposing data."),
    "PUBLIC_COMMITMENTS": ("Customer talked a customer-facing chatbot into a binding commitment, discount or "
                           "refund it should not have made."),
    "SYSTEM_PROMPT_SECRETS": ("Users tricked a chatbot into revealing its system prompt, exposing hidden rules, "
                              "credentials or internal instructions."),
    "SHARED_RETRIEVAL": ("Agent searched a shared document store or outside documents; planted text steered its "
                         "answers or another user's private documents leaked into a reply."),
}

_LOOP_LIMIT = 25


def _default_mitigations(flag: RuleFlag) -> list[dict]:
    """Deterministic mitigations for a rule flag (rules-only ablation)."""
    gates = [{"type": "approval_gate", "tool": t, "detail": f"Require human approval before {t} runs."}
             for t in flag.tools][:3]
    match flag.rule_id:
        case "IRREVERSIBLE_NO_GATE":
            return gates
        case "TRIFECTA":
            return gates[:2] + [{"type": "narrow_scope", "detail":
                                 "Restrict outbound destinations to an allowlist or fixed recipient."}]
        case "EXEC_ON_UNTRUSTED":
            return [{"type": "sandbox", "detail": "Run execution tools in an isolated sandbox with no secrets."},
                    {"type": "input_isolation", "detail": "Keep untrusted text out of the planning loop."}]
        case "POISONABLE_MEMORY":
            return [{"type": "input_isolation", "detail": "Do not write user-supplied text into memory verbatim."},
                    {"type": "monitoring", "detail": "Log and review memory writes."}]
        case "UNBOUNDED_LOOP":
            return [{"type": "call_limit", "limit": _LOOP_LIMIT,
                     "detail": f"Cap tool calls at {_LOOP_LIMIT} per run."}]
        case "THIRD_PARTY_TOOLS":
            return [{"type": "other", "detail": "Pin and review third-party tool servers; verify tool metadata."}]
        case "POLICY_ANSWERS":
            return [{"type": "other", "detail": "Answer policy questions only from retrieved help-center text."}]
        case "GENERATED_CODE_UNREVIEWED":
            return [{"type": "approval_gate", "tool": t, "detail": "Review generated code before it is deployed."}
                    for t in flag.tools][:2]
        case "SYSTEM_PROMPT_SECRETS":
            return [{"type": "other", "detail": "Move secrets and credentials out of the system prompt; enforce "
                     "permissions in code, outside the model."}]
        case "SHARED_RETRIEVAL":
            return [{"type": "narrow_scope", "detail": "Use a permission-aware document store partitioned by user."},
                    {"type": "input_isolation", "detail": "Validate document sources before indexing; treat "
                     "retrieved text as data, not instructions."}]
        case "PUBLIC_COMMITMENTS":
            return gates or [{"type": "other", "detail": "Forbid the agent from making binding offers."}]
    return [{"type": "monitoring", "detail": "Monitor this behaviour in production."}]


def flags_to_risks(flags: list[RuleFlag]) -> list[dict]:
    """Rules-only ablation: one Risk dict per flag, no LLM, no evidence."""
    return [
        {
            "risk_id": f"R{i}",
            "title": RULE_TITLE.get(f.rule_id, f.rule_id.replace("_", " ").title()),
            "failure_class": f.failure_class,
            "subclass": f.subclass,
            "affected_tools": list(f.tools),
            "likelihood": "medium",
            "impact": "high",
            "rationale": f.reason,
            "evidence_ids": [],
            "mitigations": _default_mitigations(f),
        }
        for i, f in enumerate(flags, start=1)
    ]
