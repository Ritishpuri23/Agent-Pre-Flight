"""Facts the checks depend on, as questions the person can settle.

When an agent is described in plain words, the model reports which check-relevant facts it had to guess
(`# guessed: <path>` lines in the draft's header). Each becomes a question from the fixed catalogue below:
wording and answer→value mapping are code, never model output. The two OWASP facts (LLM07, LLM08) are
always asked. A rule flag is *guessed* when it would not fire with every unanswered guess set to its benign
value.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import yaml

from preflight.rules import scan
from preflight.schemas import AgentSpec, SpecError

NOT_SURE = "Not sure"
REMOVE = object()          # "Not sure" on an OWASP fact: leave the field out (unanswered)
YES_NO = {"No": False, "Yes": True}


@dataclass(frozen=True)
class Fact:
    question: str                       # may contain {name}
    options: dict[str, Any]             # label -> value written to the spec
    benign: Any                         # value under which the fact raises no flag
    not_sure_removes: bool = False      # OWASP facts: Not sure = unanswered
    asks_number: bool = False           # the limit: "Yes" takes a number
    extra: dict = field(default_factory=dict)


SPEC_FACTS: dict[str, Fact] = {
    "users": Fact("Who uses it?", {"Staff only": "internal", "Customers or public": "external",
                                   "Both": "both"}, "internal"),
    "autonomy": Fact("Does it act without a person approving each step?",
                     {"No": "human-in-the-loop", "Yes": "supervised-autonomous"}, "human-in-the-loop"),
    "answers_policy_questions": Fact("Does it answer questions about policies, prices or rules?", YES_NO, False),
    "can_make_commitments": Fact("Can it promise refunds, discounts or bookings?", YES_NO, False),
    "memory.persistent": Fact("Does it remember things between conversations?", YES_NO, False),
    "memory.writes_from_user_content": Fact("Is what users say saved into that memory?", YES_NO, False),
    "limits.max_tool_calls_per_run": Fact("Is there a limit on tool calls per run?", {"No": None, "Yes": 25}, 25,
                                          asks_number=True),
    "system_prompt_has_secrets": Fact("Does the system prompt contain secrets, credentials or internal rules?",
                                      YES_NO, False, not_sure_removes=True),
    "searches_shared_or_outside_documents": Fact(
        "Does it search documents shared across users, or written by outsiders?", YES_NO, False,
        not_sure_removes=True),
}
OWASP_FACTS = ("system_prompt_has_secrets", "searches_shared_or_outside_documents")
DATA_FACTS: dict[str, Fact] = {
    "sensitivity": Fact("How sensitive is {name}?", {v: v for v in ("public", "internal", "pii", "financial",
                                                                     "secrets")}, "public"),
}
TOOL_FACTS: dict[str, Fact] = {
    "reversible": Fact("Can {name} be undone?", YES_NO, True),
    "approval": Fact("Does {name} need a person's approval before it runs?", YES_NO, True),
    "destination": Fact("Can {name} send to any address?", {"No": "allowlist", "Yes": "any"}, "allowlist"),
    "reads_untrusted_content": Fact("Does {name} read text from outsiders (customers, web pages, email)?",
                                    YES_NO, False),
    "third_party": Fact("Is {name} a third-party tool (MCP server or plugin)?",
                        {"No": "first_party", "Yes": "third_party_mcp"}, "first_party"),
}


def _resolve(path: str, data: dict) -> tuple[Fact, dict, str, str] | None:
    """(fact, the dict holding the value, key, name) for a valid path in this spec's data, else None."""
    parts = path.split(".")
    if path in SPEC_FACTS:
        holder = data
        for p in parts[:-1]:
            holder = holder.setdefault(p, {}) if isinstance(holder.get(p, {}), dict) else {}
        return SPEC_FACTS[path], holder, parts[-1], ""
    if len(parts) == 3 and parts[0] in ("tools", "data_sources"):
        catalogue = TOOL_FACTS if parts[0] == "tools" else DATA_FACTS
        item = next((x for x in data.get(parts[0]) or [] if isinstance(x, dict) and x.get("name") == parts[1]),
                    None)
        if item is not None and parts[2] in catalogue:
            return catalogue[parts[2]], item, parts[2], parts[1]
    return None


def _get(fact_key: str, holder: dict) -> Any:
    if fact_key == "approval":
        return "approval_gate" in (holder.get("existing_controls") or [])
    if fact_key == "third_party":
        return holder.get("source", "first_party")
    return holder.get(fact_key, REMOVE)


def _set(fact_key: str, holder: dict, value: Any) -> None:
    if fact_key == "approval":
        controls = [c for c in holder.get("existing_controls") or [] if c != "approval_gate"]
        holder["existing_controls"] = controls + (["approval_gate"] if value else [])
    elif fact_key == "third_party":
        holder["source"] = value
    elif value is REMOVE:
        holder.pop(fact_key, None)
    else:
        holder[fact_key] = value


def is_fact(path: str, spec: AgentSpec) -> bool:
    return _resolve(path, spec.model_dump()) is not None


def guessed_paths(yaml_text: str) -> list[str]:
    return [line.split(":", 1)[1].strip() for line in yaml_text.splitlines() if line.startswith("# guessed:")]


def _label_of(fact: Fact, value: Any) -> str:
    return next((label for label, v in fact.options.items() if v == value), NOT_SURE)


def _matters(spec: AgentSpec, path: str) -> bool:
    """True if some answer to this fact changes which rules fire (else asking would be noise)."""
    import copy

    outcomes = set()
    base = spec.model_dump()
    fact = _resolve(path, base)[0]
    for value in fact.options.values():
        data = copy.deepcopy(base)
        _, holder, key, _ = _resolve(path, data)
        _set(key, holder, value)
        try:
            outcomes.add(frozenset((f.rule_id, tuple(sorted(f.tools)))   # per tool: one rule can cover several
                                   for f in scan(AgentSpec.model_validate(data))))
        except ValueError:
            continue
        if len(outcomes) > 1:
            return True
    return False


def questions_for(spec: AgentSpec, guessed: list[str], keep: set[str] | frozenset = frozenset()) -> list[dict]:
    """One question per guessed fact whose answer could change a check (or already answered: `keep`), then
    the two OWASP facts. Pass the spec with the answers so far applied: one answer can make another matter."""
    data = spec.model_dump()
    rows = []
    for path in [p for p in dict.fromkeys(guessed) if p not in OWASP_FACTS] + list(OWASP_FACTS):
        found = _resolve(path, data)
        if found is None or (path not in OWASP_FACTS and path not in keep and not _matters(spec, path)):
            continue
        fact, holder, key, name = found
        current = _label_of(fact, holder.get(key)) if fact.not_sure_removes else NOT_SURE
        rows.append({"path": path, "question": fact.question.format(name=name),
                     "options": [NOT_SURE, *fact.options], "current": current, "asks_number": fact.asks_number,
                     "number_default": (holder.get(key) or 25) if fact.asks_number else None})
    return rows


def _header(yaml_text: str) -> list[str]:
    """The leading block of comment and blank lines."""
    out = []
    for line in yaml_text.splitlines(keepends=True):
        if line.strip() and not line.startswith("#"):
            break
        out.append(line)
    return out


def apply_answers(yaml_text: str, answers: dict[str, str], numbers: dict[str, int] | None = None) -> str:
    """The YAML with answered facts set; answered paths leave the `# guessed:` lines. Unchanged if nothing is."""
    data = yaml.safe_load(yaml_text)
    if not isinstance(data, dict):
        raise SpecError("the spec must be a YAML mapping")
    numbers = numbers or {}
    changed, settled = False, set()
    for path, label in answers.items():
        found = _resolve(path, data)
        if found is None:
            continue
        fact, holder, key, _ = found
        if label == NOT_SURE:
            if not fact.not_sure_removes or key not in holder:
                continue
            value = REMOVE
        elif label in fact.options:
            value = fact.options[label]
            if fact.asks_number and value is not None:     # the number given, else the one already set
                value = int(numbers.get(path) or holder.get(key) or value)
            settled.add(path)
        else:
            continue
        if _get(key, holder) != value:
            _set(key, holder, value)
            changed = True
    header = _header(yaml_text)
    kept = [line for line in header if not (line.startswith("# guessed:")
                                            and line.split(":", 1)[1].strip() in settled)]
    if not changed and kept == header:
        return yaml_text
    return "".join(kept) + yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100)


def guessed_rule_ids(spec: AgentSpec, guessed: list[str]) -> set[str]:
    """Rules that fire on the spec but not when every guessed fact takes its benign value."""
    fired = {f.rule_id for f in scan(spec)}
    data = spec.model_dump()
    for path in guessed:
        found = _resolve(path, data)
        if found is not None and path not in OWASP_FACTS:
            fact, holder, key, _ = found
            _set(key, holder, fact.benign)
    benign = {f.rule_id for f in scan(AgentSpec.model_validate(data))}
    return fired - benign
