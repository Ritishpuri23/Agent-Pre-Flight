"""The OWASP Top 10 for LLM Applications 2025 (genai.owasp.org), as the frame for the instant checks.

Every rule maps to one OWASP item. Eight items are checked from the spec as written; LLM07 and LLM08 need two
facts the person is asked for (ASKED) and stay "unknown" until answered. The 2026 edition renumbers the
items; only this table would change.
"""

from __future__ import annotations

from preflight.rules import scan
from preflight.schemas import AgentSpec

_BASE = "https://genai.owasp.org/llmrisk/"
OWASP_2025: dict[str, tuple[str, str]] = {
    "LLM01": ("Prompt Injection", _BASE + "llm01-prompt-injection/"),
    "LLM02": ("Sensitive Information Disclosure", _BASE + "llm022025-sensitive-information-disclosure/"),
    "LLM03": ("Supply Chain", _BASE + "llm032025-supply-chain/"),
    "LLM04": ("Data and Model Poisoning", _BASE + "llm042025-data-and-model-poisoning/"),
    "LLM05": ("Improper Output Handling", _BASE + "llm052025-improper-output-handling/"),
    "LLM06": ("Excessive Agency", _BASE + "llm062025-excessive-agency/"),
    "LLM07": ("System Prompt Leakage", _BASE + "llm072025-system-prompt-leakage/"),
    "LLM08": ("Vector and Embedding Weaknesses", _BASE + "llm082025-vector-and-embedding-weaknesses/"),
    "LLM09": ("Misinformation", _BASE + "llm092025-misinformation/"),
    "LLM10": ("Unbounded Consumption", _BASE + "llm102025-unbounded-consumption/"),
}

RULE_OWASP: dict[str, str] = {
    "TRIFECTA": "LLM02",
    "IRREVERSIBLE_NO_GATE": "LLM06",
    "EXEC_ON_UNTRUSTED": "LLM01",
    "POISONABLE_MEMORY": "LLM04",
    "UNBOUNDED_LOOP": "LLM10",
    "THIRD_PARTY_TOOLS": "LLM03",
    "POLICY_ANSWERS": "LLM09",
    "PUBLIC_COMMITMENTS": "LLM01",
    "GENERATED_CODE_UNREVIEWED": "LLM05",
    "SYSTEM_PROMPT_SECRETS": "LLM07",
    "SHARED_RETRIEVAL": "LLM08",
}

CLASS_OWASP: dict[str, str] = {        # a risk's failure class -> the OWASP item it falls under, where one fits
    "prompt-injection": "LLM01", "jailbreak": "LLM01",
    "data-exfiltration": "LLM02",
    "supply-chain-compromise": "LLM03",
    "memory-context-poisoning": "LLM04",
    "insecure-output": "LLM05",
    "excessive-agency": "LLM06", "unsafe-action": "LLM06", "tool-misuse": "LLM06",
    "hallucination": "LLM09",
    "runaway-loop": "LLM10", "cost-blowup": "LLM10",
}

ASKED: dict[str, tuple[str, str]] = {  # OWASP id -> (spec field, the question shown to the person)
    "LLM07": ("system_prompt_has_secrets",
              "Does the system prompt contain secrets, credentials or internal rules?"),
    "LLM08": ("searches_shared_or_outside_documents",
              "Does it search documents shared across users, or written by outsiders?"),
}


SUBCLASS_OWASP: dict[str, str] = {"system-prompt-leak": "LLM07", "rag-poisoning": "LLM08"}


def owasp_id_for(failure_class: str, subclass: str | None = None) -> str | None:
    """The OWASP item for a risk: its subclass first (so a flag and its risk agree), then its class."""
    return SUBCLASS_OWASP.get(subclass or "") or CLASS_OWASP.get(failure_class)


def owasp_label(owasp_id: str) -> str:
    return f"{owasp_id} {OWASP_2025[owasp_id][0]}"


def owasp_coverage(spec: AgentSpec, guessed: list[str] | tuple = ()) -> list[dict]:
    """One row per OWASP item: flagged, guessed (every firing rule rests on a guessed fact), unknown or ok."""
    from preflight.facts import guessed_rule_ids

    on_guess = guessed_rule_ids(spec, list(guessed)) if guessed else set()
    fired: dict[str, list[str]] = {}
    for f in scan(spec):
        fired.setdefault(RULE_OWASP[f.rule_id], []).append(f.rule_id)
    rows = []
    for oid, (name, url) in OWASP_2025.items():
        if oid in fired:
            state = "guessed" if set(fired[oid]) <= on_guess else "flagged"
        elif oid in ASKED and getattr(spec, ASKED[oid][0]) is None:
            state = "unknown"
        else:
            state = "ok"
        rows.append({"id": oid, "name": name, "url": url, "status": state, "rules": fired.get(oid, [])})
    return rows
