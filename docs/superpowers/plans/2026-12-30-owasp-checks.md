# OWASP Top 10 checks Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Instant checks reported against the OWASP Top 10 for LLM Applications 2025: 8 automatic, LLM07/LLM08 unknown until the person answers.

**Architecture:** Rules keep their internal ids; a new `owasp.py` holds the 2025 table, rule→OWASP and class→OWASP maps and `owasp_coverage(spec)`. Two optional spec fields feed two new rules. The app asks the two questions in step ② and writes the answers into the YAML the review runs on.

**Tech Stack:** Python 3.12, Pydantic, Streamlit 1.67 (AppTest), Typer/Rich.

**Spec:** docs/superpowers/specs/2026-12-30-owasp-checks-design.md

## Global Constraints

- IDs and names exactly as OWASP 2025: LLM01 Prompt Injection, LLM02 Sensitive Information Disclosure, LLM03 Supply Chain, LLM04 Data and Model Poisoning, LLM05 Improper Output Handling, LLM06 Excessive Agency, LLM07 System Prompt Leakage, LLM08 Vector and Embedding Weaknesses, LLM09 Misinformation, LLM10 Unbounded Consumption. URLs: https://genai.owasp.org/llmrisk/llm01-prompt-injection/ and https://genai.owasp.org/llmrisk/llm0N2025-<slug>/ for N=02..10.
- Internal rule ids, RULE_CLASS for the 9 existing rules, and ranking are unchanged.
- No new LLM calls.

## Review Focus

- A spec YAML written before this change (no new fields) loads, and LLM07/LLM08 show "unknown", not "ok".
- Answering "No" then "Not sure" returns the row to unknown (the field is removed/null, not false).
- The answers survive into the review: the reviewed spec YAML contains them and the review's flags include the new rule when "Yes".
- YAML comments (`# assumed:` lines) survive when answers are written into the YAML.
- Golden eval specs produce exactly the same flags as before.

---

### Task 1: OWASP table, new fields, new rules, coverage

**Files:** Create `src/preflight/owasp.py`; modify `src/preflight/schemas.py`, `src/preflight/rules.py`, `src/preflight/prompts/describe.md`; test `tests/test_owasp.py`.

**Interfaces — Produces:**
- `AgentSpec.system_prompt_has_secrets: bool | None = None`, `AgentSpec.searches_shared_or_outside_documents: bool | None = None`
- rules `SYSTEM_PROMPT_SECRETS` (class jailbreak, subclass system-prompt-leak) and `SHARED_RETRIEVAL` (class memory-context-poisoning, subclass rag-poisoning), firing only on `True`; RULE_TITLE / RULE_CLASS / RULE_QUERIES / default mitigations entries.
- `owasp.OWASP_2025: dict[str, tuple[str, str]]` (id → (name, url)), `RULE_OWASP: dict[str, str]`, `CLASS_OWASP: dict[str, str]`, `ASKED: dict[str, str]` (OWASP id → spec field), `owasp_coverage(spec) -> list[dict]` rows `{"id","name","url","status": "flagged"|"ok"|"unknown","rules": [rule ids]}`, `owasp_label(owasp_id) -> str` ("LLM06 Excessive Agency").
- RULE_OWASP: TRIFECTA LLM02, IRREVERSIBLE_NO_GATE LLM06, EXEC_ON_UNTRUSTED LLM01, POISONABLE_MEMORY LLM04, UNBOUNDED_LOOP LLM10, THIRD_PARTY_TOOLS LLM03, POLICY_ANSWERS LLM09, PUBLIC_COMMITMENTS LLM01, GENERATED_CODE_UNREVIEWED LLM05, SYSTEM_PROMPT_SECRETS LLM07, SHARED_RETRIEVAL LLM08.
- CLASS_OWASP: prompt-injection/jailbreak LLM01, data-exfiltration LLM02, supply-chain-compromise LLM03, memory-context-poisoning LLM04, insecure-output LLM05, excessive-agency/unsafe-action/tool-misuse LLM06, hallucination LLM09, runaway-loop/cost-blowup LLM10.

- [ ] Tests: 10 ids in order with exact names; every rule id has an OWASP id; ShopAssist coverage has LLM07/LLM08 "unknown" and LLM06 "flagged"; `True` → flagged with the new rule, `False` → "ok"; golden specs' flags unchanged vs ids before (set equality on `evals/golden/*.yaml`, excluding the two new rule ids, which never fire there).
- [ ] RED, implement, GREEN; describe.md: leave both fields null unless the description says so explicitly.

### Task 2: App step ②, review chips, Agent Spec, CLI

**Files:** modify `app/streamlit_app.py`, `app/style.css`, `src/preflight/render.py`, `src/preflight/cli.py`, `src/preflight/review_cli.py`; tests `tests/test_app.py`, `tests/test_render.py`, `tests/test_cli*.py`.

**Interfaces — Consumes:** Task 1. **Produces:** `with_answers(yaml_text: str, answers: dict[str, bool | None]) -> str` in `src/preflight/owasp.py` (keeps leading comment lines, sets/removes fields).

- [ ] Tests: step ② shows "OWASP Top 10" table with "LLM07 System Prompt Leakage" and "unknown"; radios keyed `ask-system_prompt_has_secrets` / `ask-searches_shared_or_outside_documents` with options "Not sure", "No", "Yes"; choosing "Yes" flags LLM07 and the started review's spec has the field true; `with_answers` keeps `# assumed:` lines and "Not sure" removes the field; rule chips read "LLM06 · …"; risk cards show "OWASP LLM06"; agent_spec.md has "## OWASP Top 10 (2025)" with 10 rows; `preflight scan` prints OWASP ids and an unknown note.
- [ ] RED, implement, GREEN; full suite.

### Task 3: Docs and verification

- [ ] README: rules paragraph → OWASP coverage (8 automatic + 2 asked), credit OWASP 2025, note the 2026 edition; restart app; screenshot step ②; full suite; final reviewer.
