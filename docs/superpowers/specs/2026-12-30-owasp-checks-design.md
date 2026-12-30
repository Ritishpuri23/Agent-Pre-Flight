# OWASP Top 10 checks — design (short)

Approved in conversation, 2026-12-30.

## Intent
The instant rule checks should rest on a recognised standard instead of a hand-picked list, so the tool (and
its author, in interviews) can say "the design is checked against the OWASP Top 10 for LLM Applications".

## Decisions (the user's)
- Standard: **OWASP Top 10 for LLM Applications 2025** (LLM01–LLM10). The 2026 edition exists but its guide
  is not yet published; IDs live in one table so switching later is small. README mentions 2026.
- 8 OWASP items are checked automatically by the existing rules, regrouped under OWASP IDs.
- LLM07 (System Prompt Leakage) and LLM08 (Vector and Embedding Weaknesses) need facts the spec does not
  hold. They start as **unknown** and show as warnings; the person answers Yes/No and the checks re-run.

## Decisions (my calls)
- Answers are given in step ② Confirm; changing one re-runs only the instant checks (no LLM call). The
  answers are written into the spec YAML the review runs on.
- Two optional spec fields, default `null` = unknown:
  `system_prompt_has_secrets` (secrets, credentials or internal rules in the system prompt) and
  `searches_shared_or_outside_documents` (retrieval over documents shared across users or written by outsiders).
  The describe prompt leaves them null unless the description says so explicitly.
- Two new rules fire only on `true`: SYSTEM_PROMPT_SECRETS (LLM07, class jailbreak / system-prompt-leak) and
  SHARED_RETRIEVAL (LLM08, class memory-context-poisoning / rag-poisoning), with default mitigations from the
  OWASP item pages (keep secrets and authorisation out of the prompt; permission-aware, partitioned stores
  with validated sources).
- Internal rule ids stay unchanged (stored eval results and rerank depend on them); OWASP IDs are a display
  mapping `RULE_OWASP`. Each risk card also shows an OWASP ID mapped from its failure class, where one fits.
- `owasp_coverage(spec)` returns 10 rows (id, name, url, status flagged / ok / unknown, rule ids). Shown as a
  table in step ②, as a section in agent_spec.md, and in `preflight scan`.

## Non-goals
No new LLM calls; no change to ranking or evals. Golden specs leave the new fields null, so eval flags are
unchanged (verified offline).

## Approaches considered
Tag-only (IDs on the 9 checks, two OWASP items silently missing); 8 checks + 2 manual reminders; 10 real
checks with two asked questions. The user chose the last, with the "unknown → warning → answer → re-check" flow.
