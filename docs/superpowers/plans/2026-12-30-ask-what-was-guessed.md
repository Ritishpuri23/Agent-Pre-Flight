# Ask about every guessed fact — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every check-relevant fact the description did not state is asked as a question; flags resting on guesses show "flagged (guessed)".

**Architecture:** `facts.py` holds the fact catalogue (path → question, options → values, benign value), parses `# guessed:` header lines, applies answers to the YAML and decides which flags are guessed. The describe step asks the LLM for guessed paths. The app renders one question per unanswered guessed fact plus the two OWASP questions, all through one answer path.

**Tech Stack:** Python 3.12, Pydantic, PyYAML, Streamlit 1.67.

**Spec:** docs/superpowers/specs/2026-12-30-ask-what-was-guessed-design.md (and the OWASP design it builds on).

## Global Constraints

- Question wording and option→value mapping come only from the catalogue, never from the LLM.
- Every option list starts with "Not sure" (keeps the guess / leaves the field unanswered).
- No change to review, ranking, precedents or evals for specs without `# guessed:` lines.

## Review Focus

- Hand-edited YAML wins: changing the YAML text resets the answers to what the YAML says (OWASP review finding 1).
- Applying answers keeps every header comment, including after blank lines, and returns the text unchanged when nothing changes (finding 2).
- A guessed path naming a tool or data source that no longer exists (after editing the YAML) is ignored, not a crash.
- A flag that fires with or without the guessed facts stays plain "flagged".
- Answering "Yes, limit" with a number sets that number; switching back to "Not sure" restores the guess.

---

### Task 1: Fact catalogue and answer application (`src/preflight/facts.py`, tests `tests/test_facts.py`)

**Produces:**
- `FACTS` catalogue; `questions_for(spec, guessed: list[str]) -> list[dict]` rows `{"path","question","options": [labels], "current": label}` for valid guessed paths only.
- `guessed_paths(yaml_text) -> list[str]` (from `# guessed:` lines), `apply_answers(yaml_text, answers: dict[path, label]) -> str` (keeps the header comment block including blank lines; unchanged text when no value changes; answered paths dropped from `# guessed:`; raises SpecError on non-mapping YAML). OWASP questions become catalogue facts `system_prompt_has_secrets` / `searches_shared_or_outside_documents` with "Not sure" → field removed.
- `guessed_rule_ids(spec, guessed) -> set[str]`: rules that fire on spec but not when every guessed path is set to its benign value.
- `owasp_coverage(spec, guessed=())` adds status `"guessed"` for items whose every firing rule is guessed. `owasp.with_answers` removed in favour of `apply_answers`.

- [ ] Tests (RED → GREEN): questions for ShopAssist with guessed `tools.issue_refund.reversible`, `limits.max_tool_calls_per_run`, `tools.ghost.reversible` (dropped); answering "Yes" to reversible removes IRREVERSIBLE_NO_GATE for that tool and drops the `# guessed:` line; limit answer "25" sets 25; header comments after a blank line survive; unchanged text when answers match; non-mapping YAML → SpecError; IRREVERSIBLE_NO_GATE guessed when reversible is guessed, not guessed when also unguessed; LLM06 row status "guessed".

### Task 2: Describe step reports guesses (`llm.py`, `describe.py`, `prompts/describe.md`, `tests/conftest.py`, `tests/test_describe.py`)

- `DescribedSpec.guessed: list[str]`; `describe_to_yaml` writes `# guessed: <path>` for catalogue-valid paths. Prompt lists the path forms. Fake backend returns two guessed paths.
- `llm.py` spec_yaml for prompts uses `render.spec_dict` (OWASP review finding 6).
- [ ] Tests: YAML has `# guessed:` lines; invalid paths dropped.

### Task 3: App step ② and CLI (`app/streamlit_app.py`, `app/style.css`, `src/preflight/cli.py`, tests)

- "Questions to confirm (n of m answered)" box: one radio per question, key `fact-<path>` (limit: radio + number input `fact-<path>-n`); OWASP table status "flagged (guessed)"; answers reset when the YAML text changes (finding 1); "Assumptions to check" becomes "Other guesses" (free text not covered by a question).
- Risk-card OWASP chip maps subclass first: system-prompt-leak → LLM07, rag-poisoning → LLM08 (finding 4).
- `preflight scan` marks guessed flags.
- [ ] Tests: questions shown with counts; answering flips a row; YAML edit wins over a stale answer; scan prints "guessed".

### Task 4: Docs, screenshots, review
- README paragraph; restart app; screenshot; full suite; reviewer.
