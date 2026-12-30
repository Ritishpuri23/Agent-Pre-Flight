# Design Companion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn Pre-Flight into a design companion: risks come with fixes and auto-validated citations, the builder only Accepts or Rejects, and the result is one "Agent Spec" view (build brief + system prompt + reviewed YAML).

**Architecture:** Same LangGraph workflow, reshaped: defenses are retrieved before drafting so one LLM call writes risk + fix; redesign patches attach to risks; one interrupt takes accept/reject; deterministic renderers build the three output parts from the reviewed spec. Streamlit app restyled around risk cards and the single output view.

**Tech Stack:** Python 3.12, LangGraph, LangChain, Pydantic v2, Streamlit, pytest.

**Spec:** `docs/superpowers/specs/2026-12-29-design-companion-design.md`

## Global Constraints

- **No git:** no `git init`, commits or `.gitignore` until the user asks (user rule). Each task ends with the full suite green instead of a commit: `.venv/bin/pytest -q`.
- Decisions are exactly `"accept" | "reject"`; no note, owner or rework anywhere (schema, CLI, app).
- Default decision for every risk is `reject`; eval mode auto-decides `reject` for all.
- Citations (`evidence_ids`, `fix_evidence_ids`) must be ⊆ retrieved ids; uncited fixes are shown as "LLM reasoning"; rule-default fixes (rules-only engine) as "rule default".
- Fresh items included by default in interactive reviews (`include_fresh` defaults to `mode != "eval"`), capped at 4, tier label `"new"`; always excluded in eval.
- LLM text never becomes executable code: `guardrails.py` stays template-generated from validated mitigations.
- The three output parts must agree: every applied fix appears in the brief, the YAML, and (if it has a prompt rule) the system prompt.
- Streamlit Deploy button hidden via `.streamlit/config.toml` `[client] toolbarMode = "minimal"`.
- MIT AI Risk Repository domains are credited (CC BY 4.0) in the README.

## Review Focus

- A rejected risk whose only fix is process-only (`other`, `monitoring`, `narrow_scope`, `input_isolation`) must still appear in the brief as a safeguard, even though the YAML doesn't change. → test in Task 4.
- Two rejected risks whose design changes conflict: the second is skipped with a one-line reason, and the YAML/brief contain only the first. → test in Task 3.
- A design change covering one rejected and one accepted risk is still applied. → test in Task 3.
- Submitting with every risk accepted produces a valid output (YAML unchanged, brief lists all as accepted risks, no empty sections that crash). → test in Task 4.
- A spec with no rule flags and an LLM draft with zero defenses retrieved (v1 corpus): no DEFENSES block, fixes labelled "LLM reasoning", nothing crashes. → test in Task 2.

---

### Task 1: Schemas, decision model, MIT domains

**Files:**
- Modify: `src/preflight/schemas.py` (Risk, RiskDecision, ReviewResponse)
- Modify: `src/preflight/taxonomy.py`
- Modify: `src/preflight/llm.py` (`_RiskRegisterWire` mirrors new Risk fields without list min/max)
- Test: `tests/test_schemas_v3.py` (create)

**Interfaces:**
- Produces:
  - `Risk.prompt_rule: str | None = None` (one plain sentence for the agent's system prompt)
  - `Risk.fix_evidence_ids: list[str] = Field(default_factory=list, max_length=2)`
  - `RiskDecision(risk_id: str, decision: Literal["accept", "reject"])` — no other fields, no validator
  - `ReviewResponse(decisions: list[RiskDecision])` — `request_rework`, `feedback`, `chosen_redesigns` removed
  - `taxonomy.MIT_DOMAIN: dict[str, str]` covering all 19 `FailureClass` values, e.g. `"prompt-injection": "2.2 AI system security vulnerabilities and attacks"`, `"hallucination": "3.1 False or misleading information"`, `"unsafe-action": "7.3 Lack of capability or robustness"`, `"other": "7 AI system safety, failures, & limitations"`; `taxonomy.mit_domain(cls: str) -> str`

- [ ] **Step 1: Write failing tests**
```python
def test_decision_is_accept_or_reject_only():
    RiskDecision(risk_id="R1", decision="accept"); RiskDecision(risk_id="R1", decision="reject")
    with pytest.raises(ValidationError): RiskDecision(risk_id="R1", decision="mitigate")
    assert set(RiskDecision.model_fields) == {"risk_id", "decision"}
    assert set(ReviewResponse.model_fields) == {"decisions"}

def test_risk_has_fix_fields():
    r = Risk(..., prompt_rule="Never promise refunds.", fix_evidence_ids=["pattern:x"])
    assert r.prompt_rule and r.fix_evidence_ids == ["pattern:x"]

def test_every_failure_class_has_an_mit_domain():
    assert set(MIT_DOMAIN) == set(get_args(FailureClass)); assert all(v[0].isdigit() for v in MIT_DOMAIN.values())
```
- [ ] **Step 2:** `.venv/bin/pytest tests/test_schemas_v3.py -q` → FAIL.
- [ ] **Step 3:** Implement the interfaces above. Remove `mitigate`/`dismiss`, note, owner and the `_require_reasons` validator.
- [ ] **Step 4:** Test passes. Other suites will break until later tasks; that's expected within this task only — do not fix them here.

---

### Task 2: Graph reshape (defenses first, fixes in draft, accept/reject)

**Files:**
- Modify: `src/preflight/graph.py`
- Modify: `src/preflight/llm.py` (`draft_user_message(spec, flags, profiles, evidence, defenses)`, `LLMBackend.draft_risks(..., defenses, errors)` — drop `feedback`)
- Modify: `src/preflight/prompts/draft.md`
- Modify: `tests/conftest.py` (`FakeBackend.draft_risks` signature; fake risks carry `prompt_rule` and a `fix_evidence_ids` from passed defenses when any)
- Test: `tests/test_graph.py`, `tests/test_redesign_graph.py` (update)

**Interfaces:**
- Consumes: Task 1 schemas.
- Produces:
  - new node `retrieve_defenses` (runs after `retrieve_evidence` when the corpus has defenses; full ablation only) → `state["defenses"]`: `defenses_of({"pattern"}, 3) + defenses_of({"defense"}, 3)` searched with the profiles' and rule flags' queries (reuse `pass_for` shape), cap 6 total.
  - `validate_draft_against(draft, spec, evidence_ids, rule_flags, defense_ids: set[str] = frozenset())`: `fix_evidence_ids` must be ⊆ `evidence_ids | defense_ids` (error text: `"{rid}: fix evidence id '{eid}' is not in DEFENSES or EVIDENCE"`); `repair_draft` strips invalid ones.
  - `propose_redesigns` reuses `state["defenses"]` (no second retrieval); runs when `can_redesign and ablation == "full" and mode != "eval"`.
  - `human_review` payload: `{"risks": [...ranked, each with "evidence", "fix_evidence", "mit_domain", "fix_source": "cited"|"LLM reasoning"|"rule default", "design_changes": [redesign dicts whose risk_ids include this risk]], "rule_flags", "unverified", "error"}`; validates one decision per risk id (missing/unknown/duplicate → `review_error`, as today).
  - `auto_accept` → every risk `{"risk_id", "decision": "reject"}`.
  - `include_fresh` read as `state.get("include_fresh", state.get("mode") != "eval")`.
  - Removed: `rework_rounds`, `reviewer_feedback`, `chosen_redesigns`, `MAX_REWORK_ROUNDS`, `after_review`'s rework branch.
- Prompt `draft.md` additions (exact rules): "DEFENSES are safer-design patterns and defense papers. For each risk also write `prompt_rule`: one sentence the agent's system prompt should contain to reduce this risk (omit if the risk is purely about tools or infrastructure). Set `fix_evidence_ids` to 0-2 ids from DEFENSES or EVIDENCE that support your mitigations; leave it empty if none does." DEFENSES block is omitted entirely when there are none.

- [ ] **Step 1: Update/write tests**
  - `test_defenses_retrieved_before_draft_and_cited_fix_kept`: v2-style retriever with patterns; FakeBackend cites a pattern in `fix_evidence_ids`; after the run the risk keeps it and payload `fix_source == "cited"`.
  - `test_uncited_fix_is_llm_reasoning`: no defenses in index → no DEFENSES block in the message the fake receives; payload `fix_source == "LLM reasoning"`.
  - `test_bad_fix_citation_is_retried_then_stripped`.
  - `test_review_takes_accept_reject_only`: resume with `{"decisions": [{"risk_id": "R1", "decision": "maybe"}]}` stays paused; with valid decisions → finishes.
  - `test_eval_mode_rejects_all_and_excludes_fresh`.
  - `test_interactive_includes_fresh_by_default` (adapt the existing include_fresh test).
  - `test_design_changes_attached_to_risks` (adapt `test_redesign_graph.py`).
- [ ] **Step 2:** Run them → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `.venv/bin/pytest tests/test_graph.py tests/test_redesign_graph.py -q` → PASS.

---

### Task 3: Applying fixes to the spec

**Files:**
- Create: `src/preflight/agent_spec.py`
- Modify: `src/preflight/redesign.py` (delete `apply_chosen`; keep `apply_patch`, `flag_diff`, validation)
- Test: `tests/test_agent_spec.py` (create)

**Interfaces:**
- Consumes: `redesign.apply_patch`, `redesign.flag_diff`, `redesign.PatchError`, `rules.scan`.
- Produces:
  - `@dataclass FixResult: spec: AgentSpec; applied_changes: list[str]` (design-change ids applied) `; skipped: list[str]` (one line each, e.g. `"D2 skipped: conflicts with D1 (unknown tool 'send_email')"`) `; flags_before: list[str]; flags_after: list[str]; rejected: list[dict]; accepted: list[dict]` (risk dicts)
  - `apply_fixes(spec: AgentSpec, risks: list[dict], decisions: list[dict], redesigns: list[dict]) -> FixResult`
  - Mapping of a rejected risk's mitigations into the spec (only these; the rest are brief-only):
    - `approval_gate` with tool → add `"approval_gate"` to that tool's `existing_controls`
    - `sandbox` with tool → add `"sandbox"`; `pii_redaction` with tool → add `"pii_redaction"`
    - `call_limit` → `limits.max_tool_calls_per_run = min(existing or ∞, limit)`; `model_call_limit` → `max_model_calls_per_run` likewise
    - `remove_tool` is **not** applied from mitigations (only via a design change)
  - Design changes: applied if any of their `risk_ids` is rejected, in their existing rank order, before mitigations; a `PatchError` or a change that adds a flag (vs. the spec at that point) → skipped with reason.

- [ ] **Step 1: Write failing tests**
  - `test_reject_applies_gate_and_limit`: ShopAssist, reject a risk with `approval_gate(issue_refund)` + `call_limit(10)` → `"approval_gate" in tool.existing_controls`, `limits.max_tool_calls_per_run == 10`, `"IRREVERSIBLE_NO_GATE" not in flags_after`.
  - `test_accept_changes_nothing`: all accepted → `result.spec == spec`, `applied_changes == []`.
  - `test_design_change_applied_if_any_linked_risk_rejected`: D1 covers R1 (accepted) and R2 (rejected) → applied, `"TRIFECTA" not in flags_after`.
  - `test_conflicting_design_change_skipped_with_reason`: D1 removes `send_email`, D2 sets a field on it → `applied_changes == ["D1"]`, `skipped[0].startswith("D2 skipped:")`.
  - `test_limit_never_raised`: existing limit 5, mitigation limit 10 → stays 5.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** `.venv/bin/pytest tests/test_agent_spec.py -q` → PASS.

---

### Task 4: One output — the Agent Spec document

**Files:**
- Modify: `src/preflight/codegen.py` — delete `render_register_md`, `render_checklist_md`, `render_before_after_md`, `render_redesigns_md`, `design_outcome`, `drop_removed_tool_mitigations`; keep plan building + `render_guardrails_py`; rewrite `write_outputs`, `write_review_json`.
- Create: `src/preflight/render.py`
- Replace: `tests/fixtures/golden/` (register.md, checklist.md → agent_spec.md, system_prompt.md; guardrails.py regenerated)
- Test: `tests/test_codegen.py` (update), `tests/test_render.py` (create)

**Interfaces:**
- Consumes: `agent_spec.apply_fixes`, `FixResult`; `codegen.build_plan`, `render_guardrails_py`.
- Produces:
  - `render_build_brief(state: dict, fix: FixResult) -> str` — sections in order: `## Purpose`, `## Tools` (name, action, reversible, controls, destination — from `fix.spec`), `## Safeguards to implement` (one bullet per rejected risk's mitigation: what, why = risk title, cites = titles of `fix_evidence_ids`/`evidence_ids` or "LLM reasoning"/"rule default"), `## Design changes` (applied, plus skipped lines), `## Accepted risks` (title + one-line rationale; "None" if empty).
  - `render_system_prompt(state: dict, fix: FixResult) -> str` — opening line from `spec.purpose`, then `Rules:` bullets = deduped `prompt_rule` of rejected risks; if none, just the opening line.
  - `render_agent_spec_md(state, fix, review_id) -> str` — header line `"{name} · Agent Spec"`, summary line `"{n} risks · {r} fixed · {a} accepted · removed: {flags or 'none'}"`, then the three parts under `## 1. Build brief`, `## 2. System prompt` (fenced), `## 3. Agent spec (YAML)` (fenced), then `## Evidence` (every cited item with tier label and link).
  - `write_outputs(state, out_dir, meta) -> dict[str, str]` keys: `agent_spec_md`, `system_prompt_md`, `spec_reviewed_yaml`, `guardrails_py`, `review_json`. Guardrails built from rejected risks' mitigations against `fix.spec` tools.
  - `review.json` keeps `usage`, `meta`, `risks`, `decisions`, `flags_before`, `flags_after`, `applied_changes`, `skipped` (evals read `usage` and draft risks only).

- [ ] **Step 1: Write failing tests**
  - `test_brief_lists_process_only_fix`: rejected risk with only an `other` mitigation → its detail appears under Safeguards; YAML unchanged.
  - `test_all_accepted_output_is_valid`: every section present, Accepted risks lists all, summary says `0 fixed`.
  - `test_parts_agree`: a rejected TRIFECTA fix (destination=fixed + prompt rule) → `destination: fixed` in YAML, the design change in the brief, the rule in the system prompt.
  - `test_write_outputs_files`: exactly the five keys; files exist; `spec.reviewed.yaml` loads with `load_spec`.
  - Golden test: regenerate with `PREFLIGHT_UPDATE_GOLDEN=1`, inspect the diff once, then lock.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** `.venv/bin/pytest tests/test_render.py tests/test_codegen.py -q` → PASS.

---

### Task 5: CLI and fresh scan without approval

**Files:**
- Modify: `src/preflight/review_cli.py` — delete note/owner/gate-edit/redesign-pick prompts; `prompt_decision(risk) -> RiskDecision` asks `[R]eject (fix) / [a]ccept` (Enter = reject); renders fix + source + design changes; `finish` prints the path to `agent_spec.md` and the summary line.
- Modify: `src/preflight/cli.py` — delete `promote`; `review --no-fresh` replaces `--include-fresh`.
- Modify: `src/preflight/fresh.py` — delete `promote`, `_update_index`, `REJECT_REASON`; keep `list_fresh` (used by the app's info line).
- Modify: `src/preflight/corpus.py` — `TIER_LABEL["new"] = "new"`, `TIER_NOUN["new"] = ("new item", "new items")`.
- Modify: `src/preflight/llm.py` — `FRESH_GUIDE = "NEW (recent items from the named sources; less established). Prefer the evidence above; cite one only when it shows the same mechanism."`
- Test: `tests/test_fresh.py` (drop promote tests), `tests/test_cli_review.py` (create)

- [ ] **Step 1: Tests**
  - `test_prompt_decision_default_is_reject` (monkeypatch `Prompt.ask` → `""`) and `"a"` → accept.
  - `test_promote_command_removed`: `CliRunner` `promote` → exit code 2.
  - `test_fresh_scan_has_no_approval_step`: after a mocked scan, items are in the index with tier label `"new"`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Tests PASS.

---

### Task 6: Professional Streamlit UI

**Files:**
- Create: `.streamlit/config.toml`, `app/style.css`
- Rewrite: `app/streamlit_app.py`
- Test: `tests/test_app.py` (rewrite)

**Interfaces:**
- Consumes: graph payload from Task 2; `write_outputs` paths from Task 4; `fresh.run_default_scan`, `fresh.funnel_lines`.
- Layout:
  - `config.toml`: `[client] toolbarMode = "minimal"`, `showSidebarNavigation = false`; `[theme]` base light, primary `#2F5BEA`, font "sans serif"; `[server] headless = true`.
  - Sidebar: title, spec source (Example / Upload / Paste), engine (`Full` / `Quick check (no LLM)`), toggle "Use newest items" (default on), primary **Review agent** button; "Recent reviews" list; footer caption with corpus and model; small "Refresh evidence" button (fresh scan, spinner, funnel summary).
  - Main, before review: spec name + purpose, rule-flag chips.
  - Running: one `st.status` with the step list.
  - Review: summary bar (risk count by severity); one bordered card per risk: title + severity chip + MIT domain chip, one-line rationale, evidence chips (tier · title, linked), "Proposed fix" bullets with source tag, design-change line(s), and a horizontal radio `Reject (fix it) | Accept risk` (key `dec-{round}-{risk_id}`, default Reject). One **Build agent spec** button.
  - Output: single view rendering `agent_spec.md` parts — summary metrics row; three `st.code` blocks (brief as markdown in an expander-free container with a copy-enabled `st.code(..., language="markdown")`, system prompt, YAML) each with `st.download_button`; collapsed expanders "Evidence" and "Guardrail code (guardrails.py)".
  - No tabs anywhere; no promote page.

- [ ] **Step 1: Tests (AppTest, rules-only engine, no network)**
  - `test_preview_shows_rule_flags`; `test_review_defaults_to_reject_and_builds_spec`: click Review → cards → Build → page contains "Agent Spec", three download buttons, no `st.tabs`.
  - `test_accept_one_risk_shows_in_accepted`.
  - `test_resume_after_restart` (adapt existing).
  - `test_config_hides_toolbar`: parse `.streamlit/config.toml`, `toolbarMode == "minimal"`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** PASS. **Step 5:** Launch the app and check it visually in a browser (screenshot): no Deploy button, cards readable, output view complete.

---

### Task 7: Cleanup, README, backtest check

**Files:**
- Delete: `PLAN.md`, `docs/corpus.md`, `docs/demo.md`, `docs/evaluation.md`, `docs/fresh-scan.md`, `docs/redesigns.md`, `runs/*` (except `runs/checkpoints.db` may be deleted too), obsolete tests (`test_redesign.py` parts for `apply_chosen`, promote tests).
- Rewrite: `README.md` (short: what it is, quick start, the flow in 4 steps, the Agent Spec output, how citations are validated, evaluation summary + link to `evals/reports/summary.md`, limitations, credits incl. MIT AI Risk Repository CC BY 4.0).
- Keep: `evals/` (update `run_eval.py` only if signatures changed), `data/`, `examples/`, `corpus/`.

- [ ] **Step 1:** Grep for dead references: `rg "register_md|checklist_md|chosen_redesigns|request_rework|promote\(|render_register|MAX_REWORK" src app tests evals` → no hits.
- [ ] **Step 2:** `.venv/bin/pytest -q` → all PASS.
- [ ] **Step 3:** Re-run `python -m evals.run_eval --ablation full --corpus v2 --force` (≈25 min); compare top-3, retrieval hit, valid-citation share and tokens with `evals/reports/results_full_v2.json`; add a 3-line note to `evals/reports/summary.md`. Report, don't gate.
