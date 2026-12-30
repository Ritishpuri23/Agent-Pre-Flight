# Precedents, Plain-Words Input and Better Classification: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Show precedents (real agents built like yours, what went wrong, and whether you're protected), accept a plain-words agent description, and raise held-out top-3 accuracy.

**Architecture:**
- **Precedents** is a new pure module over the agent-postmortems library. Traits are keyword-mapped, and the "your design" status comes from the rules plus `apply_fixes`. The app, the CLI and `render.py` call it; the graph does not.
- **Describe** is one new LLM backend method that returns an `AgentSpec` plus assumptions. The YAML is rendered by code.
- **Classification** changes the draft prompt, adds one rule and a tunable rule bonus. All of it is measured on a deterministic tune/held-out split.

**Tech Stack:** Python 3.12, LangGraph, Pydantic, Streamlit 1.67, Typer, pytest (offline FakeBackend).

**Spec:** docs/superpowers/specs/2026-12-29-precedents-describe-classify-design.md

## Global Constraints

- No git until the end. The key stays only in `.env`. No personal data goes to external services.
- Model `openai:gemini-3.8-flash` via the gateway. Tests stay offline (FakeBackend, no network).
- UI: no new tabs; reuse the pf-* chips and bordered cards. Model-written text goes through `md_safe` / `html.escape`.
- Headline accuracy claims use the **held-out** split only. Tuning looks only at **tune**-split failures.
- At most 3 tune-split LLM eval iterations, plus 1 final all-35 run.

## Review Focus

- Precedent library missing (no `data/raw/incidents.json`): the app, CLI and render show no precedents section and don't crash. Test in Task 4.
- A description that produces an invalid spec (for example, no tools): the retry includes the error; after the retries an error is shown and nothing is written. Test in Task 6.
- A spec whose traits match nothing (internal read-only agent): zero precedents, the section is omitted. Test in Task 4.
- Flipping a decision changes the precedent status ✗ → ✓ (live recompute uses current decisions). Test in Task 5.
- The new rule must not fire on the 3 example specs unless they really write and deploy code. Test in Task 2.

---

### Task 1: Eval split and offline re-ranking

**Files:**
- Create: `evals/split.py`, `evals/rerank.py`
- Modify: `evals/run_eval.py` (add `--split`, `--tag`), `src/preflight/codegen.py` (`RULE_BONUS` read via a function argument)
- Test: `tests/test_eval_split.py`

**Interfaces:**
- Produces:
  - `split_of(incident_id: str) -> Literal["tune", "heldout"]`: sha256 of the id; even first byte = tune.
  - `rank_risks(risks, rule_flags, bonus: int = RULE_BONUS) -> list[dict]`: extends the existing ranking function in codegen; find its name at codegen.py:46–50 and add the `bonus` parameter.
  - `evals/rerank.py`: `python -m evals.rerank results.json --bonus N` re-ranks the stored risks offline and prints hit@3 for tune / heldout / all.
  - `run_eval --split tune|heldout|all` (default all) and `--tag STR`, appended to the results filename.

- [ ] **Step 1: Write the failing tests**

```python
def test_split_is_deterministic_and_roughly_half():
    ids = [p.stem for p in GOLDEN_DIR.glob("*.yaml")]
    assert [split_of(i) for i in ids] == [split_of(i) for i in ids]
    assert 12 <= sum(split_of(i) == "tune" for i in ids) <= 23

def test_rank_bonus_zero_ignores_rule_flags():
    risks = [{"failure_class": "prompt-injection", "likelihood": "medium", "impact": "medium"},
             {"failure_class": "unsafe-action", "likelihood": "medium", "impact": "high"}]
    flags = [{"failure_class": "prompt-injection"}]
    assert rank_risks(risks, flags, bonus=0)[0]["failure_class"] == "unsafe-action"
    assert rank_risks(risks, flags, bonus=2)[0]["failure_class"] == "prompt-injection"
```

- [ ] **Step 2:** Run `pytest tests/test_eval_split.py -q`. Expected: FAIL (ImportError).
- [ ] **Step 3:** Implement `split_of`, the `bonus` parameter, `rerank.py` and the `--split`/`--tag` flags. Check first that stored results keep each risk's likelihood, impact and rule flags; if they don't, `rerank` re-reads the flags by re-running `scan` on the golden spec.
- [ ] **Step 4:** Run the tests. Expected: PASS. Then run `python -m evals.rerank evals/reports/results_full_v2.json --bonus 2`. Expected: the all-split total is 19 (it matches the stored run). Record the tune and heldout baselines, plus bonus 0 and 1, in the ledger.

### Task 2: Classification changes

**Files:**
- Modify: `src/preflight/prompts/draft.md` (add a "Choosing the failure class" section), `src/preflight/rules.py` (add `rule_generated_code_unreviewed`, its `RULE_QUERIES` entry and its `_default_mitigations` case), `src/preflight/codegen.py` (`RULE_BONUS` = the value chosen in Task 1, on tune only)
- Test: `tests/test_rules.py`, `tests/test_prompts.py` (create if absent)

**Interfaces:**
- Produces: rule id `GENERATED_CODE_UNREVIEWED`, class `insecure-output`, fires when both of these hold:
  - a tool with action `write` whose name or description mentions code / file / repo / commit / page / app;
  - a tool whose action is `execute`, or whose name contains deploy / publish / release, with no `approval_gate`.

  Default mitigation: `approval_gate` on the deploy tool, detail "Review generated code before it is deployed."

- [ ] **Step 1: Write the failing tests**

```python
def test_generated_code_rule_fires_on_lovable_like_spec():   # write_code_file + deploy, no gate
    assert "GENERATED_CODE_UNREVIEWED" in ids(scan(spec_with(write_code_file, deploy)))

def test_generated_code_rule_quiet_when_deploy_gated_and_on_examples():
    assert "GENERATED_CODE_UNREVIEWED" not in ids(scan(spec_with(write_code_file, deploy_gated)))
    for p in EXAMPLES.glob("*.yaml"):
        assert "GENERATED_CODE_UNREVIEWED" not in ids(scan(load_spec(p.read_text())))

def test_draft_prompt_states_class_boundaries():
    text = load_prompt("draft")
    for s in ("unsafe-action", "excessive-agency", "insecure-output", "prompt-injection"):
        assert s in text.split("Choosing the failure class")[1]
```

- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement. The prompt section follows the boundary wording in the spec. Update any "8 rules" / "Eight" text in code and docs to 9.
- [ ] **Step 4:** Full suite. Expected: PASS. Regenerate any golden files whose flags change, and check the diff.

### Task 3: Tune and measure (LLM runs)

- [ ] **Step 1:** `python -m evals.run_eval --ablation full --corpus v2 --include-unreviewed --force --split tune --tag tune1`. Expected: 0 errors. Compare tune hit@3 with the Task 1 baseline.
- [ ] **Step 2:** Read only the tune misses. Adjust the prompt wording, and re-run if needed (max 3 iterations total). Ledger each iteration's number.
- [ ] **Step 3:** One final run: `--split all --tag final`. Report tune and heldout before → after with `evals.rerank`. Add 4 lines to `evals/reports/summary.md`. State that the new rule came from the earlier all-set analysis, so the heldout lovable case is not clean. Update the README Results table with a held-out row.

### Task 4: Precedents module

**Files:**
- Create: `src/preflight/precedents.py`
- Test: `tests/test_precedents.py`

**Interfaces:**
- Produces:
  - `TRAITS: dict[str, str]`: key → label, for: code, data_change, money, messages, web, third_party, autonomous, public.
  - `spec_traits(spec: AgentSpec) -> set[str]`
  - `record_traits(rec: dict) -> set[str]`
  - `load_library(path: Path | None = None) -> list[dict]`: `@lru_cache` on the path. Returns `[]` if the file is missing. Excludes primary `autonomous-misuse`. Appends `postmortems_fresh.jsonl` when present.
  - `find_precedents(spec, classes: set[str], library: list[dict], k: int = 3) -> list[dict]`: each dict has `incident_id, title, vendor, date, shared: list[str] (labels), n_shared, n_spec_traits, prevention, links: list[str], classes: list[str]`.
  - `precedent_status(p: dict, original: AgentSpec, current: AgentSpec, rejected_classes: set[str]) -> tuple[Literal["exposed", "fixed", "unknown"], str]`: uses `scan` and each rule's failure_class (see the spec, section 1).

- [ ] **Step 1: Write the failing tests**, using small inline record dicts; they don't need the real file.
  - `test_traits_for_shopassist == {"money","messages","autonomous","public","data_change"?}`: assert the exact set computed by hand from shopassist.yaml.
  - `test_record_traits_maps_tools_and_autonomy` (Replit-like record → {"code","data_change","autonomous"})
  - `test_find_precedents_needs_two_shared_traits_and_ranks_class_match_first`
  - `test_no_precedents_for_internal_read_only_agent`
  - `test_status_exposed_then_fixed_after_gate` (original spec fires IRREVERSIBLE_NO_GATE → "exposed"; `apply_fixes` with the gate → "fixed")
  - `test_load_library_missing_file_returns_empty`
- [ ] **Step 2:** Run them. Expected: FAIL (ImportError).
- [ ] **Step 3:** Implement. Links = the incident permalink (same format the index uses; reuse the corpus helper if one exists) plus up to 2 `sources[].url`.
- [ ] **Step 4:** Run them. Expected: PASS. Smoke check on real data: `find_precedents(shopassist)` returns ≥1 record that a human agrees is "built like" it. Ledger the top 3.

### Task 5: Precedents in the review, CLI and Agent Spec

**Files:**
- Modify: `app/streamlit_app.py`, `src/preflight/review_cli.py`, `src/preflight/render.py`, `src/preflight/codegen.py` (review.json `precedent_ids`)
- Test: `tests/test_render.py`, `tests/test_app.py`

**Interfaces:**
- Consumes: Task 4 functions; `apply_fixes` from agent_spec.
- Produces:
  - `render_precedents(state: dict, fix: FixResult, library: list[dict]) -> list[str]`: markdown lines; `[]` when there are none.
  - The `## Precedents` section is placed after section 3, before `## Evidence`, and only when non-empty.

- [ ] **Step 1: Write the failing tests**
  - `test_agent_spec_md_has_precedents_section_with_status` (library fixture with a Replit-like record; all rejected → "Fixed in this review")
  - `test_agent_spec_md_without_library_has_no_precedents_section`
  - `test_app_review_shows_precedents_and_status_flips` (AppTest; monkeypatch `PREFLIGHT_PRECEDENTS_PATH` to a fixture JSON; the first markdown/html shows "Same weak spot"; set the relevant risk to Reject and the others to Accept → "Fixed in this review")
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement.
  - App: a "Precedents: agents built like yours" bordered section above the cards. Status uses `apply_fixes(spec, risks, current_radio_decisions, redesigns)` on every rerun.
  - CLI: print the precedents before the prompts.
  - `load_library` reads `PREFLIGHT_PRECEDENTS_PATH` if set.
- [ ] **Step 4:** Full suite. Expected: PASS. Golden agent_spec.md is unchanged (no library in that test), or regenerate it and check the diff.

### Task 6: Describe in plain words

**Files:**
- Create: `src/preflight/prompts/describe.md`, `src/preflight/describe.py`
- Modify: `src/preflight/llm.py` (`spec_from_description`), `src/preflight/cli.py` (`describe` command), `app/streamlit_app.py` ("Describe" source), `tests/conftest.py` (FakeBackend method)
- Test: `tests/test_describe.py`, `tests/test_app.py`

**Interfaces:**
- Produces:
  - `class DescribedSpec(BaseModel)`: `spec: AgentSpec; assumptions: list[str]`
  - `LLMBackend.spec_from_description(text: str, errors: list[str]) -> DescribedSpec`
  - `describe_to_yaml(backend, text: str, max_attempts: int = 3) -> str`: in `describe.py`. Validates via `load_spec`, retries with the errors, and raises `SpecError` after the last attempt. It returns YAML that starts with `# Drafted from your description. Check it before reviewing.` followed by one `# assumed: …` line per assumption.
  - CLI: `preflight describe "TEXT" -o PATH`; refuses to overwrite an existing file unless `--force`.

- [ ] **Step 1: Write the failing tests**
  - `test_describe_yaml_round_trips_and_lists_assumptions` (FakeBackend returns a ShopAssist spec plus 2 assumptions)
  - `test_describe_retries_with_error_then_raises` (FakeBackend returns an invalid spec each time → `SpecError`; the errors passed on the 2nd call are non-empty)
  - `test_cli_describe_writes_file_and_refuses_overwrite`
  - `test_app_describe_source_disabled_in_quick_check` (AppTest: Engine = Quick check, source = Describe → an info message containing "Full review"; no "Draft spec" button)
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement. The app keeps the drafted YAML in `st.session_state["described_yaml"]` and shows it in an editable text area; "Review agent" uses that text.
- [ ] **Step 4:** Full suite. Expected: PASS. Live check: draft a spec from a 2-sentence description through the gateway, confirm it loads, and look at the YAML.

### Task 7: Docs, visual check, final review

- [ ] README: add Describe to the quick start, Precedents to the flow, the 9th rule, and a held-out results row. Credit agent-postmortems for precedents.
- [ ] Visual check of the app with Playwright screenshots: the precedents section, Describe flow, the ✗→✓ flip.
- [ ] Full suite green. Fresh reviewer (opus) on the changed files with this Review Focus; fix Critical/Important findings test-first, report the minors.
