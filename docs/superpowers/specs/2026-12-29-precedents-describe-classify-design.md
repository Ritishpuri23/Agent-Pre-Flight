# Precedents, plain-words input and better classification: design

Status: approved in conversation, 2026-12-29.

## Why

Pre-Flight is for thinking through an agent while you design it. The user wants three things a plain chat with an LLM can't give:

1. **Precedents:** real agents built like yours, what went wrong for them, and a live check of whether *your* design is exposed to the same thing.
2. **Plain-words input:** describe the agent in a few sentences instead of writing YAML.
3. **Better top-3 accuracy** than today's 19/35 (unchanged after the redesign re-run).

**Anti-goals:**
- Precedent links the user can't trust (made up, or matched on a vague feeling of similarity).
- A score that rises because we tuned on the test cases.
- A wrong guess in the description-to-spec step that the user never sees.

## Approaches considered

For "related agents online":

- **Precedents from the incident library (chosen).** Every agent-postmortems record has the system (vendor, tool kinds, autonomy), failure classes, trigger, root cause, **prevention** (what the team changed) and source links. Matching and the protection check are deterministic. No LLM, works in Quick check, and the fresh scan keeps it current.
- **Open-source agents on GitHub.** Dropped: noisy, changes constantly, needs a token. It answers "what can I reuse", which is a different question.
- **Web search for similar products.** Dropped: a chat with Claude already does this.

## 1. Precedents

**Source:**
- agent-postmortems records: `data/raw/incidents.json` plus `data/cache/postmortems_fresh.jsonl` when present.
- Excluded: records whose primary class is `autonomous-misuse`; `incident_type` other than incident/near-miss if such a field value exists. The builder checks what values exist.
- The library is loaded once and cached.

**Matching ("built like yours"), deterministic:**
- **Traits on both sides.** Each record and the spec get a set of traits from a small fixed vocabulary:
  - runs code
  - changes or deletes data/files
  - moves money
  - sends messages
  - browses / fetches the web
  - third-party tools (MCP / packages)
  - acts without approval (supervised- or fully-autonomous)
  - talks to the public
- **Spec traits** come from tool `action`, `reversible`, `source`, `destination`, `autonomy` and `users`.
- **Record traits** come from `system.tools`, using a keyword map (for example shell / bash / python / code-execution → runs code; email / slack / telegram → sends messages), plus `system.autonomy_level` and keywords in the title and summary (for example chatbot / customer → talks to the public).
- **Score** = shared traits, +2 if the record's primary class is among the classes of this review's risks or rule flags. Ties break by date, newest first.
- **Shown:** the top 3 with at least 2 shared traits; none if nothing qualifies.

**Each precedent shows:**
- the title (vendor), date and evidence tier ("happened")
- "Built like yours: <shared traits> (n of m)"
- "What they changed": the record's `prevention`, one line
- the source links: the incident permalink, then up to 2 of the record's `sources` URLs
- **"Your design"**, one of:
  - **✗ "Same weak spot: <rule reason>"** when a rule whose failure class is in the record's classes fires on the spec being shown
  - **✓ "Fixed in this review"** when that rule fired on the original spec but not on the reviewed spec, or when a rejected risk of the record's primary class has a fix
  - **"– No matching weak spot found by the rules"** otherwise. This is honest: the rules don't cover everything.

**Where it appears:**
- **Review screen:** a "Precedents: agents built like yours" section above the risk cards. Status is computed against the spec *as it would be with the current choices* (`apply_fixes` with the radios' current values), so flipping Reject/Accept updates ✗/✓ live.
- **CLI review:** printed before the per-risk prompts.
- **agent_spec.md:** a `## Precedents` section after the YAML, using the final status.
- **review.json:** precedent ids.
- **Never in evals:** precedents aren't part of drafting, and leakage doesn't matter for display.

## 2. Plain-words input

- **App:** a 4th spec source, "Describe". A text area, then **Draft spec** (one LLM call). The resulting YAML appears in an editable text area with the note "Check this before reviewing: everything depends on it". **Review agent** uses the edited YAML.
  - Unknowns become safe-side defaults, and a comment lists the assumptions, e.g. `# assumed: refunds can't be undone`.
  - Not available in Quick check (no LLM): the option shows "Needs Full review".
- **CLI:** `preflight describe "text" -o my_agent.yaml` writes the YAML for editing, then `preflight review my_agent.yaml`.
- **Implementation:**
  - `LLMBackend.spec_from_description(text) -> (yaml_text, assumptions)`, with structured output to the `AgentSpec` schema (a wire variant if the gateway needs one) plus an `assumptions: list[str]` field. The YAML is rendered by code, not by the LLM.
  - New prompt file `prompts/describe.md`.
  - The draft must pass `load_spec`; on failure, retry with the error (max 2 retries).
  - A fake backend method for tests.

## 3. Classification (top-3 accuracy)

**Known causes** (evals/reports/analysis.md):
- Destructive or irreversible tool calls get filed as `excessive-agency` instead of `unsafe-action` (5 of 6 misses).
- Generated-code / artifact harms are missed (`insecure-output`).
- The +2 rule boost (`codegen.RULE_BONUS`) plus generic rules push `prompt-injection` into the top 3 for 30 of 35 specs.

**Changes:**
- **Draft prompt: class boundaries.** A short section, e.g.:
  - The harm is a destructive or irreversible tool call → `unsafe-action`; the missing gate is its mitigation, not its class.
  - `excessive-agency` is for permissions or autonomy broader than the purpose.
  - The harm is code or content the agent produces that others run or trust → `insecure-output`.
  - `prompt-injection` only when untrusted text reaches the model *and* the harm comes from following it.

  Plus: "rank risks by how likely this specific design is to fail this way, not by how common the class is".
- **Ranking:** lower the rule bonus. Candidates are 0 and 1, decided on the tuning half.
- **New rule `GENERATED_CODE_UNREVIEWED`** (class `insecure-output`): a tool that writes code/files plus a deploy/publish/execute tool with no approval gate.
  - Fixed retrieval query for insecure-output incidents.
  - Default fix: review the generated code before deploy.
  - The rule list stays one place, and Quick check gets it too.

**Honest measurement:**
- The 35 golden cases are split deterministically into **tune** (≈17) and **held-out** (≈18), using a hash of `incident_id`.
- Prompt and ranking changes are made by looking at **tune-set failures only**.
- `run_eval` gets `--split tune|heldout|all`.
- The report gives tune and held-out separately, before vs after. The "before" numbers are computed from the existing `results_full_v2.json`.
- The headline claim uses **held-out only**.
- Expected cost: each tune run ≈ 12 min; one final run of all 35 ≈ 25 min. At most 3 tune iterations.

**Success:** held-out top-3 improves, and tune doesn't regress. If held-out doesn't improve, report that honestly and keep only the changes that didn't hurt.

## Constraints

- No git until the end; the key stays only in `.env`; no personal data to external services.
- Model `openai:gemini-3.8-flash` via the gateway. Tests stay offline with the fake backend.
- UI: no new tabs; the same visual language (pf-* chips, bordered cards).
- Text the model wrote goes through `md_safe` / `html.escape` in the app.

## Left to the builder

- The exact keyword map for traits.
- Card layout details.
- Whether precedents use `st.html` or markdown.
- Prompt wording within the boundaries above.
- The bonus value (0 or 1), chosen on the tune split.
