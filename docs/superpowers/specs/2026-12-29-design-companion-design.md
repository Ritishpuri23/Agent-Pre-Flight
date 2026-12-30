# Pre-Flight as a design companion — design

Date: 2026-12-29 · Status: ready for approval

## Intent

Pre-Flight becomes a **thinking partner while someone builds an AI agent**, not a compliance sign-off. The builder describes the agent, Pre-Flight shows the risks similar agents actually ran into (with evidence it picks by itself), the builder makes a quick yes/no call on each, and Pre-Flight hands back **one improved agent spec** they can paste into a coding assistant, use as a system prompt, or re-run through Pre-Flight.

The person using it is busy: every step that asks for their time must earn it.

## Goals

- Citations are picked correctly **without human checking**: validated automatically against what was retrieved, from named sources only.
- Per risk, exactly **two choices: Accept or Reject**. No mandatory note or owner.
  - **Accept** = "I'll live with this risk"; it is recorded as accepted in the output.
  - **Reject** = "don't let this happen"; its proposed fix is applied.
- Each risk shows its **proposed fix up front** (so the decision is informed and there is no second wait). A fix cites evidence (a defense pattern, paper or incident) when one supports it, or is marked as LLM reasoning when none does.
- **One output view: "Agent Spec"**, with three copy-ready parts (below).
- A clean, professional UI; Streamlit's Deploy button and toolbar hidden.
- Risks carry the **MIT AI Risk Repository domain** (e.g. "7.3 Lack of capability or robustness") next to Pre-Flight's own class, so they line up with a recognised taxonomy.

## Non-goals

- No human approval of evidence or fresh-scan items (the promote/approve step is removed).
- No rework loop, notes, owners, or multi-round review.
- No ingesting the MIT AI Incident Tracker data: it has no bulk download, covers all AI (not agents), and is LLM-classified. Only its domain taxonomy is used, as a static mapping (CC BY 4.0, credited).
- No new web framework; no auth / multi-user.

## Anti-goals (would be a failure even if it works)

- The builder has to read a wall of text to decide. Each risk card must be decidable in seconds.
- The output contradicts itself (e.g. the YAML says email is fixed-destination but the brief or system prompt doesn't).
- LLM-written text becomes executable code.
- A fix silently cites a source that wasn't retrieved.

## The flow

1. **Input:** an agent spec (YAML), from an example, an upload, or pasted text.
2. **Analysis (automatic):** rules (no LLM) → tool profiles (LLM) → hybrid retrieval of incidents + research (+ fresh items, now used directly, marked "new") → draft risks, each with:
   - evidence (validated: cited ids ⊆ retrieved; retried, then repaired as today);
   - a **proposed fix** = guardrail mitigations (existing types) + optional **design change** (existing redesign spec patch, attached to the risk it addresses, only if it applies cleanly and adds no flags) + one **system-prompt rule** (plain sentence) where behaviour matters;
   - the fix's citations, or the label "LLM reasoning" if none.
3. **Decide:** one interrupt. Each risk: Accept / Reject. Default selection for every risk is **Reject** (i.e. fix it), so "submit" with no clicks = fix everything. One submit button.
4. **Output (deterministic, templates over validated data):** the Agent Spec view.

**How fixes are generated (builder's call).** Defense retrieval (patterns + defense papers, capped at 6, compact blocks) moves **before** drafting, so one `draft_risks` call writes each risk *and* its fix: guardrail mitigations, a system-prompt rule, and the fix's citations (cited ids must be in the retrieved defenses or evidence; otherwise the fix is labelled "LLM reasoning"). Design changes (spec patches) still come from `propose_redesigns` for the top 4 risks, attached to the risk(s) they address. Expected cost: about +1K input tokens per review, offset later by the planned token cuts.

**Applying fixes (builder's call).** A design change is applied if **any** risk it addresses is rejected. Patches apply in rank order (most flags removed first). One that conflicts with an earlier patch (`PatchError`) or would add a rule flag is **skipped**, and the output says so in one line ("Design change D2 skipped: conflicts with D1"). Guardrail mitigations and prompt rules never conflict; they are merged and deduplicated.

Graph changes: drop `rework` routing and `chosen_redesigns`; `propose_redesigns` runs whenever defenses exist (any mode except eval) and attaches each validated redesign to a risk id; `human_review` takes `{decisions: [{risk_id, decision: accept|reject}]}`. Eval mode auto-decides "reject" for all (metrics unchanged).

## The output: one "Agent Spec" view

```
ShopAssist · Agent Spec                      5 risks · 3 fixed · 2 accepted · TRIFECTA removed
1. Build brief            [Copy]   purpose; tools + limits; safeguards to implement (why + citation);
                                   accepted risks (so the builder knows what they took on)
2. System prompt          [Copy]   behaviour rules from rejected risks' prompt rules + base purpose
3. Agent spec (YAML)      [Copy] [Download]   original spec with fixes applied; re-runnable
▸ Evidence                (collapsed) every cited incident / paper / pattern with links and tier
▸ Guardrail code          (collapsed, [Download]) generated guardrails.py, for those who want it
```

Every rejected risk's fix must appear consistently in all three parts. Files written to `runs/<id>/`: `agent_spec.md` (the whole view), `system_prompt.md`, `spec.reviewed.yaml`, `guardrails.py`, `review.json`.

## UI

Streamlit, restyled:
- `.streamlit/config.toml`: custom theme, `client.toolbarMode = "minimal"` (hides Deploy), no default menu clutter.
- Layout: a slim sidebar (spec picker, Start, recent reviews, corpus info); main area is one column of compact **risk cards** (title, severity chip, MIT domain chip, one-line why, evidence chips, proposed fix, Accept/Reject segmented control), then the Agent Spec view after submit.
- Progress shown as a single step list while analysis runs.
- A "Fresh scan" action stays in the sidebar (runs the scan; no approve/reject list).

## Other behaviour (builder's calls)

- **Fresh items** are included in every review by default (no approval step any more), capped at 4 and labelled "new" in the UI. A sidebar toggle can turn them off. They stay excluded from backtests.
- **No LLM:** the app keeps a "Quick check (no LLM)" engine. Fixes come from the rule defaults and are labelled "rule default"; there is no system-prompt section beyond the base purpose.
- **Evals:** the same metrics are computed. After the change, the full v2 backtest is re-run once and compared with `evals/reports/results_full_v2.json`; the result is reported, not used as a hard gate.

## Cleanup

- **Delete:** PLAN.md; docs/ (corpus, demo, evaluation, fresh-scan, redesigns pages; keep PRD.md and this spec); promote/approve code paths (CLI `promote`, Streamlit promote page, `fresh.promote`/`list_fresh` UI uses); register / checklist / before-after renderers; note/owner/rework code in CLI and app; old `runs/` folders.
- **Keep:** `data/` (corpus + index), sources and ingest (fresh scan still runs), example specs, `evals/` (proof that automatic citation picking works), tests (rewritten for the new flow).
- README rewritten short for the new flow; evaluation summary stays in `evals/reports/`.

## Approaches considered

- **A. Restyle Streamlit + reshape the graph (chosen).** Keeps the tested graph, retrieval and app tests; fastest; Deploy button hideable by config. Limit: Streamlit's look can be pushed far but not fully custom.
- **B. New web front end (FastAPI + HTML/JS) over the same graph.** Most polished UI; roughly doubles the work and drops the Streamlit app tests.
- **C. CLI-first, UI later.** Fastest to ship the logic, but the user explicitly asked for a professional UI now.

## Calls made by the builder (Claude), for the user to check

- Fixes are generated up front with the risks (no second LLM round after Reject).
- Default decision is Reject (fix) for every risk.
- Guardrail code remains available, collapsed on the same view, rather than removed.
- Fresh items are used as evidence immediately, still limited to named sources and labelled "new" in the UI; still excluded from backtests.
- MIT domain shown via a static mapping from Pre-Flight's 19 failure classes.

## Left to the builder

Exact theme colours and CSS; exact template wording of the brief and system prompt; how mitigations map into YAML fields (`controls`, `limits`, tool fields); test rewrite details.
