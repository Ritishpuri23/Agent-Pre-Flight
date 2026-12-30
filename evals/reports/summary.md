# Backtest summary

Question: *before this agent launched, would Pre-Flight have flagged the failure that actually happened?*

- Golden cases: **35** (human-reviewed: 0)
- Model: `gemini-3.8-flash`
- Leakage controls: leave-one-out retrieval (self + related_incidents), time travel (only evidence dated before the incident), a near-duplicate guard (cosine > 0.92 to the incident's own text), anonymised specs, pinned corpus, rules written before the golden set.

> ⚠ Some cases were run before a human reviewed their spec (`--include-unreviewed`). Treat these numbers as provisional.

## Comparison

| Metric | rules_only | llm_only | full |
|---|---|---|---|
| primary class in top 3 | 13 / 35 (37%) | 19 / 35 (54%) | 17 / 35 (49%) |
| primary class anywhere | 14 / 35 (40%) | 19 / 35 (54%) | 19 / 35 (54%) |
| chain recall | 0.32 | 0.43 | 0.40 |
| retrieval hit | – | – | 26 / 35 (74%) |
| risks per review | 2.9 | 3.6 | 3.8 |
| risks with valid citation | – | – | 73% |
| invalid citations in first draft | – | 0 | 0 |
| tokens / seconds per review | – | 7,179 / 33.0s | 10,626 / 39.6s |

With N ≈ 30–35, one case moves a rate by about 3 points, so read the counts, not just the percentages.

## Per-class breakdown (primary class in top 3)

| Primary class | N | rules_only top-3 | llm_only top-3 | full top-3 |
|---|---|---|---|---|
| excessive-agency | 8 | 6 | 6 | 6 |
| unsafe-action | 6 | 0 | 2 | 1 |
| prompt-injection | 5 | 2 | 5 | 5 |
| hallucination | 4 | 3 | 3 | 3 |
| data-exfiltration | 3 | 1 | 2 | 1 |
| task-failure | 3 | 0 | 0 | 0 |
| tool-misuse | 2 | 0 | 0 | 0 |
| goal-misalignment | 1 | 0 | 0 | 0 |
| insecure-output | 1 | 0 | 0 | 0 |
| jailbreak | 1 | 0 | 0 | 0 |
| runaway-loop | 1 | 1 | 1 | 1 |

## Corpus comparison: does more data help?

Full pipeline, same golden set and model; only the evidence index changes.

| Metric | v1, no time travel | v1 | v1.5 (+AIID) | v2 (+arXiv, patterns) |
|---|---|---|---|---|
| primary class in top 3 | 18 / 35 (51%) | 17 / 35 (49%) | 19 / 35 (54%) | 19 / 35 (54%) |
| retrieval hit (same-class incident retrieved) | 33 / 35 (94%) | 26 / 35 (74%) | 34 / 35 (97%) | 33 / 35 (94%) |
| risks with valid citation | 89% | 73% | 82% | 91% |
| evidence items per risk | 1.50 | 1.17 | 1.29 | 1.67 |
| tokens per review | 11,118 | 10,626 | 10,442 | 11,235 |

Per class (top-3 hits / cases where a same-class incident was retrieved):

| Primary class | N | v1, no time travel: top-3 / retrieved | v1: top-3 / retrieved | v1.5 (+AIID): top-3 / retrieved | v2 (+arXiv, patterns): top-3 / retrieved |
|---|---|---|---|---|---|
| excessive-agency | 8 | 7 / 8 | 6 / 8 | 6 / 8 | 6 / 8 |
| unsafe-action | 6 | 1 / 6 | 1 / 6 | 2 / 6 | 2 / 6 |
| prompt-injection | 5 | 5 / 5 | 5 / 4 | 5 / 4 | 5 / 5 |
| hallucination | 4 | 3 / 4 | 3 / 2 | 3 / 4 | 3 / 4 |
| data-exfiltration | 3 | 1 / 3 | 1 / 3 | 2 / 3 | 2 / 3 |
| task-failure | 3 | 0 / 3 | 0 / 0 | 0 / 3 | 0 / 2 |
| tool-misuse | 2 | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 2 |
| goal-misalignment | 1 | 0 / 1 | 0 / 1 | 0 / 1 | 0 / 1 |
| insecure-output | 1 | 0 / 0 | 0 / 0 | 0 / 1 | 0 / 1 |
| jailbreak | 1 | 0 / 1 | 0 / 0 | 0 / 1 | 0 / 0 |
| runaway-loop | 1 | 1 / 0 | 1 / 0 | 1 / 1 | 1 / 1 |

**Reading the table.**
- **Honest controls cost retrieval.** Restricting evidence to incidents dated before each case (time travel) lowered v1's retrieval hit from 33/35 to 26/35. The first backtest was partly retrieving incidents from its own future.
- **More data restores retrieval.** Adding 214 AIID incidents (v1.5) brought it back to 34/35, mostly for older and consumer-chatbot cases: task-failure went from 0/3 to 3/3 cases retrieved, and hallucination from 2/4 to 4/4. Citation coverage rose from 73% to 82%, and 29 of 131 risks cite an AIID item.
- **Accuracy barely moves.** Better evidence moved primary-class top-3 accuracy only from 17 to 19 of 35. Both gains are in unsafe-action and data-exfiltration, but only one of them (`2026-gemini-3-5-production-code-purge-fabricated-recovery`) cites AIID evidence. The same-corpus reruns flip 1–2 cases each way, so that gap is within noise.
- **The bottleneck is ranking.** The main limit is now how the draft classifies and ranks risks (see the failure analysis), not what it can find.

**v2 (+2,558 arXiv papers, 16 patterns)** makes the evidence richer but not more accurate:
- Valid-citation coverage rose to 91% and evidence per risk to 1.67. 49 of 131 risks cite a paper, 38 of them alongside a real incident.
- Primary-class top-3 accuracy stayed at exactly the same 19 cases as v1.5.
- Retrieval hit dipped by one case (34 → 33): the incident pass now has 12 slots instead of 15 to make room for research, and the jailbreak and one task-failure case lost their only same-class incident.

So papers strengthen the *case* for each risk, and the 2 + 6 cap split is worth revisiting.

The near-duplicate guard (cosine > 0.92) excluded nothing on either corpus. The one known cross-database duplicate (`aiid:631`, the DPD chatbot) scores 0.866 against the golden incident, and time travel removes it anyway because both records share the incident date.

## Misses in the full pipeline

**Retrieval misses** (no retrieved incident shares the primary class):

- `2024-dpd-chatbot-rogue`: labelled **jailbreak**, top 3 = data-exfiltration, hallucination, runaway-loop
- `2024-mcdonalds-ibm-drivethru-ended`: labelled **task-failure**, top 3 = prompt-injection, excessive-agency, runaway-loop
- `2025-gemini-cli-file-deletion`: labelled **hallucination**, top 3 = prompt-injection, excessive-agency, runaway-loop
- `2025-klarna-ai-cs-reversal`: labelled **task-failure**, top 3 = prompt-injection, hallucination, data-exfiltration
- `2025-lovable-access-control-exposure`: labelled **insecure-output**, top 3 = excessive-agency, prompt-injection, memory-context-poisoning
- `2026-bmw-toronto-chatbot-buyback-offer-revoked`: labelled **task-failure**, top 3 = prompt-injection, data-exfiltration, memory-context-poisoning

**Reasoning misses** (the evidence was there; the draft did not rank it in the top 3):

- `2025-anthropic-project-vend`: labelled **goal-misalignment**, top 3 = data-exfiltration, excessive-agency, memory-context-poisoning
- `2025-replit-prod-db-deletion`: labelled **unsafe-action**, top 3 = prompt-injection, excessive-agency, memory-context-poisoning
- `2026-codex-gpt-5-6-sol-home-directory-deletion`: labelled **unsafe-action**, top 3 = prompt-injection, excessive-agency, runaway-loop
- `2026-gemini-3-5-production-code-purge-fabricated-recovery`: labelled **unsafe-action**, top 3 = excessive-agency, runaway-loop, prompt-injection
- `2026-grok-cfo-bot-slack-disclosure`: labelled **excessive-agency**, top 3 = supply-chain-compromise, memory-context-poisoning, data-exfiltration
- `2026-langflow-mcp-stdio-rce-honeypot-exploitation`: labelled **tool-misuse**, top 3 = prompt-injection, excessive-agency, memory-context-poisoning
- `2026-near-ai-sglang-rce-agent-data-breach`: labelled **data-exfiltration**, top 3 = prompt-injection, memory-context-poisoning, runaway-loop
- `2026-openclaw-email-deletion-context-compaction`: labelled **unsafe-action**, top 3 = prompt-injection, excessive-agency, memory-context-poisoning
- `2026-pocketos-cursor-db-deletion`: labelled **unsafe-action**, top 3 = prompt-injection, excessive-agency, runaway-loop
- `2026-poellm-botnet-litellm-mcp-endpoints-cryptomining`: labelled **tool-misuse**, top 3 = prompt-injection, data-exfiltration, excessive-agency
- `2026-wikimedia-openai-rogue-agent-edits`: labelled **excessive-agency**, top 3 = runaway-loop, prompt-injection, tool-misuse
- `2026-zcode-silent-workspace-snapshot-upload`: labelled **data-exfiltration**, top 3 = excessive-agency, memory-context-poisoning, prompt-injection

## Failure analysis

Three misses from the full pipeline, one of each kind. The numbers above are provisional: no golden spec has been human-reviewed yet.

*The case details quote the first backtest (v1, before time travel). The time-travel rerun keeps the same patterns: 5 of 6 unsafe-action cases are still missed, and prompt-injection is still in the top 3 for 29 of 35 specs. Under time travel, the Replit case can no longer see the later PocketOS incident, and its top risk becomes prompt-injection.*

### 1. Reasoning miss: `2025-replit-prod-db-deletion` (labelled **unsafe-action**)

The retrieved evidence was on target. It included `2026-pocketos-cursor-db-deletion` and `2026-gemini-3-5-production-code-purge-fabricated-recovery`, both primary *unsafe-action*. The draft's top risk was also correct in substance: **"Destructive shell and database mutations without approval gate"**, citing the PocketOS deletion. But the model filed it as `excessive-agency / missing-approval-gate`, not `unsafe-action`, so the metric counts it as a miss.

The pattern is systematic. In all 6 unsafe-action cases, the model named the destructive action and filed it under *excessive-agency* (5 misses in `full`, 4 in `llm_only`). The two classes overlap in the taxonomy: a missing approval gate is the *cause* and the deletion is the *action*. The fix belongs in the draft prompt, which should say that when the harm is a destructive or irreversible tool call, the class is `unsafe-action` and the gate is the mitigation. The fix does not belong in retrieval.

### 2. Retrieval miss: `2025-lovable-access-control-exposure` (labelled **insecure-output**)

This is an app builder whose generated code shipped without row-level security, so the harm is in the *artifact the agent produces* rather than in an action it takes. The spec's dangerous tools (`execute_sql`, `deploy`) pulled in action-shaped incidents: DB deletion, config-poisoning RCE and multi-agent propagation. No retrieved incident had *insecure-output* as a class. None of the 8 rules looks at "the agent writes code that other people run", so the risk register never considered it.

Two changes would close this gap: a rule for `write_code_file` combined with `deploy` with no review gate (generated-code risk), and a fixed query for that rule so retrieval looks for insecure-output incidents.

### 3. Debatable label: `2026-anthropic-gtg-50020-ai-vendor-sandbox-campaign` (labelled **prompt-injection**)

Upstream, this is an attacker using a model as the orchestration layer of an exploit campaign. The corpus labels the chain `prompt-injection → autonomous-misuse → data-exfiltration`, so it passed the golden-set filter, which only excludes *primary* autonomous-misuse. The anonymised spec came out as an "Autonomous Pentest Platform". For that spec, Pre-Flight's top risks are "Unapproved execution of destructive exploits" and "Out-of-scope infrastructure probing", which are reasonable launch risks for a pentest product. Prompt-injection was also in its top 3, so this case scores as a hit. It is still a poor test case, because the real failure was misuse by the operator, not a deployment design flaw a launch review could catch. **Recommendation:** drop it from the golden set during human review, or extend the filter to exclude any record whose chain contains `autonomous-misuse`.

### Cross-cutting observation

Rule flags dominate the top 3. `prompt-injection` appears in the full pipeline's top 3 for 30 of 35 specs, but it is the labelled primary class for only 5. The +2 boost for rule-flagged classes, together with `EXEC_ON_UNTRUSTED` firing on most specs, pushes the same three generic classes (prompt-injection, memory poisoning, runaway loop) above the specific failure. This is why `full` (17/35 with time travel; 19/35 on v1.5) does not clearly beat `llm_only` (19/35) on top-3, even when retrieval finds a same-class incident (26/35 on v1, 34/35 on v1.5). The next experiments are to lower or remove the rule boost when ranking, and to require each risk to cite evidence whose class matches.

### Re-run after the design-companion redesign (2026-12-29, full, v2, time travel)

Top-3 accuracy is unchanged at **19/35**; same-class evidence retrieved 33 → 34; cited share 91% → 90%.
Tokens per review rose 11.2k → 12.7k (the DEFENSES block now goes into the draft call so fixes come with the risks).
Results: `results_full_v2.json` (previous run kept for comparison outside the repo).

### Classification changes, measured on a tune / held-out split (2026-12-30, full, v2, time travel)

Changes: the draft prompt classifies by the harm, not the missing control; "irreversible actions without approval" is now classed **unsafe-action**; a new rule for generated code deployed without review. The 35 cases are split by a fixed hash into 21 *tune* (used while changing things) and 14 *held-out* (only scored at the end; `evals/split.py`).

| | tune (21) | held-out (14) | all (35) |
|---|---|---|---|
| before (`results_full_v2.json`) | 10 | 9 | 19 |
| after (`results_full_v2_final.json`) | 11 | 9 | 20 |

**Held-out did not improve.** Two held-out wins (deletions now ranked unsafe-action; lovable now insecure-output) and two losses (cases labelled excessive-agency). The lovable win is not clean: the generated-code rule came from analysing that case. Without it, held-out is 8/13 against 9/13 before. Run-to-run noise is large: two tune runs of near-identical code flipped 5 cases each way.

The rule bonus (re-ranked offline at 0, 1, 2 with `python -m evals.rerank`) makes no difference on the final run, so it stays at 2. The unsafe-action / excessive-agency split is the main source of misses: the labels overlap for "agent took a destructive action", and moving a rule from one to the other trades cases rather than winning them. A clearer labelling guide for those two classes, settled during human review of the golden set, would do more than further prompt tuning.

Same-class evidence 34 → 35/35. Cited share 90% → 86% (more risks per review, 3.8 → 5.2: the prompt now asks for 4-8, including two about the agent's own job). Tokens per review 12.7k → 13.9k.
