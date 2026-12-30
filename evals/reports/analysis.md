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
