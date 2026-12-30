# Agent Pre-Flight — one-page PRD

## User

The **platform or security reviewer** at a company shipping AI agents: the person asked "is this agent safe to launch?" with a design doc, a deadline and no time to research how similar agents have failed.

## Job to be done

"When a team asks me to sign off an agent, help me find the ways agents like it have **actually** failed, decide what to do about each, and hand the team enforceable controls, so the decision is fast, defensible and auditable."

## What we ship (v1)

- A spec-in, review-out workflow: rule flags → cited risk register → human decisions → register, checklist, `guardrails.py`, audit JSON.
- CLI and a browser UI; a review survives restarts.
- A backtest on real incidents that measures whether the tool would have caught them.

Out of scope: reviewing live code, auth/multi-user, a hosted database, fine-tuning.

## Success metrics

| Type | Metric | Why |
|---|---|---|
| Quality (offline) | `primary_hit@3` on the golden set | Would we have flagged the real failure near the top? |
| Quality (offline) | Share of risks with a valid citation; invalid citations in first drafts | Grounding, and why the validator exists |
| Adoption | Share of agents reviewed before launch | The tool only helps if it is in the path |
| Efficiency | Median review time; tokens per review | Must be cheaper than a manual review |
| Decision mix | Share of risks mitigated vs. accepted vs. dismissed | Too many dismissals means noisy drafts |
| Draft quality | Reviewer edit rate on proposed mitigations | Fewer edits = better proposals |
| Outcome (the real proof) | Post-launch incidents in flagged vs. unflagged classes | Did the review predict where failures happen? |

## Ship threshold

Set after the baseline backtest (see `evals/reports/summary.md`): the full pipeline must put the primary failure class in the **top 3 for ≥ 60 %** of the reviewed golden set, **and** beat the LLM-only ablation, **and** ≥ 80 % of risks must carry a valid citation. Revisit the 60 % bar once the golden set has been human-reviewed.

## Fallback

If the LLM is unavailable or over budget, run in **rules-only mode** (UI engine switch, or `--ablation rules_only`): deterministic flags, default mitigations and generated guardrails, with no evidence citations.

## Risks to the product

- **Spec drift:** the review is only as good as the spec. Mitigation: isolation claims go on the checklist for code review.
- **Corpus coverage:** some classes have few incidents. Mitigation: v1.5 adds the AI Incident Database agent subset; measure whether it helps.
- **Over-flagging:** alert fatigue. Watch `risks_per_review` and the dismissal rate.
