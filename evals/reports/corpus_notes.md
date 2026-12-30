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
