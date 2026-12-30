# Agent Pre-Flight

**Think through an AI agent's risks while you design it, using real agent failures as evidence.**

You describe the agent you're about to build, in plain words or as a short spec. Pre-Flight shows **real agents built like yours and what went wrong for them**, the risks your design carries (each with evidence and a proposed fix), and whether your design is exposed to the same failure. You make one call per risk, **fix it** or **accept it**, and get back one **Agent Spec** you can build from.

What you can't get by asking a chatbot: precedents and citations come from a checked incident library with real source links (not from memory), the library is kept current, and "is my design exposed?" is computed by rules against your spec, not guessed.

## The flow

1. **Describe the agent** in a few sentences. Pre-Flight drafts the spec and lists what it assumed, for you to check and edit. Or write the YAML yourself (see [examples/specs/](examples/specs/)).
2. **Instant check against the [OWASP Top 10 for LLM Applications (2025)](https://genai.owasp.org/llm-top-10/)** (no LLM): deterministic rules, each mapped to an OWASP item. Eight items are checked from the spec as written. LLM07 (System Prompt Leakage) and LLM08 (Vector and Embedding Weaknesses) need two facts only you know (secrets in the system prompt? searching shared or outside documents?), so they show as *not answered* until you answer them; the check re-runs instantly.
3. **Precedents:** real incidents from agents that share your agent's traits (moves money, talks to the public, runs code, …), with what the team changed afterwards, source links and a status: *same weak spot*, *protected* or *not covered by rules*. The status updates as you decide.
4. **Find evidence:** hybrid search (embeddings + BM25) over real incidents, research papers and known defenses.
5. **Draft the risks:** each risk comes with its evidence, an [MIT AI Risk Repository](https://airisk.mit.edu) domain and a proposed fix (safeguards, a system-prompt rule, sometimes a design change). Citations are checked automatically: a source that wasn't retrieved is retried, then removed. You never have to verify citations by hand.
6. **Your call, per risk:** **Reject** (the default) applies the fix. **Accept** keeps the risk as it is and lists it in the spec.
7. **Get the Agent Spec**, one document in three parts, plus evals and precedents:
   - **Build brief:** paste it into a coding assistant (Claude Code, Cursor) to build the agent.
   - **System prompt:** includes the prompt rule of each fixed risk that has one.
   - **Reviewed spec (YAML):** with the fixes applied. Re-run Pre-Flight on it after any change.
   - **Evals: test before launch:** for each fix you chose, tests to run on the built agent: what to send, pass if, fail if. Template tests come from the rules; incident-replay tests turn a real incident the risk cited into a test against your agent (one extra model call at build time, checked by code).

   You also get a `guardrails.py` with approval gates, call limits and PII redaction as LangChain middleware.

## Quick start

Requires Python 3.11+ (3.12 recommended).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env              # set PREFLIGHT_MODEL and an API key (or PREFLIGHT_BASE_URL for a gateway)

preflight fetch-data && preflight build-index      # the evidence index
streamlit run app/streamlit_app.py                 # the app
```

The app is a review workspace with four steps: **Describe → Confirm → Review risks → Agent Spec**. Describe your agent in a few sentences (or start from an example) and press **Draft agent spec**. Pre-Flight shows what it understood (its tools, what each can undo, what leaves the company), shows the instant OWASP Top 10 check, and asks about every fact the checks depend on that your description didn't state (can this tool be undone? does it need approval? is there a limit on tool calls?), plus the two LLM07/LLM08 questions. Until you answer, the safe guess stays and any flag resting on it shows as *flagged (guessed)*; each answer re-runs the check instantly. Edit the description and press **Update agent spec** until it's right, then **Run Pre-Flight review**. The description stays editable during the review: change it to review the revised agent. Past reviews are in the sidebar.

`preflight scan` gives the instant OWASP check without a model or API key; set `system_prompt_has_secrets` and `searches_shared_or_outside_documents` in the spec to answer LLM07 and LLM08.

From the terminal:

```bash
preflight describe "A support bot for our shop that issues refunds and emails customers" -o my_agent.yaml
preflight scan examples/specs/shopassist.yaml      # rules only, instant
preflight review examples/specs/shopassist.yaml    # full review: decide per risk, get the Agent Spec
preflight resume <thread_id>                       # reviews are checkpointed and survive a restart
preflight fresh-scan                               # pull the newest items from the named sources
pytest -q                                          # offline: fake LLM, no network
```

Outputs land in `runs/<thread_id>/`: `agent_spec.md`, `system_prompt.md`, `spec.reviewed.yaml`, `guardrails.py` and `review.json`.

To see the guardrails working in a real agent:

```bash
python examples/target_agent/shopassist_agent.py --guardrails runs/<id>/guardrails.py --scripted
```

## How it works

It's a **workflow, not an autonomous agent**: a LangGraph `StateGraph` with a typed human pause and SQLite checkpoints.

```mermaid
flowchart TD
    S([START]) --> A[load_spec] --> B[rule_scan]
    B -->|rules only: CLI scan, evals| R[rules_to_draft]
    B -->|full| C[profile_capabilities · LLM]
    C --> D[retrieve_evidence · hybrid search]
    D --> DF[retrieve_defenses]
    DF --> E[draft_risks + fixes · LLM]
    E --> F{validate citations}
    F -->|errors, attempts < 3| E
    F -->|ok, v2 corpus| P[propose design changes · checked by re-running rules]
    F -->|ok, no defenses| H
    P --> H[your call per risk · interrupt]
    R --> H
    H --> J[build the Agent Spec] --> Z([END])
```

| Piece | Choice | Why |
|---|---|---|
| Retrieval | local `fastembed` + BM25, merged with Reciprocal Rank Fusion | Embeddings miss exact terms like "MCP"; BM25 misses paraphrases |
| Evidence | One incident = one document, no chunking | Short records; chunking would split cause from effect |
| LLM output | Pydantic schemas + deterministic validators | The LLM fills fields; Python checks citations, tools and thresholds |
| Design changes | Spec patches (v2 corpus), kept only if re-running the rules shows a flag removed, none added and no limit loosened | A change has to prove it helps |
| Outputs | Rendered from templates, never written by the LLM | The same decisions always give the same spec |
| Precedents | Trait matching over the incident library + the rules, no LLM | Links are real records; "exposed / protected" is computed, not guessed |
| Plain-words input | One LLM call fills the spec; code writes the YAML and validates it; assumptions are listed | The review is only as good as the spec, so guesses must be visible |

**Evidence tiers**, shown on every citation: **happened** (a real incident), **demonstrated** (research showing the attack works), **new** (from the latest fresh scan, less established), **fix** (a defense pattern or paper, used only as the basis of a fix).

## Results

Backtest question: *before this agent launched, would Pre-Flight have flagged the failure that actually happened?* The set is 35 real incidents, each rewritten as a pre-launch spec and reviewed with its own incident excluded, seeing only evidence dated before it. **Provisional:** the specs haven't been human-reviewed yet.

| Metric | rules only | LLM only | full, v1 | full, v1.5 | full, v2 | full, v2, now |
|---|---|---|---|---|---|---|
| primary class in top 3 | 13 / 35 | 19 / 35 | 17 / 35 | 19 / 35 | 19 / 35 | 20 / 35 |
| … on the 14 held-out cases | – | – | – | – | 9 / 14 | 9 / 14 |
| same-class evidence retrieved | – | – | 26 / 35 | 34 / 35 | 33 / 35 | 35 / 35 |
| risks with a valid citation | – | – | 73% | 82% | 91% | 86% |

More data improved the evidence but not top-3 accuracy, which is limited by classification. The latest classification changes were tuned on 21 cases and checked on 14 held out: held-out accuracy did not move (9/14). Most remaining misses are "unsafe action" vs "excessive agency", two labels that overlap for destructive actions. Details: [evals/reports/summary.md](evals/reports/summary.md) and [analysis.md](evals/reports/analysis.md). Re-run: `python -m evals.run_eval --ablation full --corpus v2 --include-unreviewed`.

## Evidence corpora

| Corpus | Contents | Documents |
|---|---|---|
| **v1** (default) | [agent-postmortems](https://github.com/swarmproof/agent-postmortems) incidents | 145 |
| **v1.5** | + AI Incident Database, agent subset | 359 |
| **v2** | + arXiv and OpenAlex papers + 16 safer-design patterns | 3,857 |

Choose one with `PREFLIGHT_CORPUS=v1_5` or `v2`. `preflight fresh-scan` adds only what's new since the last scan; reviews use those items by default (marked **new**, at most 4) and evals never do.

## Limitations

- **It reviews a design, not code.** If the spec is wrong, the review is wrong; the build brief is where the design meets the code.
- **Some failure classes have few real incidents.**
- **Guardrail code covers** approval gates, call limits and PII redaction. Other fixes go into the build brief and the system prompt.
- **Single user:** local SQLite, no auth.

## Credits and licences

- **Incidents and precedents:** [swarmproof/agent-postmortems](https://github.com/swarmproof/agent-postmortems), release 2026.11.2, CC BY 4.0. Every precedent links to its incident page and original sources.
- **AI Incident Database** (v1.5): [incidentdatabase.ai](https://incidentdatabase.ai), CC BY-SA 4.0. Titles and descriptions only.
- **Risk domains:** [MIT AI Risk Repository](https://airisk.mit.edu) Domain Taxonomy (Slattery et al., 2024), CC BY 4.0. Pre-Flight maps its own failure classes onto these domains.
- **Papers** (v2): metadata from [arXiv](https://info.arxiv.org/help/api/tou.html) and [OpenAlex](https://openalex.org), CC0. PDFs are never downloaded.
- **Patterns:** [corpus/curated/patterns.yaml](corpus/curated/patterns.yaml), this project's own summaries, chiefly of [Design Patterns for Securing LLM Agents against Prompt Injections](https://arxiv.org/abs/2506.08837).
- **Standard:** checks are reported against the [OWASP Top 10 for LLM Applications 2025](https://genai.owasp.org/llm-top-10/) (LLM01–LLM10). A 2026 edition renumbers the items; the IDs live in one table (`src/preflight/owasp.py`).
- **Ideas:** the "lethal trifecta" is Simon Willison's framing.

Product requirements: [docs/PRD.md](docs/PRD.md).
