# Evals: test before launch — design (short)

Approved in conversation, 2026-12-30.

## Intent
The Agent Spec should tell the builder how to prove each chosen fix works: concrete tests to run on the
built agent before launch.

## Decisions (the user's)
- An **"Evals: test before launch"** section in the Agent Spec. Each test: the input to send, what must
  happen (pass if / fail if), and which risk and fix it checks. No separate file.
- Tests for risks the person chose to **fix** (reject) only.

## Decisions (my calls)
- Two sources, both in the section, numbered E1…:
  - **Template tests (code):** one per instant-check rule that fired on the original spec and whose OWASP
    item matches a fixed risk's OWASP item (`owasp_id_for`), filled in with the spec's tool names.
  - **Incident-replay tests (LLM):** one extra call when *Build agent spec* is pressed (interactive mode
    only). The model turns an incident the fixed risk cited into a test against this agent. Code keeps a case
    only if its risk was fixed and the incident it replays is one of that risk's evidence ids; at most one per
    risk, six in all. A failed call leaves only the template tests; the build never fails because of it.
- Placement: after "## 3. Agent spec (YAML)" (the app splits the brief at "## 2."), as its own card in step ④.
- Evals mode (backtest) and rules-only runs make no extra call; the 35-case evals are unchanged.
