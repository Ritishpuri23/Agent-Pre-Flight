# Ask about every guessed fact — design

Approved in conversation, 2026-12-30.

## Intent
When the agent is described in plain words, every fact the checks depend on that the description does not
state should be **asked**, not silently guessed. The person sees which flags rest on a guess and settles
them with one click, instead of rewriting the description.

## Decisions (the user's)
- Every check-relevant fact the description does not state becomes a question; the two OWASP questions
  (LLM07, LLM08) stay as they are.
- Questions replace the "Assumptions to check" list as the way to correct guesses.
- Until answered, the safe guess stays in the spec; a flag that rests on a guess shows as **flagged (guessed)**.
- Answering re-runs the checks instantly; no LLM call.

## Decisions (my calls)
- **Fact catalogue in code** (`src/preflight/facts.py`), the only facts that can be asked. Each has a path,
  a question template, answer options mapped to spec values, and a *benign* value:

  | Path | Question | Answers → value | Benign |
  |---|---|---|---|
  | `users` | Who uses it? | Staff only → internal, Customers or public → external, Both → both | internal |
  | `autonomy` | Does it act without a person approving each step? | Yes → supervised-autonomous, No → human-in-the-loop | human-in-the-loop |
  | `answers_policy_questions` | Does it answer questions about policies, prices or rules? | Yes/No | false |
  | `can_make_commitments` | Can it promise refunds, discounts or bookings? | Yes/No | false |
  | `memory.persistent` | Does it remember things between conversations? | Yes/No | false |
  | `memory.writes_from_user_content` | Is what users say saved into that memory? | Yes/No | false |
  | `limits.max_tool_calls_per_run` | Is there a limit on tool calls per run? | No → none, Yes → a number (default 25) | 25 |
  | `data_sources.<name>.sensitivity` | How sensitive is <name>? | public / internal / pii / financial / secrets | public |
  | `tools.<name>.reversible` | Can <name> be undone? | Yes/No | true |
  | `tools.<name>.approval` | Does <name> need a person's approval before it runs? | Yes → add approval_gate, No → remove it | has gate |
  | `tools.<name>.destination` | Can <name> send to any address? | Yes → any, No → allowlist | allowlist |
  | `tools.<name>.reads_untrusted_content` | Does <name> read text from outsiders (customers, web, email)? | Yes/No | false |
  | `tools.<name>.third_party` | Is <name> a third-party tool (MCP server or plugin)? | Yes → third_party_mcp, No → first_party | first_party |

  Every option list starts with **Not sure** (keeps the guess).
- **The LLM reports guesses as paths.** `DescribedSpec` gains `guessed: list[str]`; paths are validated
  against the catalogue and the spec (unknown paths dropped). The question wording never comes from the LLM.
- **Stored in the YAML header** as `# guessed: <path>` lines, next to the existing `# assumed:` lines, so the
  draft stays one text. Free-text assumptions that match no catalogue fact remain as a short "Other guesses"
  list.
- **"Flagged (guessed)"** is computed: a rule flag is guessed if it does not fire when every unanswered
  guessed fact is set to its benign value. OWASP rows: flagged / flagged (guessed) / no flag / not answered.
- **Answers** are applied to the YAML the review runs on (generalising `owasp.with_answers` to paths); an
  answered path is removed from the `# guessed:` lines.
- `preflight scan` marks guessed flags too when the YAML carries `# guessed:` lines.

## Non-goals
No change to the review, ranking, precedents or evals. Hand-written YAML has no `# guessed:` lines, so
nothing is asked for it beyond the two OWASP questions.

## Approaches considered
LLM writes the questions (rejected: wording drifts, answers can't be mapped reliably); ask about every field
(rejected: too many questions); ask only about guessed, check-relevant facts from a fixed catalogue (chosen).
