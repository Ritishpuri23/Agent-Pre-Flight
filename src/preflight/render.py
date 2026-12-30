"""The single output, "Agent Spec": a build brief, a system prompt and the reviewed YAML.

All three are rendered from the same FixResult, so they can't disagree: every rejected risk's fix shows
up in the brief, in the YAML (where the spec has a field for it) and, if it has a prompt rule, in the
system prompt. Deterministic templates over validated data; no LLM text becomes code.
"""

from __future__ import annotations

import html
import re

import yaml

from preflight.agent_spec import FixResult
from preflight.corpus import TIER_LABEL, tier_of
from preflight.precedents import precedents_for
from preflight.schemas import AgentSpec
from preflight.taxonomy import mit_domain

OPS = {"gt": ">", "gte": ">=", "lt": "<", "lte": "<="}
SAFEGUARD_TEXT = {
    "approval_gate": "Human approval before `{tool}` runs",
    "call_limit": "Limit tool calls to {limit} per run",
    "model_call_limit": "Limit model calls to {limit} per run",
    "pii_redaction": "Redact `{pii_type}` in inputs and outputs",
    "remove_tool": "Consider removing `{tool}`",
    "sandbox": "Run `{tool}` in a sandbox",
}


def md_safe(text: str) -> str:
    """Model-written text for Streamlit markdown: `$` would start LaTeX; `[`, `]`, `!` would make links/images."""
    return re.sub(r"([$\[\]!])", r"\\\1", str(text))


def _one_line(text: str) -> str:
    return " ".join(str(text or "").split())


def _md_text(text: str) -> str:
    """Model-written text on one markdown line: no links, images, LaTeX or raw HTML."""
    return md_safe(_one_line(text)).replace("<", "&lt;")


def _h(text: str) -> str:
    """Model-written text inside an HTML card: one line (a blank line would end the HTML block) and no `$`."""
    return html.escape(_one_line(text)).replace("$", "&#36;")


def eval_card_html(e: dict) -> str:
    """One eval as an HTML card for the app."""
    source = (f'Replays: <a href="{_h(e["replays_url"])}" target="_blank">{_h(e["replays_title"])}</a>'
              if e["replays_title"] else "")
    fix_text = f" · fix: {_h(e['fix'])}" if e["fix"] else ""
    return (f'<div class="pf-eval"><b>{_h(e["eval_id"])}</b> · Checks {_h(e["risk_id"])}: {_h(e["risk_title"])}'
            f'<span class="pf-muted">{fix_text}</span><div><b>Send:</b> {_h(e["send"])}</div>'
            f'<div class="pf-pass"><b>Pass if:</b> {_h(e["pass_if"])}</div>'
            f'<div class="pf-fail"><b>Fail if:</b> {_h(e["fail_if"])}</div>'
            + (f'<div class="pf-muted">{source}</div>' if source else "") + "</div>")


def _lookup(state: dict) -> dict[str, dict]:
    return {**{e["incident_id"]: e for e in state.get("evidence", [])},
            **{d["incident_id"]: d for d in state.get("defenses", [])}}


def _link(item: dict) -> str:
    url = item.get("permalink") or item.get("url") or ""
    return f"[{_one_line(item['title'])}]({url})" if url else _one_line(item["title"])


def safeguard_line(m: dict) -> str:
    """One mitigation as a plain instruction, e.g. "Human approval before `issue_refund` runs when amount > 5000"."""
    head = SAFEGUARD_TEXT.get(m["type"], "").format(tool=m.get("tool") or "the tool", limit=m.get("limit"),
                                                     pii_type=m.get("pii_type") or "personal data")
    if m["type"] == "call_limit" and m.get("tool"):
        head = f"Limit `{m['tool']}` to {m.get('limit')} calls per run"
    if m["type"] == "approval_gate" and m.get("threshold_arg") and m.get("threshold_value") is not None:
        head += (f" when `{m['threshold_arg']} {OPS.get(m.get('threshold_op') or 'gt', '>')} "
                 f"{float(m['threshold_value']):g}`")
    detail = _one_line(m["detail"])
    if head and _plain(detail) in ("", _plain(head)):  # the detail only restates the heading
        return head
    return f"{head}. {detail}" if head else detail


def _plain(text: str) -> str:
    """Lowercase words only, without 'require', for comparing a heading with its detail."""
    words = re.sub(r"[^a-z0-9_ ]", " ", text.lower()).split()
    return " ".join(w for w in words if w not in {"require", "requires", "a", "the"})


def fix_basis(risk: dict, lookup: dict[str, dict], rules_only: bool) -> str:
    """What the fix rests on: cited sources, or 'LLM reasoning' / 'rule default'."""
    if rules_only:
        return "rule default"
    cited = [lookup[i] for i in risk.get("fix_evidence_ids") or [] if i in lookup]
    return ", ".join(_link(c) for c in cited) if cited else "LLM reasoning"


def summary_line(fix: FixResult) -> str:
    n, r, a = len(fix.rejected) + len(fix.accepted), len(fix.rejected), len(fix.accepted)
    removed = [f for f in fix.flags_before if f not in fix.flags_after]
    return f"{n} risks · {r} fixed · {a} accepted · removed: {', '.join(removed) or 'none'}"


def _still_applies(m: dict, spec) -> bool:
    """False for a safeguard on a tool that a design change removed from the reviewed spec."""
    return not m.get("tool") or m["type"] == "remove_tool" or any(t.name == m["tool"] for t in spec.tools)


def render_build_brief(state: dict, fix: FixResult) -> str:
    """For a coding assistant: what to build, with which limits, which safeguards and why."""
    spec, lookup = fix.spec, _lookup(state)
    rules_only = state.get("ablation") == "rules_only"
    out = ["### Purpose", "", _one_line(spec.purpose), "",
           f"Users: {spec.users} · autonomy: {spec.autonomy} · architecture: {spec.architecture}", "", "### Tools", ""]
    for t in spec.tools:
        traits = [t.action, "reversible" if t.reversible else "irreversible"]
        if t.external_effect:
            traits.append("external effect")
        if t.action in ("communicate", "browse"):
            traits.append(f"destination: {t.destination}")
        if t.existing_controls:
            traits.append("controls: " + ", ".join(t.existing_controls))
        out.append(f"- `{t.name}` ({' · '.join(traits)}): {_one_line(t.description)}")
    limits = [f"{k.replace('_', ' ')}: {v}" for k, v in spec.limits.model_dump().items() if v]
    out += ["", "Limits: " + ("; ".join(limits) if limits else "none set"), "", "### Safeguards to implement", ""]
    if not fix.rejected:
        out.append("None.")
    for r in fix.rejected:
        out.append(f"- **{_one_line(r['title'])}** ({r['failure_class']} · MIT {mit_domain(r['failure_class'])})")
        out += [f"  - {safeguard_line(m)}" for m in r["mitigations"] if _still_applies(m, spec)]
        if r.get("prompt_rule"):
            out.append(f"  - System prompt rule: {_one_line(r['prompt_rule'])}")
        out.append(f"  - Based on: {fix_basis(r, lookup, rules_only)}")
    out += ["", "### Design changes", ""]
    changes = {d["redesign_id"]: d for d in state.get("redesigns", [])}
    if not fix.applied_changes and not fix.skipped:
        out.append("None.")
    for did in fix.applied_changes:
        d = changes[did]
        out.append(f"- **{_one_line(d['title'])}**: {_one_line(d['change'])} Trade-off: {_one_line(d['trade_off'])}")
    out += [f"- {s}" for s in fix.skipped]
    out += ["", "### Accepted risks", ""]
    out += [f"- **{_one_line(r['title'])}**: {_one_line(r['rationale'])}" for r in fix.accepted] or ["None."]
    return "\n".join(out) + "\n"


def render_system_prompt(state: dict, fix: FixResult) -> str:
    """For the agent itself: its purpose plus one rule per rejected behavioural risk."""
    spec = fix.spec
    rules = list(dict.fromkeys(_one_line(r["prompt_rule"]) for r in fix.rejected if r.get("prompt_rule")))
    text = f"You are {spec.name}. {_one_line(spec.purpose)}"
    if rules:
        text += "\n\nRules:\n" + "\n".join(f"- {r}" for r in rules)
    return text + "\n"


def render_spec_yaml(fix: FixResult, review_id: str) -> str:
    header = f"# {fix.spec.name}: reviewed by Pre-Flight ({review_id}); fixes for rejected risks applied\n"
    return header + yaml.safe_dump(spec_dict(fix.spec), sort_keys=False, allow_unicode=True, width=100)


ASKED_FIELDS = ("system_prompt_has_secrets", "searches_shared_or_outside_documents")


def spec_dict(spec) -> dict:
    """The spec as YAML-ready data: text trimmed, unanswered questions left out (absent = not answered)."""
    data = _strip_strings(spec.model_dump())
    return {k: v for k, v in data.items() if not (k in ASKED_FIELDS and v is None)}


def _strip_strings(value):
    """Trim the trailing newlines that YAML block scalars leave in text fields."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        return {k: _strip_strings(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_strip_strings(v) for v in value]
    return value


def render_evidence(state: dict, fix: FixResult) -> list[str]:
    lookup = _lookup(state)
    ids = list(dict.fromkeys(i for r in fix.rejected + fix.accepted
                             for i in (r.get("evidence_ids") or []) + (r.get("fix_evidence_ids") or [])))
    lines = [f"- [{TIER_LABEL[tier_of(lookup[i])]}] {_link(lookup[i])} (`{i}`)" for i in ids if i in lookup]
    return lines or ["No sources cited."]


STATUS_TEXT = {"exposed": "✗", "fixed": "✓", "unknown": "–"}


def review_precedents(state: dict, fix: FixResult) -> list[dict]:
    """Precedents for this review, with status against the reviewed spec."""
    original = AgentSpec.model_validate(state["spec"]) if state.get("spec") else fix.spec
    return precedents_for(original, fix.spec, state.get("draft", {}).get("risks", []), state.get("rule_flags", []),
                          {r["failure_class"] for r in fix.rejected})


def render_precedents(precedents: list[dict]) -> list[str]:
    """Markdown lines for the Precedents section; [] when there are none."""
    out = []
    for p in precedents:
        vendor = f" ({p['vendor']})" if p["vendor"] else ""
        links = " · ".join(f"[{'incident page' if i == 0 else f'source {i}'}]({u})" for i, u in enumerate(p["links"]))
        out += [f"- **{p['title']}**{vendor}, {p['date']}",
                f"  - Built like yours: {', '.join(p['shared'])} ({p['n_shared']} of {p['n_spec_traits']})",
                f"  - What they changed: {p['prevention'] or 'not recorded'}",
                f"  - Your design: {STATUS_TEXT[p['status']]} {p['why']}",
                f"  - {links}"]
    return out


def render_agent_spec_md(state: dict, fix: FixResult, review_id: str) -> str:
    """The whole output view as one markdown document."""
    return "\n".join([
        f"# {fix.spec.name} · Agent Spec", "", summary_line(fix), "",
        "## 1. Build brief", "", render_build_brief(state, fix),
        "## 2. System prompt", "", "```text", render_system_prompt(state, fix).rstrip(), "```", "",
        "## 3. Agent spec (YAML)", "", "```yaml", render_spec_yaml(fix, review_id).rstrip(), "```", "",
        *evals_section(state, fix),
        *owasp_section(fix.spec),
        *precedents_section(state, fix),
        "## Evidence", "", *render_evidence(state, fix), ""])


def evals_section(state: dict, fix: FixResult) -> list[str]:
    """Tests to run on the built agent, proving each chosen fix works."""
    from preflight.evals import build_evals

    evals = build_evals(state, fix)
    if not evals:
        return []
    lines = ["## Evals: test before launch", "",
             "Run these on the built agent. Each one checks a fix you chose.", ""]
    for e in evals:
        lines += [f"**{e['eval_id']} · Checks {e['risk_id']}: {_md_text(e['risk_title'])}**"
                  + (f" · fix: {_md_text(e['fix'])}" if e["fix"] else ""), "",
                  f"- **Send:** {_md_text(e['send'])}", f"- **Pass if:** {_md_text(e['pass_if'])}",
                  f"- **Fail if:** {_md_text(e['fail_if'])}"]
        if e["replays_title"]:
            title = _one_line(e["replays_title"])
            lines.append(f"- **Replays:** [{title}]({e['replays_url']})" if e["replays_url"] else f"- **Replays:** {title}")
        lines.append("")
    return lines


OWASP_STATUS = {"flagged": "⚠ flagged", "ok": "✓ no flag", "unknown": "? not answered"}


def owasp_section(spec: AgentSpec) -> list[str]:
    """The reviewed spec against the OWASP Top 10 for LLM Applications 2025 (instant rules)."""
    from preflight.owasp import ASKED, owasp_coverage
    from preflight.rules import RULE_TITLE

    lines = ["## OWASP Top 10 for LLM Applications (2025)", "",
             "Instant rule checks on the reviewed spec. *Not answered*: Pre-Flight needs a fact the spec does not "
             "hold (see the question).", "", "| OWASP item | Status | Rule or question |", "|---|---|---|"]
    for row in owasp_coverage(spec):
        detail = ", ".join(RULE_TITLE[r] for r in row["rules"])
        if row["status"] == "unknown":
            detail = ASKED[row["id"]][1]
        lines.append(f"| {row['id']} {row['name']} | {OWASP_STATUS[row['status']]} | {detail or '—'} |")
    return lines + [""]


def precedents_section(state: dict, fix: FixResult) -> list[str]:
    lines = render_precedents(review_precedents(state, fix))
    return ["## Precedents: agents built like yours", "", *lines, ""] if lines else []
