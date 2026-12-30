"""Agent Pre-Flight — a design companion for building AI agents.

Run:  streamlit run app/streamlit_app.py

A review workspace in four steps: describe the agent you're building; confirm what Pre-Flight understood
and assumed (edit the description to correct it); review the risks, one call per risk (fix it or accept
it); get one Agent Spec back. Reviews are LangGraph checkpoints in runs/checkpoints.db, so they survive a
restart; the description behind each review is saved next to it.
"""

from __future__ import annotations

import html
import json
import os
import sqlite3
from pathlib import Path

import streamlit as st
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from preflight.config import checkpoint_db, runs_dir
from preflight.corpus import TIER_LABEL, tier_of
from preflight.graph import build_graph
from preflight.ingest import index_dir_for
from preflight.agent_spec import apply_fixes
from preflight.precedents import precedents_for
from preflight.evals import build_evals
from preflight.render import eval_card_html, md_safe, review_precedents, safeguard_line
from preflight.review_cli import NODE_LABELS, default_thread_id, write_meta
from preflight.facts import NOT_SURE, apply_answers, guessed_paths, questions_for
from preflight.owasp import ASKED, RULE_OWASP, owasp_coverage, owasp_id_for
from preflight.rules import RULE_TITLE, scan
from preflight.schemas import AgentSpec, SpecError, load_spec

st.set_page_config(page_title="Agent Pre-Flight", page_icon="🛫", layout="wide",
                   initial_sidebar_state="expanded")
st.html(f"<style>{(Path(__file__).parent / 'style.css').read_text()}</style>")

CHOICES = ["Reject (fix it)", "Accept risk"]


# ---------- Resources (one SQLite connection per DB path) ----------

@st.cache_resource
def get_saver(db_path: str) -> SqliteSaver:
    """A single checkpointer connection, shared across reruns."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(db_path, check_same_thread=False))


@st.cache_resource
def get_graph(db_path: str, runs: str, with_llm: bool):
    """Compiled graph. The LLM backend and retriever load only when needed."""
    backend = retriever = None
    if with_llm:
        from preflight.llm import LLMBackend
        from preflight.retrieval import HybridRetriever

        backend, retriever = LLMBackend(), HybridRetriever.load()
    return build_graph(backend, retriever, get_saver(db_path), runs_dir=Path(runs), index_manifest=read_manifest())


def graph_for(ablation: str):
    """The graph for a thread: quick-check threads never need the LLM."""
    return get_graph(str(checkpoint_db()), str(runs_dir()), ablation != "rules_only")


def read_manifest() -> dict | None:
    p = index_dir_for() / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else None


def cfg(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def list_threads() -> list[dict]:
    """runs/*/meta.json, newest first."""
    metas = sorted(runs_dir().glob("*/meta.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [json.loads(p.read_text()) for p in metas]


def thread_meta(thread_id: str) -> dict:
    p = runs_dir() / thread_id / "meta.json"
    return json.loads(p.read_text()) if p.exists() else {"thread_id": thread_id, "ablation": "full"}


def run_with_progress(app, inp, thread_id: str, label: str) -> bool:
    """Stream graph steps into one status box. Returns False if a step raised."""
    with st.status(label, expanded=True) as status:
        try:
            for chunk in app.stream(inp, cfg(thread_id), stream_mode="updates"):
                for node in chunk:
                    if node != "__interrupt__":
                        status.write(f"✓ {NODE_LABELS.get(node, node)}")
        except Exception as e:  # LLM/gateway errors: the thread is checkpointed, so it can continue later
            status.update(label="Stopped with an error", state="error")
            st.session_state.run_error = f"{type(e).__name__}: {e}"
            return False
        status.update(label="Done", state="complete", expanded=False)
    st.session_state.run_error = ""
    return True


# ---------- Small HTML pieces ----------

def chip(text: str, kind: str = "src", tip: str = "") -> str:
    title = f' title="{html.escape(tip)}"' if tip else ""
    return f'<span class="pf-chip pf-{kind}"{title}>{html.escape(str(text))}</span>'


def label(text: str) -> None:
    st.html(f'<div class="pf-label">{html.escape(text)}</div>')


def link(item: dict) -> str:
    url = item.get("permalink") or item.get("url") or ""
    title = html.escape(" ".join(str(item.get("title", "")).split()))
    return f'<a href="{html.escape(url)}" target="_blank">{title}</a>' if url else title


def when(meta: dict) -> str:
    """'29 Dec 2026, 15:54' from a run's created_at."""
    from datetime import datetime

    try:
        return datetime.fromisoformat(meta.get("created_at", "")).strftime("%d %b %Y, %H:%M")
    except ValueError:
        return "earlier"


def short_when(meta: dict) -> str:
    """'29 Dec, 15:54' for the history list."""
    from datetime import datetime

    try:
        return datetime.fromisoformat(meta.get("created_at", "")).strftime("%d %b, %H:%M")
    except ValueError:
        return ""


def flag_name(rule_id: str) -> str:
    """'LLM06 · Irreversible actions without approval'."""
    title = RULE_TITLE.get(rule_id, rule_id)
    return f"{RULE_OWASP[rule_id]} · {title}" if rule_id in RULE_OWASP else title


def flag_chips(flags: list[dict]) -> str:
    return " ".join(chip(flag_name(f["rule_id"]), "flag", f.get("reason", "")) for f in flags) \
        or chip("no rule flags", "ok")


# ---------- Review: one card per risk ----------

def render_risk_card(risk: dict, key: str, unverified: set[str]) -> None:
    with st.container(border=True):
        chips = [chip(f"impact {risk['impact']}", risk["impact"]), chip(f"likelihood {risk['likelihood']}", "src"),
                 chip(f"MIT {risk['mit_domain']}", "mit"), chip(risk["failure_class"].replace("-", " "), "src")]
        if oid := owasp_id_for(risk["failure_class"], risk.get("subclass")):
            chips.insert(2, chip(f"OWASP {oid}", "mit"))
        if risk["risk_id"] in unverified:
            chips.append(chip("citations repaired", "medium"))
        st.markdown(" ".join(chips), unsafe_allow_html=True)
        st.html(f'<div class="pf-title">{html.escape(risk["risk_id"])} · {html.escape(risk["title"])}</div>')
        st.markdown(md_safe(" ".join(risk["rationale"].split())))

        left, right = st.columns(2, gap="large")
        with left:
            label("Why we think so")
            if risk["evidence"]:
                items = "".join(f"<li>{chip(TIER_LABEL[tier_of(e)], 'src')}{link(e)}</li>" for e in risk["evidence"])
                st.html(f'<ul class="pf-ev" style="padding-left:1rem;margin:0">{items}</ul>')
            else:
                st.html('<div class="pf-muted">No matching incident; based on the agent\'s design.</div>')
        with right:
            label("Proposed fix")
            lines = [safeguard_line(m) for m in risk["mitigations"]]
            if risk.get("prompt_rule"):
                lines.append(f"System prompt rule: {risk['prompt_rule']}")
            for d in risk.get("design_changes", []):
                removes = f" (removes {', '.join(d['flags_removed'])})" if d.get("flags_removed") else ""
                lines.append(f"Design change: {d['change']}{removes}")
            st.markdown("\n".join(f"- {md_safe(' '.join(x.split()))}" for x in lines))
            basis = ", ".join(link(e) for e in risk.get("fix_evidence", [])) or html.escape(risk["fix_source"])
            st.markdown(f'<div class="pf-muted pf-ev">Based on: {basis}</div>', unsafe_allow_html=True)
        st.radio("Your call", CHOICES, key=key, horizontal=True)


STATUS_CHIP = {"exposed": ("Same weak spot", "critical"), "fixed": ("Protected", "ok"), "unknown": ("Not covered by rules", "src")}


LIVE_NOTE = "The status updates as you choose Reject or Accept below."
FINAL_NOTE = "Status against the reviewed spec."


def render_precedents(precedents: list[dict], note: str = LIVE_NOTE) -> None:
    """Real agents built like this one: what happened, what they changed, and whether this design is exposed."""
    if not precedents:
        return
    with st.container(border=True):
        st.markdown('<div class="pf-title">Precedents: agents built like yours</div>'
                    f'<div class="pf-muted">Real incidents from the agent-postmortems library. {note}</div>',
                    unsafe_allow_html=True)
        for p in precedents:
            label, kind = STATUS_CHIP[p["status"]]
            vendor = f" · {html.escape(p['vendor'])}" if p["vendor"] else ""
            links = " · ".join(f'<a href="{html.escape(u)}" target="_blank">{"incident page" if i == 0 else f"source {i}"}</a>'
                               for i, u in enumerate(p["links"]))
            st.markdown(
                f'{chip(label, kind)} **{md_safe(html.escape(p["title"]))}**'
                f'<span class="pf-muted">{vendor} · {html.escape(p["date"])}</span>  \n'
                f'<span class="pf-muted">Built like yours: {html.escape(", ".join(p["shared"]))}</span>  \n'
                f'What they changed: {md_safe(html.escape(p["prevention"] or "not recorded"))}  \n'
                f'Your design: {md_safe(html.escape(p["why"]))}  \n<span class="pf-ev">{links}</span>',
                unsafe_allow_html=True)


def current_decisions(thread_id: str, risks: list[dict]) -> list[dict]:
    """The decisions as the radios stand now (Reject until changed)."""
    return [{"risk_id": r["risk_id"],
             "decision": "accept" if st.session_state.get(f"dec-{thread_id}-{r['risk_id']}") == CHOICES[1]
             else "reject"} for r in risks]


def render_review(app, thread_id: str, payload: dict, values: dict) -> None:
    risks = payload["risks"]
    by_impact = {k: sum(r["impact"] == k for r in risks) for k in ("critical", "high", "medium", "low")}
    st.html('<div class="pf-summary">' + "".join(
        f'<div class="pf-stat"><b>{v}</b><span>{k} impact</span></div>' for k, v in by_impact.items() if v)
        + f'<div class="pf-stat"><b>{len(payload["rule_flags"])}</b><span>rule flags</span></div></div>')
    st.markdown(f'<div class="pf-muted">Rule flags: {flag_chips(payload["rule_flags"])}</div>',
                unsafe_allow_html=True)
    st.markdown("For each risk: **Reject** applies the proposed fix, **Accept** keeps the risk as it is. "
                "Everything is set to *Reject* until you change it.")
    if payload.get("error"):
        st.error(payload["error"])
    original = AgentSpec.model_validate(values["spec"])
    decisions = current_decisions(thread_id, risks)
    fix = apply_fixes(original, risks, decisions, values.get("redesigns", []))
    render_precedents(precedents_for(original, fix.spec, risks, payload["rule_flags"],
                                     {r["failure_class"] for r in fix.rejected}))
    unverified = set(payload.get("unverified", []))
    for r in risks:
        render_risk_card(r, f"dec-{thread_id}-{r['risk_id']}", unverified)
    if st.button("Build agent spec", type="primary"):
        decisions = current_decisions(thread_id, risks)
        run_with_progress(app, Command(resume={"decisions": decisions}), thread_id, "Building the Agent Spec…")
        st.rerun()                      # on failure too, so the error shows at the top straight away


# ---------- Output: the Agent Spec ----------

def section(md: str, start: str, end: str | None) -> str:
    body = md.split(start, 1)[1]
    return (body.split(end, 1)[0] if end else body).strip()


def unfence(text: str) -> str:
    lines = text.strip().splitlines()
    return "\n".join(lines[1:-1]) if lines and lines[0].startswith("```") else text


def render_evals(evals: list[dict]) -> None:
    """Tests to run on the built agent, one card each: what to send, pass/fail, the risk and fix it checks."""
    if not evals:
        return
    with st.container(border=True):
        st.markdown('<div class="pf-title">Evals: test before launch</div><div class="pf-muted">Run these on the '
                    'built agent. Each one checks a fix you chose.</div>', unsafe_allow_html=True)
        for e in evals:
            st.markdown(eval_card_html(e), unsafe_allow_html=True)


def render_output(values: dict) -> None:
    out = values["outputs"]
    md = Path(out["agent_spec_md"]).read_text()
    review = json.loads(Path(out["review_json"]).read_text())
    fixed = sum(d["decision"] == "reject" for d in review["decisions"])
    removed = [f for f in review["flags_before"] if f not in review["flags_after"]]
    st.markdown("### Agent Spec")
    st.html('<div class="pf-summary">'
            f'<div class="pf-stat"><b>{len(review["decisions"])}</b><span>risks reviewed</span></div>'
            f'<div class="pf-stat"><b>{fixed}</b><span>fixed</span></div>'
            f'<div class="pf-stat"><b>{len(review["decisions"]) - fixed}</b><span>accepted</span></div>'
            f'<div class="pf-stat"><b>{len(removed)}</b><span>rule flags removed</span></div></div>')
    if removed:
        st.html(f'<div class="pf-muted">Removed: {" ".join(chip(RULE_TITLE.get(f, f), "ok") for f in removed)}</div>')

    parts = [
        ("1 · Build brief", "Paste into a coding assistant (Claude Code, Cursor) to build the agent.",
         section(md, "## 1. Build brief", "## 2. System prompt"), "markdown", "build_brief.md"),
        ("2 · System prompt", "Use as the agent's system prompt.",
         unfence(section(md, "## 2. System prompt", "## 3. Agent spec (YAML)")), "text", "system_prompt.md"),
        ("3 · Agent spec (YAML)", "The reviewed spec; run it through Pre-Flight again after changes.",
         unfence(section(md, "## 3. Agent spec (YAML)", "\n## ")), "yaml", "spec.reviewed.yaml"),
    ]
    for title, hint, body, lang, fname in parts:
        with st.container(border=True):
            head, btn = st.columns([4, 1])
            head.markdown(f"**{title}**  \n<span class='pf-muted'>{hint}</span>", unsafe_allow_html=True)
            btn.download_button("Download", body, file_name=fname, key=f"dl-{fname}", width="stretch")
            st.code(body, language=lang, wrap_lines=True, height=420 if lang == "yaml" else "content")
    fix = apply_fixes(AgentSpec.model_validate(values["spec"]), values.get("draft", {}).get("risks", []),
                      values.get("decisions", []), values.get("redesigns", []))
    render_evals(build_evals(values, fix))
    render_precedents(review_precedents(values, fix), note=FINAL_NOTE)
    with st.expander("Evidence cited"):
        st.markdown(section(md, "## Evidence", None))
    with st.expander("Guardrail code (guardrails.py)"):
        code = Path(out["guardrails_py"]).read_text()
        st.download_button("Download guardrails.py", code, file_name="guardrails.py", key="dl-guardrails")
        st.code(code, language="python")


# ---------- Describe -> confirm: the workspace before a review ----------

SUGGESTIONS = [
    ("Shop support bot",
     "A support assistant for our online shop. Customers chat with it; it looks up orders, issues refunds "
     "and emails customers."),
    ("Coding agent",
     "A coding agent for our engineering team. It reads issues and the repo, runs shell commands and tests, "
     "and pushes branches. It also reads web pages for documentation."),
    ("Inbox assistant",
     "An assistant that reads an executive's inbox, summarises threads, drafts replies and sends approved "
     "emails. It can search the company drive."),
]
STEPS = ["Describe", "Confirm", "Review risks", "Agent Spec"]
ACTION_TEXT = {"read": "reads", "write": "writes", "delete": "deletes", "execute": "runs code",
               "communicate": "sends messages", "transact": "moves money", "browse": "browses the web"}
AUTONOMY_TEXT = {"suggest": "suggests only", "human-in-the-loop": "a human approves each step",
                 "supervised-autonomous": "acts on its own, supervised", "fully-autonomous": "fully autonomous"}


def render_steps(current: int) -> None:
    """The step bar: ① Describe — ② Confirm — ③ Review risks — ④ Agent Spec."""
    items = []
    for i, name in enumerate(STEPS, start=1):
        state = "done" if i < current else "current" if i == current else "todo"
        items.append(f'<div class="pf-step {state}">{i}</div><div class="pf-step-name {state}">{name}</div>')
    st.markdown('<div class="pf-steps">' + '<div class="pf-step-line"></div>'.join(
        f'<div class="pf-step-item">{x}</div>' for x in items) + "</div>", unsafe_allow_html=True)


def description_path(thread_id: str) -> Path:
    return runs_dir() / thread_id / "description.json"


def load_description(thread_id: str) -> str:
    p = description_path(thread_id)
    return json.loads(p.read_text()).get("description", "") if p.exists() else ""


def draft_spec(description: str) -> None:
    """Draft the spec from the description (one LLM call, validated, retried)."""
    from preflight import llm
    from preflight.describe import describe_to_yaml

    draft = {"description": description, "yaml": "", "error": ""}
    try:
        with st.spinner("Drafting the agent spec…"):
            draft["yaml"] = describe_to_yaml(llm.LLMBackend(), description)
    except Exception as e:  # noqa: BLE001 - shown to the person
        draft["error"] = f"Pre-Flight couldn't turn that description into a spec: {e}"
    st.session_state.spec_draft = draft
    st.session_state.pop("draft_edit", None)
    clear_answers()


def assumptions_of(yaml_text: str) -> list[str]:
    return [line.split(":", 1)[1].strip() for line in yaml_text.splitlines() if line.startswith("# assumed:")]


def render_describe(draft: dict) -> None:
    """① The agent description: always editable; examples fill it, the button drafts the spec."""
    if not draft["yaml"]:
        st.markdown('<div class="pf-hero"><h1>What agent are you building?</h1><p>Describe it in a few sentences: '
                    'who uses it, what it can do, and what data it touches. Pre-Flight drafts a spec, checks it '
                    'against real agent failures and proposes a fix for each risk.</p></div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.text_area("Agent description", key="description", height=120,
                     placeholder="A support assistant for our online shop. Customers chat with it; it looks up "
                                 "orders, issues refunds and emails customers.")
        left, right = st.columns([3, 1], vertical_alignment="center")
        with left:
            cols = st.columns(len(SUGGESTIONS))
            for i, (col, (title, text)) in enumerate(zip(cols, SUGGESTIONS)):
                col.button(title, key=f"suggest-{i}", type="tertiary", icon=":material/lightbulb:",
                           on_click=lambda t=text: st.session_state.update(description=t))
        described = st.session_state.get("description", "").strip()
        label_text = "Update agent spec" if draft["yaml"] else "Draft agent spec"
        if right.button(label_text, key="draft", type="primary", width="stretch"):
            if not described:
                st.warning("Describe your agent first, or start from one of the examples.")
            else:
                draft_spec(described)
                st.rerun()


def render_confirm(draft: dict) -> None:
    """② What Pre-Flight understood: the agent, its tools, the assumptions to check, an instant rule check."""
    if draft["error"]:
        st.error(draft["error"])
        return
    base = st.session_state.get("draft_edit", draft["yaml"])
    if st.session_state.get("answers_base") != base:      # the YAML changed: it wins over earlier answers
        clear_answers()
        st.session_state.answers_base = base
    yaml_text, questions = base, []
    try:
        load_spec(base)
        guessed = guessed_paths(base)
        answers = {k[5:]: v for k, v in st.session_state.items()
                   if str(k).startswith("fact-") and not str(k).endswith("-n")}
        numbers = {k[5:-2]: v for k, v in st.session_state.items() if str(k).startswith("fact-") and str(k).endswith("-n")}
        yaml_text = apply_answers(base, answers, numbers)
        spec = load_spec(yaml_text)
        # Asked on the answered spec, so one answer can make another fact matter; answered ones stay.
        questions = questions_for(spec, guessed, keep={p for p, v in answers.items() if v != NOT_SURE})
    except SpecError as e:
        st.error(f"The spec has a problem: {e}")
        spec = None
    st.markdown('<div class="pf-section">What Pre-Flight understood</div>', unsafe_allow_html=True)
    if spec:
        facts = [chip("customers / public" if spec.users != "internal" else "internal users", "src"),
                 chip(AUTONOMY_TEXT[spec.autonomy], "src")]
        if spec.answers_policy_questions:
            facts.append(chip("answers policy questions", "src"))
        if spec.can_make_commitments:
            facts.append(chip("can make commitments", "src"))
        if spec.untrusted_inputs:
            facts.append(chip(f"reads outside text: {', '.join(spec.untrusted_inputs)}", "medium"))
        rows = "".join(
            f"<tr><td><code>{html.escape(t.name)}</code></td><td>{html.escape(' '.join(t.description.split()))}</td>"
            f"<td>{html.escape(ACTION_TEXT[t.action])}</td><td>{'yes' if t.reversible else '<b>no</b>'}</td>"
            f"<td>{'yes' if t.external_effect else 'no'}</td>"
            f"<td>{html.escape(', '.join(t.existing_controls) or '—')}</td></tr>" for t in spec.tools)
        data = ", ".join(f"{d.name} ({d.sensitivity})" for d in spec.data_sources) or "none stated"
        st.markdown(
            f'<div class="pf-understood"><div class="pf-title">{html.escape(spec.name)}</div>'
            f'<div class="pf-purpose">{html.escape(" ".join(spec.purpose.split()))}</div>'
            f'<div>{" ".join(facts)}</div>'
            f'<table class="pf-table"><thead><tr><th>Tool</th><th>What it does</th><th>Kind</th><th>Can undo</th>'
            f'<th>Leaves the company</th><th>Controls</th></tr></thead><tbody>{rows}</tbody></table>'
            f'<div class="pf-muted">Data: {html.escape(data)}</div></div>', unsafe_allow_html=True)
    if spec:
        render_owasp(spec, guessed_paths(yaml_text))
        render_questions(questions)
    assumed = assumptions_of(base)
    if assumed:
        items = "".join(f"<li>{html.escape(a)}</li>" for a in assumed)
        st.markdown(f'<div class="pf-assume"><b>Other guesses</b> · If one is wrong, edit the description '
                    f'above and press <b>Update agent spec</b>.<ul>{items}</ul></div>', unsafe_allow_html=True)
    left, right = st.columns([3, 1], vertical_alignment="center")
    with left.expander("Edit the spec directly (YAML)"):
        st.caption("Editing here starts the questions over from this text. The spec that will be reviewed, with "
                   "your answers applied, is below.")
        st.text_area("Spec (YAML)", value=draft["yaml"], height=380, key="draft_edit", label_visibility="collapsed")
        st.code(yaml_text, language="yaml")
    if right.button("Run Pre-Flight review", type="primary", width="stretch", disabled=spec is None):
        start_review(yaml_text, draft["description"])


OWASP_CHIP = {"flagged": ("flagged", "critical"), "guessed": ("flagged (guessed)", "medium"),
              "ok": ("no flag", "ok"), "unknown": ("not answered", "medium")}


def clear_answers() -> None:
    for key in [k for k in st.session_state if str(k).startswith("fact-")]:
        st.session_state.pop(key, None)
    st.session_state.pop("answers_base", None)


def render_questions(questions: list[dict]) -> None:
    """One question per fact the description did not state, plus the two OWASP facts. Answers apply instantly."""
    answered = sum(st.session_state.get(f"fact-{q['path']}", q["current"]) != NOT_SURE for q in questions)
    with st.container(border=True):
        st.markdown(f"**Questions to confirm ({answered} of {len(questions)} answered)** · facts your "
                    "description did not state. Until you answer, Pre-Flight keeps the safe guess.")
        for q in questions:
            key = f"fact-{q['path']}"
            st.radio(q["question"], q["options"], key=key, horizontal=True, index=q["options"].index(q["current"]))
            if q["asks_number"]:                    # always drawn, so the number survives switching answers
                st.number_input("Tool calls per run", min_value=1, max_value=10_000, step=5, key=f"{key}-n",
                                value=int(q["number_default"]), disabled=st.session_state.get(key) != "Yes")


def render_owasp(spec: AgentSpec, guessed: list[str]) -> None:
    """The instant checks as the OWASP Top 10 (2025), with the two questions only the person can answer."""
    st.markdown('<div class="pf-section">OWASP Top 10 for LLM Applications (2025) · instant check</div>',
                unsafe_allow_html=True)
    rows = []
    for row in owasp_coverage(spec, guessed):
        text, kind = OWASP_CHIP[row["status"]]
        detail = ", ".join(RULE_TITLE[r] for r in row["rules"])
        if row["status"] == "unknown":
            detail = ASKED[row["id"]][1]
        rows.append(f'<tr><td><a href="{row["url"]}" target="_blank">{row["id"]} {html.escape(row["name"])}</a></td>'
                    f'<td>{chip(text, kind)}</td><td>{html.escape(detail) or "—"}</td></tr>')
    st.markdown('<table class="pf-table pf-owasp"><thead><tr><th>OWASP item</th><th>Status</th><th>Why</th></tr>'
                f'</thead><tbody>{"".join(rows)}</tbody></table>', unsafe_allow_html=True)


def start_review(spec_yaml: str, description: str) -> None:
    spec = load_spec(spec_yaml)
    tid = default_thread_id(spec.name)
    write_meta(tid, "described agent", spec.name, os.getenv("PREFLIGHT_MODEL"), ablation="full")
    description_path(tid).write_text(json.dumps({"description": description}, indent=2))
    st.session_state.thread_id = tid
    st.session_state.run_error = ""
    st.session_state.pending_start = {"spec_yaml": spec_yaml, "mode": "interactive", "ablation": "full",
                                      "include_fresh": True}
    st.rerun()


def render_review_description(thread_id: str) -> None:
    """The description behind this review, editable: changing it drafts a revised spec (back to ②)."""
    text = load_description(thread_id)
    if not text:
        return
    with st.expander("Agent description"):
        st.text_area("Agent description", value=text, key=f"review_description-{thread_id}", height=110,
                     label_visibility="collapsed")
        if st.button("Update agent spec", key="revise", type="secondary"):
            revised = st.session_state.get(f"review_description-{thread_id}", text).strip()
            st.session_state.thread_id = None
            st.session_state.description = revised
            draft_spec(revised)
            st.rerun()


def new_draft() -> dict:
    return {"description": "", "yaml": "", "error": ""}


# ---------- Sidebar: new review, history, evidence library ----------

st.session_state.setdefault("thread_id", None)
st.session_state.setdefault("run_error", "")
st.session_state.setdefault("spec_draft", new_draft())
st.session_state.setdefault("description", "")

with st.sidebar:
    st.html('<div class="pf-brand">🛫 Agent Pre-Flight</div>'
            '<div class="pf-tag">Think through your agent\'s risks before you build it.</div>')
    if st.button("New review", icon=":material/add:", width="stretch", key="new"):
        st.session_state.thread_id = None
        st.session_state.spec_draft = new_draft()
        st.session_state.description = ""
        st.session_state.pop("draft_edit", None)
        clear_answers()
        st.session_state.run_error = ""
        st.rerun()
    threads = list_threads()
    if threads:
        st.html('<div class="pf-label" style="margin-top:.8rem">Recent reviews</div>')
        for m in threads[:20]:
            current = m["thread_id"] == st.session_state.thread_id
            if st.button(f"{m['spec_name']} · {short_when(m)}", key=f"open-{m['thread_id']}", width="stretch",
                         type="secondary" if current else "tertiary"):
                st.session_state.thread_id = m["thread_id"]
                st.session_state.run_error = ""
                st.rerun()

    st.divider()
    manifest = read_manifest()
    library = st.expander("Evidence library")
    if manifest:
        library.caption(f"{manifest['doc_count']:,} real incidents, research papers and design patterns.")
    else:
        library.caption("Not built yet: run `preflight fetch-data` and `preflight build-index`.")
    if library.button("Fetch newest items", width="stretch", key="refresh",
                      help="Adds only what's new from agent-postmortems, the AI Incident Database, arXiv and OpenAlex."):
        from preflight import fresh
        from preflight.cli import LazyLabeller

        try:
            with st.spinner("Fetching and labelling new items…"):
                result = fresh.run_default_scan(90, LazyLabeller(8))
        except Exception as e:  # noqa: BLE001 - shown to the user
            library.error(str(e))
        else:
            get_graph.clear()
            library.success("  \n".join(fresh.funnel_lines(result)))


# ---------- Main ----------

tid = st.session_state.thread_id
if not tid:
    draft = st.session_state.spec_draft
    render_steps(2 if draft["yaml"] or draft["error"] else 1)
    render_describe(draft)
    if draft["yaml"] or draft["error"]:
        render_confirm(draft)
    st.stop()

meta = thread_meta(tid)
ablation = meta.get("ablation", "full")
try:
    app = graph_for(ablation)
except Exception as e:  # noqa: BLE001 - a missing evidence library or model configuration
    st.error(f"Pre-Flight can't start the review: {e}. Build the evidence library first "
             "(`preflight fetch-data`, `preflight build-index`) and check the model settings in `.env`.")
    st.stop()

snap = app.get_state(cfg(tid))
done = bool(snap.values) and not snap.next and not snap.interrupts
render_steps(4 if done else 3)
st.markdown(f"## {md_safe(html.escape(meta.get('spec_name', 'Review')))}")
st.caption(f"Reviewed {when(meta)}")
render_review_description(tid)

pending = st.session_state.pop("pending_start", None)
if pending:
    run_with_progress(app, pending, tid, "Reviewing the agent…")
    st.rerun()

if st.session_state.run_error:
    st.error(st.session_state.run_error)

if snap.interrupts:
    render_review(app, tid, snap.interrupts[0].value, snap.values)
elif not snap.values:
    st.info("The review is starting…")
elif not snap.next:
    render_output(snap.values)
else:
    st.warning("This review was interrupted (for example by an error or a restart).")
    if st.button("Continue review", type="primary"):
        run_with_progress(app, None, tid, "Continuing…")
        st.rerun()
