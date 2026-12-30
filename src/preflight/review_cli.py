"""Interactive CLI review: run the graph, pause at human_review, prompt per risk, resume.

The pause is a checkpoint in runs/checkpoints.db, so Ctrl+C (or a crash) at the prompt
loses nothing: `preflight resume <thread_id>` picks up the same interrupt.
"""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import typer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from preflight.config import checkpoint_db, runs_dir
from preflight.render import safeguard_line
from preflight.corpus import TIER_LABEL, TIERS, tier_counts, tier_of
from preflight.ingest import index_dir_for
from preflight.graph import build_graph
from preflight.schemas import ReviewResponse, RiskDecision, SpecError, load_spec

console = Console()


# ---------- App construction ----------

def open_app(with_llm: bool = True, with_retriever: bool = True):
    """Compile the graph with a SQLite checkpointer; load only the dependencies needed."""
    runs_dir().mkdir(parents=True, exist_ok=True)
    saver = SqliteSaver(sqlite3.connect(checkpoint_db(), check_same_thread=False))
    backend = retriever = None
    if with_llm:
        from preflight.llm import LLMBackend

        backend = LLMBackend()
    if with_retriever:
        from preflight.retrieval import HybridRetriever

        with console.status("Loading incident index..."):
            retriever = HybridRetriever.load()
    manifest_path = index_dir_for() / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    return build_graph(backend, retriever, saver, runs_dir=runs_dir(), index_manifest=manifest), backend


def cfg_for(thread_id: str) -> dict:
    """LangGraph config for a thread."""
    return {"configurable": {"thread_id": thread_id}}


def default_thread_id(spec_name: str) -> str:
    """'<spec-name>-<UTC timestamp>' in a filesystem-safe form."""
    slug = re.sub(r"[^a-z0-9]+", "-", spec_name.lower()).strip("-") or "review"
    base = f"{slug}-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    tid, n = base, 2
    while (runs_dir() / tid).exists():            # two reviews in the same second must not share a thread
        tid, n = f"{base}-{n}", n + 1
    return tid


def write_meta(thread_id: str, spec_path: Path | str, spec_name: str, model_id: str | None,
               ablation: str = "full") -> None:
    """runs/<thread_id>/meta.json, written when a review starts (read by `preflight list`)."""
    d = runs_dir() / thread_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps({
        "thread_id": thread_id, "spec_path": str(spec_path), "spec_name": spec_name, "model": model_id,
        "ablation": ablation,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2))


# ---------- Streaming ----------

NODE_LABELS = {
    "load_spec": "Parsed spec", "rule_scan": "Ran deterministic rules",
    "profile_capabilities": "Profiled tool capabilities (LLM)", "retrieve_evidence": "Found similar incidents and research",
    "retrieve_defenses": "Found defense patterns", "draft_risks": "Drafted risks and fixes (LLM)",
    "validate_draft": "Checked every citation", "propose_redesigns": "Proposed design changes (LLM)",
    "rules_to_draft": "Turned rule flags into risks", "human_review": "Recorded your decisions",
    "auto_accept": "Auto-decided (eval)", "generate_outputs": "Built the Agent Spec",
}


def run_stream(app, inp, cfg: dict) -> None:
    """Stream graph updates, printing one line per finished node; stops at an interrupt or END."""
    for chunk in app.stream(inp, cfg, stream_mode="updates"):
        for node, update in chunk.items():
            if node == "__interrupt__":
                continue
            extra = ""
            if node == "rule_scan":
                extra = f" — {len(update.get('rule_flags', []))} flag(s)"
            elif node == "retrieve_evidence":
                extra = f" — {len(update.get('evidence', []))} incident(s)"
            elif node == "draft_risks":
                extra = f" — {len(update['draft']['risks'])} risk(s), attempt {update['draft_attempts']}"
            elif node == "validate_draft" and update.get("validation_errors"):
                extra = f" — {len(update['validation_errors'])} problem(s)"
                if not update.get("unverified_risk_ids"):
                    extra += ", retrying"
            console.print(f"[green]✓[/green] {NODE_LABELS.get(node, node)}{extra}")


# ---------- Rendering ----------

def render_flags(flags: list[dict]) -> None:
    """Rule flags as a Rich table."""
    if not flags:
        console.print("[green]No rule flags.[/green]")
        return
    t = Table(title="Deterministic rule flags", show_lines=False)
    from preflight.owasp import RULE_OWASP

    for col in ("OWASP", "Rule", "Class", "Tools"):
        t.add_column(col)
    for f in flags:
        cls = f"{f['failure_class']}/{f['subclass']}" if f.get("subclass") else f["failure_class"]
        t.add_row(RULE_OWASP.get(f["rule_id"], "—"), f["rule_id"], cls, ", ".join(f["tools"]) or "—")
    console.print(t)


def _fix_basis(risk: dict) -> str:
    """Where the fix comes from: cited titles, or 'LLM reasoning' / 'rule default'."""
    if risk.get("fix_evidence"):
        return "; ".join(e["title"] for e in risk["fix_evidence"])
    return risk.get("fix_source", "LLM reasoning")


def render_risk(rank: int, risk: dict, unverified: set[str]) -> None:
    """A single risk card with evidence and proposed mitigations."""
    cls = f"{risk['failure_class']}/{risk['subclass']}" if risk.get("subclass") else risk["failure_class"]
    badge = " [yellow]⚠ unverified[/yellow]" if risk["risk_id"] in unverified else ""
    lines = [
        f"[dim]{cls} · MIT {risk.get('mit_domain', '')} · likelihood {risk['likelihood']} · "
        f"impact {risk['impact']} · score {risk['score']}"
        f" · tools: {', '.join(risk['affected_tools']) or '—'}[/dim]",
        "", escape(risk["rationale"]), "",
    ]
    if risk["evidence"]:
        lines.append(f"[bold]Evidence[/bold] [dim]({tier_counts(risk['evidence'])})[/dim]")
        for e in sorted(risk["evidence"], key=lambda e: TIERS.index(tier_of(e))):
            kind = TIER_LABEL[tier_of(e)]
            via = f" [dim]({escape(e['source_name'])})[/dim]" if e.get("source_name") else ""
            lines.append(f"  • \\[{kind}] {escape(e['title'])}{via}\n    [link={e['permalink']}]{e['permalink']}[/link]")
    else:
        lines.append("[dim]No cited incident.[/dim]")
    lines.append(f"[bold]Proposed fix[/bold] [dim](based on: {escape(_fix_basis(risk))})[/dim]")
    lines += [f"  • {escape(safeguard_line(m))}" for m in risk["mitigations"]]
    if risk.get("prompt_rule"):
        lines.append(f"  • System prompt rule: {escape(risk['prompt_rule'])}")
    for d in risk.get("design_changes", []):
        removes = f" (removes {', '.join(d['flags_removed'])})" if d.get("flags_removed") else ""
        lines.append(f"  • Design change {d['redesign_id']}: {escape(d['change'])}{removes}")
    console.print(Panel("\n".join(lines), title=f"#{rank}  {risk['risk_id']}  {escape(risk['title'])}{badge}",
                        title_align="left"))


# ---------- Prompting ----------

def prompt_decision(risk: dict) -> RiskDecision:
    """One keypress: Enter / r = reject (apply the fix), a = accept the risk."""
    while True:
        raw = Prompt.ask(f"{risk['risk_id']}  [R]eject = fix it  /  [a]ccept risk", default="r").strip().lower()
        if raw in ("r", "reject", "a", "accept"):
            return RiskDecision(risk_id=risk["risk_id"], decision="accept" if raw.startswith("a") else "reject")
        console.print("[red]Type r (fix it) or a (accept the risk).[/red]")


def collect_response(payload: dict) -> ReviewResponse:
    """Render the interrupt payload and collect one decision per risk."""
    render_flags(payload["rule_flags"])
    unverified = set(payload.get("unverified", []))
    for rank, risk in enumerate(payload["risks"], start=1):
        render_risk(rank, risk, unverified)
    if payload.get("error"):
        console.print(f"[red bold]Previous submission rejected:[/red bold] [red]{payload['error']}[/red]")
    return ReviewResponse(decisions=[prompt_decision(r) for r in payload["risks"]])


STATUS_MARK = {"exposed": "[red]✗ [/red]", "fixed": "[green]✓ [/green]", "unknown": "[dim]– [/dim]"}


def render_precedents(precedents: list[dict]) -> None:
    """Real agents built like this one, before the per-risk questions."""
    if not precedents:
        return
    console.print("\n[bold]Precedents: agents built like yours[/bold]")
    for p in precedents:
        vendor = f" ({escape(p['vendor'])})" if p["vendor"] else ""
        console.print(f"  • [bold]{escape(p['title'])}[/bold]{vendor}, {escape(p['date'])}")
        console.print(f"    Built like yours: {escape(', '.join(p['shared']))}", style="dim")
        console.print(f"    What they changed: {escape(p['prevention'] or 'not recorded')}")
        console.print(f"    Your design: {STATUS_MARK[p['status']]}{escape(p['why'])}")
        console.print(f"    {escape(p['links'][0])}", style="dim")


def _show_precedents(values: dict, payload: dict) -> None:
    from preflight.precedents import precedents_for
    from preflight.schemas import AgentSpec

    spec = AgentSpec.model_validate(values["spec"])
    render_precedents(precedents_for(spec, spec, payload["risks"], payload["rule_flags"], set()))


def review_loop(app, thread_id: str) -> None:
    """While the thread is paused at an interrupt: show it, collect decisions, resume."""
    cfg = cfg_for(thread_id)
    try:
        shown = False
        while (state := app.get_state(cfg)).interrupts:
            if not shown:
                _show_precedents(state.values, state.interrupts[0].value)
                shown = True
            resp = collect_response(state.interrupts[0].value)
            run_stream(app, Command(resume=resp.model_dump()), cfg)
    except (KeyboardInterrupt, EOFError):
        console.print(f"\n[yellow]Paused.[/yellow] Resume later with: [bold]preflight resume {thread_id}[/bold]")
        raise typer.Exit(code=130)
    finish(app, thread_id)


def finish(app, thread_id: str) -> None:
    """Report the outcome of a finished thread."""
    values = app.get_state(cfg_for(thread_id)).values
    outputs = values.get("outputs", {})
    if not outputs:
        console.print("[red]Review stopped before writing outputs.[/red]")
        raise typer.Exit(code=1)
    counts: dict[str, int] = {}
    for d in values.get("decisions", []):
        counts[d["decision"]] = counts.get(d["decision"], 0) + 1
    console.print(f"[bold green]Review complete[/bold green] ({thread_id}): "
                  + ", ".join(f"{n} {k}" for k, n in sorted(counts.items())))
    summary = Path(outputs["agent_spec_md"]).read_text().splitlines()[2] if outputs.get("agent_spec_md") else ""
    if summary:
        console.print(f"  {summary}")
    console.print(f"  [bold]Agent Spec:[/bold] {outputs.get('agent_spec_md', '')}")
    for name in ("system_prompt_md", "spec_reviewed_yaml", "guardrails_py"):
        if outputs.get(name):
            console.print(f"  [dim]{name}: {outputs[name]}[/dim]")
    usage = values.get("usage", {})
    if usage:
        total = sum(u.get("total_tokens", 0) for u in usage.values())
        console.print(f"  tokens: {total:,} ({', '.join(usage)})")


# ---------- Commands ----------

def start_review(spec_path: Path, thread_id: str | None, include_fresh: bool = True) -> None:
    """`preflight review <spec.yaml>`."""
    text = spec_path.read_text()
    try:
        spec = load_spec(text)
    except SpecError as e:
        console.print(f"[red]{spec_path}: {e}[/red]")
        raise typer.Exit(code=2)
    thread_id = thread_id or default_thread_id(spec.name)
    app, backend = open_app()
    if app.get_state(cfg_for(thread_id)).values:
        console.print(f"[red]Thread {thread_id} already exists.[/red] Use `preflight resume {thread_id}`.")
        raise typer.Exit(code=1)
    write_meta(thread_id, spec_path, spec.name, backend.model_id)
    console.print(f"Reviewing [bold]{spec.name}[/bold] · thread [bold]{thread_id}[/bold] · model {backend.model_id}")
    try:
        run_stream(app, {"spec_yaml": text, "mode": "interactive", "ablation": "full",
                         "include_fresh": include_fresh}, cfg_for(thread_id))
    except KeyboardInterrupt:
        console.print(f"\n[yellow]Interrupted.[/yellow] Resume with: preflight resume {thread_id}")
        raise typer.Exit(code=130)
    review_loop(app, thread_id)


def resume_review(thread_id: str) -> None:
    """`preflight resume <thread_id>`: continue a paused (or crashed) review."""
    app, _ = open_app(with_llm=True, with_retriever=False)
    state = app.get_state(cfg_for(thread_id))
    if not state.values:
        console.print(f"[red]No review named {thread_id}.[/red] Run `preflight list`.")
        raise typer.Exit(code=1)
    if not state.next:
        finish(app, thread_id)
        return
    if not state.interrupts:
        # Crashed mid-run (not at the review pause): continue from the last checkpoint.
        # Any step before the review may need the retriever (evidence, defenses) or, through the graph's
        # wiring, the redesign step; rebuild the full graph.
        app, _ = open_app()
        run_stream(app, None, cfg_for(thread_id))
    review_loop(app, thread_id)


def plain_status(app, thread_id: str) -> str:
    """Status of a thread from its latest checkpoint, as plain text."""
    state = app.get_state(cfg_for(thread_id))
    if not state.values:
        return "not started"
    if state.interrupts:
        return "awaiting review"
    if not state.next:
        return "done" if state.values.get("outputs") else "stopped"
    return f"interrupted at {', '.join(state.next)}"


STATUS_STYLE = {"awaiting review": "yellow", "done": "green"}


def thread_status(app, thread_id: str) -> str:
    """plain_status with Rich colour markup for the CLI table."""
    s = plain_status(app, thread_id)
    return f"[{STATUS_STYLE[s]}]{s}[/{STATUS_STYLE[s]}]" if s in STATUS_STYLE else s


def list_reviews() -> None:
    """`preflight list`: threads from runs/*/meta.json with their status."""
    metas = sorted(runs_dir().glob("*/meta.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not metas:
        console.print("No reviews yet. Start one with `preflight review <spec.yaml>`.")
        return
    app, _ = open_app(with_llm=False, with_retriever=False)
    t = Table(title="Reviews")
    for col in ("Thread", "Agent", "Started (UTC)", "Status"):
        t.add_column(col)
    for p in metas:
        m = json.loads(p.read_text())
        t.add_row(m["thread_id"], m["spec_name"], m["created_at"].replace("+00:00", ""),
                  thread_status(app, m["thread_id"]))
    console.print(t)
