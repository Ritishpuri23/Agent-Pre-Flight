"""The `preflight` command line."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

app = typer.Typer(help="Agent Pre-Flight: launch reviews for AI agents, citing real incidents.",
                  no_args_is_help=True)
console = Console()


@app.command("fetch-data")
def fetch_data(version: str = typer.Option("2026.11.2", help="Pinned corpus release.")) -> None:
    """Download the agent-postmortems incident export."""
    from preflight import ingest

    n = ingest.fetch(version)
    console.print(f"Saved {n} incidents (corpus {version})")


@app.command("build-index")
def build_index(
    force: bool = typer.Option(False, "--force", help="Rebuild even if an index exists."),
    include_misuse: bool = typer.Option(False, "--include-misuse",
                                        help="Keep autonomous-misuse records."),
    corpus: str = typer.Option("v1", "--corpus",
                               help="v1 (agent-postmortems), v1_5 (+ AI Incident Database), v2 (+ arXiv + patterns)."),
) -> None:
    """Embed incidents and build the hybrid search index."""
    from preflight import ingest

    with console.status("Embedding incidents (first run downloads the embedding model)..."):
        m = ingest.build_index(include_misuse=include_misuse, force=force, corpus=corpus)
    if m.get("skipped"):
        console.print(f"Index already exists ({m['doc_count']} incidents, {m['embeddings']}). "
                      "Use --force to rebuild.")
        return
    note = f"excluded {m['excluded_misuse']} autonomous-misuse" if not include_misuse else "misuse included"
    by_source = ", ".join(f"{k}: {v}" for k, v in m["by_source"].items())
    console.print(f"Indexed {m['doc_count']} incidents ({note}) · corpus {corpus} · {by_source}")


class LazyLabeller:
    """Builds the small model only if a cache miss actually needs it; counts real LLM calls."""

    def __init__(self, max_concurrency: int = 4):
        self.max_concurrency, self.calls = max_concurrency, 0

    def label_items(self, items):
        from preflight.llm import SmallModelLabeller

        lab = SmallModelLabeller(max_concurrency=self.max_concurrency)
        out = lab.label_items(items)
        self.calls += lab.calls
        return out


def _labelling_guard(fn):
    """Turn a systemic labelling failure into a one-line message (progress so far stays cached)."""
    import functools

    @functools.wraps(fn)
    def wrapper(*a, **k):
        from preflight.llm import LabellingUnavailable

        try:
            return fn(*a, **k)
        except LabellingUnavailable as e:
            console.print(f"[red]Labelling stopped:[/red] {e}\nLabels finished so far are cached; rerun when fixed.")
            raise typer.Exit(code=1)
    return wrapper


@app.command("ingest-aiid")
@_labelling_guard
def ingest_aiid(
    max_concurrency: int = typer.Option(4, help="Parallel labelling calls."),
    accept_near_duplicates: bool = typer.Option(
        False, "--accept-near-duplicates",
        help="Mark every pair left in data/index/v1_5/near_duplicates.csv as the same event, then rebuild v1_5."),
) -> None:
    """Add the agent-related subset of the AI Incident Database to the v1_5 index."""
    import os

    from preflight import ingest
    from preflight.config import CACHE_DIR, get_embeddings
    from preflight.sources import aiid

    if accept_near_duplicates:
        n = aiid.accept_near_duplicates(ingest.index_dir_for("v1_5") / "near_duplicates.csv",
                                        CACHE_DIR / "aiid_records.jsonl")
        with console.status("Rebuilding the v1_5 index..."):
            m = ingest.build_index(force=True, corpus="v1_5")
        console.print(f"Marked {n} near-duplicate(s); v1_5 now has {m['doc_count']} documents · {m['by_source']}")
        return

    url = os.getenv("PREFLIGHT_AIID_SNAPSHOT_URL", "").strip()
    if not url:
        console.print("[red]Set PREFLIGHT_AIID_SNAPSHOT_URL in .env[/red] (newest .tar.bz2 link from "
                      "https://incidentdatabase.ai/research/snapshots/).")
        raise typer.Exit(code=2)

    labeller = LazyLabeller(max_concurrency)

    with console.status("Fetching, filtering, labelling and indexing AIID incidents..."):
        f = aiid.run_ingest(url, labeller=labeller, embeddings=get_embeddings(),
                            incidents=ingest.load_raw()["incidents"], v1_index_dir=ingest.index_dir_for("v1"),
                            v15_index_dir=ingest.index_dir_for("v1_5"), cache_dir=CACHE_DIR)
    console.print(f"fetched {f['fetched']:,} → new {f['new']:,} → keyword {f['keyword']:,} → "
                  f"relevant {f['relevant']:,} → upserted {f['upserted']:,}")
    console.print(f"  LLM labels this run: {labeller.calls} · cross-ref duplicates: {f['cross_ref_duplicates']} · "
                  f"near-duplicates auto-marked: {f['near_dup_auto']}, to skim: {f['near_dup_review']}")


@app.command()
def search(
    query: str = typer.Argument(..., help="Free-text query."),
    k: int = typer.Option(5, "-k", help="Number of hits."),
    exclude: Optional[list[str]] = typer.Option(None, "--exclude", help="Incident ids to drop."),
) -> None:
    """Hybrid search over the incident index."""
    from rich.table import Table

    from preflight.retrieval import HybridRetriever

    hits = HybridRetriever.load().search(query, k=k, exclude=set(exclude or []))
    table = Table(title=f"Top {len(hits)} for: {query}", show_lines=True)
    for col in ("#", "Incident", "Class", "Type", "Severity", "RRF"):
        table.add_column(col)
    for rank, h in enumerate(hits, start=1):
        table.add_row(str(rank), f"[bold]{h.incident_id}[/bold]\n{h.title}", h.primary_failure_class,
                      "happened" if h.incident_type == "incident" else "demonstrated",
                      h.severity, f"{h.score:.4f}")
    console.print(table)


@app.command()
def describe(
    text: str = typer.Argument(..., help="What the agent is for, who uses it, and what it can do."),
    out: Path = typer.Option(..., "-o", "--out", help="Where to write the drafted spec (YAML)."),
    force: bool = typer.Option(False, "--force", help="Overwrite an existing file."),
) -> None:
    """Draft an agent spec from a plain-words description (one LLM call). Check it, then run `review`."""
    from preflight import llm
    from preflight.describe import describe_to_yaml
    from preflight.schemas import SpecError

    if out.exists() and not force:
        console.print(f"[red]{out} already exists.[/red] Use --force to overwrite it.")
        raise typer.Exit(code=1)
    try:
        yaml_text = describe_to_yaml(llm.LLMBackend(), text)
    except SpecError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=2)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml_text)
    console.print(yaml_text)
    console.print(f"[green]Wrote {out}.[/green] Check the assumptions, then: [bold]preflight review {out}[/bold]")


@app.command()
def scan(spec: Path = typer.Argument(..., exists=True, dir_okay=False)) -> None:
    """Run the deterministic rules on an agent spec (no LLM)."""
    from rich.table import Table

    from preflight.rules import scan as run_rules
    from preflight.schemas import SpecError, load_spec

    try:
        agent = load_spec(spec.read_text())
    except SpecError as e:
        console.print(f"[red]{spec}: {e}[/red]")
        raise typer.Exit(code=2)
    from preflight.facts import guessed_paths, guessed_rule_ids
    from preflight.owasp import ASKED, RULE_OWASP, owasp_coverage

    flags = run_rules(agent)
    on_guess = guessed_rule_ids(agent, guessed_paths(spec.read_text()))
    if flags:
        table = Table(title=f"{agent.name}: {len(flags)} rule flag(s)", show_lines=True)
        for col in ("OWASP", "Rule", "Failure class", "Tools", "Why"):
            table.add_column(col)
        for f in flags:
            cls = f"{f.failure_class}/{f.subclass}" if f.subclass else f.failure_class
            owasp = RULE_OWASP[f.rule_id] + (" (guessed)" if f.rule_id in on_guess else "")
            table.add_row(owasp, f"[bold]{f.rule_id}[/bold]", cls, ", ".join(f.tools) or "—",
                          f.reason)
        console.print(table)
    else:
        console.print(f"[green]{agent.name}: no rule flags.[/green]")
    for row in owasp_coverage(agent):
        if row["status"] == "unknown":
            field, question = ASKED[row["id"]]
            console.print(f"[yellow]{row['id']} {row['name']}: not answered.[/yellow] {question} "
                          f"(set {field}: true or false in the spec)")


@app.command()
def review(
    spec: Path = typer.Argument(..., exists=True, dir_okay=False),
    thread_id: Optional[str] = typer.Option(None, "--thread-id", help="Defaults to <spec-name>-<timestamp>."),
    no_fresh: bool = typer.Option(False, "--no-fresh", help="Leave out the newest items from the last fresh scan."),
) -> None:
    """Run a full interactive review of an agent spec."""
    from preflight import review_cli

    review_cli.start_review(spec, thread_id, include_fresh=not no_fresh)


@app.command()
def resume(thread_id: str = typer.Argument(...)) -> None:
    """Resume a paused review."""
    from preflight import review_cli

    review_cli.resume_review(thread_id)


@app.command("list")
def list_runs() -> None:
    """List review threads and their status."""
    from preflight import review_cli

    review_cli.list_reviews()



@app.command("ingest-arxiv")
@_labelling_guard
def ingest_arxiv(
    since: str = typer.Option(None, help="YYYY-MM-DD (default: window_start in arxiv_queries.yaml)."),
    until: str = typer.Option(None, help="YYYY-MM-DD (default: today). Same window = cached pages, 0 API calls."),
    max_label: int = typer.Option(1500, "--max-label", help="Label at most this many new papers this run."),
    max_concurrency: int = typer.Option(8, help="Parallel labelling calls."),
) -> None:
    """Add agent-security papers from arXiv (CC0 metadata) and the curated patterns to the v2 index."""
    from preflight import ingest
    from preflight.sources import arxiv

    since = since or str(arxiv.load_queries()["window_start"])
    labeller = LazyLabeller(max_concurrency)
    client = arxiv.ArxivClient()
    with console.status("Querying arXiv (≥ 3 s between calls), filtering and labelling..."):
        f = arxiv.run_ingest(since=since, until=until, max_label=max_label, labeller=labeller, client=client)
    with console.status("Embedding new items into the v2 index..."):
        m = ingest.upsert_corpus("v2", seed="v1_5")
    console.print(f"arXiv {f['window']}: fetched {f['fetched']:,} → new {f['new']:,} → keyword {f['keyword']:,} → "
                  f"relevant {f['relevant']:,}" + (f" (deferred {f['deferred']:,}: rerun to label)" if f["deferred"]
                                                   else ""))
    console.print(f"  API calls: {f['api_calls']} · LLM labels: {labeller.calls} · embedded now: {m['upserted']} · removed: {m['removed']} · "
                  f"papers kept so far: {f['by_collection']}")
    console.print(f"  v2 index: {m['doc_count']} documents · {m['by_source']}")


@app.command("ingest-openalex")
@_labelling_guard
def ingest_openalex(
    since: str = typer.Option(None, help="YYYY-MM-DD (default: window_start in openalex_queries.yaml)."),
    until: str = typer.Option(None, help="YYYY-MM-DD (default: today). Same window = cached pages, 0 API calls."),
    max_label: int = typer.Option(1500, "--max-label", help="Label at most this many new papers this run."),
    max_concurrency: int = typer.Option(16, help="Parallel labelling calls."),
) -> None:
    """Add venue papers (journals, conferences) from OpenAlex (CC0) that arXiv doesn't cover to the v2 index."""
    from preflight import ingest
    from preflight.sources import openalex

    since = since or str(openalex.load_queries()["window_start"])
    labeller = LazyLabeller(max_concurrency)
    client = openalex.OpenAlexClient()
    try:
        with console.status("Querying OpenAlex (sequential, cached), filtering and labelling..."):
            f = openalex.run_ingest(since=since, until=until, max_label=max_label, labeller=labeller, client=client)
    except openalex.BudgetExhausted as e:
        console.print(f"[yellow]{e}[/yellow]")
        raise typer.Exit(code=1)
    with console.status("Embedding new items into the v2 index..."):
        m = ingest.upsert_corpus("v2", seed="v1_5")
    console.print(f"OpenAlex {f['window']} ({'own key' if f['keyed'] else 'shared keyless budget'}): "
                  f"fetched {f['fetched']:,} → new {f['new']:,} → not on arXiv {f['new'] - f['duplicates']:,} → "
                  f"keyword {f['keyword']:,} → relevant {f['relevant']:,}"
                  + (f" (deferred {f['deferred']:,}: rerun to label)" if f["deferred"] else ""))
    console.print(f"  API calls: {f['api_calls']} · LLM labels: {labeller.calls} · embedded now: {m['upserted']} · "
                  f"removed: {m['removed']}")
    console.print(f"  v2 index: {m['doc_count']} documents · {m['by_source']}")


@app.command("fresh-scan")
@_labelling_guard
def fresh_scan(
    days: int = typer.Option(90, help="Look-back for a source with nothing held yet; otherwise fetch since its newest item."),
    max_label: int = typer.Option(1500, "--max-label", help="Label at most this many new papers per source."),
    max_concurrency: int = typer.Option(8, help="Parallel labelling calls."),
) -> None:
    """Fetch only what's new from the named sources and add it to the v2 index (labelled "new")."""
    from preflight import fresh

    labeller = LazyLabeller(max_concurrency)
    with console.status("Fresh scan: fetching new items, labelling, embedding..."):
        result = fresh.run_default_scan(days, labeller, max_label)
    for line in fresh.funnel_lines(result):
        console.print(line)
    console.print(f"  LLM labels this run: {labeller.calls}")


if __name__ == "__main__":
    app()
