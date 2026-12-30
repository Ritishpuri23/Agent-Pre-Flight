"""Run the backtest for one ablation.

    python -m evals.run_eval --ablation rules_only
    python -m evals.run_eval --ablation llm_only
    python -m evals.run_eval --ablation full --max-concurrency 2
    python -m evals.run_eval --ablation full --corpus v1_5

Each golden case runs in eval mode (auto-accept, no interrupt) with its own thread. Leakage controls
for retrieval: leave-one-out exclude_ids, time travel (only evidence dated before the incident,
`as_of = incident_date`), and a near-duplicate guard (evidence with cosine > 0.92 to the incident's
own text is excluded: the same event can sit in another database under another id).
Results go to evals/reports/results_<ablation>[_<corpus>].json; finished cases are skipped on a
re-run (use --force to redo them).
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from langgraph.checkpoint.memory import InMemorySaver

from evals.split import split_of
from preflight.codegen import RULE_BONUS
from preflight.config import DATA_DIR
from preflight.graph import build_graph
from preflight.rules import RULE_CLASS

GOLDEN_DIR = Path(__file__).parent / "golden"
REPORTS_DIR = Path(__file__).parent / "reports"


def load_golden(include_unreviewed: bool, golden_dir: Path = GOLDEN_DIR) -> list[dict]:
    """Golden cases, sorted by id. Unreviewed cases are skipped unless asked for."""
    cases = [yaml.safe_load(p.read_text()) for p in sorted(golden_dir.glob("*.yaml"))]
    return [c for c in cases if include_unreviewed or c.get("reviewed")]


NEAR_DUP_THRESHOLD = 0.92


def results_path(ablation: str, tag: str = "") -> Path:
    return REPORTS_DIR / f"results_{ablation}{('_' + tag) if tag else ''}.json"


def summarize_state(case: dict, state: dict, seconds: float) -> dict:
    """The parts of the final graph state that metrics and the report need."""
    from preflight.codegen import rank_risks

    risks = rank_risks(state.get("draft", {}).get("risks", []), state.get("rule_flags", []))
    return {
        "incident_id": case["incident_id"],
        "labels": case["labels"],
        "risks": [{k: r[k] for k in ("risk_id", "title", "failure_class", "subclass", "score", "evidence_ids")}
                  for r in risks],
        "rule_flags": [f["rule_id"] for f in state.get("rule_flags", [])],
        "evidence": [{"incident_id": e["incident_id"], "all_classes": e["all_classes"]}
                     for e in state.get("evidence", [])],
        "first_draft_citation_errors": state.get("first_draft_citation_errors"),
        "draft_attempts": state.get("draft_attempts", 0),
        "unverified_risk_ids": state.get("unverified_risk_ids", []),
        "tokens": sum(u.get("total_tokens", 0) for u in state.get("usage", {}).values()),
        "seconds": round(seconds, 2),
        "as_of": state.get("as_of"),
        "near_dup_excluded": case.get("near_dup_excluded", {}),
    }


def incident_texts(raw_path: Path | None = None) -> dict[str, str]:
    """incident_id -> the text the index embeds for it (used by the near-duplicate guard)."""
    from preflight import ingest

    raw = ingest.load_raw(raw_path) if raw_path else ingest.load_raw()
    return {r["incident_id"]: ingest.to_document(r).page_content for r in raw["incidents"]}


def leakage_controls(case: dict, retriever, texts: dict[str, str], time_travel: bool = True) -> dict:
    """exclude_ids (+ near-duplicates of the incident itself) and as_of for one case."""
    near = {}
    if retriever is not None and case["incident_id"] in texts:
        near = {i: s for i, s in retriever.near_duplicates(texts[case["incident_id"]], NEAR_DUP_THRESHOLD).items()
                if i not in case["exclude_ids"]}
    return {"exclude_ids": sorted({*case["exclude_ids"], *near}), "near_dup_excluded": near,
            "as_of": str(case.get("incident_date") or "") if time_travel else ""}


def run_case(app, case: dict, ablation: str, controls: dict | None = None, tag: str = "") -> dict:
    """Run one golden case to the end; never raises (errors are recorded)."""
    controls = controls or {"exclude_ids": case["exclude_ids"], "near_dup_excluded": {}, "as_of": ""}
    case = {**case, "near_dup_excluded": controls["near_dup_excluded"]}
    cfg = {"configurable": {"thread_id": f"eval-{ablation}{('-' + tag) if tag else ''}-{case['incident_id']}"}}
    inp = {"spec_yaml": yaml.safe_dump(case["spec"], sort_keys=False, allow_unicode=True), "mode": "eval",
           "ablation": ablation, "exclude_ids": controls["exclude_ids"], "as_of": controls["as_of"]}
    t0 = time.perf_counter()
    try:
        state = app.invoke(inp, cfg)
    except Exception as e:
        return {"incident_id": case["incident_id"], "labels": case["labels"], "error": f"{type(e).__name__}: {e}"}
    return summarize_state(case, state, time.perf_counter() - t0)


def build_app(ablation: str, corpus: str = "v1"):
    """Graph with only the dependencies this ablation needs; outputs go under data/ (gitignored)."""
    backend = retriever = None
    if ablation != "rules_only":
        from preflight.llm import LLMBackend

        backend = LLMBackend()
    if ablation == "full":
        from preflight.retrieval import HybridRetriever

        retriever = HybridRetriever.load(corpus=corpus)
    runs = DATA_DIR / "eval_runs" / (ablation if corpus == "v1" else f"{ablation}_{corpus}")
    return build_graph(backend, retriever, InMemorySaver(), runs_dir=runs), backend, retriever


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ablation", choices=["rules_only", "llm_only", "full"], required=True)
    ap.add_argument("--max-concurrency", type=int, default=1)
    ap.add_argument("--include-unreviewed", action="store_true",
                    help="also run cases a human has not reviewed yet (report says so)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N cases (smoke test)")
    ap.add_argument("--force", action="store_true", help="re-run cases that already have a result")
    ap.add_argument("--split", choices=["tune", "heldout", "all"], default="all",
                    help="tune: cases used to adjust prompts; heldout: cases only used to report accuracy")
    ap.add_argument("--tag", default="", help="suffix for the results file, e.g. tune1")
    ap.add_argument("--corpus", choices=["v1", "v1_5", "v2"], default="v1", help="evidence index (full ablation only)")
    ap.add_argument("--no-time-travel", action="store_true",
                    help="allow evidence dated after the incident (old v1 behaviour)")
    args = ap.parse_args(argv)
    tag = "" if args.corpus == "v1" else args.corpus
    if args.tag:
        tag = f"{tag}_{args.tag}" if tag else args.tag

    cases = load_golden(args.include_unreviewed)
    if args.split != "all":
        cases = [c for c in cases if split_of(c["incident_id"]) == args.split]
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        raise SystemExit("No golden cases. Build them, review them (reviewed: true), or pass --include-unreviewed.")

    path = results_path(args.ablation, tag)
    previous = {} if args.force or not path.exists() else {
        r["incident_id"]: r for r in json.loads(path.read_text())["results"] if not r.get("error")}
    todo = [c for c in cases if c["incident_id"] not in previous]
    print(f"{args.ablation}: {len(cases)} case(s), {len(todo)} to run")

    app, backend, retriever = build_app(args.ablation, args.corpus)
    texts = incident_texts() if retriever is not None else {}
    controls = {c["incident_id"]: leakage_controls(c, retriever, texts, not args.no_time_travel) for c in todo}
    results = dict(previous)
    with ThreadPoolExecutor(max_workers=max(1, args.max_concurrency)) as pool:
        for res in pool.map(lambda c: run_case(app, c, args.ablation, controls[c["incident_id"]], tag), todo):
            results[res["incident_id"]] = res
            mark = "✗ " + res["error"][:120] if res.get("error") else \
                f"✓ top3={[r['failure_class'] for r in res['risks'][:3]]}"
            print(f"  {res['incident_id']}: {mark}")

    ordered = [results[c["incident_id"]] for c in cases if c["incident_id"] in results]
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "ablation": args.ablation,
        "corpus": args.corpus if args.ablation == "full" else None,
        "time_travel": args.ablation == "full" and not args.no_time_travel,
        "near_dup_threshold": NEAR_DUP_THRESHOLD if args.ablation == "full" else None,
        "model": getattr(backend, "model_id", None),
        "include_unreviewed": args.include_unreviewed,
        "n_reviewed": sum(1 for c in cases if c.get("reviewed")),
        "split": args.split,
        "rule_bonus": RULE_BONUS,
        "rule_classes": RULE_CLASS,
        "results": ordered,
    }, indent=2) + "\n")
    errors = sum(1 for r in ordered if r.get("error"))
    print(f"Wrote {path} ({len(ordered)} results, {errors} error(s))")


if __name__ == "__main__":
    main()
