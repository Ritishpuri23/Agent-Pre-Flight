"""Write evals/reports/summary.md from the results_<ablation>.json files.

    python -m evals.report
"""

from __future__ import annotations

import json
from pathlib import Path

from evals.metrics import aggregate, by_class, case_metrics

REPORTS_DIR = Path(__file__).parent / "reports"
ABLATIONS = ["rules_only", "llm_only", "full"]


def load_runs(reports_dir: Path = REPORTS_DIR) -> dict[str, dict]:
    runs = {}
    for ab in ABLATIONS:
        p = reports_dir / f"results_{ab}.json"
        if p.exists():
            runs[ab] = json.loads(p.read_text())
    return runs


CORPUS_RUNS = [  # (column label, results file) for the corpus comparison
    ("v1, no time travel", "results_full_no_time_travel.json"),
    ("v1", "results_full.json"),
    ("v1.5 (+AIID)", "results_full_v1_5.json"),
    ("v2 (+arXiv, patterns)", "results_full_v2.json"),
]


def load_corpus_runs(reports_dir: Path = REPORTS_DIR) -> dict[str, dict]:
    return {label: json.loads((reports_dir / f).read_text())
            for label, f in CORPUS_RUNS if (reports_dir / f).exists()}


def corpus_table(runs: dict[str, dict]) -> list[str]:
    """Same golden set and model, different evidence index."""
    aggs = {k: aggregate(v["results"]) for k, v in runs.items()}
    cols = list(runs)
    rows = [
        ("primary class in top 3", lambda a: _count(a["primary_hit@3"], a["n"])),
        ("retrieval hit (same-class incident retrieved)", lambda a: _count(a["retrieval_hit"], a["n"])),
        ("risks with valid citation", lambda a: f"{100 * a['cited_share']:.0f}%"),
        ("evidence items per risk", lambda a: f"{a['evidence_per_risk']:.2f}"),
        ("tokens per review", lambda a: f"{a['tokens_per_review']:,.0f}"),
    ]
    out = ["| Metric | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for name, fn in rows:
        out.append(f"| {name} | " + " | ".join(fn(aggs[c]) if aggs[c]["n"] else "–" for c in cols) + " |")
    return out


def corpus_class_table(runs: dict[str, dict]) -> list[str]:
    """Per primary class: top-3 hits and retrieval hits for each corpus."""
    cols = list(runs)
    per = {c: by_class(runs[c]["results"]) for c in cols}
    classes = sorted({k for p in per.values() for k in p}, key=lambda k: (-max(p.get(k, {}).get("n", 0)
                                                                              for p in per.values()), k))
    out = ["| Primary class | N | " + " | ".join(f"{c}: top-3 / retrieved" for c in cols) + " |",
           "|---|---|" + "---|" * len(cols)]
    for k in classes:
        n = max(per[c].get(k, {}).get("n", 0) for c in cols)
        cells = [f"{per[c].get(k, {}).get('hit@3', '–')} / {per[c].get(k, {}).get('retrieval_hit', '–')}"
                 for c in cols]
        out.append(f"| {k} | {n} | " + " | ".join(cells) + " |")
    return out


def _count(x: int, n: int) -> str:
    return f"{x} / {n} ({100 * x / n:.0f}%)" if n else "–"


def comparison_table(aggs: dict[str, dict]) -> list[str]:
    cols = [a for a in ABLATIONS if a in aggs]
    llm_cols = {"llm_only", "full"}
    rows = [
        ("primary class in top 3", lambda a, ab: _count(a["primary_hit@3"], a["n"])),
        ("primary class anywhere", lambda a, ab: _count(a["primary_hit_any"], a["n"])),
        ("chain recall", lambda a, ab: f"{a['chain_recall']:.2f}"),
        ("retrieval hit", lambda a, ab: _count(a["retrieval_hit"], a["n"]) if ab == "full" else "–"),
        ("risks per review", lambda a, ab: f"{a['risks_per_review']:.1f}"),
        ("risks with valid citation", lambda a, ab: f"{100 * a['cited_share']:.0f}%" if ab == "full" else "–"),
        ("invalid citations in first draft",
         lambda a, ab: str(a["first_draft_citation_errors"]) if ab in llm_cols else "–"),
        ("tokens / seconds per review",
         lambda a, ab: f"{a['tokens_per_review']:,.0f} / {a['seconds_per_review']:.1f}s" if ab in llm_cols else "–"),
    ]
    out = ["| Metric | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for name, fn in rows:
        out.append(f"| {name} | " + " | ".join(fn(aggs[c], c) if aggs[c]["n"] else "–" for c in cols) + " |")
    return out


def class_table(runs: dict[str, dict]) -> list[str]:
    cols = [a for a in ABLATIONS if a in runs]
    per = {ab: by_class(runs[ab]["results"]) for ab in cols}
    classes = sorted({c for p in per.values() for c in p}, key=lambda c: (-max(p.get(c, {}).get("n", 0)
                                                                              for p in per.values()), c))
    out = ["| Primary class | N | " + " | ".join(f"{c} top-3" for c in cols) + " |",
           "|---|---|" + "---|" * len(cols)]
    for cls in classes:
        n = max(per[c].get(cls, {}).get("n", 0) for c in cols)
        out.append(f"| {cls} | {n} | " + " | ".join(str(per[c].get(cls, {}).get("hit@3", "–")) for c in cols) + " |")
    return out


def miss_lists(full: dict) -> list[str]:
    """Candidate cases for the written failure analyses (full pipeline misses)."""
    retrieval, reasoning = [], []
    for r in full["results"]:
        if r.get("error"):
            continue
        m = case_metrics(r)
        if m["primary_hit@3"]:
            continue
        line = (f"- `{r['incident_id']}`: labelled **{r['labels']['primary_failure_class']}**, top 3 = "
                f"{', '.join(x['failure_class'] for x in r['risks'][:3]) or '—'}")
        (reasoning if m["retrieval_hit"] else retrieval).append(line)
    return (["**Retrieval misses** (no retrieved incident shares the primary class):", ""] + (retrieval or ["- none"])
            + ["", "**Reasoning misses** (the evidence was there; the draft did not rank it in the top 3):", ""]
            + (reasoning or ["- none"]))


def render(runs: dict[str, dict], analysis: str = "", corpus_runs: dict[str, dict] | None = None,
           corpus_notes: str = "") -> str:
    aggs = {ab: aggregate(run["results"]) for ab, run in runs.items()}
    any_run = next(iter(runs.values()))
    n_cases = max(a["n"] + a.get("errors", 0) for a in aggs.values())
    unreviewed = any(run.get("include_unreviewed") for run in runs.values())
    out = ["# Backtest summary", "",
           "Question: *before this agent launched, would Pre-Flight have flagged the failure that actually happened?*",
           "",
           f"- Golden cases: **{n_cases}** (human-reviewed: {any_run.get('n_reviewed', 0)})",
           f"- Model: `{runs.get('full', runs.get('llm_only', any_run)).get('model') or '—'}`",
           "- Leakage controls: leave-one-out retrieval (self + related_incidents), time travel (only evidence "
           "dated before the incident), a near-duplicate guard (cosine > 0.92 to the incident's own text), "
           "anonymised specs, pinned corpus, rules written before the golden set."]
    if unreviewed:
        out += ["", "> ⚠ Some cases were run before a human reviewed their spec (`--include-unreviewed`). "
                    "Treat these numbers as provisional."]
    errs = {ab: a.get("errors", 0) for ab, a in aggs.items() if a.get("errors")}
    if errs:
        out += ["", "Cases that errored and are excluded: " + ", ".join(f"{k}: {v}" for k, v in errs.items())]
    out += ["", "## Comparison", ""] + comparison_table(aggs)
    out += ["", "With N ≈ 30–35, one case moves a rate by about 3 points, so read the counts, not just the "
                "percentages.", "", "## Per-class breakdown (primary class in top 3)", ""] + class_table(runs)
    if corpus_runs and len(corpus_runs) > 1:
        out += ["", "## Corpus comparison: does more data help?", "",
                "Full pipeline, same golden set and model; only the evidence index changes.", ""]
        out += corpus_table(corpus_runs) + ["", "Per class (top-3 hits / cases where a same-class incident "
                                                "was retrieved):", ""] + corpus_class_table(corpus_runs)
        if corpus_notes.strip():
            out += ["", corpus_notes.strip()]
    if "full" in runs:
        out += ["", "## Misses in the full pipeline", ""] + miss_lists(runs["full"])
    if analysis.strip():
        out += ["", analysis.strip()]
    out.append("")
    return "\n".join(out)


def main() -> None:
    runs = load_runs()
    if not runs:
        raise SystemExit("No results yet. Run python -m evals.run_eval --ablation <name> first.")
    analysis_path = REPORTS_DIR / "analysis.md"
    analysis = analysis_path.read_text() if analysis_path.exists() else ""
    notes_path = REPORTS_DIR / "corpus_notes.md"
    notes = notes_path.read_text() if notes_path.exists() else ""
    out = REPORTS_DIR / "summary.md"
    out.write_text(render(runs, analysis, load_corpus_runs(), notes))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
