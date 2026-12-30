"""Deterministic backtest metrics. Inputs are the per-case result dicts from run_eval."""

from __future__ import annotations

from statistics import mean


def risk_classes(result: dict) -> list[str]:
    """Failure classes of the ranked risks, in rank order."""
    return [r["failure_class"] for r in result.get("risks", [])]


def case_metrics(result: dict) -> dict:
    """Metrics for one golden case."""
    primary = result["labels"]["primary_failure_class"]
    chain = set(result["labels"]["chain"])
    classes = risk_classes(result)
    evidence_ids = {e["incident_id"] for e in result.get("evidence", [])}
    risks = result.get("risks", [])
    return {
        "primary_hit@3": primary in classes[:3],
        "primary_hit_any": primary in classes,
        "chain_recall": len(chain & set(classes)) / len(chain) if chain else 0.0,
        "retrieval_hit": any(primary in e.get("all_classes", []) for e in result.get("evidence", [])),
        "n_risks": len(risks),
        "n_cited": sum(1 for r in risks if any(i in evidence_ids for i in r.get("evidence_ids", []))),
        "evidence_per_risk": (sum(len(r.get("evidence_ids", [])) for r in risks) / len(risks)) if risks else 0.0,
        "first_draft_citation_errors": result.get("first_draft_citation_errors") or 0,
        "tokens": result.get("tokens", 0),
        "seconds": result.get("seconds", 0.0),
    }


def aggregate(results: list[dict]) -> dict:
    """Summary over all successfully completed cases (errors are counted separately)."""
    ok = [r for r in results if not r.get("error")]
    per = [case_metrics(r) for r in ok]
    n = len(per)
    total_risks = sum(m["n_risks"] for m in per)
    if n == 0:
        return {"n": 0, "errors": len(results)}
    return {
        "n": n,
        "errors": len(results) - n,
        "primary_hit@3": sum(m["primary_hit@3"] for m in per),
        "primary_hit_any": sum(m["primary_hit_any"] for m in per),
        "chain_recall": mean(m["chain_recall"] for m in per),
        "retrieval_hit": sum(m["retrieval_hit"] for m in per),
        "risks_per_review": total_risks / n,
        "cited_share": (sum(m["n_cited"] for m in per) / total_risks) if total_risks else 0.0,
        "evidence_per_risk": mean(m["evidence_per_risk"] for m in per),
        "first_draft_citation_errors": sum(m["first_draft_citation_errors"] for m in per),
        "tokens_per_review": mean(m["tokens"] for m in per),
        "seconds_per_review": mean(m["seconds"] for m in per),
    }


def by_class(results: list[dict]) -> dict[str, dict]:
    """Counts per labelled primary class: {class: {"n": .., "hit@3": .., "retrieval_hit": ..}}."""
    out: dict[str, dict] = {}
    for r in results:
        if r.get("error"):
            continue
        cls = r["labels"]["primary_failure_class"]
        slot = out.setdefault(cls, {"n": 0, "hit@3": 0, "retrieval_hit": 0})
        m = case_metrics(r)
        slot["n"] += 1
        slot["hit@3"] += m["primary_hit@3"]
        slot["retrieval_hit"] += m["retrieval_hit"]
    return dict(sorted(out.items(), key=lambda kv: (-kv[1]["n"], kv[0])))
