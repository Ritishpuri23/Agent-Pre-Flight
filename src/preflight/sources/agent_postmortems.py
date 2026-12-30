"""Agent-postmortems (CC-BY-4.0): the v1 corpus as EvidenceRecords. Labels come from the dataset (no LLM)."""

from __future__ import annotations

from preflight.corpus import EvidenceRecord, content_hash, now_iso

SOURCE_NAME = "agent-postmortems"
PERMALINK_TEMPLATE = "https://swarmproof.github.io/agent-postmortems/{incident_id}/"


def failure_chain(rec: dict) -> str:
    """Ordered causal chain as 'class/subclass → class/subclass'."""
    return " → ".join(f"{fc['class']}/{fc.get('subclass') or '-'}" for fc in rec["failure_classes"])


def record_text(rec: dict) -> str:
    """The embedded text (one incident = one document)."""
    system = rec.get("system") or {}
    tools = ", ".join(system.get("tools") or [])
    return "\n".join([
        f"TITLE: {rec['title']}",
        f"SUMMARY: {rec['summary']}",
        f"SYSTEM: tools={tools}; autonomy={system.get('autonomy_level', 'unknown')}",
        f"FAILURE CHAIN: {failure_chain(rec)}",
        f"TRIGGER: {rec['trigger']}",
        f"ROOT CAUSE: {rec['root_cause']}",
        f"PREVENTION: {rec['prevention']}",
    ])


def to_record(rec: dict, fetched_at: str | None = None) -> EvidenceRecord:
    """One agent-postmortems incident -> EvidenceRecord (ids unchanged)."""
    text = record_text(rec)
    mappings = rec.get("mappings") or {}
    sources = rec.get("sources") or []
    owasp_llm = list(mappings.get("owasp_llm") or [])
    owasp_agentic = list(mappings.get("owasp_agentic") or [])
    return EvidenceRecord(
        evidence_id=rec["incident_id"],
        source="agent_postmortems",
        kind="incident" if rec["incident_type"] == "incident" else "hazard",
        collection="incidents",
        title=rec["title"],
        text=text,
        date=rec["date"],
        url=sources[0]["url"] if sources else "",
        failure_classes=list(dict.fromkeys(fc["class"] for fc in rec["failure_classes"])),
        owasp=owasp_llm + owasp_agentic,
        license="CC-BY-4.0",
        content_hash=content_hash(rec["title"], text),
        fetched_at=fetched_at or now_iso(),
        extra={
            "source_name": SOURCE_NAME,
            "permalink": PERMALINK_TEMPLATE.format(incident_id=rec["incident_id"]),
            "primary_failure_class": rec["primary_failure_class"],
            "incident_type": rec["incident_type"],
            "severity": rec["severity"],
            "reversibility": (rec.get("blast_radius") or {}).get("reversibility", "unknown"),
            "attack_vector": rec["attack_vector"],
            "owasp_llm": owasp_llm,
            "owasp_agentic": owasp_agentic,
            "related_incidents": list(rec.get("related_incidents") or []),
        },
    )


def aiid_cross_refs(incidents: list[dict]) -> dict[int, str]:
    """AIID incident number -> agent-postmortems slug, from external_ids.aiid."""
    out = {}
    for rec in incidents:
        aiid = (rec.get("external_ids") or {}).get("aiid")
        for n in (aiid if isinstance(aiid, list) else [aiid]):
            if n is not None:
                out[int(n)] = rec["incident_id"]
    return out
