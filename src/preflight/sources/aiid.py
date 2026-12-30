"""AI Incident Database (CC BY-SA 4.0): the agent-related subset of the incidents collection.

Uses ONLY the incidents collection (title + description). Report text is never read: the
snapshot's licence notes that report contents carry their own rights.
"""

from __future__ import annotations

import csv
import re
import tarfile
import urllib.request
from pathlib import Path

from preflight import corpus as corpus_mod
from preflight.config import RAW_DIR
from preflight.corpus import EvidenceRecord, content_hash, now_iso
from preflight.taxonomy import MISUSE_CLASS

SOURCE_NAME = "AI Incident Database"
AIID_DIR = RAW_DIR / "aiid"
CSV_MEMBER = "mongodump_full_snapshot/incidents.csv"
LICENSE_MEMBER = "mongodump_full_snapshot/license.txt"
KEYWORDS = re.compile(
    r"\b(agents?|agentic|autonomous|assistants?|chat ?bots?|copilots?|coding assistants?|tools?|mcp|"
    r"plug-?ins?|browsers?|prompt injections?)\b", re.I)


def download_snapshot(url: str, dest_dir: Path = AIID_DIR) -> Path:
    """Download the weekly .tar.bz2 once (skipped if the file is already there)."""
    dest = dest_dir / url.rsplit("/", 1)[-1]
    if not dest.exists():
        dest_dir.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as f:
            while chunk := resp.read(1 << 20):
                f.write(chunk)
        tmp.rename(dest)
    return dest


def extract_incidents_csv(archive: Path) -> Path:
    """Extract only incidents.csv and license.txt (never the reports collection)."""
    out_dir = archive.parent / "extracted"
    csv_path = out_dir / CSV_MEMBER
    if not csv_path.exists():
        with tarfile.open(archive, "r:bz2") as tar:
            for name in (CSV_MEMBER, LICENSE_MEMBER):
                tar.extract(tar.getmember(name), out_dir, filter="data")
    return csv_path


def read_rows(csv_path: Path) -> list[dict]:
    csv.field_size_limit(10**8)
    with csv_path.open(newline="") as f:
        return list(csv.DictReader(f))


def row_text(title: str, description: str) -> str:
    return f"TITLE: {title}\nSUMMARY: {description}\nSOURCE: {SOURCE_NAME}"


def to_record(row: dict, fetched_at: str | None = None) -> EvidenceRecord:
    """incidents.csv row -> EvidenceRecord (unlabelled: failure_classes filled after labelling)."""
    n = int(row["incident_id"])
    title = " ".join(row["title"].split())
    description = " ".join(row["description"].split())
    text = row_text(title, description)
    url = f"https://incidentdatabase.ai/cite/{n}"
    return EvidenceRecord(
        evidence_id=f"aiid:{n}", source="aiid", kind="incident", collection="incidents",
        title=title, text=text, date=row["date"][:10], url=url, license="CC-BY-SA-4.0",
        content_hash=content_hash(title, text), fetched_at=fetched_at or now_iso(),
        extra={"source_name": SOURCE_NAME, "permalink": url, "incident_type": "incident",
               "severity": "unknown", "reversibility": "unknown", "attack_vector": "unknown",
               "owasp_llm": [], "owasp_agentic": [], "related_incidents": []},
    )


def keyword_match(record: EvidenceRecord) -> bool:
    """Free prefilter on title + description."""
    return bool(KEYWORDS.search(record.text))


def mark_cross_ref_duplicates(records: list[EvidenceRecord], cross_refs: dict[int, str]) -> int:
    """Set duplicate_of for AIID items that agent-postmortems already covers. Returns how many."""
    n = 0
    for r in records:
        slug = cross_refs.get(int(r.evidence_id.split(":", 1)[1]))
        if slug:
            r.duplicate_of = slug
            n += 1
    return n


# ---------- The ingestion cascade ----------

LABEL_FAILURE_RUNS = 2   # runs a record may fail labelling before it is rejected
NEAR_DUP_AUTO = 0.95      # above: mark duplicate_of automatically
NEAR_DUP_REVIEW = 0.90    # between REVIEW and AUTO: written to near_duplicates.csv to skim


def _cosine_max(vectors: list[list[float]], reference: dict[str, list[float]]) -> list[tuple[str | None, float]]:
    """For each vector, the most similar reference id and its cosine similarity."""
    import numpy as np

    if not reference:
        return [(None, 0.0)] * len(vectors)
    ids = list(reference)
    ref = np.array([reference[i] for i in ids], dtype=float)
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    out = []
    for v in vectors:
        q = np.array(v, dtype=float)
        sims = ref @ (q / np.linalg.norm(q))
        j = int(sims.argmax())
        out.append((ids[j], float(sims[j])))
    return out


def run_ingest(snapshot_url: str | None, *, labeller, embeddings, incidents: list[dict],
               v1_index_dir: Path, v15_index_dir: Path, cache_dir: Path,
               csv_path: Path | None = None, fresh: bool = False) -> dict:
    """fetch → dedupe → keyword → label (cached) → near-dup check → upsert into the v1_5 index.

    Returns the funnel counts. Re-running makes no LLM calls for labelled items and re-embeds nothing.
    """
    import json

    from langchain_core.vectorstores import InMemoryVectorStore

    from preflight.ingest import load_index, write_index
    from preflight.sources.agent_postmortems import aiid_cross_refs

    records_path = cache_dir / "aiid_records.jsonl"
    rejected_path = cache_dir / "rejected.json"
    emb, emb_name = embeddings

    # 1. fetch
    if csv_path is None:
        csv_path = extract_incidents_csv(download_snapshot(snapshot_url))
    fetched = [to_record(r) for r in read_rows(csv_path)]
    n_xref = mark_cross_ref_duplicates(fetched, aiid_cross_refs(incidents))

    # 2. dedupe against everything already processed or rejected
    existing = corpus_mod.load_records(records_path)
    rejected: dict[str, str] = json.loads(rejected_path.read_text()) if rejected_path.exists() else {}
    new = corpus_mod.dedupe(fetched, seen_ids={r.evidence_id for r in existing}, rejected=set(rejected))
    for r in new:
        if r.duplicate_of:
            rejected[r.evidence_id] = f"duplicate_of:{r.duplicate_of}"

    # 3. keyword prefilter (free)
    candidates = [r for r in new if not r.duplicate_of]
    keyword = [r for r in candidates if keyword_match(r)]
    keyword_ids = {r.evidence_id for r in keyword}
    for r in candidates:
        if r.evidence_id not in keyword_ids:
            rejected[r.evidence_id] = "keyword"

    # 4. small-model labels, cached by content hash
    cache = corpus_mod.LabelCache(cache_dir / "labels.json")
    failures_path = cache_dir / "label_failures.json"
    failures: dict[str, int] = json.loads(failures_path.read_text()) if failures_path.exists() else {}
    labels, n_labelled = corpus_mod.label_batch(keyword, cache, labeller)
    relevant: list = []
    for r in keyword:
        label = labels.get(r.content_hash)
        if label is None:                             # labelling failed: retried once on the next run,
            failures[r.evidence_id] = failures.get(r.evidence_id, 0) + 1     # then rejected (e.g. refusals)
            if failures[r.evidence_id] >= LABEL_FAILURE_RUNS:
                rejected[r.evidence_id] = "label_failed"
            continue
        if not label.relevant or not label.failure_classes:
            rejected[r.evidence_id] = "irrelevant"
            continue
        r.failure_classes = list(label.failure_classes)
        r.capabilities = list(label.capabilities)
        r.extra = {**r.extra, "one_line": label.one_line, "primary_failure_class": label.failure_classes[0]}
        if fresh:                                       # fresh scan: shown as "new" in reviews
            r.fresh, r.verified = True, False
        relevant.append(r)

    # 5. near-duplicates of agent-postmortems items (same event, different database)
    _, v1_docs, _ = load_index(v1_index_dir, embeddings)
    v1_store = InMemoryVectorStore.load(str(v1_index_dir / "vectors.json"), emb)
    reference = {i: v["vector"] for i, v in v1_store.store.items()}
    vectors = emb.embed_documents([r.text for r in relevant]) if relevant else []
    review_rows, n_auto = [], 0
    for r, (best, sim) in zip(relevant, _cosine_max(vectors, reference)):
        if sim > NEAR_DUP_AUTO:
            r.duplicate_of = best
            n_auto += 1
        elif sim >= NEAR_DUP_REVIEW:
            review_rows.append((r.evidence_id, best, f"{sim:.3f}", r.title))
    if review_rows:
        import csv as _csv

        v15_index_dir.mkdir(parents=True, exist_ok=True)
        with (v15_index_dir / "near_duplicates.csv").open("a", newline="") as f:
            _csv.writer(f).writerows(review_rows)

    # 6. upsert into the v1_5 store (seeded from the v1 vectors, so nothing is re-embedded)
    if (v15_index_dir / "vectors.json").exists():
        store = InMemoryVectorStore.load(str(v15_index_dir / "vectors.json"), emb)
    else:
        store = v1_store
    v1_manifest = json.loads((v1_index_dir / "manifest.json").read_text())
    misuse_ok = bool(v1_manifest.get("include_misuse"))            # same misuse policy as the v1 index
    upserted = corpus_mod.upsert_new(store, [corpus_mod.to_document(r) for r in relevant if not r.duplicate_of
                                             and (misuse_ok or r.failure_classes[0] != MISUSE_CLASS)])
    write_index(store, v15_index_dir, {
        "corpus": "v1_5", "corpus_source": "agent-postmortems + AI Incident Database (agent subset)",
        "corpus_version": v1_manifest.get("corpus_version"), "aiid_snapshot": snapshot_url or str(csv_path),
        "excluded_misuse": v1_manifest.get("excluded_misuse"), "include_misuse": v1_manifest.get("include_misuse"),
        "embeddings": emb_name,
    })

    # 7. persist what was processed
    corpus_mod.save_records(existing + relevant, records_path)
    rejected_path.parent.mkdir(parents=True, exist_ok=True)
    rejected_path.write_text(json.dumps(rejected, indent=1, sort_keys=True))
    failures_path.write_text(json.dumps(failures, indent=1, sort_keys=True))
    return {"fetched": len(fetched), "cross_ref_duplicates": n_xref, "new": len(new), "keyword": len(keyword),
            "labelled_now": n_labelled, "relevant": len(relevant), "near_dup_auto": n_auto,
            "near_dup_review": len(review_rows), "upserted": upserted, "v1_docs": len(v1_docs)}


def accept_near_duplicates(csv_path: Path, records_path: Path) -> int:
    """Mark every (aiid id, agent-postmortems id) pair in a reviewed near_duplicates.csv as a duplicate.

    Delete rows that are *not* the same event before calling this. Returns how many records changed.
    """
    import csv as _csv

    if not csv_path.exists():
        return 0
    pairs = {row[0]: row[1] for row in _csv.reader(csv_path.open()) if len(row) >= 2}
    records = corpus_mod.load_records(records_path)
    changed = 0
    for r in records:
        if r.evidence_id in pairs and r.duplicate_of != pairs[r.evidence_id]:
            r.duplicate_of = pairs[r.evidence_id]
            changed += 1
    corpus_mod.save_records(records, records_path)
    return changed
