"""Fresh scan: add only new items from the named sources to the same RAG index, marked "new".

`fresh_scan` fetches only what is new from each named source (agent-postmortems main export, AIID when
its snapshot URL changed, arXiv and OpenAlex since the newest item already held), runs the usual cascade
(dedupe → keyword → cached small-model label) and upserts the survivors into the v2 index with
fresh=True, verified=False. Nothing already embedded is embedded again.

Fresh items are used in reviews straight away (labelled "new"); there is no approval step. Safety comes
from fetching only the named sources and keeping only items the labelling model marks relevant.
"""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from preflight import corpus as corpus_mod
from preflight.config import CACHE_DIR, INDEX_DIR, RAW_DIR
from preflight.corpus import EvidenceRecord

STATE_PATH = INDEX_DIR / "sources_state.json"
POSTMORTEMS_MAIN_URL = "https://raw.githubusercontent.com/swarmproof/agent-postmortems/main/export/incidents.json"
SOURCES = ("agent_postmortems", "aiid", "arxiv", "openalex")
RECORD_FILES = {"agent_postmortems": "postmortems_fresh.jsonl", "aiid": "aiid_records.jsonl",
                "arxiv": "arxiv_records.jsonl", "openalex": "openalex_records.jsonl"}


# ---------- State ----------

def _max_date(records: list[EvidenceRecord]) -> str | None:
    dates = [r.date[:10] for r in records if r.date]
    return max(dates) if dates else None


def load_state(path: Path = STATE_PATH, cache_dir: Path = CACHE_DIR, raw_path: Path = RAW_DIR / "incidents.json",
               v15_manifest: Path = INDEX_DIR / "v1_5" / "manifest.json") -> dict:
    """Per-source state; missing entries are bootstrapped from what is already held (first run)."""
    state = json.loads(path.read_text()) if path.exists() else {}
    for src in SOURCES:
        entry = state.setdefault(src, {})
        if "last_item_date" not in entry:
            recs = corpus_mod.load_records(cache_dir / RECORD_FILES[src])
            if src == "agent_postmortems" and raw_path.exists():
                pinned = json.loads(raw_path.read_text()).get("incidents", [])
                dates = [i["date"][:10] for i in pinned if i.get("date")] + [r.date[:10] for r in recs]
                entry["last_item_date"] = max(dates) if dates else None
            else:
                entry["last_item_date"] = _max_date(recs)
        entry.setdefault("last_fetched_at", None)
    if "snapshot_url" not in state["aiid"] and v15_manifest.exists():
        state["aiid"]["snapshot_url"] = json.loads(v15_manifest.read_text()).get("aiid_snapshot")
    return state


def save_state(state: dict, path: Path = STATE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, sort_keys=True))


def window_start(entry: dict, days: int, today: date) -> str:
    """Fetch from the newest item already held (re-fetching that day is harmless: dedupe drops it);
    without one, the last `days` days. Never later than today (some venues post-date their papers)."""
    since = entry.get("last_item_date") or (today - timedelta(days=days)).isoformat()
    return min(since, today.isoformat())


# ---------- agent-postmortems (labels come from the dataset: no LLM) ----------

def _http_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "agent-preflight/0.2 (fresh scan)"})
    with urllib.request.urlopen(req, timeout=60) as r:          # noqa: S310 (fixed https URL)
        return json.loads(r.read())


def scan_postmortems(fetch_json: Callable[[str], dict], *, cache_dir: Path, raw_path: Path,
                     url: str = POSTMORTEMS_MAIN_URL) -> dict:
    """Keep only main-branch incidents whose id is not pinned, already fresh, or rejected."""
    from preflight.ingest import validate_corpus
    from preflight.sources import agent_postmortems

    incidents = validate_corpus(fetch_json(url))
    pinned = {i["incident_id"] for i in json.loads(raw_path.read_text()).get("incidents", [])} \
        if raw_path.exists() else set()
    path = cache_dir / RECORD_FILES["agent_postmortems"]
    existing = corpus_mod.load_records(path)
    rejected = _load_rejected(cache_dir)
    known = pinned | {r.evidence_id for r in existing} | set(rejected)
    new = []
    for inc in incidents:
        if inc["incident_id"] in known:
            continue
        rec = agent_postmortems.to_record(inc)
        rec.fresh, rec.verified = True, False
        new.append(rec)
    corpus_mod.save_records(existing + new, path)
    return {"fetched": len(incidents), "new": len(new), "relevant": len(new), "labelled_now": 0}


# ---------- Scan ----------

def _load_rejected(cache_dir: Path) -> dict[str, str]:
    p = cache_dir / "rejected.json"
    return json.loads(p.read_text()) if p.exists() else {}


def fresh_scan(*, days: int = 90, today: date | None = None, labeller,
               arxiv_client=None, openalex_client=None, fetch_json: Callable[[str], dict] | None = None,
               aiid_url: str | None = None, aiid_ingest: Callable[[str], dict] | None = None,
               upsert: Callable[[], dict] | None = None, max_label: int = 1500,
               cache_dir: Path = CACHE_DIR, state_path: Path = STATE_PATH,
               raw_path: Path = RAW_DIR / "incidents.json") -> dict:
    """Fetch only what is new from every named source, label it once, upsert it marked fresh. Returns the funnel.

    Any source argument left as None is skipped (tests; or a source that is unavailable).
    """
    from preflight.sources import arxiv, openalex

    today = today or date.today()
    state = load_state(state_path, cache_dir, raw_path)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    funnel: dict[str, dict] = {}

    failed: set[str] = set()

    def guarded(name: str, run: Callable[[], dict]) -> None:
        """One source failing (network, budget) is reported and retried next run; the others still go in.
        A systemic labelling failure (LabellingUnavailable) still stops the whole scan."""
        from preflight.llm import LabellingUnavailable

        try:
            funnel[name] = run()
        except LabellingUnavailable:
            raise
        except Exception as e:                      # noqa: BLE001 - reported per source
            funnel[name] = {"skipped": f"failed: {str(e).splitlines()[0][:160]}"}
            failed.add(name)

    if fetch_json is not None:
        guarded("agent_postmortems", lambda: scan_postmortems(fetch_json, cache_dir=cache_dir, raw_path=raw_path))
    if aiid_ingest is not None and aiid_url:
        if aiid_url != state["aiid"].get("snapshot_url"):
            guarded("aiid", lambda: aiid_ingest(aiid_url))
            if "aiid" not in failed:
                state["aiid"]["snapshot_url"] = aiid_url
        else:
            funnel["aiid"] = {"skipped": "snapshot unchanged"}
    for name, mod, client in (("arxiv", arxiv, arxiv_client), ("openalex", openalex, openalex_client)):
        if client is None:
            continue
        since = window_start(state[name], days, today)
        guarded(name, lambda mod=mod, client=client, since=since: mod.run_ingest(
            since=since, until=today.isoformat(), max_label=max_label, labeller=labeller, client=client,
            cache_dir=cache_dir, fresh=True))

    for name in set(funnel) - failed - {k for k, f in funnel.items() if f.get("skipped")}:
        state[name]["last_fetched_at"] = now
        newest = _max_date(corpus_mod.load_records(cache_dir / RECORD_FILES[name]))
        if newest and newest > (state[name].get("last_item_date") or ""):
            state[name]["last_item_date"] = min(newest, today.isoformat())
    save_state(state, state_path)

    m = upsert() if upsert else {"upserted": 0, "removed": 0}
    return {"sources": funnel, "upserted": m.get("upserted", 0), "removed": m.get("removed", 0),
            "doc_count": m.get("doc_count"), "new_total": sum(f.get("relevant", 0) for f in funnel.values()),
            "failed": sorted(failed)}


# ---------- Listing ----------

def list_fresh(cache_dir: Path = CACHE_DIR) -> list[dict]:
    """Every fresh ("new") item in the index, newest first: id, title, source, date, one_line, labels, url.

    Same inclusion rules as ingest.extra_documents (papers must be useful; misuse incidents are left out)."""
    from preflight.sources.arxiv import is_useful
    from preflight.taxonomy import MISUSE_CLASS

    def indexed(name: str, r: EvidenceRecord) -> bool:
        if name in ("arxiv", "openalex"):
            return is_useful(r)
        primary = r.extra.get("primary_failure_class") or (r.failure_classes or [None])[0]
        return bool(r.failure_classes) and primary != MISUSE_CLASS

    out = []
    for name, fname in RECORD_FILES.items():
        for r in corpus_mod.load_records(cache_dir / fname):
            if r.fresh and not r.duplicate_of and indexed(name, r):
                out.append({"evidence_id": r.evidence_id, "title": r.title, "source": r.source, "date": r.date,
                            "kind": r.kind, "collection": r.collection, "url": r.url,
                            "one_line": r.extra.get("one_line", ""), "failure_classes": r.failure_classes})
    return sorted(out, key=lambda x: (x["date"], x["evidence_id"]), reverse=True)


# ---------- Wiring for the CLI and the app ----------

def run_default_scan(days: int, labeller, max_label: int = 1500) -> dict:
    """fresh_scan with the real named sources (and nothing else). AIID runs only if
    PREFLIGHT_AIID_SNAPSHOT_URL changed since the last ingest."""
    import os

    from preflight import ingest
    from preflight.config import get_embeddings
    from preflight.sources import aiid, arxiv, openalex

    def aiid_ingest(url: str) -> dict:
        return aiid.run_ingest(url, labeller=labeller, embeddings=get_embeddings(),
                               incidents=ingest.load_raw()["incidents"], v1_index_dir=ingest.index_dir_for("v1"),
                               v15_index_dir=ingest.index_dir_for("v1_5"), cache_dir=CACHE_DIR, fresh=True)

    return fresh_scan(days=days, labeller=labeller, max_label=max_label,
                      arxiv_client=arxiv.ArxivClient(), openalex_client=openalex.OpenAlexClient(),
                      fetch_json=_http_json, aiid_url=os.getenv("PREFLIGHT_AIID_SNAPSHOT_URL", "").strip() or None,
                      aiid_ingest=aiid_ingest, upsert=lambda: ingest.upsert_corpus("v2", seed="v1_5"))


def funnel_lines(result: dict) -> list[str]:
    """One plain line per source plus the total, for the CLI and the app."""
    names = {"agent_postmortems": "agent-postmortems", "aiid": "AIID", "arxiv": "arXiv", "openalex": "OpenAlex"}
    out = []
    for src, f in result["sources"].items():
        if f.get("skipped"):
            out.append(f"{names[src]}: skipped ({f['skipped']})")
            continue
        window = f" {f['window']}" if f.get("window") else ""
        calls = f" · API calls {f['api_calls']}" if "api_calls" in f else ""
        out.append(f"{names[src]}{window}: fetched {f.get('fetched', 0):,} → new {f.get('new', 0):,} → "
                   f"relevant {f.get('relevant', 0):,} · labelled now {f.get('labelled_now', 0)}{calls}")
    out.append(f"upserted {result['upserted']} · new unverified items: {result['new_total']}"
               + (f" · v2 index: {result['doc_count']} documents" if result.get("doc_count") else ""))
    return out
