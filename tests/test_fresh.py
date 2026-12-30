"""Fresh scan: incremental windows, no re-embedding, items marked "new" (no approval step)."""

import copy
import json
from datetime import date
from pathlib import Path

from langchain_core.embeddings import DeterministicFakeEmbedding

from preflight import corpus as corpus_mod
from preflight import fresh, ingest
from preflight.corpus import EvidenceLabel, TIER_LABEL, tier_of
from preflight.llm import FRESH_GUIDE, format_evidence
from preflight.retrieval import make_filter

FIX = Path(__file__).parent / "fixtures"
TODAY = date(2026, 12, 26)


class CountingEmbedding(DeterministicFakeEmbedding):
    texts: int = 0

    def embed_documents(self, texts):
        self.texts += len(texts)
        return super().embed_documents(texts)


class Labeller:
    def __init__(self):
        self.calls, self.seen = 0, []

    def label_items(self, items):
        self.calls += len(items)
        self.seen += [it["title"] for it in items]
        return [EvidenceLabel(relevant=True, kind="research_demo", failure_classes=["prompt-injection"],
                              capabilities=["browse_web"], one_line="agent hijacked via a web page")
                for _ in items]


class FakeArxiv:
    """Records every search window; returns the papers dated inside it."""

    def __init__(self, papers):
        self.papers, self.queries, self.api_calls = papers, [], 0

    def search(self, sq, max_results):
        self.queries.append(sq)
        self.api_calls += 1
        lo, hi = sq.split("submittedDate:[")[1].split(" TO ")
        lo, hi = lo[:8], hi[:8]
        return [p for p in self.papers if lo <= p["date"].replace("-", "")[:8] <= hi]


def paper(n: str, day: str, title: str = "Prompt injection hijacks LLM agents") -> dict:
    return {"arxiv_id": f"2612.{n}", "title": f"{title} {n}", "abstract": "Tool-using agents follow web text.",
            "date": day, "url": f"https://arxiv.org/abs/2612.{n}"}


def setup(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    held = corpus_mod.EvidenceRecord(
        evidence_id="arxiv:2612.00000", source="arxiv", kind="research_demo", collection="research",
        title="Agents and tools (held)", text="TITLE: x\nSUMMARY: agent tool", date="2026-12-01", url="u",
        failure_classes=["prompt-injection"], license="CC0-1.0", content_hash="h0", fetched_at="t")
    corpus_mod.save_records([held], cache / "arxiv_records.jsonl")
    return cache, dict(cache_dir=cache, state_path=tmp_path / "state.json", raw_path=FIX / "incidents_sample.json",
                       today=TODAY)


def test_incremental_window_and_second_run_is_free(tmp_path) -> None:
    cache, kw = setup(tmp_path)
    client = FakeArxiv([paper("00001", "2026-12-20"), paper("00002", "2026-12-24")])
    lab = Labeller()
    out = fresh.fresh_scan(labeller=lab, arxiv_client=client, **kw)
    assert client.queries and all("submittedDate:[202612010000 TO 202612262359]" in q for q in client.queries)
    assert out["sources"]["arxiv"]["relevant"] == 2 and lab.calls == 2
    recs = {r.evidence_id: r for r in corpus_mod.load_records(cache / "arxiv_records.jsonl")}
    assert recs["arxiv:2612.00001"].fresh and not recs["arxiv:2612.00001"].verified
    assert not recs["arxiv:2612.00000"].fresh                                # what was held stays verified
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["arxiv"]["last_item_date"] == "2026-12-24" and state["arxiv"]["last_fetched_at"]

    client2 = FakeArxiv(client.papers)
    out2 = fresh.fresh_scan(labeller=lab, arxiv_client=client2, **kw)
    assert all("submittedDate:[202612240000 TO 202612262359]" in q for q in client2.queries)   # only the new window
    assert (out2["sources"]["arxiv"]["new"], out2["new_total"], lab.calls) == (0, 0, 2)    # 0 new, 0 LLM calls


def test_empty_source_uses_days_and_future_dates_are_clamped(tmp_path) -> None:
    assert fresh.window_start({}, 90, TODAY) == "2026-09-27"
    assert fresh.window_start({"last_item_date": "2027-03-01"}, 90, TODAY) == "2026-12-26"


def test_postmortems_keep_only_new_ids(tmp_path) -> None:
    cache, kw = setup(tmp_path)
    env = json.loads((FIX / "incidents_sample.json").read_text())
    new = copy.deepcopy(env["incidents"][0])
    new.update(incident_id="2026-new-agent-incident", date="2026-12-15", title="A brand-new agent incident")
    env["incidents"].append(new)
    env["count"] = len(env["incidents"])
    out = fresh.fresh_scan(labeller=Labeller(), fetch_json=lambda url: env, **kw)
    assert out["sources"]["agent_postmortems"]["new"] == 1
    out2 = fresh.fresh_scan(labeller=Labeller(), fetch_json=lambda url: env, **kw)
    assert out2["sources"]["agent_postmortems"]["new"] == 0
    (r,) = corpus_mod.load_records(cache / fresh.RECORD_FILES["agent_postmortems"])
    assert r.evidence_id == "2026-new-agent-incident" and r.fresh and not r.verified


def test_upsert_never_reembeds_or_relabels(tmp_path) -> None:
    cache, kw = setup(tmp_path)
    emb = CountingEmbedding(size=16)
    v1, v2 = tmp_path / "v1", tmp_path / "v2"
    ingest.build_index(raw_path=FIX / "incidents_sample.json", index_dir=v1, embeddings=(emb, "fake:e"))

    def upsert():
        return ingest.upsert_corpus("v2", "v1", embeddings=(emb, "fake:e"), index_dir=v2, seed_dir=v1,
                                    aiid_records=cache / "none.jsonl", arxiv_records=cache / "arxiv_records.jsonl")

    upsert()                                                                 # the index before the scan
    before = emb.texts
    papers = [paper("00001", "2026-12-20"), paper("00002", "2026-12-24")]
    lab = Labeller()
    out = fresh.fresh_scan(labeller=lab, arxiv_client=FakeArxiv(papers), upsert=upsert, **kw)
    assert out["upserted"] == 2 and emb.texts == before + 2                  # only the two new items embedded

    _, docs, _ = ingest.load_index(v2, (emb, "fake:e"))
    by_id = {d.id: d for d in docs}
    assert by_id["arxiv:2612.00001"].metadata["fresh"] is True
    assert make_filter()(by_id["arxiv:2612.00001"]) is False                 # main pass: kept separate
    assert make_filter(fresh_only=True)(by_id["arxiv:2612.00001"]) is True
    assert [x["evidence_id"] for x in fresh.list_fresh(cache)] == ["arxiv:2612.00002", "arxiv:2612.00001"]

    calls = lab.calls                                                        # rescan the same window
    fresh.fresh_scan(labeller=lab, arxiv_client=FakeArxiv(papers), upsert=upsert,
                     **{**kw, "state_path": tmp_path / "state2.json"})
    assert lab.calls == calls                                                # labelled once, never again
    assert upsert()["upserted"] == 0 and emb.texts == before + 2


def test_fresh_items_get_their_own_prompt_block_and_label() -> None:
    old = {"incident_id": "a", "title": "Old", "content": "SUMMARY: s", "collection": "incidents"}
    new = {**old, "incident_id": "b", "title": "New", "fresh": True}
    text = format_evidence([old, new])
    assert text.startswith(format_evidence([old]))                           # verified evidence unchanged
    assert FRESH_GUIDE in text and text.index("[a]") < text.index(FRESH_GUIDE) < text.index("[b]")
    assert "(new ·" in text and TIER_LABEL[tier_of(new)] == "new"
    assert format_evidence([]) == "(none)"


def test_one_failing_source_does_not_sink_the_scan(tmp_path) -> None:
    cache, kw = setup(tmp_path)

    class Broke:
        api_calls = 0

        def search(self, *a):
            raise RuntimeError("OpenAlex daily API budget is used up")

    out = fresh.fresh_scan(labeller=Labeller(), arxiv_client=FakeArxiv([paper("00001", "2026-12-20")]),
                           openalex_client=Broke(), upsert=lambda: {"upserted": 1}, **kw)
    assert out["failed"] == ["openalex"] and out["sources"]["arxiv"]["relevant"] == 1 and out["upserted"] == 1
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["arxiv"]["last_fetched_at"] and not state["openalex"]["last_fetched_at"]   # retried next run
    assert "failed: OpenAlex daily" in fresh.funnel_lines(out)[1]
