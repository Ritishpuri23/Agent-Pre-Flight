"""ArXiv parsing, polite client, curated patterns, v2 corpus and evidence tiers."""

import json
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from preflight import ingest
from preflight.corpus import EvidenceLabel, tier_counts, tier_of
from preflight.sources import arxiv, curated

FIX = Path(__file__).parent / "fixtures"
FEED = (FIX / "arxiv_sample.xml").read_bytes()


def test_parse_feed() -> None:
    entries, total = arxiv.parse_feed(FEED)
    assert total == 3 and len(entries) == 3
    e = entries[0]
    assert e["arxiv_id"] == "2506.08837"                        # version suffix stripped
    assert e["title"] == "Design Patterns for Securing LLM Agents against Prompt Injections"
    assert e["abstract"].startswith("We propose design patterns that constrain LLM agents")
    assert (e["date"], e["url"]) == ("2025-06-10", "https://arxiv.org/abs/2506.08837")
    assert e["authors"] == ["A. Author", "B. Author"] and e["categories"] == ["cs.CR", "cs.AI"]
    r = arxiv.to_record(e)
    assert (r.evidence_id, r.license, r.source) == ("arxiv:2506.08837", "CC0-1.0", "arxiv")
    assert [arxiv.keyword_match(arxiv.to_record(x)) for x in entries] == [True, True, False]


def test_search_query_window() -> None:
    q = arxiv.build_search_query('abs:"prompt injection"', "(cat:cs.CR)", "2023-01-01", "2026-12-10")
    assert q == '(abs:"prompt injection") AND (cat:cs.CR) AND submittedDate:[202301010000 TO 202612102359]'
    assert "sortBy=submittedDate" in arxiv.page_url(q, 200) and "start=200" in arxiv.page_url(q, 200)


class FakeClock:
    def __init__(self):
        self.t, self.slept = 100.0, []

    def clock(self):
        return self.t

    def sleep(self, s):
        self.slept.append(round(s, 3))
        self.t += s


def test_rate_limiter_enforces_three_seconds() -> None:
    c = FakeClock()
    lim = arxiv.RateLimiter(3.0, sleep=c.sleep, clock=c.clock)
    lim.wait(); lim.done()                     # first call: no wait
    c.t += 1.0                                 # 1 s of work elsewhere
    lim.wait(); lim.done()                     # must wait the remaining 2 s
    c.t += 5.0
    lim.wait(); lim.done()                     # already 5 s later: no wait
    assert c.slept == [2.0]


def test_client_caches_and_spaces_calls(tmp_path) -> None:
    c = FakeClock()
    urls = []

    def fetch(url):
        urls.append(url)
        c.t += 0.5                             # request takes 0.5 s
        return FEED

    client = arxiv.ArxivClient(tmp_path, arxiv.RateLimiter(3.0, sleep=c.sleep, clock=c.clock), fetch)
    a = client.get("http://x/1")
    client.get("http://x/2")
    client.get("http://x/1")                   # cached: no request, no wait
    assert a == FEED and urls == ["http://x/1", "http://x/2"] and client.api_calls == 2
    assert c.slept == [3.0]                    # second request waited a full 3 s after the first finished


def test_patterns_yaml_validates() -> None:
    patterns = curated.load_patterns()
    assert len(patterns) == 16 and len({p.id for p in patterns}) == 16
    recs = curated.pattern_records()
    assert all(r.collection == "defenses" and r.kind == "pattern" and r.verified for r in recs)
    assert recs[0].evidence_id == "pattern:destination-allowlist"


def test_bad_pattern_is_rejected(tmp_path) -> None:
    bad = tmp_path / "p.yaml"
    bad.write_text("- {id: x, title: t, addresses: [not-a-class], summary: s, trade_off: t, patch_hint: null,"
                   " sources: [{title: s, url: 'https://example.com'}]}\n")
    with pytest.raises(ValueError, match="unknown failure class"):
        curated.load_patterns(bad)


class Labeller:
    def __init__(self):
        self.calls = 0

    def label_items(self, items):
        self.calls += len(items)
        out = []
        for it in items:
            defense = "design patterns" in it["text"].lower()
            out.append(EvidenceLabel(relevant=True, kind="defense" if defense else "research_demo",
                                     failure_classes=["prompt-injection"] if defense else ["data-exfiltration"],
                                     capabilities=["send_message"], one_line="x"))
        return out


def test_ingest_cascade_and_v2_index(tmp_path) -> None:
    queries = tmp_path / "q.yaml"
    queries.write_text("window_start: '2023-01-01'\ncategories: '(cat:cs.CR)'\nmax_results_per_query: 600\n"
                       "queries:\n  - {id: a, q: 'abs:agent'}\n  - {id: b, q: 'abs:tool'}\n")
    c = FakeClock()
    client = arxiv.ArxivClient(tmp_path / "arxiv", arxiv.RateLimiter(3.0, sleep=c.sleep, clock=c.clock),
                               lambda url: FEED)
    lab = Labeller()
    kw = dict(since="2023-01-01", until="2026-12-10", labeller=lab, cache_dir=tmp_path, queries_path=queries)
    f = arxiv.run_ingest(client=client, **kw)
    assert (f["fetched"], f["keyword"], f["relevant"], f["api_calls"], lab.calls) == (3, 2, 2, 2, 2)
    assert f["by_collection"] == {"defenses": 1, "research": 1}
    recs = {r.evidence_id: r for r in arxiv.corpus_mod.load_records(tmp_path / "arxiv_records.jsonl")}
    assert recs["arxiv:2401.00001"].collection == "research" and recs["arxiv:2506.08837"].kind == "defense"

    client2 = arxiv.ArxivClient(tmp_path / "arxiv", fetch=lambda url: pytest.fail("cache should be used"))
    f2 = arxiv.run_ingest(client=client2, **kw)
    assert (f2["api_calls"], f2["new"], f2["labelled_now"], lab.calls) == (0, 0, 0, 2)

    emb = (DeterministicFakeEmbedding(size=16), "fake:e")
    v1 = tmp_path / "index"
    ingest.build_index(raw_path=FIX / "incidents_sample.json", index_dir=v1, embeddings=emb)
    kw2 = dict(embeddings=emb, index_dir=tmp_path / "v2", seed_dir=v1, aiid_records=tmp_path / "none.jsonl",
               arxiv_records=tmp_path / "arxiv_records.jsonl")
    m = ingest.upsert_corpus("v2", "v1", **kw2)
    assert m["upserted"] == 2 + 16 and m["corpus"] == "v2"
    assert m["by_collection"] == {"defenses": 17, "incidents": 3, "research": 1}
    again = ingest.upsert_corpus("v2", "v1", **kw2)
    assert (again["upserted"], again["removed"]) == (0, 0)                   # nothing re-embedded

    path = tmp_path / "arxiv_records.jsonl"                                  # a paper later filtered out
    recs = arxiv.corpus_mod.load_records(path)
    for r in recs:
        if r.evidence_id == "arxiv:2401.00001":
            r.kind, r.failure_classes = "benchmark", ["task-failure"]
    arxiv.corpus_mod.save_records(recs, path)
    m = ingest.upsert_corpus("v2", "v1", **kw2)
    assert (m["upserted"], m["removed"], m["by_collection"].get("research", 0)) == (0, 1, 0)


def test_tiers_and_split_evidence_prompt() -> None:
    from preflight.llm import format_evidence

    inc = {"incident_id": "a", "title": "A", "collection": "incidents", "incident_type": "incident", "content": ""}
    haz = {**inc, "incident_id": "h", "incident_type": "hazard"}
    paper = {"incident_id": "arxiv:1", "title": "P", "collection": "research", "content": "SUMMARY: s"}
    fix = {"incident_id": "pattern:x", "title": "F", "collection": "defenses"}
    assert [tier_of(e) for e in (inc, haz, paper, fix)] == ["happened", "demonstrated", "demonstrated", "fix"]
    assert tier_counts([inc, inc, paper]) == "2 incidents · 1 research demo"
    assert "HAPPENED" not in format_evidence([inc, haz])                     # incident-only corpora unchanged
    split = format_evidence([inc, paper, haz])
    h, d = split.index("\n\nHAPPENED:\n"), split.index("\n\nDEMONSTRATED:\n")
    assert h < split.index("[a]") < d < split.index("[arxiv:1]") and d < split.index("[h]")


def test_capability_only_benchmarks_are_not_indexed() -> None:
    r = arxiv.to_record(arxiv.parse_feed(FEED)[0][1])
    for kind, classes, ok in [("benchmark", ["task-failure"], False), ("benchmark", ["task-failure", "other"], False),
                              ("benchmark", ["task-failure", "unsafe-action"], True),
                              ("research_demo", ["task-failure"], True), ("defense", ["other"], False)]:
        assert arxiv.is_useful(r.model_copy(update={"kind": kind, "failure_classes": classes})) is ok
