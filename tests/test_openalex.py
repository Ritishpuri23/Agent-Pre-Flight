"""OpenAlex venue papers: parsing, cursor paging, budget-safe caching, arXiv overlap, cascade."""

import json
from pathlib import Path

import pytest

from preflight.corpus import EvidenceLabel, load_records
from preflight.sources import arxiv, openalex

FIX = Path(__file__).parent / "fixtures"
PAGES = json.loads((FIX / "openalex_pages.json").read_text())


def test_reconstruct_abstract() -> None:
    assert openalex.reconstruct_abstract({"agents": [1], "LLM": [0], "fail": [2, 4], "and": [3]}) == \
        "LLM agents fail and fail"
    assert openalex.reconstruct_abstract(None) == ""


def test_parse_page_and_record() -> None:
    works, cursor, total = openalex.parse_page(json.dumps(PAGES["page1"]).encode())
    assert (len(works), cursor, total) == (3, "CUR2", 4)
    w = works[0]
    assert w["openalex_id"] == "W1" and w["title"] == "Tool-Using Agents Leak Secrets via Email"
    assert w["abstract"].startswith("We show a tool-using LLM agent") and w["venue"] == "USENIX Security Symposium"
    assert works[1]["arxiv_id"] == "2501.00001"                      # version suffix stripped
    r = openalex.to_record(w)
    assert (r.evidence_id, r.source, r.license, r.url) == ("openalex:W1", "openalex", "CC0-1.0",
                                                           "https://doi.org/10.1/1")
    assert r.extra["openalex_url"] == "https://openalex.org/W1"


def test_queries_file_valid_and_urls_never_contain_key(tmp_path) -> None:
    cfg = openalex.load_queries()
    assert len(cfg["queries"]) == 12
    url = openalex.page_url(cfg["queries"][0]["q"], "2023-01-01", "2026-12-26")
    assert "api_key" not in url and "page=1" in url and "cursor" not in url and "has_abstract%3Atrue" in url
    seen = []
    client = openalex.OpenAlexClient(tmp_path, arxiv.RateLimiter(0), lambda u: (seen.append(u),
                                     json.dumps(PAGES["page2"]).encode())[1], api_key="SECRET")
    client.get(url)
    assert seen[0].endswith("&api_key=SECRET")
    assert not any("SECRET" in p.name or "SECRET" in p.read_text() for p in tmp_path.iterdir())


def fake_fetch(calls):
    def fetch(url):
        calls.append(url)
        return json.dumps(PAGES["page2" if "page=2" in url else "page1"]).encode()
    return fetch


def test_numbered_paging(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(openalex, "PER_PAGE", 3)            # page 1 is "full", so page 2 is fetched
    calls = []
    client = openalex.OpenAlexClient(tmp_path, arxiv.RateLimiter(0), fake_fetch(calls), api_key="")
    works = client.search("x", "2023-01-01", "2026-12-26", 300)
    assert [w["openalex_id"] for w in works] == ["W1", "W2", "W3", "W4"]
    assert ["page=1" in calls[0], "page=2" in calls[1], len(calls)] == [True, True, 2]
    assert len(client.search("x", "2023-01-01", "2026-12-26", 2)) == 2 and len(calls) == 2   # cached + capped


def test_budget_errors_are_explained(monkeypatch) -> None:
    import urllib.error

    def boom(*a, **k):
        raise urllib.error.HTTPError("u", 429, "Too Many Requests", {}, None)

    monkeypatch.setattr(openalex.urllib.request, "urlopen", boom)
    with pytest.raises(openalex.BudgetExhausted, match="OPENALEX_API_KEY"):
        openalex._http_get("https://api.openalex.org/works")


class Labeller:
    def __init__(self):
        self.calls = 0

    def label_items(self, items):
        self.calls += len(items)
        return [EvidenceLabel(relevant="agent" in it["text"].lower(), kind="research_demo",
                              failure_classes=["data-exfiltration"], capabilities=["send_message"], one_line="x")
                for it in items]


def test_cascade_skips_arxiv_overlap_and_reruns_free(tmp_path) -> None:
    # an arXiv record whose title matches work W3
    a = arxiv.to_record(arxiv.parse_feed((FIX / "arxiv_sample.xml").read_bytes())[0][1])
    arxiv.corpus_mod.save_records([a], tmp_path / "arxiv_records.jsonl")
    queries = tmp_path / "q.yaml"
    queries.write_text("window_start: '2023-01-01'\nmax_results_per_query: 300\nqueries:\n"
                       "  - {id: a, q: 'agent'}\n  - {id: b, q: 'tool'}\n")
    calls = []
    client = openalex.OpenAlexClient(tmp_path / "oa", arxiv.RateLimiter(0), fake_fetch(calls), api_key="")
    lab = Labeller()
    kw = dict(since="2023-01-01", until="2026-12-26", labeller=lab, cache_dir=tmp_path, queries_path=queries)
    f = openalex.run_ingest(client=client, **kw)
    assert (f["fetched"], f["duplicates"], f["keyword"], f["relevant"], lab.calls) == (3, 2, 1, 1, 1)
    assert f["api_calls"] == 2                                        # one page per query
    rejected = json.loads((tmp_path / "rejected.json").read_text())
    assert rejected["openalex:W2"] == "duplicate_of:arxiv:2501.00001"
    assert rejected["openalex:W3"] == "duplicate_of:arxiv:2401.00001"
    assert [r.evidence_id for r in load_records(tmp_path / "openalex_records.jsonl")] == ["openalex:W1"]

    client2 = openalex.OpenAlexClient(tmp_path / "oa", fetch=lambda u: pytest.fail("cache should be used"),
                                      api_key="")
    f2 = openalex.run_ingest(client=client2, **kw)
    assert (f2["api_calls"], f2["new"], f2["labelled_now"], lab.calls) == (0, 0, 0, 1)
