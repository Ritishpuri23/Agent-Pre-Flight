"""RRF math, filters, determinism, snippets."""

import pytest

from preflight.retrieval import SNIPPET_CHARS, make_snippet, rrf_fuse, tokenize, top_ids

REPLIT = "2025-replit-prod-db-deletion"
AIR_CANADA = "2024-air-canada-chatbot-liability"
CHEVY = "2023-chevrolet-dealer-chatbot-1usd"


def test_rrf_math_on_toy_rankings() -> None:
    scores = rrf_fuse([["a", "b", "c"], ["b", "c", "d"]], k=60)
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["c"] == pytest.approx(1 / 63 + 1 / 62)
    assert scores["d"] == pytest.approx(1 / 63)
    assert top_ids(scores, 4) == ["b", "c", "a", "d"]


def test_top_ids_ties_break_by_id() -> None:
    # "x" and "y" swap ranks across the two lists -> identical scores.
    scores = rrf_fuse([["y", "x"], ["x", "y"]])
    assert scores["x"] == scores["y"]
    assert top_ids(scores, 2) == ["x", "y"]


def test_tokenize_keeps_tool_names() -> None:
    assert tokenize("Agent called send_email and git-push via MCP.") == [
        "agent", "called", "send_email", "and", "git-push", "via", "mcp"]


def test_bm25_finds_keyword_match(tiny_retriever) -> None:
    hits = tiny_retriever.search("production database deleted during code freeze", k=1)
    assert hits[0].incident_id == REPLIT


def test_exclude_is_respected(tiny_retriever) -> None:
    hits = tiny_retriever.search("production database deleted", k=10, exclude={REPLIT})
    assert REPLIT not in {h.incident_id for h in hits}
    assert len(hits) == 3


def test_classes_filter_matches_any_class_in_chain(tiny_retriever) -> None:
    # Replit's primary class is unsafe-action; hallucination is only in its chain.
    hits = tiny_retriever.search("agent", k=10, classes={"hallucination"})
    ids = {h.incident_id for h in hits}
    assert REPLIT in ids
    for h in hits:
        assert "hallucination" in h.all_classes


def test_order_is_deterministic(tiny_retriever) -> None:
    runs = [[h.incident_id for h in tiny_retriever.search("chatbot policy refund", k=4)] for _ in range(3)]
    assert runs[0] == runs[1] == runs[2]


def test_hit_has_metadata_and_short_snippet(tiny_retriever) -> None:
    hit = tiny_retriever.search("chatbot sells car for one dollar", k=4)[0]
    assert hit.permalink.endswith(f"/{hit.incident_id}/")
    assert hit.snippet.startswith("Trigger: ")
    assert "Root cause: " in hit.snippet
    assert len(hit.snippet) <= SNIPPET_CHARS
    assert hit.score > 0


def test_make_snippet_truncates() -> None:
    content = "TITLE: t\nTRIGGER: " + "x" * 500 + "\nROOT CAUSE: y"
    s = make_snippet(content)
    assert len(s) == SNIPPET_CHARS and s.endswith("…")
