"""Backtest leakage controls (time travel + near-duplicate guard)."""

from evals.run_eval import leakage_controls


def test_near_duplicates_find_same_text(tiny_retriever, sample_docs) -> None:
    doc = sample_docs[0]
    sims = tiny_retriever.near_duplicates(doc.page_content, 0.92)
    assert sims.get(doc.metadata["evidence_id"]) == 1.0
    assert all(s > 0.92 for s in sims.values())


def test_leakage_controls_add_near_dups_and_as_of(tiny_retriever, sample_docs) -> None:
    me, other = sample_docs[0], sample_docs[1]
    case = {"incident_id": "golden-x", "incident_date": "2025-03-01", "exclude_ids": ["golden-x"]}
    # the golden incident's text is identical to another stored item: that item must be excluded
    ctl = leakage_controls(case, tiny_retriever, {"golden-x": other.page_content})
    assert ctl["as_of"] == "2025-03-01"
    assert other.metadata["evidence_id"] in ctl["exclude_ids"] and "golden-x" in ctl["exclude_ids"]
    assert other.metadata["evidence_id"] in ctl["near_dup_excluded"]
    assert me.metadata["evidence_id"] not in ctl["exclude_ids"]
    assert leakage_controls(case, tiny_retriever, {}, time_travel=False) == {
        "exclude_ids": ["golden-x"], "near_dup_excluded": {}, "as_of": ""}
