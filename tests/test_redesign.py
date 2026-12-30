"""Spec patches, flag diffs and redesign validation (all deterministic)."""

import pytest

from preflight.redesign import PatchError, apply_patch, flag_diff, validate_redesigns
from preflight.rules import scan
from preflight.schemas import RedesignSet, SpecPatchOp, load_spec


@pytest.fixture
def spec(shopassist_yaml):
    return load_spec(shopassist_yaml)


def op(**kw) -> SpecPatchOp:
    return SpecPatchOp(**kw)


def flags(s) -> set[str]:
    return {f.rule_id for f in scan(s)}


def test_every_op_applies(spec) -> None:
    s = apply_patch(spec, [op(op="set_tool_field", tool="send_email", field="destination", value="fixed")])
    assert next(t for t in s.tools if t.name == "send_email").destination == "fixed"
    s = apply_patch(spec, [op(op="remove_tool", tool="send_email")])
    assert "send_email" not in {t.name for t in s.tools}
    s = apply_patch(spec, [op(op="add_control", tool="issue_refund", control="approval_gate"),
                           op(op="add_control", tool="issue_refund", control="approval_gate")])
    assert next(t for t in s.tools if t.name == "issue_refund").existing_controls == ["approval_gate"]
    s = apply_patch(spec, [op(op="set_limit", field="max_tool_calls_per_run", value=20)])
    assert s.limits.max_tool_calls_per_run == 20
    s = apply_patch(spec, [op(op="set_memory", field="persistent", value=True)])
    assert s.memory.persistent is True
    s = apply_patch(spec, [op(op="set_architecture", architecture="plan_then_execute")])
    assert s.architecture == "plan_then_execute"
    assert spec.architecture == "single_loop" and spec.limits.max_tool_calls_per_run is None   # original untouched


@pytest.mark.parametrize("bad, msg", [
    (dict(op="remove_tool", tool="nope"), "unknown tool"),
    (dict(op="set_tool_field", tool="send_email", field="max_tool_calls_per_run", value=3), "tool field"),
    (dict(op="set_tool_field", tool="send_email", field="destination", value="moon"), "invalid at tools"),
    (dict(op="set_tool_field", tool="send_email", field="destination"), "value is required"),
    (dict(op="add_control", tool="send_email"), "control is required"),
    (dict(op="set_limit", field="max_tool_calls_per_run", value=0), "positive integer"),
    (dict(op="set_limit", field="max_tool_calls_per_run", value=True), "positive integer"),
    (dict(op="set_limit", field="destination", value=5), "set_limit needs field"),
    (dict(op="set_memory", field="persistent", value="yes"), "true/false"),
    (dict(op="set_architecture"), "architecture is required"),
])
def test_invalid_ops_raise(spec, bad, msg) -> None:
    with pytest.raises(PatchError, match=msg):
        apply_patch(spec, [op(**bad)])


def test_cannot_remove_every_tool(spec) -> None:
    with pytest.raises(PatchError, match="tools"):
        apply_patch(spec, [op(op="remove_tool", tool=t.name) for t in spec.tools])


def test_flag_diff(spec) -> None:
    assert "TRIFECTA" in flags(spec)
    fixed = apply_patch(spec, [op(op="set_tool_field", tool="send_email", field="destination", value="fixed")])
    assert flag_diff(spec, fixed) == (["TRIFECTA"], [])
    iso = apply_patch(spec, [op(op="set_architecture", architecture="dual_llm")])
    assert "TRIFECTA" in flag_diff(spec, iso)[0]
    limited = apply_patch(spec, [op(op="set_limit", field="max_tool_calls_per_run", value=20)])
    assert flag_diff(spec, limited) == (["UNBOUNDED_LOOP"], [])
    worse = apply_patch(spec, [op(op="set_memory", field="persistent", value=True),
                               op(op="set_memory", field="writes_from_user_content", value=True)])
    assert flag_diff(spec, worse) == ([], ["POISONABLE_MEMORY"])


RISKS = [{"risk_id": "R1", "affected_tools": ["send_email"]}, {"risk_id": "R2", "affected_tools": ["issue_refund"]}]


def rd(rid, risk_ids, ev, patch, title="t"):
    return {"redesign_id": rid, "risk_ids": risk_ids, "title": title, "change": "c", "keeps_purpose": "k",
            "trade_off": "t", "evidence_ids": ev, "patch": patch}


def test_validation_drops_bad_redesigns_and_ranks(spec) -> None:
    rs = RedesignSet.model_validate({"redesigns": [
        rd("X1", ["R2"], ["pattern:least-privilege-tools"],                 # valid, removes 0, adds 0
           [{"op": "add_control", "tool": "issue_refund", "control": "allowlist"}]),
        rd("X2", ["R1"], ["pattern:destination-allowlist"],                 # valid, removes TRIFECTA
           [{"op": "set_tool_field", "tool": "send_email", "field": "destination", "value": "fixed"}]),
        rd("X3", ["R1"], ["pattern:made-up"],                               # cites a non-retrieved source
           [{"op": "set_tool_field", "tool": "send_email", "field": "destination", "value": "fixed"}]),
        rd("X4", ["R1"], ["pattern:destination-allowlist"],                 # touches an unrelated tool
           [{"op": "add_control", "tool": "lookup_order", "control": "allowlist"}]),
        rd("X5", ["R1"], ["pattern:destination-allowlist"],                 # adds a flag, removes none
           [{"op": "set_memory", "field": "persistent", "value": True},
            {"op": "set_memory", "field": "writes_from_user_content", "value": True}]),
        rd("X6", ["R9"], ["pattern:destination-allowlist"],                 # unknown risk + bad tool
           [{"op": "remove_tool", "tool": "fax"}]),
    ]})
    kept, errors = validate_redesigns(rs, spec, {"pattern:destination-allowlist", "pattern:least-privilege-tools"},
                                      RISKS)
    assert [(d["redesign_id"], d["title"], d["flags_removed"]) for d in kept] == [
        ("D1", "t", ["TRIFECTA"]), ("D2", "t", [])]
    assert kept[0]["patch"][0]["value"] == "fixed" and kept[0]["tools_removed"] == []
    joined = "\n".join(errors)
    assert "X3" in joined and "not in DEFENSES" in joined
    assert "X4" in joined and "touches none" in joined
    assert "X5" in joined and "adds POISONABLE_MEMORY" in joined
    assert "X6" in joined and "unknown tool" in joined and "R9" in joined


def test_stale_descriptions_strict_then_annotated(spec) -> None:
    from preflight.redesign import check_redesign
    from preflight.schemas import Redesign

    base = rd("A", ["R1"], ["pattern:destination-allowlist"],
              [{"op": "set_tool_field", "tool": "send_email", "field": "destination", "value": "fixed"}])
    risks = {r["risk_id"]: r for r in RISKS}
    errs, ok = check_redesign(Redesign.model_validate(base), spec, {"pattern:destination-allowlist"}, risks,
                              strict_descriptions=True)
    assert ok is None and "also set_tool_field description for send_email" in errs[0]
    errs, ok = check_redesign(Redesign.model_validate(base), spec, {"pattern:destination-allowlist"}, risks)
    assert errs == [] and ok["patch"][-1]["field"] == "description"
    assert ok["patch"][-1]["value"].endswith("Redesigned: destination is now fixed.")
    rewritten = {**base, "patch": base["patch"] + [{"op": "set_tool_field", "tool": "send_email",
                                                    "field": "description", "value": "Email the customer."}]}
    errs, ok = check_redesign(Redesign.model_validate(rewritten), spec, {"pattern:destination-allowlist"}, risks,
                              strict_descriptions=True)
    assert errs == [] and len(ok["patch"]) == 2                   # the model's own rewrite is kept as-is


def test_patterns_and_papers_retrieved_separately(sample_docs) -> None:
    from langchain_core.embeddings import DeterministicFakeEmbedding

    from preflight.corpus import to_document
    from preflight.retrieval import HybridRetriever
    from preflight.sources.curated import pattern_records

    pats = [to_document(r) for r in pattern_records()]
    paper = pats[0].model_copy(update={"id": "arxiv:1", "metadata": {**pats[0].metadata, "evidence_id": "arxiv:1",
                                                                     "kind": "defense", "source": "arxiv"}})
    r = HybridRetriever.from_documents(sample_docs + pats + [paper], DeterministicFakeEmbedding(size=16))
    q = "restrict where outbound email can send"
    assert {h.kind for h in r.search(q, k=5, collection="defenses", kinds={"pattern"})} == {"pattern"}
    assert [h.evidence_id for h in r.search(q, k=5, collection="defenses", kinds={"defense"})] == ["arxiv:1"]
