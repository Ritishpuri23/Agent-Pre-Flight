"""The Pre-Flight LangGraph workflow.

A fixed workflow, not an autonomous agent: known steps, explicit loops, one human pause.
Dependencies (LLM backend, retriever, output dir) are injected through build_graph's closure.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, TypedDict

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from preflight import codegen
from preflight.config import RUNS_DIR
from preflight.llm import Backend
from preflight.redesign import validate_redesigns
from preflight.retrieval import HybridRetriever
from preflight.rules import RULE_QUERIES, flags_to_risks, scan
from preflight.taxonomy import mit_domain
from preflight.schemas import (AgentSpec, CapabilityProfiles, ReviewResponse, RiskRegisterDraft,
                               RuleFlag, load_spec)

MAX_DRAFT_ATTEMPTS = 3
MAX_EVIDENCE = 15          # incident-only corpora (v1, v1.5)
MAX_INCIDENTS = 12         # corpora with research papers (v2): incidents ≤ 12 + research ≤ 6
MAX_RESEARCH = 6
MAX_FRESH = 4               # newest items (fresh scan), searched separately; never in evals
REDESIGN_TOP_RISKS = 4      # design changes (spec patches) are proposed for the top 4 ranked risks
MAX_PATTERNS = 3            # defenses retrieved before drafting, so each risk comes with a fix: curated patterns
MAX_DEFENSE_PAPERS = 3      # and defense papers searched separately (papers would crowd out the 16 patterns)
K_PER_QUERY = 3


class PreflightState(TypedDict, total=False):
    spec_yaml: str                      # input: raw YAML text
    mode: Literal["interactive", "eval"]
    ablation: Literal["full", "llm_only", "rules_only"]
    exclude_ids: list[str]              # eval leakage control
    spec: dict                          # AgentSpec.model_dump()
    rule_flags: list[dict]              # RuleFlag dumps
    profiles: list[dict]                # CapabilityProfile dumps
    evidence: list[dict]                # Hit dumps (deduped, ≤15)
    draft: dict                         # RiskRegisterDraft dump
    draft_attempts: int
    first_draft_citation_errors: int    # measured for eval
    validation_errors: list[str]
    unverified_risk_ids: list[str]
    decisions: list[dict]
    review_error: str
    outputs: dict                       # {"review_json": path, ...}
    usage: dict                         # token totals per model
    # v1.5 / v2 additions
    as_of: str
    include_fresh: bool
    redesigns: list[dict]               # validated Redesign dumps + flags_removed/added, tools_removed
    defenses: list[dict]                # Hit dumps (patterns + defense papers) retrieved before drafting
    evals: list[dict]                   # incident-replay tests for fixed risks, checked (interactive builds)
    redesign_errors: list[str]          # what the last attempt got wrong (dropped redesigns)


# ---------- Pure helpers (unit-tested directly) ----------

def merge_usage(total: dict, new: dict) -> dict:
    """Add per-model token counts from get_usage_metadata_callback into a running total."""
    out = {m: dict(v) for m, v in (total or {}).items()}
    for model, usage in (new or {}).items():
        slot = out.setdefault(model, {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0})
        for key in ("input_tokens", "output_tokens", "total_tokens"):
            slot[key] = slot.get(key, 0) + int(usage.get(key, 0) or 0)
    return out


def round_robin(rankings: list[list[dict]], cap: int) -> list[dict]:
    """Interleave ranked hit lists (1st of each, then 2nd of each...), dedupe by id, cap."""
    seen: set[str] = set()
    out: list[dict] = []
    for rank in range(max((len(r) for r in rankings), default=0)):
        for ranking in rankings:
            if rank < len(ranking) and ranking[rank]["incident_id"] not in seen:
                seen.add(ranking[rank]["incident_id"])
                out.append(ranking[rank])
                if len(out) == cap:
                    return out
    return out


def validate_draft_against(draft: dict, spec: AgentSpec, evidence_ids: set[str],
                           rule_flags: list[dict], defense_ids: set[str] = frozenset()) -> tuple[list[str], int]:
    """Deterministic checks on a draft. Returns (errors, number_of_citation_errors)."""
    errors: list[str] = []
    citation_errors = 0
    tools = {t.name: t for t in spec.tools}
    risk_ids = [r["risk_id"] for r in draft["risks"]]
    for rid in {r for r in risk_ids if risk_ids.count(r) > 1}:
        errors.append(f"risk_id {rid} is used more than once; risk ids must be unique")
    for risk in draft["risks"]:
        rid = risk["risk_id"]
        for eid in risk["evidence_ids"]:
            if eid not in evidence_ids:
                citation_errors += 1
                errors.append(f"{rid}: evidence id '{eid}' is not in EVIDENCE; cite only listed ids")
        for eid in risk.get("fix_evidence_ids") or []:
            if eid not in evidence_ids | defense_ids:     # not counted in citation_errors (an eval metric)
                errors.append(f"{rid}: fix evidence id '{eid}' is not in DEFENSES or EVIDENCE")
        for t in risk["affected_tools"]:
            if t not in tools:
                errors.append(f"{rid}: affected tool '{t}' is not in the spec")
        for m in risk["mitigations"]:
            if m.get("tool") and m["tool"] not in tools:
                errors.append(f"{rid}: mitigation tool '{m['tool']}' is not in the spec")
            if m.get("threshold_arg") and m.get("threshold_value") is None:
                errors.append(f"{rid}: threshold_arg '{m['threshold_arg']}' needs a numeric threshold_value")
            if m.get("threshold_arg"):
                tool = tools.get(m.get("tool") or "")
                if tool is None:
                    errors.append(f"{rid}: a threshold needs a valid mitigation tool")
                elif m["threshold_arg"] not in tool.args:
                    errors.append(f"{rid}: threshold_arg '{m['threshold_arg']}' is not an argument of "
                                  f"{tool.name} (args: {', '.join(tool.args) or 'none'})")
            if m["type"] in ("call_limit", "model_call_limit") and not m.get("limit"):
                errors.append(f"{rid}: {m['type']} needs a positive limit")
    covered = {r["failure_class"] for r in draft["risks"]}
    for f in rule_flags:
        if f["failure_class"] not in covered:
            errors.append(f"rule flag {f['rule_id']} ({f['failure_class']}) is not covered by any risk")
    return errors, citation_errors


def repair_draft(draft: dict, spec: AgentSpec, evidence_ids: set[str],
                 defense_ids: set[str] = frozenset()) -> tuple[dict, list[str]]:
    """Fallback after the last attempt: strip invalid citations, unknown tools and bad thresholds.

    Returns (repaired draft, ids of risks that were changed -> shown as unverified).
    """
    tools = {t.name: t for t in spec.tools}
    unverified: list[str] = []
    risks = []
    for risk in draft["risks"]:
        r = {**risk, "mitigations": [dict(m) for m in risk["mitigations"]]}
        changed = False
        kept = [e for e in r["evidence_ids"] if e in evidence_ids]
        if kept != r["evidence_ids"]:
            r["evidence_ids"], changed = kept, True
        fix_kept = [e for e in r.get("fix_evidence_ids") or [] if e in evidence_ids | defense_ids]
        if fix_kept != (r.get("fix_evidence_ids") or []):
            r["fix_evidence_ids"], changed = fix_kept, True
        known = [t for t in r["affected_tools"] if t in tools]
        if known != r["affected_tools"]:
            r["affected_tools"], changed = known, True
        for m in r["mitigations"]:
            if m.get("tool") and m["tool"] not in tools:
                m["tool"], changed = None, True
            if m.get("threshold_arg") and (not m.get("tool") or m["threshold_arg"] not in tools[m["tool"]].args
                                           or m.get("threshold_value") is None):
                m.update(threshold_arg=None, threshold_op=None, threshold_value=None)
                changed = True
        if changed:
            unverified.append(r["risk_id"])
        risks.append(r)
    return {**draft, "risks": risks}, unverified


def renumber_risks(draft: dict) -> dict:
    """Give risks canonical ids R1..Rn in the order the drafter wrote them."""
    return {**draft, "risks": [{**r, "risk_id": f"R{i}"} for i, r in enumerate(draft["risks"], start=1)]}


EVIDENCE_KEYS = ("incident_id", "title", "incident_type", "severity", "permalink", "url", "snippet",
                 "owasp_llm", "owasp_agentic", "source", "source_name", "collection", "kind", "fresh", "verified")


def attach_evidence(risks: list[dict], evidence: list[dict]) -> list[dict]:
    """Add the cited evidence (title, type, links, snippet) to each risk for display."""
    by_id = {e["incident_id"]: e for e in evidence}
    return [{**r, "evidence": [{k: by_id[i].get(k) for k in EVIDENCE_KEYS} for i in r["evidence_ids"] if i in by_id]}
            for r in risks]


def attach_defenses(redesigns: list[dict], defenses: list[dict]) -> list[dict]:
    """Add the cited defenses (title, link, kind) to each redesign for display."""
    by_id = {d["incident_id"]: d for d in defenses}
    keys = ("incident_id", "title", "permalink", "url", "kind", "source_name", "collection")
    return [{**rd, "evidence": [{k: by_id[i].get(k) for k in keys} for i in rd["evidence_ids"] if i in by_id]}
            for rd in redesigns]


# ---------- Graph ----------

def build_graph(backend: Backend | None, retriever: HybridRetriever | None, checkpointer=None,
                runs_dir: Path = RUNS_DIR, index_manifest: dict | None = None):
    """Wire the nodes and edges and compile with the given checkpointer.

    index_manifest: corpus/embedding versions for review.json when no retriever is loaded (resume).
    """

    def spec_of(state: PreflightState) -> AgentSpec:
        return AgentSpec.model_validate(state["spec"])

    def flags_of(state: PreflightState) -> list[RuleFlag]:
        return [RuleFlag.model_validate(f) for f in state.get("rule_flags", [])]

    # --- deterministic nodes ---
    def load_spec_node(state: PreflightState) -> dict:
        return {"spec": load_spec(state["spec_yaml"]).model_dump()}

    def rule_scan(state: PreflightState) -> dict:
        return {"rule_flags": [f.model_dump() for f in scan(spec_of(state))]}

    has_research = retriever is not None and any(
        d.metadata.get("collection") == "research" for d in retriever.docs)
    has_defenses = retriever is not None and any(
        d.metadata.get("collection") == "defenses" for d in retriever.docs)
    can_redesign = has_defenses and backend is not None and hasattr(backend, "propose_redesigns")

    def include_fresh(state: PreflightState) -> bool:
        """Newest (fresh-scan) items: on by default in reviews, never in evals."""
        return bool(state.get("include_fresh", state.get("mode") != "eval")) and state.get("mode") != "eval"

    def defenses_for(state: PreflightState, queries: list[str], kinds: set[str], cap: int) -> list[dict]:
        rankings = []
        for q in queries:
            hits = retriever.search(q, k=K_PER_QUERY, collection="defenses", kinds=kinds,
                                    exclude=set(state.get("exclude_ids", [])), as_of=state.get("as_of") or None)
            rankings.append([{**h.model_dump(), **{k: retriever.by_id[h.evidence_id].metadata.get(k)
                                                   for k in ("patch_hint", "trade_off")}} for h in hits])
        return round_robin(rankings, cap)

    def retrieve_defenses(state: PreflightState) -> dict:
        """Patterns and defense papers for the same queries as the evidence, so each risk comes with a fix."""
        queries = [p["retrieval_query"] for p in state.get("profiles", [])] + \
                  [RULE_QUERIES[f["rule_id"]] for f in state.get("rule_flags", [])]
        return {"defenses": defenses_for(state, queries, {"pattern"}, MAX_PATTERNS)
                + defenses_for(state, queries, {"defense"}, MAX_DEFENSE_PAPERS)}

    def retrieve_evidence(state: PreflightState) -> dict:
        exclude = set(state.get("exclude_ids", []))
        as_of = state.get("as_of") or None              # eval time travel: only evidence dated before this

        def pass_for(collections: tuple[str, ...], cap: int, fresh_only: bool = False) -> list[dict]:
            rankings: list[list[dict]] = []
            for collection in collections:
                for p in state.get("profiles", []):
                    hits = retriever.search(p["retrieval_query"], k=K_PER_QUERY, exclude=exclude, as_of=as_of,
                                            collection=collection, fresh_only=fresh_only)
                    rankings.append([h.model_dump() for h in hits])
                for f in state.get("rule_flags", []):
                    hits = retriever.search(RULE_QUERIES[f["rule_id"]], k=K_PER_QUERY, exclude=exclude,
                                            classes={f["failure_class"]}, as_of=as_of, collection=collection,
                                            fresh_only=fresh_only)
                    rankings.append([h.model_dump() for h in hits])
            return round_robin(rankings, cap)

        if not has_research:
            evidence = pass_for(("incidents",), MAX_EVIDENCE)
        else:
            evidence = pass_for(("incidents",), MAX_INCIDENTS) + pass_for(("research",), MAX_RESEARCH)
        if include_fresh(state):                    # newest items: a separate, small pass
            evidence += pass_for(("incidents", "research"), MAX_FRESH, fresh_only=True)
        return {"evidence": evidence}

    def validate_draft(state: PreflightState) -> dict:
        spec = spec_of(state)
        evidence_ids = {e["incident_id"] for e in state.get("evidence", [])}
        defense_ids = {d["incident_id"] for d in state.get("defenses", [])}
        draft = state["draft"]
        errors, citation_errors = validate_draft_against(draft, spec, evidence_ids, state.get("rule_flags", []),
                                                         defense_ids)
        update: dict = {"validation_errors": errors, "unverified_risk_ids": []}
        if state.get("draft_attempts", 0) == 1:
            update["first_draft_citation_errors"] = citation_errors
        if errors and state.get("draft_attempts", 0) >= MAX_DRAFT_ATTEMPTS:
            draft, unverified = repair_draft(draft, spec, evidence_ids, defense_ids)
            remaining, _ = validate_draft_against(draft, spec, evidence_ids, state.get("rule_flags", []), defense_ids)
            update.update(draft=draft, unverified_risk_ids=unverified, validation_errors=remaining)
        return update

    def rules_to_draft(state: PreflightState) -> dict:
        return {"draft": {"risks": flags_to_risks(flags_of(state))}, "draft_attempts": 0,
                "validation_errors": [], "unverified_risk_ids": []}

    def auto_accept(state: PreflightState) -> dict:
        return {"decisions": [{"risk_id": r["risk_id"], "decision": "reject"} for r in state["draft"]["risks"]]}

    manifest = getattr(retriever, "manifest", None) or index_manifest or {}
    meta = {"model": getattr(backend, "model_id", None), "corpus_version": manifest.get("corpus_version"),
            "corpus": manifest.get("corpus", "v1"), "embeddings": manifest.get("embeddings")}

    def generate_outputs(state: PreflightState, config: RunnableConfig) -> dict:
        thread_id = config["configurable"]["thread_id"]
        return {"outputs": codegen.write_outputs(dict(state), runs_dir / thread_id, meta)}

    # --- LLM nodes ---
    def profile_capabilities(state: PreflightState) -> dict:
        with get_usage_metadata_callback() as cb:
            profiles = backend.profile_capabilities(spec_of(state), flags_of(state))
        return {"profiles": [p.model_dump() for p in profiles.profiles],
                "usage": merge_usage(state.get("usage", {}), cb.usage_metadata)}

    def draft_risks(state: PreflightState) -> dict:
        profiles = (CapabilityProfiles.model_validate({"profiles": state["profiles"]})
                    if state.get("profiles") else None)
        errors = state.get("validation_errors", []) if state.get("draft_attempts", 0) else []
        with get_usage_metadata_callback() as cb:
            draft: RiskRegisterDraft = backend.draft_risks(
                spec_of(state), flags_of(state), profiles, state.get("evidence", []),
                state.get("defenses", []), errors)
        return {"draft": renumber_risks(draft.model_dump()), "draft_attempts": state.get("draft_attempts", 0) + 1,
                "usage": merge_usage(state.get("usage", {}), cb.usage_metadata)}

    def propose_redesigns(state: PreflightState) -> dict:
        """defenses for the top risks -> LLM redesigns -> deterministic checks (retry once)."""
        spec = spec_of(state)
        top = codegen.rank_risks(state["draft"]["risks"], state.get("rule_flags", []))[:REDESIGN_TOP_RISKS]
        defenses = state.get("defenses", [])          # retrieved once, before drafting
        defense_ids = {d["incident_id"] for d in defenses}
        usage = state.get("usage", {})
        kept, errors = [], []
        for attempt in range(2):                        # first try + one retry with the errors
            with get_usage_metadata_callback() as cb:
                rs = backend.propose_redesigns(spec, flags_of(state), top, defenses, errors)
            usage = merge_usage(usage, cb.usage_metadata)
            # 1st attempt: a stale tool description is an error (retried); 2nd: annotate it instead of dropping
            kept, errors = validate_redesigns(rs, spec, defense_ids, top, strict_descriptions=attempt == 0)
            if not errors:
                break
        return {"redesigns": kept, "redesign_errors": errors, "usage": usage}

    def draft_evals(state: PreflightState) -> dict:
        """One model call at build time: incident-replay tests for the fixed risks. Never blocks the build."""
        from preflight.evals import EvalSet, keep_replays

        fixed_ids = {d["risk_id"] for d in state.get("decisions", []) if d["decision"] == "reject"}
        fixed = [r for r in state["draft"]["risks"] if r["risk_id"] in fixed_ids]
        cited = {i for r in fixed for i in r.get("evidence_ids", [])}
        if backend is None or not hasattr(backend, "draft_evals") or not cited:   # nothing to replay
            return {"evals": []}
        try:
            with get_usage_metadata_callback() as cb:
                proposed = backend.draft_evals(spec_of(state), fixed, state.get("evidence", []))
        except Exception:  # noqa: BLE001 - the template tests still ship
            return {"evals": []}
        return {"evals": keep_replays(EvalSet.model_validate(proposed.model_dump()), dict(state)),
                "usage": merge_usage(state.get("usage", {}), cb.usage_metadata)}

    # --- human review ---
    def human_review(state: PreflightState) -> dict:
        # interrupt() FIRST: this node re-runs from the top on resume, so nothing with side effects before it.
        ranked = codegen.rank_risks(state["draft"]["risks"], state.get("rule_flags", []))
        payload = {
            "risks": review_cards(ranked, state),
            "rule_flags": state.get("rule_flags", []),
            "unverified": state.get("unverified_risk_ids", []),
            "error": state.get("review_error", ""),
        }
        resp: ReviewResponse = interrupt(payload, response_schema=ReviewResponse)
        if isinstance(resp, dict):          # defensive: older langgraph returns the raw value
            resp = ReviewResponse.model_validate(resp)
        expected = {r["risk_id"] for r in state["draft"]["risks"]}
        got = [d.risk_id for d in resp.decisions]
        missing, extra = expected - set(got), set(got) - expected
        dupes = {g for g in got if got.count(g) > 1}
        if missing or extra or dupes:
            parts = []
            if missing:
                parts.append(f"missing decisions for {', '.join(sorted(missing))}")
            if extra:
                parts.append(f"unknown risk ids {', '.join(sorted(extra))}")
            if dupes:
                parts.append(f"duplicate decisions for {', '.join(sorted(dupes))}")
            return {"review_error": "; ".join(parts)}
        return {"decisions": [d.model_dump() for d in resp.decisions], "review_error": ""}

    def review_cards(ranked: list[dict], state: PreflightState) -> list[dict]:
        """Each risk with its evidence, its fix's evidence and source, MIT domain and attached design changes."""
        rules_only = state.get("ablation") == "rules_only"
        defenses = {d["incident_id"]: d for d in state.get("defenses", [])}
        lookup = {**{e["incident_id"]: e for e in state.get("evidence", [])}, **defenses}
        changes = attach_defenses(state.get("redesigns", []), state.get("defenses", []))
        cards = []
        for r in attach_evidence(ranked, state.get("evidence", [])):
            fix_ids = r.get("fix_evidence_ids") or []
            cards.append({**r,
                          "fix_evidence": [{k: lookup[i].get(k) for k in EVIDENCE_KEYS} for i in fix_ids if i in lookup],
                          "fix_source": "rule default" if rules_only else ("cited" if fix_ids else "LLM reasoning"),
                          "mit_domain": mit_domain(r["failure_class"]),
                          "design_changes": [d for d in changes if r["risk_id"] in d["risk_ids"]]})
        return cards

    # --- routers ---
    def after_rule_scan(state: PreflightState) -> str:
        return "rules_to_draft" if state.get("ablation") == "rules_only" else "profile_capabilities"

    def after_profile(state: PreflightState) -> str:
        return "draft_risks" if state.get("ablation") == "llm_only" else "retrieve_evidence"

    def after_evidence(state: PreflightState) -> str:
        return "retrieve_defenses" if has_defenses else "draft_risks"

    def after_validate(state: PreflightState) -> str:
        if state.get("validation_errors") and state.get("draft_attempts", 0) < MAX_DRAFT_ATTEMPTS:
            return "draft_risks"
        # redesigns: full interactive reviews on a corpus with defenses (skipped in evals: not scored, costs tokens)
        if can_redesign and state.get("ablation", "full") == "full" and state.get("mode") != "eval":
            return "propose_redesigns"
        return by_mode(state)

    def by_mode(state: PreflightState) -> str:
        return "auto_accept" if state.get("mode") == "eval" else "human_review"

    def after_review(state: PreflightState) -> str:
        if state.get("review_error"):
            return "human_review"
        return "generate_outputs" if state.get("ablation") == "rules_only" else "draft_evals"

    g = StateGraph(PreflightState)
    g.add_node("load_spec", load_spec_node)
    g.add_node("rule_scan", rule_scan)
    g.add_node("profile_capabilities", profile_capabilities)
    g.add_node("retrieve_evidence", retrieve_evidence)
    g.add_node("retrieve_defenses", retrieve_defenses)
    g.add_node("draft_risks", draft_risks)
    g.add_node("validate_draft", validate_draft)
    g.add_node("rules_to_draft", rules_to_draft)
    g.add_node("propose_redesigns", propose_redesigns)
    g.add_node("human_review", human_review)
    g.add_node("auto_accept", auto_accept)
    g.add_node("generate_outputs", generate_outputs)
    g.add_node("draft_evals", draft_evals)

    g.add_edge(START, "load_spec")
    g.add_edge("load_spec", "rule_scan")
    g.add_conditional_edges("rule_scan", after_rule_scan, ["rules_to_draft", "profile_capabilities"])
    g.add_conditional_edges("profile_capabilities", after_profile, ["draft_risks", "retrieve_evidence"])
    g.add_conditional_edges("retrieve_evidence", after_evidence, ["retrieve_defenses", "draft_risks"])
    g.add_edge("retrieve_defenses", "draft_risks")
    g.add_edge("draft_risks", "validate_draft")
    g.add_conditional_edges("validate_draft", after_validate,
                            ["draft_risks", "propose_redesigns", "human_review", "auto_accept"])
    g.add_conditional_edges("propose_redesigns", by_mode, ["human_review", "auto_accept"])
    g.add_conditional_edges("rules_to_draft", by_mode, ["human_review", "auto_accept"])
    g.add_conditional_edges("human_review", after_review, ["human_review", "draft_evals", "generate_outputs"])
    g.add_edge("draft_evals", "generate_outputs")
    g.add_edge("auto_accept", "generate_outputs")
    g.add_edge("generate_outputs", END)
    return g.compile(checkpointer=checkpointer)
