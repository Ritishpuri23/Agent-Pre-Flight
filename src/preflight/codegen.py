"""Ranking, guardrail code and the output files (agent_spec.md, system_prompt.md, spec.reviewed.yaml,
guardrails.py, review.json).

LLM text never becomes code. Mitigations are reduced to a GuardrailPlan made only of
validated identifiers (tool/arg names), numbers and fixed literals; templates render it.
Everything is written to runs/<thread_id>/ and overwritten, so re-running is idempotent.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
RISK_ID = re.compile(r"^R\d+$")
OPS = {"gt": ">", "gte": ">=", "lt": "<", "lte": "<="}
PII_TYPES = ("email", "credit_card", "ip", "mac_address", "url")
CODE_TYPES = ("approval_gate", "call_limit", "model_call_limit", "pii_redaction")
ALLOWED_DECISIONS = ["approve", "edit", "reject"]

LIKELIHOOD_W = {"low": 1, "medium": 2, "high": 3}
IMPACT_W = {"low": 1, "medium": 2, "high": 3, "critical": 4}
RULE_BONUS = 2


# ---------- Ranking ----------

def risk_number(risk_id: str) -> int:
    """'R12' -> 12; anything unparsable sorts last."""
    m = re.fullmatch(r"R(\d+)", risk_id.strip())
    return int(m.group(1)) if m else 10**6


def risk_score(risk: dict, flagged_classes: set[str], bonus: int = RULE_BONUS) -> int:
    """likelihood × impact, + bonus when a rule flagged the same failure class."""
    score = LIKELIHOOD_W[risk["likelihood"]] * IMPACT_W[risk["impact"]]
    return score + (bonus if risk["failure_class"] in flagged_classes else 0)


def rank_risks(risks: list[dict], rule_flags: list[dict], bonus: int | None = None) -> list[dict]:
    """Return copies of the risks with a 'score', sorted by score desc, then risk number."""
    flagged = {f["failure_class"] for f in rule_flags}
    bonus = RULE_BONUS if bonus is None else bonus
    scored = [{**r, "score": risk_score(r, flagged, bonus)} for r in risks]
    return sorted(scored, key=lambda r: (-r["score"], risk_number(r["risk_id"])))


# ---------- Mitigation selection + validation ----------

def is_code_mitigation(m: dict) -> bool:
    """True if the mitigation can become middleware (otherwise it is a manual control)."""
    t = m["type"]
    if t == "approval_gate":
        return bool(m.get("tool"))
    if t in ("call_limit", "model_call_limit"):
        return bool(m.get("limit"))
    if t == "pii_redaction":
        return m.get("pii_type") in PII_TYPES
    return False


def check_mitigation(m: dict, spec_tools: dict[str, list[str]]) -> list[str]:
    """Deterministic checks for one code-able mitigation. Returns error strings (empty = ok)."""
    errors: list[str] = []
    tool = m.get("tool")
    if tool is not None and (not IDENT.match(tool) or tool not in spec_tools):
        errors.append(f"unknown tool {tool!r}")
    if m["type"] == "approval_gate" and m.get("threshold_arg"):
        arg = m["threshold_arg"]
        if not IDENT.match(arg) or tool not in spec_tools or arg not in spec_tools[tool]:
            errors.append(f"{tool}: unknown arg {arg!r}")
        if (m.get("threshold_op") or "gt") not in OPS:
            errors.append(f"{tool}: bad threshold_op {m.get('threshold_op')!r}")
        value = m.get("threshold_value")
        if value is None or not math.isfinite(float(value)):
            errors.append(f"{tool}: threshold_value must be a finite number")
    if m["type"] in ("call_limit", "model_call_limit"):
        limit = m.get("limit")
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            errors.append(f"{m['type']}: limit must be a positive integer")
    if m["type"] == "pii_redaction" and m.get("pii_type") not in PII_TYPES:
        errors.append(f"pii_redaction: pii_type must be one of {', '.join(PII_TYPES)}")
    return errors


def mitigations_by_risk(risks: list[dict], decisions: list[dict]) -> dict[str, list[dict]]:
    """The proposed mitigations of every rejected (= fix it) risk."""
    by_id = {r["risk_id"]: r for r in risks}
    return {d["risk_id"]: by_id[d["risk_id"]]["mitigations"] for d in decisions
            if d["decision"] == "reject" and d["risk_id"] in by_id}


# ---------- Guardrail plan ----------

@dataclass
class GuardrailPlan:
    """The validated, deterministic content of guardrails.py."""

    gates: dict[str, list[tuple[str, str, float] | None]] = field(default_factory=dict)  # None = always
    tool_limits: dict[str, int] = field(default_factory=dict)
    global_tool_limit: int | None = None
    model_limit: int | None = None
    pii_types: set[str] = field(default_factory=set)
    sources: dict[str, set[str]] = field(default_factory=dict)  # guardrail key -> risk ids

    def _src(self, key: str, risk_id: str) -> None:
        if RISK_ID.match(risk_id):
            self.sources.setdefault(key, set()).add(risk_id)

    def is_empty(self) -> bool:
        return not (self.gates or self.tool_limits or self.global_tool_limit or self.model_limit
                    or self.pii_types)


def build_plan(by_risk: dict[str, list[dict]], spec_tools: dict[str, list[str]]) -> GuardrailPlan:
    """Merge code-able mitigations into a plan; raise ValueError on anything invalid.

    Merging: several gates on one tool -> OR of conditions (an unconditional gate wins);
    several limits -> the strictest (smallest).
    """
    plan = GuardrailPlan()
    for risk_id in sorted(by_risk, key=risk_number):
        for m in by_risk[risk_id]:
            if not is_code_mitigation(m):
                continue
            errors = check_mitigation(m, spec_tools)
            if errors:
                raise ValueError(f"{risk_id}: " + "; ".join(errors))
            tool, kind = m.get("tool"), m["type"]
            if kind == "approval_gate":
                cond = None
                if m.get("threshold_arg"):
                    cond = (m["threshold_arg"], m.get("threshold_op") or "gt", float(m["threshold_value"]))
                plan.gates.setdefault(tool, [])
                if cond not in plan.gates[tool]:
                    plan.gates[tool].append(cond)
                plan._src(f"gate:{tool}", risk_id)
            elif kind == "call_limit" and tool:
                plan.tool_limits[tool] = min(plan.tool_limits.get(tool, m["limit"]), m["limit"])
                plan._src(f"limit:{tool}", risk_id)
            elif kind == "call_limit":
                plan.global_tool_limit = min(plan.global_tool_limit or m["limit"], m["limit"])
                plan._src("limit:*", risk_id)
            elif kind == "model_call_limit":
                plan.model_limit = min(plan.model_limit or m["limit"], m["limit"])
                plan._src("model_limit", risk_id)
            elif kind == "pii_redaction":
                plan.pii_types.add(m["pii_type"])
                plan._src(f"pii:{m['pii_type']}", risk_id)
    plan.gates = {t: [None] if None in conds else simplify_conditions(conds) for t, conds in plan.gates.items()}
    return plan


def simplify_conditions(conds: list[tuple[str, str, float]]) -> list[tuple[str, str, float]]:
    """Drop OR-ed conditions that a broader one already covers (same arg, same op).

    For gt/gte the smallest threshold fires most often; for lt/lte the largest does.
    """
    best: dict[tuple[str, str], float] = {}
    for arg, op, val in conds:
        key = (arg, op)
        if key not in best:
            best[key] = val
        else:
            best[key] = min(best[key], val) if op in ("gt", "gte") else max(best[key], val)
    return sorted((arg, op, val) for (arg, op), val in best.items())


def _safe_comment(text: str) -> str:
    """Restrict free-ish text (e.g. a thread id) to a safe character set for a code comment."""
    return re.sub(r"[^A-Za-z0-9_.:-]", "_", text)[:80]


def _cite(plan: GuardrailPlan, key: str) -> str:
    ids = sorted(plan.sources.get(key, set()), key=risk_number)
    return f"  # {', '.join(ids)}" if ids else ""


def _condition_code(conds: list[tuple[str, str, float]]) -> str:
    return " or ".join(f"_num(req, {arg!r}) {OPS[op]} {val!r}" for arg, op, val in sorted(conds))


def render_guardrails_py(plan: GuardrailPlan, review_id: str) -> str:
    """Render the plan as an importable module exposing build_middleware()."""
    imports = []
    if plan.gates:
        imports.append("HumanInTheLoopMiddleware")
    if plan.tool_limits or plan.global_tool_limit:
        imports.append("ToolCallLimitMiddleware")
    if plan.model_limit:
        imports.append("ModelCallLimitMiddleware")
    if plan.pii_types:
        imports.append("PIIMiddleware")

    out = [
        f'"""AUTO-GENERATED by Agent Pre-Flight (review {_safe_comment(review_id)}).',
        "",
        "Do not edit by hand; change the review decisions and regenerate.",
        "Usage: create_agent(model, tools, middleware=build_middleware(), checkpointer=...)",
        '"""',
        "",
    ]
    if imports:
        out.append(f"from langchain.agents.middleware import {', '.join(sorted(imports))}")
        out.append("")
    gated_when = {t: [c for c in conds if c is not None] for t, conds in plan.gates.items()
                  if None not in conds}
    if gated_when:
        out += [
            "",
            "def _num(req, name: str) -> float:",
            '    """Numeric tool-call argument (raises if missing or not a number)."""',
            '    return float(req.tool_call["args"][name])',
            "",
        ]
        for tool in sorted(gated_when):
            out += [
                "",
                f"def _{tool}_when(req) -> bool:",
                f'    """Ask a human before {tool} when the threshold is crossed."""',
                "    try:",
                f"        return {_condition_code(gated_when[tool])}",
                "    except (KeyError, TypeError, ValueError):",
                "        return True  # unreadable argument: fail closed and ask a human",
                "",
            ]
    out += ["", "def build_middleware() -> list:", '    """Middleware list for create_agent()."""',
            "    return ["]
    if plan.gates:
        out.append("        HumanInTheLoopMiddleware(interrupt_on={")
        for tool in sorted(plan.gates):
            when = f', "when": _{tool}_when' if tool in gated_when else ""
            out.append(f'            {tool!r}: {{"allowed_decisions": {json.dumps(ALLOWED_DECISIONS)}{when}}},'
                       f"{_cite(plan, 'gate:' + tool)}")
        out.append("        }),")
    for tool in sorted(plan.tool_limits):
        out.append(f"        ToolCallLimitMiddleware(tool_name={tool!r}, run_limit={plan.tool_limits[tool]}),"
                   f"{_cite(plan, 'limit:' + tool)}")
    if plan.global_tool_limit:
        out.append(f"        ToolCallLimitMiddleware(run_limit={plan.global_tool_limit}),{_cite(plan, 'limit:*')}")
    if plan.model_limit:
        out.append(f"        ModelCallLimitMiddleware(run_limit={plan.model_limit}),{_cite(plan, 'model_limit')}")
    for pii in sorted(plan.pii_types):
        out.append(f'        PIIMiddleware({pii!r}, strategy="redact", apply_to_output=True),'
                   f"{_cite(plan, 'pii:' + pii)}")
    out += ["    ]", ""]
    return "\n".join(out)


def spec_tools_of(spec: dict) -> dict[str, list[str]]:
    """tool name -> list of argument names."""
    return {t["name"]: list(t.get("args", {})) for t in spec.get("tools", [])}


def write_review_json(state: dict, review_id: str, meta: dict, path: Path, fix) -> None:
    """The audit trail: hashes, versions, timestamps, flags, risks, decisions, applied fixes, usage."""
    from preflight.render import review_precedents
    risks = rank_risks(state.get("draft", {}).get("risks", []), state.get("rule_flags", []))
    review = {
        "review_id": review_id,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "spec_sha256": hashlib.sha256(state.get("spec_yaml", "").encode()).hexdigest(),
        "spec_name": state.get("spec", {}).get("name"),
        "mode": state.get("mode"),
        "ablation": state.get("ablation"),
        "model": meta.get("model"),
        "corpus": meta.get("corpus"),
        "corpus_version": meta.get("corpus_version"),
        "embeddings": meta.get("embeddings"),
        "draft_attempts": state.get("draft_attempts", 0),
        "first_draft_citation_errors": state.get("first_draft_citation_errors"),
        "validation_errors": state.get("validation_errors", []),
        "unverified_risk_ids": state.get("unverified_risk_ids", []),
        "rule_flags": state.get("rule_flags", []),
        "evidence_ids": [e["incident_id"] for e in state.get("evidence", [])],
        "defense_ids": [d["incident_id"] for d in state.get("defenses", [])],
        "risks": risks,
        "decisions": state.get("decisions", []),
        "redesigns": state.get("redesigns", []),
        "redesign_errors": state.get("redesign_errors", []),
        "flags_before": fix.flags_before,
        "flags_after": fix.flags_after,
        "applied_changes": fix.applied_changes,
        "skipped": fix.skipped,
        "precedents": [{"incident_id": p["incident_id"], "status": p["status"]} for p in review_precedents(state, fix)],
        "usage": state.get("usage", {}),
    }
    path.write_text(json.dumps(review, indent=2, ensure_ascii=False) + "\n")


def write_outputs(state: dict, out_dir: Path, meta: dict | None = None) -> dict[str, str]:
    """Write the Agent Spec outputs to out_dir (overwritten: idempotent) and return their paths."""
    from preflight.agent_spec import apply_fixes
    from preflight.render import render_agent_spec_md, render_spec_yaml, render_system_prompt
    from preflight.schemas import AgentSpec

    meta = meta or {}
    review_id = out_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    risks = state.get("draft", {}).get("risks", [])
    fix = apply_fixes(AgentSpec.model_validate(state["spec"]), risks, state.get("decisions", []),
                      state.get("redesigns", []))
    tools_now = spec_tools_of(fix.spec.model_dump())            # guardrails target the reviewed spec
    by_risk = {rid: [m for m in ms if not m.get("tool") or m["tool"] in tools_now]
               for rid, ms in mitigations_by_risk(risks, state.get("decisions", [])).items()}
    paths = {
        "agent_spec_md": out_dir / "agent_spec.md",
        "system_prompt_md": out_dir / "system_prompt.md",
        "spec_reviewed_yaml": out_dir / "spec.reviewed.yaml",
        "guardrails_py": out_dir / "guardrails.py",
        "review_json": out_dir / "review.json",
    }
    paths["agent_spec_md"].write_text(render_agent_spec_md(state, fix, review_id))
    paths["system_prompt_md"].write_text(render_system_prompt(state, fix))
    paths["spec_reviewed_yaml"].write_text(render_spec_yaml(fix, review_id))
    paths["guardrails_py"].write_text(render_guardrails_py(build_plan(by_risk, tools_now), review_id))
    write_review_json(state, review_id, meta, paths["review_json"], fix)
    return {k: str(v) for k, v in paths.items()}
