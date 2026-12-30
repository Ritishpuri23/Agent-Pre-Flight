"""Apply a review's decisions to the spec: the reviewed agent spec behind every output part.

Rejected risks get their fix. Design changes (spec patches) apply first, in rank order, when any risk
they address is rejected; one that conflicts with an earlier change or adds a rule flag is skipped with
a reason. Then each rejected risk's guardrail mitigations are recorded in the spec where the spec has a
field for them. Everything is deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from preflight.redesign import PatchError, apply_patch, flag_diff
from preflight.rules import scan
from preflight.schemas import AgentSpec, SpecPatchOp

TOOL_CONTROLS = {"approval_gate", "sandbox", "pii_redaction"}      # mitigation type -> existing_controls entry
LIMITS = {"call_limit": "max_tool_calls_per_run", "model_call_limit": "max_model_calls_per_run"}


@dataclass
class FixResult:
    spec: AgentSpec
    applied_changes: list[str] = field(default_factory=list)   # design-change ids applied
    skipped: list[str] = field(default_factory=list)           # one line each: "D2 skipped: ..."
    flags_before: list[str] = field(default_factory=list)
    flags_after: list[str] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)          # risk dicts the reviewer rejected (fixed)
    accepted: list[dict] = field(default_factory=list)          # risk dicts the reviewer accepted


def _rule_ids(spec: AgentSpec) -> list[str]:
    return [f.rule_id for f in scan(spec)]


def _apply_mitigations(spec: AgentSpec, mitigations: list[dict]) -> AgentSpec:
    """Record guardrail mitigations in the spec's own fields. Limits only ever go down."""
    data = spec.model_dump()
    tools = {t["name"]: t for t in data["tools"]}
    for m in mitigations:
        kind, tool = m.get("type"), m.get("tool")
        if kind in TOOL_CONTROLS and tool in tools and kind not in tools[tool]["existing_controls"]:
            tools[tool]["existing_controls"].append(kind)
        elif kind in LIMITS and m.get("limit") and not (kind == "call_limit" and tool):  # per-tool: guardrail only
            key = LIMITS[kind]
            current = data["limits"].get(key)
            data["limits"][key] = int(m["limit"]) if current is None else min(current, int(m["limit"]))
    return AgentSpec.model_validate(data)


def _touches(op: SpecPatchOp) -> tuple:
    """The part of the spec an op writes: ("tool", name, field | "*" for the whole tool) or (section, field)."""
    if op.op == "remove_tool":
        return ("tool", op.tool, "*")
    if op.op == "set_tool_field":
        return ("tool", op.tool, op.field)
    if op.op == "add_control":
        return ("tool", op.tool, "+control")      # additive: clashes only with removing the tool
    if op.op == "set_limit":
        return ("limits", op.field)
    if op.op == "set_memory":
        return ("memory", op.field)
    return ("architecture",)


def _overlaps(a: tuple, b: tuple) -> bool:
    if a[0] == b[0] == "tool":
        if a[1] != b[1]:
            return False
        return "*" in (a[2], b[2]) or (a[2] == b[2] and a[2] != "+control")
    return a == b


def _part_text(a: tuple, b: tuple) -> str:
    if a[0] == "tool":
        return a[1] if "*" in (a[2], b[2]) else f"{a[1]}.{a[2]}"
    return ".".join(str(x) for x in a)


def _raised_limits(before: AgentSpec, after: AgentSpec) -> list[str]:
    """Limits a patch would loosen (set higher, or removed). Fixes never loosen a limit."""
    old, new = before.limits.model_dump(), after.limits.model_dump()
    return [k for k, v in old.items() if v is not None and (new.get(k) is None or new[k] > v)]


def apply_fixes(spec: AgentSpec, risks: list[dict], decisions: list[dict], redesigns: list[dict]) -> FixResult:
    """The reviewed spec: rejected risks' design changes, then their guardrail mitigations."""
    rejected_ids = {d["risk_id"] for d in decisions if d["decision"] == "reject"}
    out = FixResult(spec=spec, flags_before=_rule_ids(spec),
                    rejected=[r for r in risks if r["risk_id"] in rejected_ids],
                    accepted=[r for r in risks if r["risk_id"] not in rejected_ids])
    current = spec
    owners: dict[tuple, str] = {}          # spec part -> the applied change that wrote it
    for d in redesigns:
        if not rejected_ids & set(d["risk_ids"]):
            continue
        ops = [SpecPatchOp.model_validate(op) for op in d["patch"]]
        keys = [_touches(op) for op in ops]
        clash = next(((owners[o], _part_text(k, o)) for k in keys for o in owners if _overlaps(k, o)), None)
        if clash:
            out.skipped.append(f"{d['redesign_id']} skipped: conflicts with {clash[0]} (both change {clash[1]})")
            continue
        try:
            patched = apply_patch(current, ops)
        except PatchError as e:
            out.skipped.append(f"{d['redesign_id']} skipped: it doesn't fit the spec ({e})")
            continue
        _, added = flag_diff(current, patched)
        if added:
            out.skipped.append(f"{d['redesign_id']} skipped: it adds {', '.join(added)}")
            continue
        raised = _raised_limits(current, patched)
        if raised:
            out.skipped.append(f"{d['redesign_id']} skipped: it raises {', '.join(raised)}")
            continue
        current = patched
        out.applied_changes.append(d["redesign_id"])
        owners.update({k: d["redesign_id"] for k in keys})
    current = _apply_mitigations(current, [m for r in out.rejected for m in r["mitigations"]])
    out.spec, out.flags_after = current, _rule_ids(current)
    return out
