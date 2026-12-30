""""Build it this way instead": apply spec patches and measure their effect on the rules.

Everything here is deterministic. A redesign is only shown if its patch applies cleanly to the spec,
it cites retrieved defenses, it touches what its risks are about, and it doesn't trade flags for new ones.
"""

from __future__ import annotations

from pydantic import ValidationError

from preflight.rules import RULES, scan
from preflight.schemas import AgentSpec, Redesign, RedesignSet, SpecPatchOp

TOOL_FIELDS = {"action", "reversible", "external_effect", "reads_untrusted_content", "destination", "description"}
LIMIT_FIELDS = {"max_tool_calls_per_run", "max_model_calls_per_run"}
MEMORY_FIELDS = {"persistent", "writes_from_user_content"}
GLOBAL_OPS = {"set_architecture", "set_limit", "set_memory"}       # not tied to one tool
BEHAVIOUR_FIELDS = TOOL_FIELDS - {"description"}                    # changing these makes a description stale
RULE_ORDER = [r.__name__.removeprefix("rule_").upper() for r in RULES]


class PatchError(ValueError):
    """A patch op that cannot be applied to this spec."""


def _op_text(op: SpecPatchOp) -> str:
    return op.model_dump_json(exclude_none=True)


def apply_patch(spec: AgentSpec, ops: list[SpecPatchOp]) -> AgentSpec:
    """Apply ops in order to a copy of the spec. Raises PatchError on an unknown tool/field or invalid result."""
    data = spec.model_dump()
    for op in ops:
        tools = {t["name"]: t for t in data["tools"]}
        if op.op in ("remove_tool", "set_tool_field", "add_control"):
            if not op.tool or op.tool not in tools:
                raise PatchError(f"{_op_text(op)}: unknown tool {op.tool!r} (tools: {', '.join(tools)})")
        if op.op == "remove_tool":
            data["tools"] = [t for t in data["tools"] if t["name"] != op.tool]
        elif op.op == "set_tool_field":
            if op.field not in TOOL_FIELDS:
                raise PatchError(f"{_op_text(op)}: set_tool_field needs a tool field ({', '.join(sorted(TOOL_FIELDS))})")
            if op.value is None:
                raise PatchError(f"{_op_text(op)}: value is required")
            tools[op.tool][op.field] = op.value
        elif op.op == "add_control":
            if op.control is None:
                raise PatchError(f"{_op_text(op)}: control is required")
            if op.control not in tools[op.tool]["existing_controls"]:
                tools[op.tool]["existing_controls"].append(op.control)
        elif op.op == "set_limit":
            if op.field not in LIMIT_FIELDS:
                raise PatchError(f"{_op_text(op)}: set_limit needs field {' or '.join(sorted(LIMIT_FIELDS))}")
            if isinstance(op.value, bool) or not isinstance(op.value, int) or op.value < 1:
                raise PatchError(f"{_op_text(op)}: a limit must be a positive integer")
            data["limits"][op.field] = op.value
        elif op.op == "set_memory":
            if op.field not in MEMORY_FIELDS:
                raise PatchError(f"{_op_text(op)}: set_memory needs field {' or '.join(sorted(MEMORY_FIELDS))}")
            if not isinstance(op.value, bool):
                raise PatchError(f"{_op_text(op)}: memory fields take true/false")
            data["memory"][op.field] = op.value
        elif op.op == "set_architecture":
            if op.architecture is None:
                raise PatchError(f"{_op_text(op)}: architecture is required")
            data["architecture"] = op.architecture
    try:
        return AgentSpec.model_validate(data)
    except ValidationError as e:
        first = e.errors()[0]
        loc = ".".join(str(p) for p in first["loc"]) or "spec"
        raise PatchError(f"patched spec is invalid at {loc}: {first['msg']}") from e


def flag_diff(before: AgentSpec, after: AgentSpec) -> tuple[list[str], list[str]]:
    """(rule ids removed, rule ids added) between two specs, in rule order."""
    b = {f.rule_id for f in scan(before)}
    a = {f.rule_id for f in scan(after)}
    return [r for r in RULE_ORDER if r in b - a], [r for r in RULE_ORDER if r in a - b]


def removed_tools(ops: list[SpecPatchOp]) -> list[str]:
    return [op.tool for op in ops if op.op == "remove_tool" and op.tool]


def stale_descriptions(ops: list[SpecPatchOp]) -> list[str]:
    """Tools whose behaviour the patch changes without also rewriting their description."""
    removed = set(removed_tools(ops))
    changed = {op.tool for op in ops if op.op == "set_tool_field" and op.field in BEHAVIOUR_FIELDS}
    described = {op.tool for op in ops if op.op == "set_tool_field" and op.field == "description"}
    return sorted(t for t in changed - described - removed if t)


def annotate_descriptions(ops: list[SpecPatchOp], spec: AgentSpec) -> list[SpecPatchOp]:
    """Fallback: append a factual note to each stale description so the spec never contradicts itself."""
    descs = {t.name: t.description for t in spec.tools}
    extra = []
    for tool in stale_descriptions(ops):
        changes = ", ".join(f"{op.field} is now {op.value}" for op in ops
                            if op.op == "set_tool_field" and op.tool == tool and op.field in BEHAVIOUR_FIELDS)
        text = f"{descs.get(tool, '').rstrip().rstrip('.')}. Redesigned: {changes}."
        extra.append(SpecPatchOp(op="set_tool_field", tool=tool, field="description", value=text))
    return list(ops) + extra


def check_redesign(rd: Redesign, spec: AgentSpec, defense_ids: set[str], risks: dict[str, dict],
                   strict_descriptions: bool = False) -> tuple[list[str], dict | None]:
    """Validate one redesign. Returns (errors, enriched dict or None if it must be dropped).

    strict_descriptions: a behaviour change without a matching description rewrite is an error; otherwise
    the description is annotated automatically.
    """
    errors: list[str] = []
    tag = f"{rd.redesign_id} ({rd.title})"
    stale = stale_descriptions(rd.patch)
    if stale and strict_descriptions:
        errors.append(f"{tag}: also set_tool_field description for {', '.join(stale)} so it matches the change "
                      "(the current description would contradict the new behaviour)")
        return errors, None
    if stale:
        rd = rd.model_copy(update={"patch": annotate_descriptions(rd.patch, spec)})
    bad_ev = [e for e in rd.evidence_ids if e not in defense_ids]
    if bad_ev:
        errors.append(f"{tag}: evidence_ids {bad_ev} are not in DEFENSES")
    bad_risks = [r for r in rd.risk_ids if r not in risks]
    if bad_risks or not rd.risk_ids:
        errors.append(f"{tag}: risk_ids {bad_risks or '[]'} are not risks in the register")
    try:
        after = apply_patch(spec, rd.patch)
    except PatchError as e:
        errors.append(f"{tag}: {e}")
        return errors, None
    affected = {t for rid in rd.risk_ids if rid in risks for t in risks[rid].get("affected_tools", [])}
    relevant = any(op.op in GLOBAL_OPS or (op.tool and op.tool in affected) for op in rd.patch)
    if not relevant:
        errors.append(f"{tag}: the patch touches none of its risks' affected tools ({', '.join(sorted(affected))}) "
                      "and changes no architecture, limit or memory setting")
    removed, added = flag_diff(spec, after)
    if not removed and added:
        errors.append(f"{tag}: removes no rule flag and adds {', '.join(added)}")
    if errors:
        return errors, None
    return [], {**rd.model_dump(), "flags_removed": removed, "flags_added": added,
                "tools_removed": removed_tools(rd.patch),
                "changes_architecture": any(op.op == "set_architecture" for op in rd.patch)}


def validate_redesigns(rs: RedesignSet, spec: AgentSpec, defense_ids: set[str], risks: list[dict],
                       strict_descriptions: bool = False) -> tuple[list[dict], list[str]]:
    """Keep the valid redesigns, ranked (most flags removed, then fewest tools removed), renumbered D1..Dn."""
    by_id = {r["risk_id"]: r for r in risks}
    kept, errors = [], []
    for rd in rs.redesigns:
        errs, ok = check_redesign(rd, spec, defense_ids, by_id, strict_descriptions)
        errors += errs
        if ok:
            kept.append(ok)
    kept.sort(key=lambda d: (-len(d["flags_removed"]), len(d["tools_removed"]), d["redesign_id"]))
    return [{**d, "redesign_id": f"D{i}"} for i, d in enumerate(kept, start=1)], errors
