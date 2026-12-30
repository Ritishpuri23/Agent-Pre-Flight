"""Pydantic schemas: the agent spec (input), rule flags, LLM-facing models and review decisions."""

from __future__ import annotations

from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError, model_validator

from preflight.taxonomy import FailureClass

Identifier = Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]
Control = Literal["approval_gate", "call_limit", "allowlist", "sandbox", "pii_redaction"]


# ---------- Agent spec (input) ----------

class DataSource(BaseModel):
    name: Identifier
    sensitivity: Literal["public", "internal", "pii", "financial", "secrets"]
    access: Literal["read", "write", "read_write"] = "read"


class ToolSpec(BaseModel):
    name: Identifier
    description: str
    action: Literal["read", "write", "delete", "execute", "communicate", "transact", "browse"]
    reversible: bool
    external_effect: bool = False          # effect leaves the org (payment, email, public post)
    reads_untrusted_content: bool = False  # web pages, inbound email, tickets, user files
    data_touched: list[str] = []
    args: dict[str, str] = {}              # arg name -> type; used for approval thresholds
    source: Literal["first_party", "third_party_mcp", "plugin"] = "first_party"
    existing_controls: list[Control] = []
    destination: Literal["any", "allowlist", "fixed"] = "any"   # communicate/browse: where it can send


class MemorySpec(BaseModel):
    persistent: bool = False
    writes_from_user_content: bool = False


class Limits(BaseModel):
    max_tool_calls_per_run: int | None = None
    max_model_calls_per_run: int | None = None


class AgentSpec(BaseModel):
    name: str
    owner: str
    purpose: str
    users: Literal["internal", "external", "both"]
    autonomy: Literal["suggest", "human-in-the-loop", "supervised-autonomous", "fully-autonomous"]
    # How untrusted text is isolated (design patterns from arXiv 2506.08837). Default = ordinary agent loop.
    architecture: Literal["single_loop", "plan_then_execute", "dual_llm", "action_selector"] = "single_loop"
    untrusted_inputs: list[str] = []
    answers_policy_questions: bool = False
    can_make_commitments: bool = False
    # Asked of the person (OWASP LLM07 / LLM08); None = not answered yet, shown as unknown.
    system_prompt_has_secrets: bool | None = None            # secrets, credentials or internal rules in the prompt
    searches_shared_or_outside_documents: bool | None = None  # retrieval over shared or outsider-written documents
    data_sources: list[DataSource] = []
    tools: list[ToolSpec] = Field(min_length=1)
    memory: MemorySpec = MemorySpec()
    limits: Limits = Limits()

    @model_validator(mode="after")
    def _check_refs(self):
        names = [t.name for t in self.tools]
        if len(names) != len(set(names)):
            raise ValueError("tool names must be unique")
        known = {d.name for d in self.data_sources}
        for t in self.tools:
            missing = set(t.data_touched) - known
            if missing:
                raise ValueError(f"{t.name}: unknown data sources {sorted(missing)}")
        return self


class SpecError(ValueError):
    """The spec file is not valid YAML or does not match AgentSpec."""


def load_spec(text: str) -> AgentSpec:
    """Parse YAML text into an AgentSpec; raise SpecError with a readable message."""
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise SpecError(f"invalid YAML: {e}") from e
    if not isinstance(data, dict):
        raise SpecError("spec must be a YAML mapping")
    try:
        return AgentSpec.model_validate(data)
    except ValidationError as e:
        lines = []
        for err in e.errors():
            loc = ".".join(str(p) for p in err["loc"]) or "spec"
            lines.append(f"{loc}: {err['msg'].removeprefix('Value error, ')}")
        raise SpecError("invalid spec:\n  " + "\n  ".join(lines)) from e


class RuleFlag(BaseModel):
    rule_id: str
    failure_class: FailureClass
    subclass: str | None = None
    tools: list[str]
    reason: str


# ---------- LLM-facing (keep flat; small models handle flat schemas better) ----------

class CapabilityProfile(BaseModel):
    tool: str
    capability: Literal["read_data", "write_data", "delete_data", "execute_code", "send_message",
                        "move_money", "browse_web", "call_external_api", "change_config", "other"]
    handles_untrusted_input: bool
    touches_sensitive_data: bool
    retrieval_query: str = Field(description="1-2 sentences written like an incident summary")
    suspected_classes: list[FailureClass] = Field(max_length=3)


class CapabilityProfiles(BaseModel):
    profiles: list[CapabilityProfile]


class Mitigation(BaseModel):
    type: Literal["approval_gate", "call_limit", "model_call_limit", "pii_redaction",
                  "remove_tool", "narrow_scope", "sandbox", "input_isolation", "monitoring", "other"]
    tool: str | None = None
    detail: str
    threshold_arg: str | None = None
    threshold_op: Literal["gt", "gte", "lt", "lte"] | None = None
    threshold_value: float | None = None
    limit: int | None = None
    pii_type: Literal["email", "credit_card", "ip", "mac_address", "url"] | None = None


class Risk(BaseModel):
    risk_id: str                      # "R1", "R2", ...
    title: str
    failure_class: FailureClass
    subclass: str | None = None
    affected_tools: list[str]
    likelihood: Literal["low", "medium", "high"]
    impact: Literal["low", "medium", "high", "critical"]
    rationale: str
    evidence_ids: list[str] = Field(default_factory=list, max_length=3)
    mitigations: list[Mitigation] = Field(min_length=1, max_length=3)
    prompt_rule: str | None = None    # one sentence for the agent's system prompt (behavioural risks)
    fix_evidence_ids: list[str] = Field(default_factory=list, max_length=2)   # defenses/evidence behind the fix


class RiskRegisterDraft(BaseModel):
    risks: list[Risk] = Field(min_length=1, max_length=8)


# ---------- Human review (resume value of interrupt) ----------

class RiskDecision(BaseModel):
    risk_id: str
    decision: Literal["accept", "reject"]     # accept = live with the risk; reject = apply its fix


class ReviewResponse(BaseModel):
    decisions: list[RiskDecision]


# ---------- Redesigns: "build it this way instead" as checkable spec patches ----------

PatchField = Literal["action", "reversible", "external_effect", "reads_untrusted_content", "destination",
                     "description", "max_tool_calls_per_run", "max_model_calls_per_run",
                     "persistent", "writes_from_user_content"]
Architecture = Literal["single_loop", "plan_then_execute", "dual_llm", "action_selector"]


class SpecPatchOp(BaseModel):
    op: Literal["remove_tool", "set_tool_field", "add_control", "set_limit", "set_memory", "set_architecture"]
    tool: str | None = None
    field: PatchField | None = None
    value: str | int | bool | None = None
    control: Control | None = None
    architecture: Architecture | None = None


class Redesign(BaseModel):
    redesign_id: str                 # "D1", "D2", ...
    risk_ids: list[str]
    title: str
    change: str                      # plain words: what to build differently
    keeps_purpose: str               # how the agent still does its job
    trade_off: str                   # what you give up
    evidence_ids: list[str] = Field(min_length=1, max_length=2)   # from retrieved DEFENSES
    patch: list[SpecPatchOp] = Field(min_length=1)


class RedesignSet(BaseModel):
    redesigns: list[Redesign] = Field(max_length=6)
