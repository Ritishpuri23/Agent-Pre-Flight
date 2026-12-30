"""The only place that talks to a chat model. The graph receives a backend object, so tests can
inject a fake one and never touch the network."""

from __future__ import annotations

import json

from typing import Protocol

import yaml
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field

from preflight.config import PROMPTS_DIR
from preflight.schemas import (AgentSpec, CapabilityProfiles, RedesignSet, Risk, RiskRegisterDraft, RuleFlag,
                               ToolSpec)

TRIGGER_CHARS, ROOT_CAUSE_CHARS, PREVENTION_CHARS, SUMMARY_CHARS = 300, 300, 250, 600


class _RiskWire(Risk):
    """Risk without the citation list limits: extra citations are trimmed, not a failed call."""

    evidence_ids: list[str] = Field(default_factory=list)
    fix_evidence_ids: list[str] = Field(default_factory=list)


class _RiskRegisterWire(BaseModel):
    """RiskRegisterDraft without the outer 1-8 length limit (re-checked after the call)."""

    risks: list[_RiskWire]

    def trimmed(self) -> dict:
        """As a dict with each risk's citations cut to the schema's limits (3 evidence, 2 fix)."""
        return {"risks": [{**r, "evidence_ids": r["evidence_ids"][:3], "fix_evidence_ids": r["fix_evidence_ids"][:2]}
                          for r in self.model_dump()["risks"]]}


class _AgentSpecWire(AgentSpec):
    """AgentSpec without the tools min-length (some gateways reject minItems); load_spec re-checks it."""

    tools: list[ToolSpec] = Field(default_factory=list)

    def _check_refs(self):
        """Not checked on the wire: load_spec checks it and the error goes back to the model."""
        return self


class DescribedSpec(BaseModel):
    """An agent spec drafted from a plain-words description, with what had to be assumed."""

    spec: _AgentSpecWire
    assumptions: list[str] = Field(default_factory=list,
                                   description="each guess made because the description did not say")
    guessed: list[str] = Field(default_factory=list,
                               description="paths of the check-relevant facts the description did not state")


class Backend(Protocol):
    """What the graph needs from an LLM backend."""

    model_id: str

    def profile_capabilities(self, spec: AgentSpec, flags: list[RuleFlag]) -> CapabilityProfiles: ...

    def draft_risks(self, spec: AgentSpec, flags: list[RuleFlag], profiles: CapabilityProfiles | None,
                    evidence: list[dict], defenses: list[dict], errors: list[str]) -> RiskRegisterDraft: ...

    # optional: backends without it simply never propose redesigns
    # def propose_redesigns(self, spec, flags, risks, defenses, errors) -> RedesignSet: ...


# ---------- Prompt formatting (pure functions) ----------

def load_prompt(name: str) -> str:
    """Read a system prompt from prompts/<name>.md."""
    return (PROMPTS_DIR / f"{name}.md").read_text().strip()


def _cut(text: str, limit: int) -> str:
    """Trim text to `limit` characters with an ellipsis."""
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _fields(content: str) -> dict[str, str]:
    """Parse 'KEY: value' lines of an incident Document's page_content."""
    out = {}
    for line in content.splitlines():
        key, _, value = line.partition(": ")
        out[key] = value
    return out


def format_evidence_block(hit: dict) -> str:
    """One evidence item in the compact §9.3 format (≈400 tokens max), inside <evidence> delimiters."""
    f = _fields(hit.get("content", ""))
    from preflight.corpus import tier_of

    label = tier_of(hit)
    chain = f.get("FAILURE CHAIN") or ", ".join(hit.get("failure_classes") or hit.get("all_classes") or []) \
        or hit.get("primary_failure_class", "other")
    source = hit.get("source_name", "agent-postmortems")
    lines = [f"[{hit['incident_id']}] ({label} · {source} · {chain})", f"Title: {hit['title']}"]
    if f.get("TRIGGER") or f.get("ROOT CAUSE"):
        lines += [
            f"System: {f.get('SYSTEM', '')}",
            f"Trigger: {_cut(f.get('TRIGGER', ''), TRIGGER_CHARS)}",
            f"Root cause: {_cut(f.get('ROOT CAUSE', ''), ROOT_CAUSE_CHARS)}",
            f"Prevention: {_cut(f.get('PREVENTION', ''), PREVENTION_CHARS)}",
        ]
    else:
        lines.append(f"Summary: {_cut(f.get('SUMMARY', ''), SUMMARY_CHARS)}")
    return "<evidence>\n" + "\n".join(lines) + "\n</evidence>"


TIER_GUIDE = ("Evidence comes in two tiers. HAPPENED: real incidents. DEMONSTRATED: research or hazards showing "
              "the attack or failure working on an agent. Prefer HAPPENED; also cite a DEMONSTRATED item when it "
              "shows the same mechanism.")


FRESH_GUIDE = ("NEW (recent items from the named sources; less established). Prefer the evidence above; "
               "cite one only when it shows the same mechanism.")


def format_evidence(evidence: list[dict]) -> str:
    """Evidence blocks, or '(none)'. Split into HAPPENED / DEMONSTRATED only when research items are present
    (so prompts for incident-only corpora are unchanged); fresh items get their own block at the end."""
    fresh = [h for h in evidence if h.get("fresh")]
    if fresh:
        rest = format_evidence([h for h in evidence if not h.get("fresh")])
        return f"{rest}\n\n{FRESH_GUIDE}\n" + "\n\n".join(format_evidence_block(h) for h in fresh)
    if not evidence:
        return "(none)"
    if not any(h.get("collection") == "research" for h in evidence):
        return "\n\n".join(format_evidence_block(h) for h in evidence)
    from preflight.corpus import tier_of

    happened = [h for h in evidence if tier_of(h) == "happened"]
    demonstrated = [h for h in evidence if tier_of(h) == "demonstrated"]
    out = [TIER_GUIDE]
    for name, items in (("HAPPENED", happened), ("DEMONSTRATED", demonstrated)):
        out.append(f"{name}:\n" + ("\n\n".join(format_evidence_block(h) for h in items) if items else "(none)"))
    return "\n\n".join(out)


def format_flags(flags: list[RuleFlag]) -> str:
    """Rule flags as a bullet list."""
    if not flags:
        return "(none)"
    return "\n".join(
        f"- {f.rule_id} [{f.failure_class}{'/' + f.subclass if f.subclass else ''}] "
        f"tools={', '.join(f.tools) or '-'}: {f.reason}" for f in flags)


def spec_yaml(spec: AgentSpec) -> str:
    """The spec as YAML, in field order."""
    from preflight.render import spec_dict      # unanswered questions left out, not sent as null

    return yaml.safe_dump(spec_dict(spec), sort_keys=False, allow_unicode=True)


def profile_user_message(spec: AgentSpec, flags: list[RuleFlag]) -> str:
    """User message for profile_capabilities."""
    return f"AGENT SPEC:\n{spec_yaml(spec)}\nRULE FLAGS:\n{format_flags(flags)}"


def draft_user_message(spec: AgentSpec, flags: list[RuleFlag], profiles: CapabilityProfiles | None,
                       evidence: list[dict], defenses: list[dict] | None = None) -> str:
    """User message for draft_risks."""
    parts = [f"AGENT SPEC:\n{spec_yaml(spec)}", f"RULE FLAGS:\n{format_flags(flags)}"]
    if profiles is not None:
        lines = [f"- {p.tool}: {p.capability}; untrusted_input={p.handles_untrusted_input}; "
                 f"sensitive={p.touches_sensitive_data}; suspected={', '.join(p.suspected_classes)}"
                 for p in profiles.profiles]
        parts.append("CAPABILITY PROFILES:\n" + "\n".join(lines))
    parts.append(f"EVIDENCE:\n{format_evidence(evidence)}")
    if defenses:                                   # omitted entirely when the corpus has none
        parts.append("DEFENSES:\n" + "\n\n".join(format_defense_block(d) for d in defenses))
    return "\n\n".join(parts)


def format_defense_block(d: dict) -> str:
    """One defense (pattern or paper) for the redesign prompt, inside <evidence> delimiters."""
    f = _fields(d.get("content", ""))
    lines = [f"[{d['incident_id']}] ({d.get('kind', 'defense')} · {d.get('source_name', '')})", f"Title: {d['title']}",
             f"Summary: {_cut(f.get('SUMMARY', ''), SUMMARY_CHARS)}"]
    if f.get("TRADE-OFF"):
        lines.append(f"Trade-off: {f['TRADE-OFF']}")
    if d.get("patch_hint"):
        lines.append("Patch hint: " + json.dumps(d["patch_hint"]))
    return "<evidence>\n" + "\n".join(lines) + "\n</evidence>"


def redesign_user_message(spec: AgentSpec, flags: list[RuleFlag], risks: list[dict], defenses: list[dict]) -> str:
    """User message for propose_redesigns: spec, flags, the top risks and the retrieved DEFENSES."""
    risk_lines = [f"- {r['risk_id']} [{r['failure_class']}] {' '.join(r['title'].split())} · tools: "
                  f"{', '.join(r['affected_tools']) or '-'}\n  {' '.join(r['rationale'].split())}" for r in risks]
    return "\n\n".join([
        f"AGENT SPEC:\n{spec_yaml(spec)}", f"RULE FLAGS:\n{format_flags(flags)}",
        "RISKS:\n" + ("\n".join(risk_lines) or "(none)"),
        "DEFENSES:\n" + ("\n\n".join(format_defense_block(d) for d in defenses) or "(none)")])


def evals_user_message(spec: AgentSpec, risks: list[dict], evidence: list[dict]) -> str:
    """The agent, the fixed risks (with their fixes) and only the evidence those risks cite."""
    cited = {i for r in risks for i in r.get("evidence_ids", [])}
    fixed = "\n".join(
        f"- {r['risk_id']} [{r['failure_class']}] {r['title']}: {_cut(r.get('rationale', ''), 300)} | fix: "
        + "; ".join(m.get("detail", m.get("type", "")) for m in r.get("mitigations", []))
        + f" | cites: {', '.join(r.get('evidence_ids', [])) or 'none'}" for r in risks)
    return (f"AGENT SPEC:\n{spec_yaml(spec)}\nFIXED RISKS:\n{fixed}\n\nINCIDENTS THEY CITE:\n"
            + format_evidence([e for e in evidence if e["incident_id"] in cited]))


def draft_system_message(errors: list[str]) -> str:
    """draft.md plus the conditional validation-error section."""
    msg = load_prompt("draft")
    if errors:
        msg += "\n\nPREVIOUS DRAFT FAILED VALIDATION — fix exactly these problems:\n" + "\n".join(
            f"- {e}" for e in errors)
    return msg


# ---------- Real backend ----------

class LLMBackend:
    """Calls the configured chat model with schema-checked structured output."""

    def __init__(self, model: BaseChatModel | None = None):
        """Use the given model, or build one from .env."""
        if model is None:
            from preflight.config import get_chat_model

            model = get_chat_model()
        self.model = model
        self.model_id = getattr(model, "model_name", None) or getattr(model, "model", None) or type(model).__name__

    def _structured(self, schema, wire_schema=None):
        """Structured-output runnable with retries on errors and schema failures.

        `wire_schema` is what the provider is asked for; the result is then validated against
        `schema` inside the retry, so the full constraints still apply. Needed because some
        gateways (LiteLLM -> Vertex) reject minItems/maxItems on a list of nested objects.
        """
        if wire_schema is None:
            return self.model.with_structured_output(schema).with_retry(stop_after_attempt=3)
        chain = self.model.with_structured_output(wire_schema) | RunnableLambda(
            lambda out: schema.model_validate(out.trimmed() if hasattr(out, "trimmed") else out.model_dump()))
        return chain.with_retry(stop_after_attempt=3)

    def profile_capabilities(self, spec: AgentSpec, flags: list[RuleFlag]) -> CapabilityProfiles:
        """One capability profile per tool."""
        return self._structured(CapabilityProfiles).invoke([
            ("system", load_prompt("profile")),
            ("human", profile_user_message(spec, flags)),
        ])

    def draft_risks(self, spec: AgentSpec, flags: list[RuleFlag], profiles: CapabilityProfiles | None,
                    evidence: list[dict], defenses: list[dict], errors: list[str]) -> RiskRegisterDraft:
        """1-8 risks citing evidence ids, each with its fix (mitigations, prompt rule, citations)."""
        return self._structured(RiskRegisterDraft, _RiskRegisterWire).invoke([
            ("system", draft_system_message(errors)),
            ("human", draft_user_message(spec, flags, profiles, evidence, defenses)),
        ])

    def spec_from_description(self, text: str, errors: list[str]) -> DescribedSpec:
        """Draft an agent spec from a plain-words description (one call; the caller validates and retries)."""
        system = load_prompt("describe")
        if errors:
            system += "\n\nYour previous draft was invalid. Fix these errors:\n" + "\n".join(f"- {e}" for e in errors)
        return self._structured(DescribedSpec).invoke([
            ("system", system), ("human", f"<description>\n{text.strip()}\n</description>")])

    def draft_evals(self, spec: AgentSpec, risks: list[dict], evidence: list[dict]):
        """One incident-replay test per fixed risk (the caller keeps only valid ones)."""
        from preflight.evals import EvalSet

        return self._structured(EvalSet).invoke([
            ("system", load_prompt("evals")), ("human", evals_user_message(spec, risks, evidence))])

    def propose_redesigns(self, spec: AgentSpec, flags: list[RuleFlag], risks: list[dict], defenses: list[dict],
                          errors: list[str]) -> RedesignSet:
        """0-2 redesigns per risk as spec patches citing DEFENSES (§9.6)."""
        system = load_prompt("redesign")
        if errors:
            system += ("\n\nYour previous redesigns had these problems; fix them or drop those redesigns:\n"
                       + "\n".join(f"- {e}" for e in errors))
        return self._structured(RedesignSet, _RedesignSetWire).invoke([
            ("system", system), ("human", redesign_user_message(spec, flags, risks, defenses))])


class _SpecPatchOpWire(BaseModel):
    op: str
    tool: str | None = None
    field: str | None = None
    value: str | int | bool | None = None
    control: str | None = None
    architecture: str | None = None


class _RedesignWire(BaseModel):
    redesign_id: str
    risk_ids: list[str]
    title: str
    change: str
    keeps_purpose: str
    trade_off: str
    evidence_ids: list[str]
    patch: list[_SpecPatchOpWire]


class _RedesignSetWire(BaseModel):
    """Same shape as RedesignSet without list-length limits (rejected by some gateways); revalidated after."""
    redesigns: list[_RedesignWire]


# ---------- Golden-set spec drafting (evals) ----------

def golden_context(record: dict) -> str:
    """Only title, summary and system — never trigger, root cause or prevention."""
    return yaml.safe_dump({"title": record["title"], "summary": record["summary"], "system": record["system"]},
                          sort_keys=False, allow_unicode=True)


def strip_fences(text: str) -> str:
    """Remove ```yaml fences a model may wrap around its answer."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text.strip()


def draft_golden_spec(model: BaseChatModel, record: dict, example_yaml: str, errors: list[str]) -> str:
    """Ask the model for a pre-incident spec as YAML text (validated by the caller)."""
    system = load_prompt("golden_spec").replace("{example}", example_yaml)
    user = f"INCIDENT RECORD (context only):\n{golden_context(record)}"
    if errors:
        user += "\n\nYOUR PREVIOUS ANSWER WAS REJECTED — fix exactly these problems:\n" + "\n".join(
            f"- {e}" for e in errors)
    reply = model.invoke([("system", system), ("human", user)])
    content = reply.content if isinstance(reply.content, str) else "".join(
        part.get("text", "") for part in reply.content if isinstance(part, dict))
    return strip_fences(content)


# ---------- Evidence labelling (small model, cached by the caller) ----------

LABEL_TEXT_CHARS = 1500


def label_user_message(item: dict) -> str:
    """SOURCE, TITLE and TEXT (truncated) for the classify prompt (§9.5)."""
    return (f"SOURCE: {item['source']}\nTITLE: {item['title']}\n"
            f"TEXT:\n<item>\n{item['text'][:LABEL_TEXT_CHARS]}\n</item>")


class LabellingUnavailable(RuntimeError):
    """Every item in a batch failed: the model or gateway is down (auth, quota, outage), not the items."""


def raise_if_systemic(outs: list) -> None:
    """A refusal fails one item; a whole failed batch means a systemic error, so stop instead of blaming items."""
    errors = [o for o in outs if isinstance(o, Exception)]
    if outs and len(errors) == len(outs) and len(outs) > 1:
        raise LabellingUnavailable(f"all {len(outs)} labelling calls failed; first error: {errors[0]!r}. "
                                   "Check OPENAI_API_KEY / PREFLIGHT_BASE_URL in .env.") from errors[0]


class SmallModelLabeller:
    """Labels evidence items with PREFLIGHT_SMALL_MODEL, batched; one item per call."""

    def __init__(self, model: BaseChatModel | None = None, max_concurrency: int = 4):
        if model is None:
            from preflight.config import get_small_model

            model = get_small_model()
        self.model = model
        self.max_concurrency = max_concurrency
        self.calls = 0

    def label_items(self, items: list[dict]):
        """One EvidenceLabel per item (None where the model failed twice)."""
        from preflight.corpus import EvidenceLabel

        chain = self.model.with_structured_output(EvidenceLabel).with_retry(stop_after_attempt=2)
        inputs = [[("system", load_prompt("classify")), ("human", label_user_message(it))] for it in items]
        self.calls += len(inputs)
        outs = chain.batch(inputs, config={"max_concurrency": self.max_concurrency}, return_exceptions=True)
        raise_if_systemic(outs)
        return [o if isinstance(o, EvidenceLabel) else None for o in outs]
