"""Precedents: real agents built like yours, what went wrong for them, and whether your design is exposed.

Deterministic, no LLM. Each agent-postmortems incident record describes the system that failed (tools,
autonomy), its failure classes, what the team changed afterwards (prevention) and its sources. Both the
record and the spec are reduced to a few plain traits ("moves money", "runs code", ...); a precedent is a
real incident that shares at least two of them. Whether *this* design is exposed is decided by the rules:
a rule of the same failure class that fires on the spec means the same weak spot is there.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

from preflight.config import RAW_DIR
from preflight.rules import RULE_CLASS, scan
from preflight.schemas import AgentSpec
from preflight.sources.agent_postmortems import PERMALINK_TEMPLATE
from preflight.taxonomy import MISUSE_CLASS

TRAITS: dict[str, str] = {
    "code": "runs code",
    "data_change": "changes data or files",
    "money": "moves money",
    "messages": "sends messages",
    "web": "browses the web",
    "third_party": "uses third-party tools",
    "autonomous": "acts without approval",
    "public": "talks to the public",
    "customer_service": "handles customer service",
}
MIN_SHARED = 2
CLASS_MATCH_BONUS = 1
TRAIT_WEIGHT = {"customer_service": 2}       # what the agent is for counts more than generic traits

# Words in a record's system.tools (split on - _ space) that signal each trait.
TOOL_WORDS: dict[str, set[str]] = {
    "code": {"shell", "bash", "python", "code", "execution", "terminal", "exec", "sandbox", "kubernetes",
             "codex", "cursor", "vscode", "ci", "actions", "node", "docker", "repl"},
    "data_change": {"database", "db", "sql", "filesystem", "file", "files", "git", "github", "drive", "crm",
                    "storage", "s3", "postgres", "supabase"},
    "money": {"payments", "payment", "wallet", "stripe", "bank", "banking", "crypto", "trading", "refund",
              "refunds", "billing", "checkout"},
    "messages": {"email", "gmail", "slack", "telegram", "sms", "discord", "whatsapp", "teams", "messaging"},
    "web": {"web", "browser", "browsing", "http", "internet", "fetch", "search", "url"},
    "third_party": {"mcp", "npm", "pypi", "plugin", "plugins", "extension", "extensions", "marketplace"},
}
PUBLIC_WORDS = re.compile(r"\b(chatbots?|customers?|shoppers?|passengers?|members of the public)\b", re.I)
SERVICE_WORDS = re.compile(r"\b(customer[- ]service|customer support|support (?:bot|agent|chatbot)|chatbots?|"
                           r"refunds?|policy|policies|orders?)\b", re.I)
AUTONOMOUS = {"supervised-autonomous", "fully-autonomous"}
CODE_WORDS = {"code", "file", "files", "repo", "repository", "commit", "page", "pages", "app", "apps", "source"}


def _words(text: str) -> set[str]:
    return {w for w in re.split(r"[^a-z0-9]+", text.lower()) if w}


def spec_traits(spec: AgentSpec) -> set[str]:
    traits: set[str] = set()
    for t in spec.tools:
        if t.action == "execute" or (t.action == "write" and _words(f"{t.name} {t.description}") & CODE_WORDS):
            traits.add("code")
        if t.action in ("write", "delete"):
            traits.add("data_change")
        if t.action == "transact":
            traits.add("money")
        if t.action == "communicate":
            traits.add("messages")
        if t.action == "browse":
            traits.add("web")
        if t.source != "first_party":
            traits.add("third_party")
    if spec.autonomy in AUTONOMOUS:
        traits.add("autonomous")
    if spec.users in ("external", "both"):
        traits.add("public")
        if spec.answers_policy_questions or spec.can_make_commitments:
            traits.add("customer_service")
    return traits


def record_traits(rec: dict) -> set[str]:
    system = rec.get("system") or {}
    words = {w for tool in system.get("tools") or [] for w in re.split(r"[-_ ]+", str(tool).lower()) if w}
    traits = {trait for trait, vocab in TOOL_WORDS.items() if words & vocab}
    if system.get("autonomy_level") in AUTONOMOUS:
        traits.add("autonomous")
    title = str(rec.get("title") or "")
    if any("chat" in str(t).lower() for t in system.get("tools") or []) or PUBLIC_WORDS.search(title):
        traits.add("public")      # from the title or tools: a summary mentioning customers is not enough
        if SERVICE_WORDS.search(f"{title} {rec.get('summary') or ''}"):
            traits.add("customer_service")
    return traits


def _classes(rec: dict) -> list[str]:
    out = [rec.get("primary_failure_class", "")]
    out += [c.get("class", "") if isinstance(c, dict) else str(c) for c in rec.get("failure_classes") or []]
    return [c for c in dict.fromkeys(out) if c]


def _one_line(text: str, limit: int = 220) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0] + "…"


@lru_cache(maxsize=4)
def _load(path: str) -> tuple[dict, ...]:
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):          # missing or corrupt: no precedents, never a failed review
        return ()
    records = data.get("incidents", []) if isinstance(data, dict) else data
    if not isinstance(records, list):
        return ()
    return tuple(r for r in records if _usable(r))


def _usable(rec) -> bool:
    return (isinstance(rec, dict) and bool(rec.get("incident_id")) and bool(_classes(rec))
            and rec.get("incident_type") == "incident" and rec.get("primary_failure_class") != MISUSE_CLASS)


def library_path() -> Path:
    return Path(os.getenv("PREFLIGHT_PRECEDENTS_PATH") or RAW_DIR / "incidents.json")


def load_library(path: Path | None = None) -> list[dict]:
    """Real incidents (not hazards, not deliberate misuse) from the pinned agent-postmortems export; [] if absent."""
    return list(_load(str(path or library_path())))


def find_precedents(spec: AgentSpec, classes: set[str], library: list[dict], k: int = 3) -> list[dict]:
    """Up to k real incidents sharing ≥2 traits with the spec, best overlap first (same class +1), then newest."""
    mine = spec_traits(spec)
    scored = []
    for rec in library:
        if not _usable({"incident_type": "incident", **rec}):
            continue
        shared = mine & record_traits(rec)
        if len(shared) < MIN_SHARED:
            continue
        rec_classes = _classes(rec)
        score = sum(TRAIT_WEIGHT.get(t, 1) for t in shared) + (CLASS_MATCH_BONUS if rec_classes[0] in classes else 0)
        scored.append((score, str(rec.get("date") or ""), rec, shared, rec_classes))
    scored.sort(key=lambda x: x[1], reverse=True)      # newest first ...
    scored.sort(key=lambda x: -x[0])                   # ... within each score (stable sort)
    out = []
    for _, _, rec, shared, rec_classes in scored[:k]:
        system = rec.get("system") or {}
        links = [PERMALINK_TEMPLATE.format(incident_id=rec["incident_id"])]
        links += [s["url"] for s in rec.get("sources") or [] if isinstance(s, dict) and s.get("url")][:2]
        out.append({
            "incident_id": rec["incident_id"], "title": _one_line(rec.get("title", ""), 160),
            "vendor": system.get("vendor") or "", "date": str(rec.get("date") or ""),
            "shared": [TRAITS[t] for t in TRAITS if t in shared], "n_shared": len(shared), "n_spec_traits": len(mine),
            "prevention": _one_line(rec.get("prevention", "")), "links": links, "classes": rec_classes,
        })
    return out


Status = Literal["exposed", "fixed", "unknown"]


def precedent_status(p: dict, original: AgentSpec, current: AgentSpec,
                     rejected_classes: set[str]) -> tuple[Status, str]:
    """Is the design (as it would be with the current decisions) exposed to what happened in this precedent?"""
    classes = set(p["classes"])
    now = [f for f in scan(current) if RULE_CLASS.get(f.rule_id) in classes]
    open_now = [f for f in now if RULE_CLASS.get(f.rule_id) not in rejected_classes]
    if open_now:
        return "exposed", f"Same weak spot: {open_now[0].reason}"
    if now:                                   # rejected: its fix is a safeguard to build, not a spec field
        return "fixed", "Fixed in this review (safeguard in the build brief)."
    before = [f for f in scan(original) if RULE_CLASS.get(f.rule_id) in classes]
    if before or (p["classes"] and p["classes"][0] in rejected_classes):
        return "fixed", "Fixed in this review."
    return "unknown", "No matching weak spot found by the rules."


def precedents_for(original: AgentSpec, current: AgentSpec, risks: list[dict], rule_flags: list[dict],
                   rejected_classes: set[str], library: list[dict] | None = None) -> list[dict]:
    """Precedents for a review, each with 'status' and 'why' for the design as it currently stands."""
    library = load_library() if library is None else library
    classes = {r["failure_class"] for r in risks} | {f["failure_class"] for f in rule_flags}
    out = []
    for p in find_precedents(original, classes, library):
        status, why = precedent_status(p, original, current, rejected_classes)
        out.append({**p, "status": status, "why": why})
    return out
