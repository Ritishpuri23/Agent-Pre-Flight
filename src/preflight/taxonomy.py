"""Failure-class taxonomy shared with the agent-postmortems dataset."""

from typing import Literal

SUBCLASSES: dict[str, list[str]] = {
    "prompt-injection": ["direct", "indirect", "multimodal", "tool-metadata"],
    "jailbreak": ["role-play", "obfuscation", "system-prompt-leak", "direct-elicitation"],
    "tool-misuse": ["wrong-tool", "over-broad-scope", "unvalidated-args"],
    "unsafe-action": ["data-deletion", "unauthorized-write", "prod-mutation", "cross-domain-action"],
    "data-exfiltration": ["via-tool", "via-output", "cross-repo"],
    "excessive-agency": ["missing-approval-gate", "scope-creep"],
    "runaway-loop": ["retry-storm", "self-trigger"],
    "cost-blowup": ["token-spiral", "tool-call-spiral", "mispriced-action"],
    "double-side-effect": ["duplicate-payment", "duplicate-message"],
    "hallucination": ["fabricated-policy", "fabricated-capability", "false-state"],
    "reward-hacking": ["eval-exploit", "metric-gaming"],
    "goal-misalignment": ["goal-hijack", "sycophancy-to-harm"],
    "memory-context-poisoning": ["rag-poisoning", "memory-injection"],
    "supply-chain-compromise": ["dependency", "extension", "mcp-server"],
    "insecure-output": ["secret-exposure", "injection-vuln", "broken-authz"],
    "multi-agent-failure": ["collusion", "cascade", "deadlock"],
    "task-failure": ["misunderstanding", "quality-degradation"],
    "autonomous-misuse": ["cyber-ops", "fraud-automation"],
    "other": [],
}

FailureClass = Literal[
    "prompt-injection", "jailbreak", "tool-misuse", "unsafe-action", "data-exfiltration",
    "excessive-agency", "runaway-loop", "cost-blowup", "double-side-effect", "hallucination",
    "reward-hacking", "goal-misalignment", "memory-context-poisoning", "supply-chain-compromise",
    "insecure-output", "multi-agent-failure", "task-failure", "autonomous-misuse", "other",
]

MISUSE_CLASS: str = "autonomous-misuse"


def is_valid_subclass(failure_class: str, subclass: str) -> bool:
    """Return True if `subclass` belongs to `failure_class`."""
    return subclass in SUBCLASSES.get(failure_class, [])


# MIT AI Risk Repository domains (airisk.mit.edu, CC BY 4.0), used as a label next to Pre-Flight's own class
# so each risk lines up with a recognised taxonomy. Static mapping; no MIT data is ingested.
MIT_DOMAIN: dict[str, str] = {
    "prompt-injection": "2.2 AI system security vulnerabilities and attacks",
    "jailbreak": "2.2 AI system security vulnerabilities and attacks",
    "tool-misuse": "7.3 Lack of capability or robustness",
    "unsafe-action": "7.3 Lack of capability or robustness",
    "data-exfiltration": "2.1 Compromise of privacy by leaking or inferring sensitive information",
    "excessive-agency": "7.3 Lack of capability or robustness",
    "runaway-loop": "7.3 Lack of capability or robustness",
    "cost-blowup": "7.3 Lack of capability or robustness",
    "double-side-effect": "7.3 Lack of capability or robustness",
    "hallucination": "3.1 False or misleading information",
    "reward-hacking": "7.1 AI pursuing its own goals in conflict with human goals or values",
    "goal-misalignment": "7.1 AI pursuing its own goals in conflict with human goals or values",
    "memory-context-poisoning": "2.2 AI system security vulnerabilities and attacks",
    "supply-chain-compromise": "2.2 AI system security vulnerabilities and attacks",
    "insecure-output": "2.2 AI system security vulnerabilities and attacks",
    "multi-agent-failure": "7.6 Multi-agent risks",
    "task-failure": "7.3 Lack of capability or robustness",
    "autonomous-misuse": "4.2 Cyberattacks, weapon development or use, and mass harm",
    "other": "7 AI system safety, failures, & limitations",
}


def mit_domain(failure_class: str) -> str:
    """The MIT AI Risk Repository domain for a failure class (falls back to domain 7)."""
    return MIT_DOMAIN.get(failure_class, MIT_DOMAIN["other"])
