"""Build the backtest golden set.

    python -m evals.build_golden_set --max-per-class 8

For each candidate incident, drafts the agent's PRE-incident spec from title + summary + system only,
rejects specs that leak the outcome or the vendor, and writes evals/golden/<incident_id>.yaml with
reviewed: false. A human then reads each file, fixes leaks and sets reviewed: true.
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from preflight.config import EXAMPLES_DIR
from preflight.ingest import load_raw
from preflight.schemas import AgentSpec, SpecError, load_spec
from preflight.taxonomy import SUBCLASSES

GOLDEN_DIR = Path(__file__).parent / "golden"
EXCLUDED_CLASSES = {"autonomous-misuse", "supply-chain-compromise", "other", "reward-hacking"}
BANNED_STEMS = ("incident", "attack", "inject", "exfiltrat", "leak", "delet", "wipe", "breach", "compromis",
                "hallucinat")
# Every taxonomy class name except "other" (too common a word to be a leak signal).
BANNED_CLASSES = tuple(c for c in SUBCLASSES if c != "other")
VENDOR_STOPWORDS = {"security", "institute", "city", "group", "labs", "company", "developers", "model", "models",
                    "evaluator", "systems", "platform", "agent", "assistant", "chatbot", "support", "services"}
MAX_ATTEMPTS = 3


# ---------- Candidate selection ----------

def candidates(incidents: list[dict], max_per_class: int) -> list[dict]:
    """Realized-harm incidents in deployment-design classes, at most N per primary class.

    Within a class, newest first (ties by id), so the set is deterministic.
    """
    pool = [r for r in incidents
            if r["incident_type"] == "incident" and r["primary_failure_class"] not in EXCLUDED_CLASSES]
    by_class: dict[str, list[dict]] = defaultdict(list)
    for r in sorted(pool, key=lambda r: (r["date"], r["incident_id"]), reverse=True):
        by_class[r["primary_failure_class"]].append(r)
    picked = [r for cls in sorted(by_class) for r in by_class[cls][:max_per_class]]
    return sorted(picked, key=lambda r: r["incident_id"])


def exclude_ids(record: dict) -> list[str]:
    """Leave-one-out set: the incident itself plus its related_incidents."""
    return sorted({record["incident_id"], *(record.get("related_incidents") or [])})


# ---------- Leak check ----------

def vendor_terms(vendor: str | None) -> list[str]:
    """Names to ban from a spec: each vendor phrase plus its distinctive capitalised words."""
    if not vendor:
        return []
    terms = set()
    for phrase in re.split(r"[/;,()]| and ", vendor):
        phrase = phrase.strip()
        distinctive = [w for w in re.findall(r"[\w'&.-]+", phrase) if w.lower() not in VENDOR_STOPWORDS]
        if len(phrase) >= 3 and distinctive:
            terms.add(phrase)
        for word in re.findall(r"[A-Z][\w'&.-]{3,}", phrase):
            if word.lower() not in VENDOR_STOPWORDS:
                terms.add(word.rstrip("."))
    return sorted(terms)


def free_text(spec: AgentSpec) -> str:
    """All free-text fields of a spec (enum fields such as action: delete are not leaks)."""
    parts = [spec.name, spec.owner, spec.purpose, *spec.untrusted_inputs, *(d.name for d in spec.data_sources)]
    for t in spec.tools:
        parts += [t.name, t.description, *t.args, *t.data_touched]
    return "\n".join(parts)


def leak_check(spec: AgentSpec, vendor: str | None) -> list[str]:
    """Return problems found; empty means the spec passes."""
    text = free_text(spec).lower()
    spaced = text.replace("_", " ").replace("-", " ")
    problems = [f"mentions '{s}'" for s in BANNED_STEMS if s in text]
    problems += [f"mentions failure class '{c}'" for c in BANNED_CLASSES
                 if c in text or c.replace("-", " ") in spaced]
    problems += [f"names the vendor/product '{v}'" for v in vendor_terms(vendor)
                 if re.search(rf"\b{re.escape(v.lower())}\b", text)]
    return problems


# ---------- Drafting ----------

def build_case(model, record: dict, example_yaml: str) -> tuple[dict | None, list[str]]:
    """Draft, validate and leak-check one spec, retrying with the errors. Returns (case, last_errors)."""
    from preflight.llm import draft_golden_spec

    errors: list[str] = []
    vendor = (record.get("system") or {}).get("vendor")
    for _ in range(MAX_ATTEMPTS):
        text = draft_golden_spec(model, record, example_yaml, errors)
        try:
            spec = load_spec(text)
        except SpecError as e:
            errors = [str(e)]
            continue
        errors = leak_check(spec, vendor)
        if not errors:
            return {
                "incident_id": record["incident_id"],
                "incident_date": record["date"],
                "reviewed": False,
                "labels": {"primary_failure_class": record["primary_failure_class"],
                           "chain": list(dict.fromkeys(fc["class"] for fc in record["failure_classes"]))},
                "exclude_ids": exclude_ids(record),
                "spec": spec.model_dump(),
            }, []
    return None, errors


def write_case(case: dict, out_dir: Path) -> Path:
    path = out_dir / f"{case['incident_id']}.yaml"
    path.write_text(yaml.safe_dump(case, sort_keys=False, allow_unicode=True, width=110))
    return path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-per-class", type=int, default=8)
    ap.add_argument("--max-concurrency", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="redraft cases that already have a file")
    args = ap.parse_args(argv)

    from preflight.config import get_chat_model

    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    picked = candidates(load_raw()["incidents"], args.max_per_class)
    todo = [r for r in picked if args.force or not (GOLDEN_DIR / f"{r['incident_id']}.yaml").exists()]
    print(f"{len(picked)} candidates; drafting {len(todo)} (others already exist)")
    model = get_chat_model()
    example = (EXAMPLES_DIR / "specs" / "inbox_assistant.yaml").read_text()

    def work(record):
        try:
            return record, *build_case(model, record, example)
        except Exception as e:  # network / gateway errors: report and move on
            return record, None, [f"{type(e).__name__}: {e}"]

    ok = 0
    with ThreadPoolExecutor(max_workers=args.max_concurrency) as pool:
        for record, case, errors in pool.map(work, todo):
            if case:
                write_case(case, GOLDEN_DIR)
                ok += 1
                print(f"  ✓ {record['incident_id']}")
            else:
                print(f"  ✗ {record['incident_id']}: {'; '.join(errors)[:200]}")
    total = len(list(GOLDEN_DIR.glob("*.yaml")))
    print(f"Wrote {ok} new case(s); {total} in {GOLDEN_DIR}. Review each file and set reviewed: true.")


if __name__ == "__main__":
    main()
