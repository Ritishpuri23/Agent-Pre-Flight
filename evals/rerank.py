"""Re-rank stored eval results with a different rule bonus, offline (no LLM calls).

    python -m evals.rerank evals/reports/results_full_v2.json --bonus 0

Stored risk scores include the bonus the run used (codegen.RULE_BONUS at the time, 2 unless the file says
otherwise); the base score is recovered by subtracting it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evals.metrics import case_metrics
from evals.split import split_of
from preflight.codegen import risk_number
from preflight.rules import RULE_CLASS

STORED_BONUS = 2
# Rule classes before IRREVERSIBLE_NO_GATE moved from excessive-agency to unsafe-action. Results files
# written then (no "split" key) stored only rule ids, so their bonus sat on the old class.
LEGACY_RULE_CLASS = {**RULE_CLASS, "IRREVERSIBLE_NO_GATE": "excessive-agency"}


def class_map_for(data: dict) -> dict[str, str]:
    """The rule-id -> class map a results file was written with."""
    if data.get("rule_classes"):
        return data["rule_classes"]
    return RULE_CLASS if "split" in data else LEGACY_RULE_CLASS


def rerank_result(result: dict, bonus: int, stored_bonus: int = STORED_BONUS,
                  classes: dict[str, str] = RULE_CLASS) -> dict:
    flagged = {classes.get(f, "") if isinstance(f, str) else f["failure_class"]
               for f in result.get("rule_flags", [])}
    risks = []
    for r in result.get("risks", []):
        base = r["score"] - (stored_bonus if r["failure_class"] in flagged else 0)
        risks.append({**r, "score": base + (bonus if r["failure_class"] in flagged else 0)})
    risks.sort(key=lambda r: (-r["score"], risk_number(r["risk_id"])))
    return {**result, "risks": risks}


def hits_by_split(results: list[dict], bonus: int, stored_bonus: int = STORED_BONUS,
                  classes: dict[str, str] = RULE_CLASS) -> dict[str, tuple[int, int]]:
    """{split: (hit@3, n)} for tune, heldout and all."""
    out = {"tune": [0, 0], "heldout": [0, 0], "all": [0, 0]}
    for res in results:
        if res.get("error"):
            continue
        hit = case_metrics(rerank_result(res, bonus, stored_bonus, classes))["primary_hit@3"]
        for key in (split_of(res["incident_id"]), "all"):
            out[key][0] += hit
            out[key][1] += 1
    return {k: (v[0], v[1]) for k, v in out.items()}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("--bonus", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--stored-bonus", type=int, default=None, help="bonus used when the file was written")
    args = ap.parse_args(argv)
    data = json.loads(args.results.read_text())
    stored = args.stored_bonus if args.stored_bonus is not None else data.get("rule_bonus", STORED_BONUS)
    for b in args.bonus:
        h = hits_by_split(data["results"], b, stored, class_map_for(data))
        print(f"bonus {b}: " + "  ".join(f"{k} {h[k][0]}/{h[k][1]}" for k in ("tune", "heldout", "all")))


if __name__ == "__main__":
    main()
