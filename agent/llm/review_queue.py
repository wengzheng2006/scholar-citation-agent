"""List remaining manual reviews and a reproducible 20% audit of attributed records."""

import argparse
from pathlib import Path

from .context import digest
from .evaluate import read_json, read_jsonl, write_json


HISTORICAL_POSITIVE = {"ADOPT", "EXTEND", "PRAISE"}
POSITIVE = HISTORICAL_POSITIVE | {"RESOURCE_REUSE", "IMPLEMENTED_INSPIRATION"}


def tiered_queue(decisions, *, seed):
    positive, remainder, unresolved = [], [], []
    if len({row["id"] for row in decisions}) != len(decisions):
        raise ValueError("Review queue requires unique citation and paper IDs")
    for row in decisions:
        decision = row["automatic"]
        if HISTORICAL_POSITIVE.intersection(decision["nature"]):
            positive.append(row["id"])
        elif decision["attribution"] == "ATTRIBUTED":
            remainder.append(row["id"])
        else:
            unresolved.append(row["id"])
    audit = sorted(remainder, key=lambda id_: (digest(f"{seed}\n{id_}"), id_))[:(len(remainder) + 4) // 5]
    return {"seed": seed, "positive_full_review": sorted(positive), "other_attributed_denominator": len(remainder),
            "other_attributed_audit": audit, "pending_full_review": sorted(unresolved)}


def make_queue(predictions, *, seed):
    if len({r["id"] for r in predictions}) != len(predictions):
        raise ValueError("Review queue requires one decision per citation instance")
    attributed, unresolved = [], []
    for row in predictions:
        if (row["result"] or {}).get("attribution") == "ATTRIBUTED":
            attributed.append(row["id"])
        else:
            unresolved.append(row["id"])
    audit_count = (len(attributed) + 4) // 5
    ordered = sorted(attributed, key=lambda id_: (digest(f"{seed}\n{id_}"), id_))
    return {"selection_seed": seed, "attributed_denominator": len(attributed), "minimum_fraction": "20%",
            "audit_count": audit_count, "attributed_audit_ids": ordered[:audit_count],
            "all_unresolved_ids": sorted(unresolved)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("--pass", dest="pass_", type=int, default=2)
    cli.add_argument("--cohort", default="holdout")
    cli.add_argument("--seed", default="attribution-audit-v1")
    args = cli.parse_args()
    cases = {r["id"] for r in read_json(args.run / "frozen-cases.json") if r["cohort"] == args.cohort}
    rows = [r for r in read_jsonl(args.run / "predictions.jsonl") if r["id"] in cases and r["pass"] == args.pass_]
    if len(rows) != len(cases):
        raise ValueError("Missing predictions for the requested cohort or pass")
    write_json(args.run / "review-queue.json", {"cohort": args.cohort, "pass": args.pass_, **make_queue(rows, seed=args.seed)})


if __name__ == "__main__":
    main()
