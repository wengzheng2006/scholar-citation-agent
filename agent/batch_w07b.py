"""Sample by citation age and replay automatic rechecks on the original W-07 batch."""

import argparse
import hashlib
from collections import Counter
from functools import cache
from pathlib import Path

import fitz

from .batch_sources import read_json, retrieve
from .batch_w07 import GOLD, anchor_specs, write_jsonl
from .fetch import FetchClient
from .parse.attribution import attribute
from .parse.bibliography import extract
from .parse.recheck import review_hit
from .smoke_w03 import write_json
from .stratified_sampling import sample


def parse(path, anchor, *, recover_appendix=False, classify_scope=True):
    with fitz.open(path) as doc:
        parsed = extract(doc, recover_appendix=recover_appendix)
    targets, hits = attribute(parsed, anchor, classify_scope=classify_scope)
    return {"bibliography": {k: v for k, v in parsed.items() if k != "body"}, "paragraphs": parsed["body"],
            "targets": targets, "hits": hits}


def recheck(anchors, runs, output, original, *, offline):
    output.mkdir(parents=True, exist_ok=True)
    alternate_dir = output / "alternate-versions"
    (alternate_dir / "pdfs").mkdir(parents=True, exist_ok=True)
    client = FetchClient(output / "recheck-http-cache", output / "recheck-fetch-ledger.jsonl", timeout=12, max_attempts=2)
    before_rows = read_json(original / "acquisition.json")
    specs = anchor_specs(anchors)
    specs["schema-dst"]["aliases"].append("Schema-Guided DST")
    decisions, results = [], []
    for candidate in before_rows:
        source = candidate["fulltext"]
        wid = candidate["work"]["id"].rsplit("/", 1)[-1]
        row = {"work_id": wid, "anchor_key": candidate["anchor_key"], "before": "SOURCE_STOP", "after": "SOURCE_STOP"}
        results.append(row)
        if source["status"] != "FULLTEXT":
            continue
        anchor = specs[candidate["anchor_key"]]
        snapshot = read_json(original / "parsed" / f"{wid}.json")
        if snapshot["source_pdf_sha256"] != source["sha256"]:
            raise ValueError(f"Source snapshot mismatch: {wid}")

        @cache
        def alternate():
            family = "formal" if source["version_read"].startswith("arXiv:") else "preprint"
            path = alternate_dir / f"{wid}.json"
            if path.is_file():
                version = read_json(path)
            elif offline:
                return {"outcome": "ALTERNATE_NOT_CACHED", "requested_family": family}
            else:
                version = retrieve(client, candidate, alternate_dir, version_family=family)
                write_json(path, version)
            details = {"requested_family": family, "version_read": version.get("version_read"),
                       "attempts": version["attempts"], "sha256": version.get("sha256")}
            if version["status"] != "FULLTEXT":
                return {**details, "outcome": "ALTERNATE_UNAVAILABLE" if version["attempts"] else "NO_ALTERNATE_ROUTE"}
            is_preprint = version["version_read"].startswith("arXiv:")
            if version["sha256"] == source["sha256"] or is_preprint != (family == "preprint"):
                return {**details, "outcome": "NO_DISTINCT_VERSION"}
            source_path = alternate_dir / version["path"]
            if hashlib.sha256(source_path.read_bytes()).hexdigest() != version["sha256"]:
                raise ValueError(f"Alternate PDF changed: {wid}")
            parsed = parse(source_path, anchor)
            frozen_parse = alternate_dir / f"{wid}-parsed.json"
            write_json(frozen_parse, parsed)
            return {**details, "outcome": "ALTERNATE_PARSED", "snapshot": frozen_parse.relative_to(output).as_posix(),
                    "hits": parsed["hits"] if parsed["bibliography"]["status"] == "PARSED" else []}

        pending = [h for h in snapshot["hits"] if h["attribution"] != "ATTRIBUTED"]
        base_ok = bool(snapshot["hits"]) and snapshot["bibliography"]["status"] == "PARSED"
        row["before"] = "AUTO_COMPLETED" if base_ok and not pending else "MANUAL_REVIEW_REQUIRED"
        reviewed = [review_hit(snapshot, h, anchor, alternate) for h in pending]
        decisions.extend({"work_id": wid, "anchor_key": candidate["anchor_key"], "source_sha256": source["sha256"],
                          **detail} for detail in reviewed)
        row["after"] = "AUTO_COMPLETED" if base_ok and all(h["after"] == "ATTRIBUTED" for h in reviewed) else "MANUAL_REVIEW_REQUIRED"
        row["pending_before"] = len(pending)
        row["pending_after"] = sum(h["after"] != "ATTRIBUTED" for h in reviewed)
    write_jsonl(output / "recheck-decisions.jsonl", decisions)
    write_jsonl(output / "original-25-comparison.jsonl", results)

    # The original PDF supplies the appendix; previously transcribed gold labels are not inputs.
    b01 = parse(runs / "W-03/B01-SIMB.pdf", GOLD)
    regression = [review_hit(b01, h, GOLD, lambda: {"outcome": "NO_ALTERNATE_ROUTE"})
                  for h in b01["hits"] if h["attribution"] != "ATTRIBUTED"]
    write_json(output / "appendix-regression.json", regression)
    before, after = (Counter(row[k] for row in results) for k in ("before", "after"))
    write_json(output / "recheck-coverage.json", {"denominator": len(results), "before": dict(before), "after": dict(after),
        "new_automatic_papers": [r["work_id"] for r in results if r["after"] == "AUTO_COMPLETED" and r["before"] != r["after"]],
        "pending_markers_before": len(decisions), "pending_markers_after": sum(d["after"] != "ATTRIBUTED" for d in decisions),
        "mark_resolutions": dict(Counter(d["reason"] for d in decisions if d["after"] == "ATTRIBUTED")),
        "appendix_regression_resolved": sum(d["reason"] == "APPENDIX_DISAMBIGUATES" for d in regression)})
    print("Original batch", dict(before), "->", dict(after))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=Path("runs"))
    cli.add_argument("--output", type=Path, default=Path("runs/W-07b"))
    cli.add_argument("--mode", choices=("sample", "recheck", "both"), default="both")
    cli.add_argument("--as-of", default="2026-12-08")
    cli.add_argument("--per-anchor", type=int, choices=range(1, 31), default=5)
    cli.add_argument("--offline-versions", action="store_true", help="Use only the frozen alternate PDF results")
    args = cli.parse_args()
    anchors = read_json(args.runs / "W-06/representatives.json")["selected"]
    original = args.runs / "W-07"
    if args.mode != "recheck":
        sample(anchors, args.output, original, count=args.per_anchor, as_of=args.as_of)
    if args.mode != "sample":
        recheck(anchors, args.runs, args.output, original, offline=args.offline_versions)


if __name__ == "__main__":
    main()
