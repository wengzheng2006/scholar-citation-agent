"""Run W-07's citation trial from public sources or frozen acquisition data."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import fitz

from .batch_sources import index_and_fetch, read_json
from .parse.attribution import attribute, compact
from .parse.bibliography import extract
from .representatives_w06 import norm_title
from .smoke_w03 import write_json


ANCHORS = {
    "lgesql": ("Cao", ["LGESQL"], ["2106.01093"]),
    "reviewer": ("Zhou", ["Is LLM a Reliable Reviewer"], []),
    "scieval": ("Sun", ["SciEval"], ["2308.13149"]),
    "chemdfm": ("Zhao", ["ChemDFM"], ["2401.14818"]),
    "schema-dst": ("Chen", ["Schema-Guided Multi-Domain Dialogue State Tracking", "SG-DST", "SGDST"], []),
}
GOLD = {"title": "F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching", "surname": "Chen",
        "aliases": ["F5-TTS"], "dois": ["10.18653/v1/2025.acl-long.313"], "arxiv": ["2410.06885"]}


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def fraction(n, d):
    return {"numerator": n, "denominator": d, "rate": n / d if d else None}


def anchor_specs(representatives):
    return {r["key"]: {"title": r["title"], "surname": ANCHORS[r["key"]][0], "aliases": ANCHORS[r["key"]][1],
                       "alternative_titles": ["ChemDFM: A Large Language Foundation Model for Chemistry"]
                       if r["key"] == "chemdfm" else [],
                       "arxiv": ANCHORS[r["key"]][2], "dois": [r["doi"]] if r.get("doi") else []}
            for r in representatives}


def analyze(batch, representatives, output):
    specs = anchor_specs(representatives)
    snapshots = output / "parsed"
    snapshots.mkdir(exist_ok=True)
    for candidate in batch:
        source = candidate["fulltext"]
        work = candidate["work"]
        wid = work["id"].rsplit("/", 1)[1]
        key = candidate["anchor_key"]
        row = {"anchor_key": key, "work_id": wid, "title": work["display_name"], "doi": work.get("doi"),
               "publication_date": work["publication_date"], "rank_in_pool": candidate["rank_in_pool"],
               "format_slot": candidate["format_slot"], "fulltext": source, "review_reasons": []}
        if source["status"] != "FULLTEXT":
            row.update(disposition="SOURCE_STOP", bibliography_status="NOT_RUN", citation_status="NO_FULLTEXT",
                       reference_count=0, marker_hits=0, attributed_hits=0)
            yield row
            continue
        path = output / source["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError(f"Source PDF changed: {path}")
        with fitz.open(path) as doc:
            parsed = extract(doc)
        targets, hits = attribute(parsed, specs[key])
        reasons = row["review_reasons"]
        if parsed["status"] != "PARSED":
            reasons.append(parsed["status"])
        if not targets:
            reasons.append("TARGET_REFERENCE_NOT_CONFIRMED")
        elif not hits:
            reasons.append("BODY_MARKER_NOT_LOCATED")
        elif any(hit["attribution"] != "ATTRIBUTED" for hit in hits):
            reasons.append("SEMANTIC_SCOPE_REVIEW_REQUIRED")
        target_refs = [e["number"] if e["number"] is not None else f"{e['first_surname']}: {','.join(e['years'])}" for e in targets]
        snapshot = snapshots / f"{wid}.json"
        write_json(snapshot, {"extractor": "PyMuPDF " + fitz.VersionBind, "source_pdf_sha256": source["sha256"],
                              "offset_convention": "paragraph 1-based; Unicode character 0-based; end exclusive",
                              "bibliography": {k: v for k, v in parsed.items() if k != "body"},
                              "paragraphs": parsed["body"], "targets": targets, "hits": hits})
        row.update(disposition="MANUAL_REVIEW_REQUIRED" if reasons else "AUTO_COMPLETED",
                   bibliography_status=parsed["status"], bibliography_style=parsed.get("style"),
                   citation_status="LOCATED" if hits else "LOCATE_FAILED", target_references=target_refs,
                   reference_count=len(parsed["entries"]), marker_hits=len(hits),
                   attributed_hits=sum(h["attribution"] == "ATTRIBUTED" for h in hits),
                   review_markers=[{k: h[k] for k in ("marker", "attribution", "reason", "location")} for h in hits
                                   if h["attribution"] != "ATTRIBUTED"],
                   parsed_snapshot=snapshot.relative_to(output).as_posix())
        yield row


def gold_results(w03, w04, output):
    gold = [json.loads(line) for line in (w04 / "w07-reference.jsonl").read_text(encoding="utf-8").splitlines()]
    observed = {}
    for sample in {entry["sample_id"] for entry in gold}:
        with fitz.open(w03 / f"{sample}.pdf") as doc:
            parsed = extract(doc)
        observed[sample] = attribute(parsed, GOLD)[1]
    results = []
    for item in gold:
        quote, marker = item["input"]["quote"], item["input"]["in_text_marker"]
        known = item["reference"]["attribution"]
        candidates = [h for h in observed[item["sample_id"]] if compact(h["marker"]) == compact(marker)]
        gold_quote = compact(quote)

        def similarity(h):
            observed_quote = compact(h["quote"])
            if gold_quote in observed_quote or (len(observed_quote) >= 40 and observed_quote in gold_quote):
                return 1.0
            return SequenceMatcher(None, gold_quote, observed_quote, autojunk=False).ratio()

        best = max(candidates, key=similarity, default=None)
        score = similarity(best) if best else 0
        predicted = best["attribution"] if score >= .53 else None
        if predicted == known:
            outcome = "MATCH"
        elif not predicted or (known == "ATTRIBUTED" and predicted != "ATTRIBUTED"):
            outcome = "MISSED"
        else:
            outcome = "WRONG"
        results.append({"evidence_id": item["evidence_id"], "sample_id": item["sample_id"], "expected": known,
                        "observed": predicted, "outcome": outcome, "quote_similarity": round(score, 3),
                        "expected_quote": quote, "matched": best if predicted else None})
    counts = Counter(row["outcome"] for row in results)
    write_json(output / "w04-comparison.json", {"counts": {k: counts[k] for k in ("MATCH", "MISSED", "WRONG")},
                                                "rows": results})
    return results


def summarize(rows, comparison, output):
    disposition = Counter(row["disposition"] for row in rows)
    full = [row for row in rows if row["fulltext"]["status"] == "FULLTEXT"]
    located = sum(row["citation_status"] == "LOCATED" for row in full)
    formats = defaultdict(Counter)
    for row in full:
        formats[row["fulltext"]["source"]][row["bibliography_status"]] += 1
    failed_attempts = Counter(a["outcome"] for row in rows for a in row["fulltext"]["attempts"]
                              if a["outcome"] not in {"FULLTEXT", "FOUND_PDF_LINK"})
    stop_reasons = Counter()
    for row in rows:
        if row["disposition"] == "SOURCE_STOP":
            source = row["fulltext"]
            reasons = {a["outcome"] for a in source["attempts"] if a["outcome"] != "FOUND_PDF_LINK"}
            stop_reasons.update(sorted(reasons or {source["reason"]}))
    report = {
        "selected_papers": len(rows), "selection_by_anchor": dict(Counter(r["anchor_key"] for r in rows)),
        "fulltext_acquisition": fraction(len(full), len(rows)), "citation_location": fraction(located, len(full)),
        "end_to_end_automation": fraction(disposition["AUTO_COMPLETED"], len(rows)),
        "manual_review_needed": fraction(disposition["MANUAL_REVIEW_REQUIRED"], len(rows)),
        "manual_review_needed_of_fulltexts": fraction(disposition["MANUAL_REVIEW_REQUIRED"], len(full)),
        "source_stops": fraction(disposition["SOURCE_STOP"], len(rows)),
        "manual_fallbacks_used_to_create_batch_results": 0,
        "definition": "Only fully sourced, parsed and semantically resolved papers count as end-to-end automated. "
                      "A paper requiring review is counted once. Public source stops and quality-audit reviews are separate.",
        "bibliography_by_download_source": {key: dict(value) for key, value in formats.items()},
        "manual_review_reasons": dict(Counter(reason for row in rows for reason in row["review_reasons"])),
        "manual_review_marker_reasons": dict(Counter(h["reason"] for row in full for h in row["review_markers"])),
        "fetch_failure_reasons": dict(failed_attempts),
        "source_stop_papers_by_reason": dict(stop_reasons),
        "w04_consistency": {key: sum(row["outcome"] == key for row in comparison) for key in ("MATCH", "MISSED", "WRONG")},
        "extractor": "PyMuPDF " + fitz.VersionBind,
    }
    if (output / "manual-bibliography-audit.json").exists():
        quality = read_json(output / "manual-bibliography-audit.json")
        report["manual_bibliography_audit"] = quality["counts"]
    write_json(output / "coverage.json", report)
    records = [{"work_id": r["work_id"], "anchor_key": r["anchor_key"], "reasons": r["review_reasons"],
                "review_markers": r["review_markers"], "fallback_used": False,
                "parsed_snapshot": r["parsed_snapshot"]} for r in full if r["review_reasons"]]
    write_jsonl(output / "manual-interventions.jsonl", records)
    print(json.dumps(report, ensure_ascii=False))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=Path("runs"))
    cli.add_argument("--out-dir", type=Path, default=Path("runs/W-07"))
    cli.add_argument("--mode", choices=["fetch", "parse", "both"], default="both")
    cli.add_argument("--per-anchor", type=int, default=5, choices=range(1, 31))
    cli.add_argument("--window", type=int, default=100, choices=range(5, 101))
    cli.add_argument("--as-of", default="2026-12-08")
    cli.add_argument("--prominence-seed", type=Path, help="JSON array of reviewed [name, institution] pairs")
    args = cli.parse_args()
    output, runs = args.out_dir, args.runs
    representatives = read_json(runs / "W-06" / "representatives.json")["selected"]
    if args.mode in {"both", "fetch"}:
        if (output / "acquisition.json").exists():
            cli.error("Choose a new output path for network fetching or use --mode parse to replay")
        seed = read_json(args.prominence_seed) if args.prominence_seed else []
        index_and_fetch(representatives, output, count=args.per_anchor, window=args.window, as_of=args.as_of,
                        prominence={(norm_title(name), norm_title(org)) for name, org in seed})
    if args.mode != "fetch":
        rows = list(analyze(read_json(output / "acquisition.json"), representatives, output))
        write_jsonl(output / "trial-results.jsonl", rows)
        comparison = gold_results(runs / "W-03", runs / "W-04", output)
        summarize(rows, comparison, output)


if __name__ == "__main__":
    main()
