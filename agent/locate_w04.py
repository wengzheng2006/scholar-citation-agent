"""Locate reviewed citations, freeze text anchors, and export W-07 examples."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import fitz

from .parse.numbered_references import page_text_blocks
from .smoke_w03 import write_json


_REFERENCES = re.compile(r"(?:\d+\.?\s+)?(?:references|bibliography)", re.IGNORECASE)
_MARKER = re.compile(r"\[\d+(?:(?:\s*[,;–-]\s*)\d+)*\]")


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def read_json(path):
    return json.loads(path.read_bytes())


def numbered_targets(marker):
    numbers = []
    for item in re.split(r"[,;]", marker[1:-1]):
        ends = [int(value) for value in re.split(r"[–-]", item)]
        numbers.extend(range(ends[0], ends[-1] + 1))
    return numbers


def unique_index(matches, label):
    if len(matches) != 1:
        raise ValueError(f"Expected one match for {label!r}, found {len(matches)}")
    return matches[0]


def paragraph_snapshot(pdf, review):
    paragraphs = []
    in_bibliography = False
    for page in pdf:
        for raw in page_text_blocks(page):
            pieces = [" ".join(raw.split())]
            if _REFERENCES.fullmatch(pieces[0]):
                in_bibliography = True
            elif pieces[0] == review.get("resume_after_references"):
                in_bibliography = False
            if in_bibliography or not pieces[0]:
                continue
            for old, new in review.get("wrap_repairs", {}).items():
                pieces[0] = pieces[0].replace(old, new)
            for boundary in review.get("paragraph_breaks", []):
                for i, part in enumerate(pieces):
                    offset = part.find(boundary)
                    if offset > 0:
                        pieces[i:i + 1] = [part[:offset].rstrip(), part[offset:]]
                        break
            paragraphs.extend(pieces)
    for left_start, right_start in review.get("paragraph_joins", []):
        left = unique_index([i for i, p in enumerate(paragraphs) if p.startswith(left_start)], left_start)
        right = unique_index([i for i, p in enumerate(paragraphs) if p.startswith(right_start)], right_start)
        if right <= left:
            raise ValueError("Paragraph continuation precedes its start")
        paragraphs[left] += " " + paragraphs.pop(right)
    return [{"paragraph_number": i, "text": value} for i, value in enumerate(paragraphs, 1)]


def locate(paragraphs, quote, marker=None):
    matches = [(p, m.start()) for p in paragraphs for m in re.finditer(re.escape(quote), p["text"])]
    paragraph, start = unique_index(matches, quote)
    location = {
        "snapshot": "paragraphs.json", "paragraph_number": paragraph["paragraph_number"],
        "char_start": start, "char_end": start + len(quote),
    }
    if marker:
        offset = unique_index([m.start() for m in re.finditer(re.escape(marker), quote)], marker)
        location.update(marker_char_start=start + offset, marker_char_end=start + offset + len(marker))
    return location, paragraph["text"]


def reference_entries(bibliography, identities, marker):
    return [
        {"number": n, "original_text": f"[{n}] {bibliography[n]}", **identities.get(str(n), {})}
        for n in numbered_targets(marker)
    ]


def make_record(spec, locator, bibliography, identities, target_refs):
    quote, marker = spec["quote"], spec["marker"]
    location, context = locate(locator, quote, marker)
    entries = reference_entries(bibliography, identities, marker)
    target_numbers = sorted(target_refs.intersection(numbered_targets(marker)))
    if not target_numbers:
        raise ValueError(f"No target reference in {marker}")
    record = {
        "evidence_id": spec["id"], "label": spec["label"], "verifiability": "FULLTEXT",
        "in_text_marker": marker, "ref_entries": entries, "target_reference_numbers": target_numbers,
        "quote": quote, "location": location, "attribution": spec["attribution"],
        "marker_points_to_anchor": bool(target_numbers), "semantic_target": spec["semantic_target"],
        "reference_and_semantics_agree": spec["attribution"] == "ATTRIBUTED", "reason": spec["reason"],
    }
    support = []
    for extra in spec.get("support", []):
        anchor, paragraph = locate(locator, extra["quote"])
        support.append({"quote": extra["quote"], "location": anchor, "context": paragraph})
    if support:
        record["support"] = [{k: v for k, v in item.items() if k != "context"} for item in support]
    example = {
        "evidence_id": spec["id"],
        "input": {"in_text_marker": marker, "ref_entries": entries, "quote": quote,
                  "context": context, "additional_context": [item["context"] for item in support]},
        "reference": {"attribution": spec["attribution"], "reason": spec["reason"],
                      "suggested_nature": spec.get("suggested_nature"),
                      "score_nature": spec.get("suggested_nature") is not None},
    }
    if "resource_type" in spec:
        example["reference"]["resource_type"] = spec["resource_type"]
    return record, example


def run(source, review, output):
    acquired = {row["id"]: row for row in read_json(source / "results.json")["samples"]}
    main, exceptions, examples, scans, snapshots, decisions = [], [], [], [], [], []
    for doc in review["documents"]:
        sample = acquired[doc["id"]]
        if sample["fulltext_status"] != "SUCCESS":
            raise ValueError(f"Cannot scan {sample['id']} without full text")
        sample_file = source / sample["pdf_file"]
        pdf_bytes = sample_file.read_bytes()
        source_sha = hashlib.sha256(pdf_bytes).hexdigest()
        if source_sha != sample["pdf_sha256"]:
            raise ValueError(f"PDF changed since W-03: {sample_file}")
        with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf:
            paragraphs = paragraph_snapshot(pdf, doc)
        bibliog = {row["number"]: row["text"] for row in read_json(source / sample["references_file"])}
        target = set(doc["target_reference_numbers"])
        hits = []
        for paragraph in paragraphs:
            for m in _MARKER.finditer(paragraph["text"]):
                if target.intersection(numbered_targets(m[0])):
                    hits.append({"marker": m[0], "paragraph_number": paragraph["paragraph_number"],
                                 "char_start": m.start(), "char_end": m.end()})
        scan = {"sample_id": doc["id"], "s2_context_status": sample["input_context"]["status"],
                "scan_status": "LOCATED" if hits else "LOCATE_FAILED", "hits": hits}
        if not hits:
            scan["reason"] = "No body marker listed an anchor reference number in the frozen full text."
        scans.append(scan)
        for spec in doc["records"]:
            row, example = make_record(spec, paragraphs, bibliog, doc["references"], target)
            row.update(sample_id=doc["id"], source_pdf_sha256=source_sha)
            (exceptions if spec.get("exception") else main).append(row)
            example["sample_id"] = doc["id"]
            example["input"]["anchor"] = review["anchor"]
            examples.append(example)
            if spec.get("decision"):
                decisions.append({"evidence_id": spec["id"], **spec["decision"],
                                  "support": row["support"], "result": row["attribution"]})
        snapshots.append({"sample_id": doc["id"], "version_read": sample["version_read"],
                          "source_pdf_sha256": source_sha, "paragraphs": paragraphs})

    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "paragraphs.json", {"offset_convention": "1-based paragraph; 0-based Unicode code points; end exclusive",
               "text_convention": "Frozen PDF text blocks in reading order, excluding bibliography; whitespace collapsed and reviewed wraps and boundaries repaired.",
               "documents": snapshots})
    write_jsonl(output / "evidence.jsonl", main)
    write_jsonl(output / "attribution-exceptions.jsonl", exceptions)
    write_jsonl(output / "decisions.jsonl", decisions)
    write_jsonl(output / "w07-reference.jsonl", examples)
    write_json(output / "summary.json", {
        "samples_scanned": len(scans), "samples_located": sum(s["scan_status"] == "LOCATED" for s in scans),
        "main_evidence_count": len(main), "exceptions_count": len(exceptions),
        "w07_reference_count": len(examples),
        "w07_with_suggested_nature_count": sum(row["reference"]["score_nature"] for row in examples),
        "main_evidence_by_sample": dict(Counter(row["sample_id"] for row in main)),
        "scans": scans, "excluded_w03_samples": [key for key, row in acquired.items() if row["fulltext_status"] != "SUCCESS"],
    })
    print(f"Scanned {len(scans)} full texts; saved {len(main)} main records and {len(exceptions)} exceptions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/W-03"))
    parser.add_argument("--review", type=Path, default=Path("runs/W-04/review.json"))
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if (args.out_dir / "summary.json").exists():
        parser.error("Choose a new output directory to preserve the previous run")
    run(args.source, read_json(args.review), args.out_dir)


if __name__ == "__main__":
    main()
