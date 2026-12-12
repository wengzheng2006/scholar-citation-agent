"""Serialize checked evidence for the directed investigation report."""

import json

CSV_FIELDS = (
    "id", "line", "record_type", "cited_work", "citing_work", "verification_status", "attribution",
    "nature", "in_text_marker", "quote", "location", "reference", "source_url", "source_record",
    "source_id", "joint_mention", "joint_objects", "evaluation_attribution", "personal_evaluation",
    "prominence", "same_use_as", "reason", "details",
)


def citation_rows(evidence, papers, anchor_names):
    for record in evidence:
        proof = record["evidence"] or {}
        source_pdf = proof.get("source_file") or proof.get("source_pdf")
        paper = papers[record["work_id"]]
        yield {
            "id": record["id"], "line": "DIRECTED_DISCOVERY", "record_type": "CITATION_RECORD",
            "cited_work": anchor_names[record["anchor_key"]], "citing_work": paper["title"],
            "verification_status": record["verifiability"], "attribution": record["attribution"],
            "nature": record["nature"], "in_text_marker": proof.get("marker"), "quote": proof.get("quote"),
            "location": proof.get("location"), "reference": proof.get("ref_entries"),
            "source_url": proof.get("source_url") or paper.get("doi"), "source_record": "../W-09/discovery/evidence-table.jsonl",
            "source_id": record["id"], "same_use_as": record.get("same_use_as"),
            "reason": record.get("classification_reason") or (record.get("review") or {}).get("reason"),
            "details": {"review_status": record["review_status"], "source_file": source_pdf,
                        "source_sha256": proof.get("source_sha256"), "version_read": proof.get("version_read"),
                        "positive_for_report": record["positive_for_report"]},
        }


def csv_cell(value):
    if value is None:
        return ""
    if not isinstance(value, str):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value
