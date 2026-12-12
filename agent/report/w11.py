"""Assemble the W-11 report and evidence appendix from frozen W-06, W-09, and W-10 artifacts."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from ..batch_w07 import write_jsonl
from ..llm.evaluate import read_json, read_jsonl, write_json


ANCHOR_NAMES = {
    "lgesql": "LGESQL",
    "reviewer": "Is LLM a Reliable Reviewer?",
    "scieval": "SciEval",
    "chemdfm": "ChemDFM",
    "schema-dst": "Schema-Guided DST",
}
METHOD_IDS = {
    "3e0f6a261aca38e9f7c8c747b7b347cc94bfbdd7": "E001",
    "516919a03bdf9913bf7677447d62818dd3adee61": "E002",
    "5d3e28f9cc108202cf97a2aa80971dbe3d4f5b4a": "E003",
    "2afdd8830b85801a036cee696e9d2cb6a913f866": "E004",
    "29bce162bd5b83cbc4c00732d03844b33b8a6007": "E005",
}
SOURCE_FILES = {
    "sample": "../W-09/coverage.json", "sample_rows": "../W-09/paper-coverage-table.jsonl",
    "sample_selection": "../W-09/selection.json", "sample_evidence": "../W-09/evidence-table.jsonl",
    "review": "../W-09/review-log.jsonl", "original": "../W-09/raw-decisions.jsonl",
    "roles": "../W-06/representatives.json", "s2": "../W-10/s2-coverage.json",
    "screen": "../W-10/keyword-hits.jsonl", "review_existence": "../W-10/existence-decisions.jsonl",
    "existence": "../W-10/existence-evidence.jsonl", "retry": "../W-10/scieval-retry.json",
    "prominence": "../W-10/prominence-verified.jsonl", "prominence_coverage": "../W-10/prominence-coverage.json",
}
CSV_FIELDS = (
    "id", "line", "record_type", "cited_work", "citing_work", "verification_status", "attribution",
    "nature", "in_text_marker", "quote", "location", "reference", "source_url", "source_record",
    "source_id", "joint_mention", "joint_objects", "evaluation_attribution", "personal_evaluation",
    "prominence", "same_use_as", "reason", "details",
)


def sample_rows(evidence, papers, anchor_names=ANCHOR_NAMES):
    for record in evidence:
        proof = record["evidence"] or {}
        source_pdf = proof.get("source_file") or proof.get("source_pdf")
        paper = papers[record["work_id"]]
        yield {
            "id": record["id"], "line": "STRATIFIED_SAMPLE", "record_type": "CITATION_RECORD",
            "cited_work": anchor_names[record["anchor_key"]], "citing_work": paper["title"],
            "verification_status": record["verifiability"], "attribution": record["attribution"],
            "nature": record["nature"], "in_text_marker": proof.get("marker"), "quote": proof.get("quote"),
            "location": proof.get("location"), "reference": proof.get("ref_entries"),
            "source_url": proof.get("source_url") or paper.get("doi"), "source_record": SOURCE_FILES["sample_evidence"],
            "source_id": record["id"], "same_use_as": record.get("same_use_as"),
            "reason": record.get("classification_reason") or (record.get("review") or {}).get("reason"),
            "details": {"review_status": record["review_status"], "source_file": source_pdf,
                        "source_sha256": proof.get("source_sha256"), "version_read": proof.get("version_read"),
                        "positive_for_report": record["positive_for_report"]},
        }


def method_row(record):
    return {
        "id": METHOD_IDS[record["paper_id"]], "line": "EXISTENCE", "record_type": "METHOD_USE",
        "cited_work": ANCHOR_NAMES[record["anchor"]], "citing_work": record["title"],
        "verification_status": record["status"], "attribution": "ATTRIBUTED", "quote": record["quote"],
        "location": record["location"], "reference": record["reference"], "source_url": record["url"],
        "source_record": SOURCE_FILES["existence"], "source_id": record["paper_id"], "reason": record["reason"],
        "details": {"display_title": record["label"], "source_status": record["source_status"]},
    }


def joint_row(record):
    if (record["joint_mention"], record["personal_evaluation"], record["evaluation_attribution"]) != (
        True, False, "CITING_PAPER"
    ) or set(record["joint_objects"]) != {"RAT-SQL", "LGESQL"}:
        raise ValueError("The joint evaluation must be attributed to its citing paper")
    return {
        "id": record["evidence_id"], "line": "PROMINENCE", "record_type": "PAPER_JOINT_EVALUATION",
        "cited_work": "LGESQL", "citing_work": record["citing_work"]["title"], "verification_status": "VERIFIED",
        "attribution": "CITING_PAPER", "in_text_marker": record["in_text_markers"],
        "quote": record["quotation"], "location": record["location"], "reference": record["reference"],
        "source_url": record["quotation_url"], "source_record": SOURCE_FILES["prominence"],
        "source_id": record["id"], "joint_mention": record["joint_mention"],
        "joint_objects": record["joint_objects"], "evaluation_attribution": record["evaluation_attribution"],
        "personal_evaluation": record["personal_evaluation"],
        "prominence": {"name": record["name"], "author_role": record["author_role"], "labels": record["labels"],
                       "institution": record["institution"]},
        "reason": "相关工作并列肯定同一类方法中的 RAT-SQL 和 LGESQL。Fellow 身份对应论文署名。",
    }


def csv_cell(value):
    if value is None:
        return ""
    if not isinstance(value, str):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value


def summary_record(id_, title, sources, details):
    return {"id": id_, "line": "AUDIT", "record_type": title, "source_record": sources[0],
            "details": {"sources": sources, "data": details}}


def location_text(location):
    if not location:
        return ""
    if isinstance(location, str):
        return location
    if "paragraph" in location:
        return f"第 {location['paragraph']} 段，字符 [{location['start']}, {location['end']})"
    if "paragraph_number" in location:
        return f"第 {location['paragraph_number']} 段，字符 [{location['char_start']}, {location['char_end']})"
    if "paragraph_in_section" in location:
        return f"{location['section']} 第 {location['paragraph_in_section']} 段"
    return location.get("section", "")


def build(out, *, frozen_sample=True, include_pdf=True):
    out.mkdir(parents=True, exist_ok=True)
    files = {k: out / path for k, path in SOURCE_FILES.items()}
    sample = read_json(files["sample"])
    papers = {p["work_id"]: p for p in read_jsonl(files["sample_rows"])}
    evidence = read_jsonl(files["sample_evidence"])
    roles = read_json(files["roles"])
    s2 = read_json(files["s2"])
    decisions = read_jsonl(files["review_existence"])
    method = sorted((method_row(row) for row in read_jsonl(files["existence"])), key=lambda row: row["id"])
    joint = joint_row(next(row for row in read_jsonl(files["prominence"]) if row.get("evidence_id") == "E006"))
    prominence = read_json(files["prominence_coverage"])

    method_counts = Counter(row["anchor"] for row in decisions if row["status"] == "VERIFIED_METHOD_USE")
    decision_by_anchor = {k: Counter(row["status"] for row in decisions if row["anchor"] == k) for k in ANCHOR_NAMES}
    scanned = {row["anchor"] for row in s2["sources"] if row["status"] == "SCANNED_TO_END"}
    anchor_coverage = []
    for key, name in ANCHOR_NAMES.items():
        stats = s2["by_anchor"][key]
        statuses = decision_by_anchor[key]
        n = method_counts[key]
        screened = key in scanned
        anchor_coverage.append({
            "key": key, "name": name, "status": ("SCANNED" if screened else "UNSCANNED"),
            "edges": stats["citation_edges_from_s2"] if screened else None,
            "contexts": stats["context_passages_screened"] if screened else None,
            "keyword_hits": stats["keyword_hit_edges"] if screened else None,
            "verified_method_use": n if screened else None,
            "pending_fulltext": statuses["PENDING_FULLTEXT"] if screened else None,
            "conclusion": (f"至少 {n} 例方法沿用" if n else "在其被引池已核查材料中未命中可确认的方法沿用")
                          if screened else "S2 被引池未扫描，本次无法判定",
        })
    totals = {field: sum(row[field] for row in s2["by_anchor"].values())
              for field in ("citation_edges_from_s2", "edges_with_context", "context_passages_screened",
                            "keyword_hit_edges", "keyword_hit_passages")}
    totals["fulltext_reviewed"] = sum(row["status"] != "PENDING_FULLTEXT" for row in decisions)
    totals["pending_fulltext"] = len(decisions) - totals["fulltext_reviewed"]
    classification = sample.get("classification")
    review = sample.get("review")
    positive_count = classification["positive"] if classification else review["positive_publishable"]
    summary = {
        "sample_size": len(papers), "years": sample["years"], "fulltext_line": sample["fulltext_line"],
        "semantic_line": sample["semantic_line"],
        **({"classification": classification} if classification else {"review": review}),
        "sample_scope": {"index": "OpenAlex", "snapshot_as_of": "2026-12-08", "per_anchor": 10,
                         "positive_evidence": positive_count},
        "targeted_search": {"index": "Semantic Scholar", "scope": "命中诊断与核查计数",
                            "by_anchor": anchor_coverage, "totals": totals,
                            "unscanned": sorted(set(ANCHOR_NAMES) - scanned)},
        "sources": SOURCE_FILES,
    }
    if len(papers) != 50 or (frozen_sample and positive_count):
        raise ValueError("W-09 statement needs to be revalidated against its frozen sample")
    if set(method_counts) != {"lgesql"} or method_counts["lgesql"] != len(method):
        raise ValueError("W-10 method-use scope has changed")
    if totals["keyword_hit_edges"] != len(decisions):
        raise ValueError("W-10 has a keyword hit without a recorded decision")

    sample_appendix = list(sample_rows(evidence, papers))
    non_method = [{
        "id": f"K-{row['paper_id']}", "line": "EXISTENCE", "record_type": "KEYWORD_REVIEW",
        "cited_work": ANCHOR_NAMES[row["anchor"]], "citing_work": row["title"],
        "verification_status": row["status"], "source_url": row.get("url"),
        "source_record": SOURCE_FILES["review_existence"], "source_id": row["paper_id"],
        "reason": row["reason"],
    } for row in decisions if row["status"] != "VERIFIED_METHOD_USE"]
    audit = [
        summary_record("C01", "抽样边界及代表作角色",
                       [SOURCE_FILES[k] for k in ("sample_selection", "sample_rows", "roles")],
                       {"scope": summary["sample_scope"], "years": sample["years"], "roles": roles["selected"]}),
        summary_record("C02", "全文可得性", [SOURCE_FILES["sample"], SOURCE_FILES["sample_rows"]],
                       summary["fulltext_line"]),
        summary_record("C03", "语义定位与归属", [SOURCE_FILES["sample"], SOURCE_FILES["sample_rows"]],
                       summary["semantic_line"]),
        summary_record("C04", "W-09 正向结论与大模型分类" if classification else "W-09 正向结论与分级复核",
                       [SOURCE_FILES[k] for k in (("sample", "original", "sample_evidence") if classification else
                                                ("sample", "review", "original", "sample_evidence"))],
                       classification or review),
        summary_record("C05", "W-10 逐篇范围与命中流程",
                       [SOURCE_FILES[k] for k in ("s2", "screen", "review_existence", "retry")],
                       summary["targeted_search"]),
        summary_record("C06", "声望身份核验范围",
                       [SOURCE_FILES["prominence_coverage"], SOURCE_FILES["prominence"]], prominence),
    ]
    appendix = [*method, joint, *audit, *sample_appendix, *non_method]
    if len({row["id"] for row in appendix}) != len(appendix):
        raise ValueError("Duplicate appendix ID")

    def proof(row):
        return {**row, "display_location": location_text(row.get("location"))}

    canonical = [row for row in sample_appendix if row["attribution"] == "ATTRIBUTED"
                 and not row["same_use_as"] and row["nature"]]
    nature_counts = summary["semantic_line"]["canonical_primary_nature"]
    if Counter(row["nature"][0] for row in canonical) != nature_counts:
        raise ValueError("Canonical evidence and primary-nature counts disagree")
    resources = [proof(row) for row in canonical if row["nature"][0] == "RESOURCE_REUSE"]
    negatives = [proof(row) for row in canonical if row["nature"][0] == "NEGATIVE"]
    positives = [proof(row) for row in canonical if row["details"]["positive_for_report"]]
    write_json(out / "coverage.json", summary)
    write_jsonl(out / "evidence-appendix.jsonl", appendix)
    with (out / "evidence-appendix.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows({field: csv_cell(row.get(field)) for field in CSV_FIELDS} for row in appendix)
    write_jsonl(out / "existence-evidence.jsonl", method)

    environment = Environment(loader=FileSystemLoader(Path(__file__).parent),
                              autoescape=select_autoescape(["html"]), trim_blocks=True, lstrip_blocks=True)
    template = environment.get_template("w11.html")
    (out / "report.html").write_text(template.render(
        coverage=summary, sources=SOURCE_FILES, authors=roles["selected"], anchor_names=ANCHOR_NAMES,
        methods=[proof(row) for row in method], joint=joint, prominence=prominence,
        resources=resources, negatives=negatives, nature_counts=nature_counts, nature_total=sum(nature_counts.values()),
        positives=positives, frozen_sample=frozen_sample, include_pdf=include_pdf,
        audit=audit, appendix_total=len(appendix),
        sample_count=len(sample_appendix), search_count=len(decisions),
    ), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=Path("runs/W-11"))
    build(cli.parse_args().output)
