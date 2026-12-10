"""Publish a configured survey with its actual sample boundaries."""

import csv
from collections import Counter
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from ..auto_prominence import POLICY as HONOR_POLICY
from ..batch_w07 import write_jsonl
from ..llm.evaluate import read_json, read_jsonl, write_json
from ..prominence import COVERAGE_FILE
from .survey_evidence import (ATTRIBUTION, NATURE, STATES, citing_evidence, group_publications,
                              representative_evidence, summarize_representatives, web_link)
from .w11 import CSV_FIELDS, csv_cell


REPORT_FIELDS = (*CSV_FIELDS, "anchor_key", "paper_id", "independent_work_id", "in_sample",
                 "supports_positive", "publication_date", "display_location", "local_pdf", "statement")


def build(work, destination):
    selection = read_json(work / "selection.json")
    coverage = read_json(work / "coverage.json")
    papers = {p["work_id"]: p for p in read_jsonl(work / "paper-coverage-table.jsonl")}
    names = {row["key"]: row["anchor"]["title"] for row in selection["representatives"]}
    prominence = destination.parent / "prominence"
    acquisition = ({row["work"]["id"].rsplit("/", 1)[-1]: row for row in read_json(path)}
                   if (path := work / "acquisition.json").is_file() else {})
    evidence = citing_evidence(work, names, papers, prominence)
    group_publications(evidence, acquisition, papers)
    followups = read_json(path) if (path := work / "source-followup.json").is_file() else {}
    for row in evidence:
        details = row["details"]
        info = acquisition.get(row["paper_id"], {}).get("fulltext", {})
        if reason := info.get("reason"):
            details["acquisition_reason"] = reason
        if detail := info.get("detail"):
            details["acquisition_detail"] = detail
        if attempts := info.get("attempts"):
            details["acquisition_outcomes"] = sorted({str(attempt.get("outcome", "")) for attempt in attempts} - {""})
        if links := followups.get(row["id"], {}).get("checked_sources"):
            details["checked_sources"] = list(filter(None, map(web_link, links)))
    originals = representative_evidence(work, selection)
    representatives = summarize_representatives(selection, evidence, originals, papers)
    positive_papers = {row["independent_work_id"] for row in evidence if row["supports_positive"]}
    positive_sample = positive_papers & {row["independent_work_id"] for row in evidence if row["in_sample"]}
    paper_outcomes = Counter(a["status"] for rep in representatives for a in rep["articles"] if a["in_sample"])
    summary = {**coverage, "teacher": selection["teacher"], "scope": selection["scope"],
               "sample_size": len(papers), "representatives": [{k: v for k, v in rep.items() if k != "articles"}
                                                               for rep in representatives],
               "distinct_positive_papers": len(positive_papers), "distinct_positive_sample_papers": len(positive_sample),
               "sample_paper_outcomes": dict(paper_outcomes)}
    downgraded = sum(row["details"].get("prior_positive_pending", False) for row in evidence)
    if downgraded:
        review = summary["review"]
        review["automated_verified"] = max(0, review.get("automated_verified", 0) - downgraded)
        review["pending_records"] = review.get("pending_records", 0) + downgraded
        review["positive_publishable"] = sum(row["in_sample"] and row["supports_positive"] for row in evidence)
    if "sources" in selection:
        summary["sources"] = selection["sources"]
    if (path := work / "source-coverage.json").is_file():
        summary["source_coverage"] = read_json(path)
    if selection.get("sources", {}).get("openalex_grobid_fallback"):
        summary["grobid_fallback"] = {pid: attempt for pid in papers
                                      if (path := work / "parsed" / f"{pid}.json").is_file()
                                      and (attempt := read_json(path).get("grobid"))}
    if (path := work / "representative-source-status.json").is_file():
        summary["representative_sources"] = read_json(path)
    if "sources" in selection and acquisition:
        fulltexts = [row["fulltext"] for row in acquisition.values()]
        summary["fulltext_sources"] = {
            "acquired": dict(sorted(Counter(row["source"] for row in fulltexts if row["status"] == "FULLTEXT").items())),
            "attempted_routes": dict(sorted(Counter(attempt["source"] for row in fulltexts if not row.get("reused_snapshot")
                                                    for attempt in row["attempts"]).items())),
            "reused_pdfs": sum(bool(row.get("reused_snapshot")) for row in fulltexts),
        }
    if (path := destination.parent / "call-budget.json").is_file():
        summary["call_budget"] = read_json(path)
    if (prominence / COVERAGE_FILE).is_file():
        summary["prominence"] = read_json(prominence / COVERAGE_FILE)
        stats = summary["prominence"]
        positive_authors = [(row, author) for row in evidence for author in row.get("prominence", ())
                            if row["supports_positive"] and author["positive_supported"]]
        stats.update(positive_evidence=len({row["id"] for row, _ in positive_authors}),
                     positive_citing_papers=len({row["independent_work_id"] for row, _ in positive_authors}),
                     verified_people_with_positive_evidence=len({author["person_id"] for _, author in positive_authors}))
        if ("automated_attempted" in stats and stats.get("automatic_evidence_policy") != HONOR_POLICY):
            stats["automatic_results_pending_revalidation"] = True
    appendix = [*originals, *evidence]
    if len({row["id"] for row in appendix}) != len(appendix):
        raise ValueError("Report evidence IDs must be unique")

    environment = Environment(loader=FileSystemLoader(Path(__file__).parent), autoescape=select_autoescape(["html"]))
    template = environment.get_template("survey.html")
    html = template.render(survey=summary, representatives=representatives, appendix=appendix,
                           nature_labels=NATURE, status_labels=STATES, attribution_labels=ATTRIBUTION,
                           web_link=web_link)
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "coverage.json", summary)
    write_jsonl(destination / "evidence-appendix.jsonl", appendix)
    with (destination / "evidence-appendix.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=REPORT_FIELDS)
        writer.writeheader()
        writer.writerows({field: csv_cell(row.get(field)) for field in REPORT_FIELDS} for row in appendix)
    (destination / "report.html").write_text(html, encoding="utf-8")
