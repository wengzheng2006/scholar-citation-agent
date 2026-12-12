"""Publish a configured survey with its actual sample boundaries."""

import csv
from collections import Counter
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from ..auto_prominence import POLICY as HONOR_POLICY
from ..batch_w07 import write_jsonl
from ..llm.evaluate import read_json, read_jsonl, write_json
from ..llm.review_queue import POSITIVE
from ..profile_review import LEVEL_PRIORITY, material_level
from ..prominence import AFFILIATION_FILE, ATTEMPTS_FILE, COVERAGE_FILE, POSITIVE_PAPER_SCOPE
from .survey_evidence import (ATTRIBUTION, NATURE, STATES, citing_evidence, group_publications,
                              representative_evidence, summarize_representatives, web_link)
from .w11 import CSV_FIELDS, csv_cell
from .synthesis import synthesize, visible_articles
from .author_audit import build_audit


REPORT_FIELDS = (*CSV_FIELDS, "anchor_key", "paper_id", "independent_work_id", "in_sample",
                 "supports_positive", "selected_for_report", "publication_date", "display_location", "local_pdf", "statement")
RECOGNITION_LABELS = {"CAAI_LANGUAGE_VICE_CHAIR": "中国人工智能学会语言智能专委会副主任委员（历史任职）",
                      "CSAC_EXECUTIVE_COUNCIL": "中国网络空间安全协会常务理事（历史任职）",
                      "GANSU_NATURAL_SCIENCE_SPECIAL": "甘肃省自然科学奖特等奖（主要完成人）",
                      "ACADEMIC_LEADERSHIP": "学术组织重要任职", "NATIONAL_TALENT": "国家级人才项目入选者",
                      "NSFC_EXCELLENT_YOUNG": "国家优秀青年科学基金获得者",
                      "PAPER_AWARD": "会议获奖论文共同作者", "QIAN_WEICHANG_AWARD": "钱伟长中文信息处理科学技术奖",
                      "CIPS_YOUTH_VICE_CHAIR": "中国中文信息学会青年工作委员会副主任",
                      "AMACAD_MEMBER": "美国艺术与科学院成员", "NOBEL_LAUREATE": "诺贝尔奖得主", "TURING_AWARD": "图灵奖得主",
                      "ACM_DISTINGUISHED_MEMBER": "ACM 杰出会员", "PRICE_MEDAL": "普赖斯奖章",
                      "NSFC_DISTINGUISHED_YOUNG": "国家杰出青年科学基金获得者",
                      "ACL_PROGRAM_CHAIR": "ACL 2014 程序委员会共同主席",
                      "EMNLP_BEST_PAPER": "EMNLP 2017 最佳长论文奖", "NSF_CAREER": "NSF CAREER 奖",
                      "CBPM_STEERING_CHAIR": "中国业务流程管理大会指导委员会执行主席",
                      "COLING_BEST_PAPER": "COLING 2022 最佳长论文通讯作者",
                      "CCF_NLP_YOUNG_AWARD": "CCF 自然语言处理专委会青年新锐奖",
                      "CAS_ACADEMICIAN": "中国科学院院士", "CAE_ACADEMICIAN": "中国工程院院士",
                      "NAS_MEMBER": "美国国家科学院院士", "NAE_MEMBER": "美国国家工程院院士",
                      "ROYAL_SOCIETY_FELLOW": "英国皇家学会 Fellow", "NOTABLE_RESEARCHER": "领域知名学者",
                      "TOP_TEAM": "核心研究团队", "TOP_INSTITUTION": "顶尖机构"}


def select_positive_papers(representatives, discovery_rows, attempts):
    ranks = {(row["anchor_key"], row["work"]["id"].rsplit("/", 1)[-1]): row["discovery_rank"]
             for row in discovery_rows if "discovery_rank" in row}
    indicators = {tuple(pair) for attempt in attempts if attempt.get("level") == "C"
                  for pair in attempt.get("paper_pairs", [])}
    final = {}
    for rep in representatives:
        key = rep["key"]
        target = rep.get("discovery", {}).get("target_positive_papers")
        if target is None:
            continue
        for article in rep["articles"]:
            passages = article["all_records"]
            pairs = {(key, row["paper_id"]) for row in passages}
            levels = set()
            for row in passages:
                for author in row.get("prominence", []):
                    if author["positive_supported"]:
                        levels.update([author["level"]] if author.get("level") else
                                      (material_level(label) for label in author["honors"]))
            if pairs & indicators:
                levels.add("C")
            article["prominence_level"] = max(levels | {"U"}, key=LEVEL_PRIORITY.__getitem__)
            article["discovery_rank"] = min((ranks[pair] for pair in pairs if pair in ranks), default=0)
        rep["articles"].sort(key=lambda a: (-LEVEL_PRIORITY[a["prominence_level"]], a["discovery_rank"],
                                           a["positives"][0]["independent_work_id"]))
        rep["articles"] = rep["articles"][:target]
        final[key] = {"target": target, "selected": [
            {"paper_id": a["positives"][0]["independent_work_id"], "title": a["title"],
             "level": a["prominence_level"], "evidence_ids": [r["id"] for r in a["all_records"]]}
            for a in rep["articles"]], "shortfall": max(0, target - len(rep["articles"]))}
    return final


def build(work, destination, *, budget=None):
    selection = read_json(work / "selection.json")
    coverage = read_json(work / "coverage.json")
    papers = {p["work_id"]: p for p in read_jsonl(work / "paper-coverage-table.jsonl")}
    names = {row["key"]: row["anchor"]["title"] for row in selection["representatives"]}
    prominence = destination.parent / "prominence"
    prominence_stats = read_json(path) if (path := prominence / COVERAGE_FILE).is_file() else None
    scoped_prominence = bool(prominence_stats and prominence_stats.get("paper_scope") == POSITIVE_PAPER_SCOPE)
    acquisition = ({row["work"]["id"].rsplit("/", 1)[-1]: row for row in read_json(path)}
                   if (path := work / "acquisition.json").is_file() else {})
    evidence = citing_evidence(work, names, papers, prominence, include_prominence=scoped_prominence)
    discovery = work / "discovery"
    additional = read_json(discovery / "acquisition.json") if (discovery / "acquisition.json").is_file() else []
    all_acquisitions = {**acquisition, **{r["work"]["id"].rsplit("/", 1)[-1]: r for r in additional}}
    group_publications(evidence, all_acquisitions, papers)
    teacher_id = selection["teacher"].get("openalex_id")
    teacher_papers = {pid for pid, record in all_acquisitions.items() if teacher_id and any(
        ((a.get("author") or {}).get("id") or "").rsplit("/", 1)[-1] == teacher_id
        for a in record["work"].get("authorships") or [])}
    followups = read_json(path) if "classification" not in coverage and (path := work / "source-followup.json").is_file() else {}
    for row in evidence:
        details = row["details"]
        if row["paper_id"] in teacher_papers:
            details["teacher_openalex_id"] = teacher_id
        info = all_acquisitions.get(row["paper_id"], {}).get("fulltext", {})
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
    positive_papers = {row["independent_work_id"] for row in evidence
                       if row["supports_positive"] and row["eligible_for_selection"]}
    positive_sample = {row["independent_work_id"] for row in evidence if row["in_sample"] and row["supports_positive"]}
    if (discovery / "coverage.json").is_file():
        stats = read_json(discovery / "coverage.json")
        for rep in representatives:
            rep["discovery"] = stats[rep["key"]]
        coverage["discovery"] = {"by_anchor": stats, "sources": read_json(discovery / "context-sources.json"),
                                 "selected_pairs": len(additional),
                                 "distinct_positive_papers": len({r["independent_work_id"] for r in evidence
                                    if r["line"] == "DIRECTED_DISCOVERY" and r["supports_positive"]})}
    paper_outcomes = Counter(a["status"] for rep in representatives for a in rep["articles"] if a["in_sample"])
    summary = {**coverage, "teacher": selection["teacher"], "scope": selection["scope"],
               "sample_size": len(papers), "representatives": [{k: v for k, v in rep.items() if k != "articles"}
                                                               for rep in representatives],
               "distinct_positive_papers": len(positive_papers), "distinct_positive_sample_papers": len(positive_sample),
               "positive_papers_with_teacher": len({r["independent_work_id"] for r in evidence
                    if r["supports_positive"] and r["eligible_for_selection"] and r["paper_id"] in teacher_papers}),
               "sample_paper_outcomes": dict(paper_outcomes)}
    if "sources" in selection:
        summary["sources"] = selection["sources"]
    if "representative_selection_policy" in selection:
        summary["representative_selection_policy"] = selection["representative_selection_policy"]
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
    if prominence_stats:
        stats = summary["prominence"] = prominence_stats
        if scoped_prominence and "verified_affiliation_work_pairs" in stats and (path := prominence / AFFILIATION_FILE).is_file():
            affiliation_by_paper = {}
            for record in read_jsonl(path):
                affiliation_by_paper.setdefault((record["anchor"], record["paper_id"]), []).append(record)
            for row in evidence:
                if entries := affiliation_by_paper.get((row["anchor_key"], row["paper_id"])):
                    row["details"]["prominence_affiliations"] = entries
        positive_authors = [(row, author) for row in evidence for author in row.get("prominence", ())
                            if row["supports_positive"] and row["eligible_for_selection"] and author["positive_supported"]]
        stats.update(positive_evidence=len({row["id"] for row, _ in positive_authors}),
                     positive_citing_papers=len({row["independent_work_id"] for row, _ in positive_authors}),
                     verified_people_with_positive_evidence=len({author["person_id"] for _, author in positive_authors}))
        if (not scoped_prominence
                or ("automated_attempted" in stats and stats.get("automatic_evidence_policy") != HONOR_POLICY)):
            stats["automatic_results_pending_revalidation"] = True
    if len({row["id"] for row in [*originals, *evidence]}) != len(originals) + len(evidence):
        raise ValueError("Report evidence IDs must be unique")
    visible = visible_articles(representatives)
    audited = [row for row in evidence if row["id"] in visible]
    if {(r["anchor_key"], r["independent_work_id"]) for r in audited} != {
            (r["anchor_key"], r["independent_work_id"]) for r in evidence
            if r["supports_positive"] and r["eligible_for_selection"]}:
        raise ValueError("报告中的正向论文与核查统计不一致。")
    attempts = (read_jsonl(path) if scoped_prominence and (path := prominence / ATTEMPTS_FILE).is_file() else [])
    final = select_positive_papers(representatives, additional, attempts)
    selected = {r["id"] for rep in representatives for article in rep["articles"] for r in article["all_records"]}
    published = [row for row in audited if row["id"] in selected]
    for row in audited:
        row["selected_for_report"] = row["id"] in selected
    appendix = [*originals, *audited]
    if final:
        summary["positive_selection"] = final
    summary["published_citation_records"] = len(published)
    summary["excluded_sample_papers"] = len(papers) - len({r["paper_id"] for r in published if r["in_sample"]})
    writing = synthesize(destination, representatives, published, budget)
    for rep in representatives:
        rep["overview_ids"] = {r["id"] for r in published if r["anchor_key"] == rep["key"]}
    summary["writing"] = {k: writing[k] for k in ("report_policy", "model", "input_sha256")}
    if budget is not None:
        if budget.path == destination.parent / "call-budget.json":
            summary["call_budget"] = read_json(budget.path)
        else:
            summary["writing_usage"] = read_json(budget.path)["usage"]

    environment = Environment(loader=FileSystemLoader(Path(__file__).parent), autoescape=select_autoescape(["html"]))
    template = environment.get_template("survey.html")
    html = template.render(survey=summary, representatives=representatives, appendix=appendix,
                           writing=writing, short_ids={v: k for k, v in writing["evidence_ids"].items()},
                           nature_labels=NATURE, positive_nature=POSITIVE, status_labels=STATES, attribution_labels=ATTRIBUTION,
                           recognition_labels=RECOGNITION_LABELS, web_link=web_link)
    destination.mkdir(parents=True, exist_ok=True)
    build_audit(destination, appendix, summary, environment, RECOGNITION_LABELS, NATURE)
    write_json(destination / "coverage.json", summary)
    if final:
        write_json(destination / "positive-selection.json", final)
    write_jsonl(destination / "evidence-appendix.jsonl", appendix)
    with (destination / "evidence-appendix.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=REPORT_FIELDS)
        writer.writeheader()
        writer.writerows({field: csv_cell(row.get(field)) for field in REPORT_FIELDS} for row in appendix)
    (destination / "report.html").write_text(html, encoding="utf-8")


def main():
    """Rebuild a sibling report without touching the source run or its checkpoint."""
    import argparse
    from ..call_budget import CallBudget
    from run import reserve_output

    parser = argparse.ArgumentParser(description="复用已完成的调查，在同一运行目录另存综合报告。")
    parser.add_argument("--survey-run", type=Path, required=True)
    root = parser.parse_args().survey_run.resolve()
    state = read_json(root / "pipeline.json")
    if state.get("mode") != "survey" or "prominence" not in state["completed"] or (root / ".pipeline.lock").exists():
        parser.error("请使用已完成声望核验且没有正在运行的调查目录。")
    destination = root / "W-11-synthesis"
    original = read_json(root / "call-budget.json")
    limits = original["limits"].copy()
    for name, metric in (("max_model_calls", "model_calls"), ("max_model_tokens", "model_reported_tokens"),
                         ("max_model_estimated_usd", "model_estimated_usd")):
        if limits.get(name) is not None:
            limits[name] = max(0, limits[name] - original["usage"][metric])
    with reserve_output(destination):
        budget = CallBudget(destination / "writing-budget.json", limits)
        build(root / "W-09", destination, budget=budget)
    print(destination / "report.html")


if __name__ == "__main__":
    main()
