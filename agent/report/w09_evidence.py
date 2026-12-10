"""Build W-09's fifty-paper evidence table without modifying automatic decisions."""

import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from bs4 import BeautifulSoup

from ..batch_w07 import write_jsonl
from ..llm.evaluate import read_json, read_jsonl, write_json
from ..llm.review_queue import POSITIVE


REPAIRS = {
    "W4416959611-01": ("Zhou, R., Chen, L., & Yu, K. (2024).", "(pp. 9340–9351)."),
    "W7160025126-01": ("Zhou, R., Chen, L., Yu, K. (2024).", "(pp. 9340–9351)."),
    "W7160025126-02": ("Zhou, R., Chen, L., Yu, K. (2024).", "(pp. 9340–9351)."),
    "W4221159401-01": ("[Chen et al., 2020] Lu Chen", "Apr. 2020."),
}
SAME_USE = {"W7225759999-02": "W7225759999-01", "W4382318183-02": "W4382318183-01"}


def interval(text, start_text, end_text):
    start = text.index(start_text)
    end = text.index(end_text, start) + len(end_text)
    return start, end


def at_paragraph(text, marker, start, end, n, *, kind="pdf_paragraph"):
    a = text.index(marker, start, end)
    return {"marker": marker, "quote": text[start:end], "location": {"kind": kind, "paragraph_number": n,
            "char_start": start, "char_end": end, "marker_char_start": a, "marker_char_end": a + len(marker)}}


def reference_entries(row):
    refs = row["ref_entries"]
    if row["id"] not in REPAIRS:
        return refs
    start, stop = REPAIRS[row["id"]]
    for ref in refs:
        if start in ref:
            a, b = interval(ref, start, stop)
            return [ref[a:b], *(other for other in refs if other != ref)]
    raise ValueError(f"Reference was not found in the original extraction: {row['id']}")


def selected_evidence(row, *, reviewed, frozen_review=True, independent=None, parsed=None):
    if independent and "position" in independent:
        position = independent["position"]
        context = row["citation_input"]["context"]
        reference = independent.get("citation_sentence")
        citation_position = reference["position"] if reference else position
        action_text = context
        if independent.get("contextual_review") and reference:
            number = position["paragraph_number"]
            if parsed is None or not 1 <= number <= len(parsed["paragraphs"]):
                raise ValueError(f"Missing contextual action paragraph: {row['id']}")
            paragraph = parsed["paragraphs"][number - 1]
            if paragraph["paragraph_number"] != number or (position.get("pdf_page") is not None
                                                           and position["pdf_page"] != paragraph.get("pdf_page")):
                raise ValueError(f"Invalid contextual action position: {row['id']}")
            action_text = paragraph["text"]
        if (action_text[position["char_start"]:position["char_end"]] != independent["quote"]
                or citation_position["paragraph_number"] != row["citation_input"]["target"]["paragraph_number"]
                or context[citation_position["marker_char_start"]:citation_position["marker_char_end"]] != row["in_text_marker"]
                or reference and context[citation_position["char_start"]:citation_position["char_end"]] != reference["quote"]):
            raise ValueError(f"Invalid independent quote or citation offsets: {row['id']}")
        return {"marker": row["in_text_marker"], "ref_entries": independent["matched_references"],
                "quote": independent["quote"], "location": {"kind": "pdf_paragraph", **position},
                "source_pdf": row["source"]["path"], "source_sha256": row["source"]["sha256"],
                "version_read": row["source"]["version_read"], "supporting_evidence": [],
                **({"citation_sentence": reference} if reference else {}),
                **({"comparison_lead": independent["comparison_lead"]} if independent.get("comparison_lead") else {})}
    if independent and not independent.get("source_verified"):
        return None
    if not row.get("quote"):
        return None
    auto = row["automatic"]
    position = ({k: v for k, v in row["location"].items() if k != "snapshot"} if reviewed else auto.get("position"))
    if position is None:
        raise ValueError(f"Missing final quote position: {row['id']}")
    quote = row["quote"] if reviewed else auto["evidence_quote"]
    context = row["citation_input"]["context"]
    if (context[position["char_start"]:position["char_end"]] != quote
            or context[position["marker_char_start"]:position["marker_char_end"]] != row["in_text_marker"]):
        raise ValueError(f"Invalid original text or marker offsets: {row['id']}")
    refs = reference_entries(row) if frozen_review else row["ref_entries"]
    return {"marker": row["in_text_marker"], "ref_entries": refs, "quote": quote,
            "location": {"kind": "pdf_paragraph", **position}, "supporting_evidence": auto.get("supporting_evidence", []),
            "source_pdf": row["source"]["path"], "source_sha256": row["source"]["sha256"],
            "version_read": row["source"]["version_read"]}


def relocated(output, row, edit):
    if edit["attribution"] != "ATTRIBUTED":
        return None
    snap = read_json(output / "parsed" / f'{row["work_id"]}.json')
    n = edit["paragraph_number"]
    para = snap["paragraphs"][n - 1]["text"]
    a, b = interval(para, edit["quote_start"], edit["quote_end"])
    if "ref_paragraphs" in edit:
        refs = [" ".join(snap["paragraphs"][j - 1]["text"] for j in edit["ref_paragraphs"])]
    else:
        refs = [entry["text"] for entry in snap["targets"] if edit["ref_key"] in entry["text"].lower()]
    if not refs:
        raise ValueError(f"Missing relocated reference: {row['id']}")
    return {**at_paragraph(para, edit["marker"], a, b, n), "ref_entries": refs,
            "source_pdf": row["source"]["path"], "source_sha256": row["source"]["sha256"],
            "version_read": row["source"]["version_read"]}


def source_evidence(runs, output, row, edit):
    if edit["status"] != "FULLTEXT":
        return None
    if edit.get("locator") == "reuse_w07":
        proof = next(s for s in read_json(runs / "W-07/manual-source-followup.json") if s["work_id"] == row["work_id"])
        val = {"marker": proof["in_text_marker"], "ref_entries": [proof["reference_entry"]],
               "quote": proof["supporting_excerpt"], "location": proof["position_anchor"],
               "source_url": proof["source_url"], "version_read": proof["version_read"]}
        if "source_file" in proof:
            val["source_file"] = (Path("..") / "W-07" / proof["source_file"]).as_posix()
            val["source_sha256"] = proof["source_sha256"]
        return val
    if edit.get("locator") == "pmc_lgesql":
        data = (output / edit["source_file"]).read_bytes()
        document = BeautifulSoup(data, "html.parser").select_one("article")
        refs = document.select_one("section.ref-list")
        entries = [p for p in document.select("p,li") if refs not in p.parents]
        n, element = next((i, p) for i, p in enumerate(entries, 1) if p.find("a", href="#CR14"))
        text = " ".join(element.get_text(" ", strip=True).split())
        start, end = interval(text, "Wang et al. 13 and Cao et al. 14", "to represent database schemas as graphs")
        ref = " ".join(refs.select_one("#CR14").get_text(" ", strip=True).split())
        return {**at_paragraph(text, "14", start, end, n, kind="html_article_paragraph_or_item"),
                "ref_entries": [ref], "source_file": edit["source_file"], "source_url": edit["source_url"],
                "source_sha256": hashlib.sha256(data).hexdigest(), "version_read": "PMC 期刊版本"}
    ref = edit["evidence"]
    location = {**ref["location"], "excerpt_char_end": len(ref["quote"])}
    return {**ref, "location": location, "source_url": edit["source_url"], "version_read": "出版方公开 PDF 网页读取"}


def ratio(n, d):
    return {"numerator": n, "denominator": d, "rate": n / d if d else None}


def independent_log(row, decision):
    return {"reviewer": decision.get("reviewer", "独立模型复核"), "reason": decision["reason"],
            "original_attribution": row["automatic"]["attribution"], "original_nature": row["automatic"]["nature"],
            "reviewed_attribution": decision["attribution"], "reviewed_nature": decision["nature"],
            "trace": decision["trace"]}


def review_and_publish(runs, output, *, frozen_review=True, expected_papers=50, automated=None):
    decisions = read_jsonl(output / "raw-decisions.jsonl")
    queue = read_json(output / "review-queue.json")
    manual, source_review, locate_review = (
        read_json(path) if automated is None or path.is_file() else {}
        for path in (output / "manual-decisions.json", output / "source-followup.json", output / "relocations.json")
    )
    all_reviews = set(manual) | set(source_review) | set(locate_review)
    required = set(queue["positive_full_review"] + queue["other_attributed_audit"] + queue["pending_full_review"])
    if (automated is None and not required <= all_reviews) or not all_reviews <= {r["id"] for r in decisions}:
        raise ValueError(f"Required manual reviews missing: {sorted(required - all_reviews)}")
    evidence, review_log, by_paper = [], [], defaultdict(list)
    for row in decisions:
        id_, auto = row["id"], row["automatic"]
        independent = (automated or {}).get(id_)
        auto_verified = bool(independent and independent["status"] == "AUTO_VERIFIED")
        status = "FULLTEXT" if row["source"]["status"] == "FULLTEXT" else "NO_FULLTEXT"
        parsed = None
        if independent and (independent.get("contextual_review") or
                            (independent.get("adjacent") or {}).get("contextual_review")):
            parsed = read_json(output / "parsed" / f"{row['work_id']}.json")
        if id_ in source_review:
            spec = source_review[id_]
            status = spec["status"]
            final = [spec["attribution"], spec["nature"], spec["basis"]]
            triple = source_evidence(runs, output, row, spec)
        elif id_ in locate_review:
            spec = locate_review[id_]
            final = [spec["attribution"], spec["nature"], spec["basis"]]
            triple = relocated(output, row, spec)
        else:
            final = manual.get(id_, [auto["attribution"], auto["nature"], auto["reason"]])
            if independent:
                final = [independent["attribution"], independent["nature"], independent["reason"]]
            triple = selected_evidence(row, reviewed=id_ in manual or automated is not None,
                                       frozen_review=frozen_review, independent=independent, parsed=parsed)
        attribution, nature, why = final
        if set(nature) & POSITIVE and (not (id_ in all_reviews or auto_verified) or attribution != "ATTRIBUTED" or triple is None):
            raise ValueError(f"Positive evidence has no confirming review: {id_}")
        review = None
        if id_ in all_reviews:
            review = {"reviewer": "Codex 人工原文复核", "original_attribution": auto["attribution"],
                      "original_nature": auto["nature"], "reviewed_attribution": attribution, "reviewed_nature": nature,
                      "reason": why, "tier": "全检待核" if id_ in queue["pending_full_review"] else
                      "全检正向" if id_ in queue["positive_full_review"] else
                      "固定种子抽检" if id_ in queue["other_attributed_audit"] else "额外复查潜在正向"}
            review_log.append({"id": id_, "work_id": row["work_id"], **review, "original_source_status": row["source"]["status"],
                               "reviewed_source_status": status, "evidence": triple})
        if independent:
            review = independent_log(row, independent)
            review_log.append({"id": id_, "work_id": row["work_id"], **review, "status": independent["status"],
                               "original_source_status": row["source"]["status"], "reviewed_source_status": status, "evidence": triple})
        item = {"id": id_, "work_id": row["work_id"], "anchor_key": row["anchor_key"], "verifiability": status if triple or status != "FULLTEXT" else "LOCATE_FAILED",
                "attribution": attribution, "nature": nature, "evidence": triple,
                "review_status": independent["status"] if independent else "REVIEWED" if review else "NOT_IN_AUDIT",
                "review": review, "same_use_as": SAME_USE.get(id_) if frozen_review else None,
                "positive_for_report": bool(POSITIVE.intersection(nature)),
                "automatic_original_id": id_}
        if auto_verified:
            item.update(joint_objects=independent["joint_objects"],
                        evidence_policy=independent.get("evidence_policy"),
                        evaluation_attribution="CITING_PAPER" if "PRAISE" in nature else None)
            if binding := independent.get("evaluation_binding"):
                item["evaluation_binding"] = binding
            if binding := independent.get("method_binding"):
                item["method_binding"] = binding
        evidence.append(item)
        by_paper[row["work_id"]].append(item)
        if adjacent := (independent or {}).get("adjacent"):
            proof = selected_evidence(row, reviewed=True, frozen_review=False, independent=adjacent, parsed=parsed)
            review = independent_log(row, adjacent)
            extra = {"id": adjacent["id"], "work_id": row["work_id"], "anchor_key": row["anchor_key"],
                     "verifiability": "FULLTEXT", "attribution": adjacent["attribution"], "nature": adjacent["nature"],
                     "evidence": proof, "review_status": adjacent["status"], "review": review, "same_use_as": None,
                     "positive_for_report": bool(POSITIVE.intersection(adjacent["nature"])), "automatic_original_id": id_,
                     "evidence_policy": adjacent.get("evidence_policy"), "method_binding": adjacent["method_binding"]}
            evidence.append(extra)
            by_paper[row["work_id"]].append(extra)
            review_log.append({"id": extra["id"], "work_id": row["work_id"], **review, "status": adjacent["status"],
                               "original_source_status": "FULLTEXT", "reviewed_source_status": "FULLTEXT", "evidence": proof})
    papers = []
    acquisition = read_json(output / "acquisition.json")
    for candidate in acquisition:
        w = candidate["work"]
        wid = w["id"].rsplit("/", 1)[-1]
        contexts = by_paper[wid]
        status = {c["verifiability"] for c in contexts}
        verified = "FULLTEXT" in status or "LOCATE_FAILED" in status
        located = any(c["evidence"] for c in contexts)
        attr = {c["attribution"] for c in contexts}
        papers.append({"work_id": wid, "title": w["display_name"], "doi": w.get("doi"), "anchor_key": candidate["anchor_key"],
                       "publication_date": w["publication_date"], "age_bin": candidate["age_bin"],
                       "automatic_fulltext": candidate["fulltext"]["status"] == "FULLTEXT", "final_fulltext": verified,
                       "context_located": located, "attribution": next(s for s in ("ATTRIBUTED", "AMBIGUOUS", "UNRESOLVED") if s in attr),
                       "has_pending_scope": bool(attr & {"AMBIGUOUS", "UNRESOLVED"}), "evidence_ids": [c["id"] for c in contexts]})
    if len(papers) != expected_papers or len({p["work_id"] for p in papers}) != expected_papers:
        raise ValueError(f"The report must represent the {expected_papers} selected papers exactly once")
    contexts = [r for r in evidence if r["evidence"]]
    canonical = [r for r in contexts if not r["same_use_as"]]
    auto_located = {r["work_id"] for r in decisions if r.get("quote")}
    auto_attr = {r["work_id"] for r in decisions if r["automatic"]["attribution"] == "ATTRIBUTED"}
    full = sum(r["final_fulltext"] for r in papers)
    loc = sum(r["context_located"] for r in papers)
    auto_full = sum(r["automatic_fulltext"] for r in papers)
    attribution = sum(r["attribution"] == "ATTRIBUTED" for r in papers)
    by_context = Counter(c["attribution"] for c in contexts)
    groups = Counter(c["nature"][0] for c in canonical if c["nature"])
    canonical_attr = Counter(c["attribution"] for c in canonical)
    coverage = {"fulltext_line": {"automatic": ratio(auto_full, expected_papers), "after_source_followup": ratio(full, expected_papers),
                                  "remaining_without_fulltext": expected_papers - full},
                "semantic_line": {"auto_location_of_acquired": ratio(len(auto_located), auto_full),
                                  "final_location_of_acquired": ratio(loc, full),
                                  "auto_papers_with_at_least_one_attributed_context": ratio(len(auto_attr), len(auto_located)),
                                  "final_papers_with_at_least_one_attributed_context": ratio(attribution, loc),
                                  "all_paper_outcomes": dict(Counter(p["attribution"] for p in papers)),
                                  "contexts_before_use_merge": dict(by_context), "canonical_contexts_after_use_merge": dict(canonical_attr),
                                  "canonical_primary_nature": dict(groups)},
                "review": {"records_manually_checked": len(all_reviews), "positive_model_results": len(queue["positive_full_review"]),
                           "other_attributed_audit": ratio(len(queue["other_attributed_audit"]), queue["other_attributed_denominator"]),
                           "pending_entries_checked": len(queue["pending_full_review"]),
                           "positive_publishable": sum(c["positive_for_report"] and not c["same_use_as"] for c in contexts)},
                "years": dict(sorted(Counter(p["publication_date"][:4] for p in papers).items()))}
    if automated is not None:
        coverage["review"].update(automated_attempted=sum(r["review_status"] in ("AUTO_VERIFIED", "PENDING") for r in evidence),
                                  automated_verified=sum(r["review_status"] == "AUTO_VERIFIED" for r in evidence),
                                  pending_records=sum(row["review_status"] == "PENDING" for row in evidence),
                                  other_attributed_audit=ratio(len(set(queue["other_attributed_audit"]) & (
                                      all_reviews | {row["id"] for row in evidence if row["review_status"] == "AUTO_VERIFIED"})),
                                      queue["other_attributed_denominator"]),
                                  positive_language_screened=len(queue["positive_language_screen"]),
                                  pending_entries_checked=len(set(queue["pending_full_review"]) & (all_reviews | set(automated))))
    write_jsonl(output / "evidence-table.jsonl", evidence)
    write_jsonl(output / "paper-coverage-table.jsonl", papers)
    write_jsonl(output / "review-log.jsonl", review_log)
    write_json(output / "coverage.json", coverage)

    actions = Counter()
    examples = []
    for row in decisions:
        for phase in row["automatic"]["trace"]:
            if phase["event"] == "machine_recheck":
                trace = phase["decision"]
                actions.update(step["action"] for step in trace["steps"])
                result = next(c for c in evidence if c["id"] == row["id"])
                examples.append({"id": row["id"], "trigger": phase["action"], "decision": trace,
                                 "automatic_outcome": row["automatic"]["attribution"], "final_outcome": result["attribution"]})
    write_json(output / "decision-summary.json", {"triggered_model_followups": len(examples), "action_counts": dict(actions), "cases": examples})
    print(coverage)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=Path("runs"))
    cli.add_argument("--output", type=Path, default=Path("runs/W-09"))
    args = cli.parse_args()
    review_and_publish(args.runs, args.output)


if __name__ == "__main__":
    main()
