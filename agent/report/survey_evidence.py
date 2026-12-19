"""Organize a survey around reviewed evidence and distinct citing publications."""

from collections import defaultdict
from functools import cache
from urllib.parse import urlsplit

from ..auto_prominence import POLICY as HONOR_POLICY
from ..batch_sources import identity_keys
from ..llm.evaluate import read_json, read_jsonl
from ..llm.review_queue import POSITIVE
from ..llm.survey_citation import CLASSIFIED, LEGACY_REVIEWED, is_confirmed_positive
from ..prominence import AUTO_REVIEW_FILE, REVIEW_FILE
from .appendix import citation_rows


NATURE = {"ADOPT": "方法采用", "EXTEND": "方法扩展", "PRAISE": "明确肯定", "RESOURCE_REUSE": "资源复用",
          "INSPIRATION": "设计启发（未确认实施）", "IMPLEMENTED_INSPIRATION": "受启发并实施",
          "BASELINE": "基线比较", "BACKGROUND": "背景提及", "NEGATIVE": "局限或负面评价"}
STATES = {"FULLTEXT": "已取得正文", "NO_FULLTEXT": "缺可核查全文", "ABSTRACT_ONLY": "仅书目或摘要",
          "LOCATE_FAILED": "有全文，正文位置未核实", "REPRESENTATIVE": "代表作筛选记录",
          "ABSTRACT": "原作摘要片段", "SOURCE_TEXT": "代表作原文已核"}
ATTRIBUTION = {"ATTRIBUTED": "已确认指向代表作", "AMBIGUOUS": "归属有歧义", "UNRESOLVED": "归属未核实"}
CLASSIFIED_STATUSES = LEGACY_REVIEWED | {CLASSIFIED}


def optional_rows(path):
    return read_jsonl(path) if path.is_file() else []


def web_link(url):
    if isinstance(url, str) and urlsplit(url).scheme in ("https", "http") and urlsplit(url).hostname:
        return url
    return None


def display_location(location, page=None):
    if isinstance(location, str):
        return location
    if not location:
        return ""
    paragraph = location.get("paragraph_number") or location.get("paragraph")
    page = location.get("pdf_page") or page
    parts = [f"PDF 第 {page} 页"] if page else []
    if section := location.get("section"):
        parts.append(section)
    if paragraph:
        parts.append(f"抽取文本第 {paragraph} 段")
    elif number := location.get("paragraph_in_section"):
        parts.append(f"本节第 {number} 段")
    start, end = location.get("char_start", location.get("start")), location.get("char_end", location.get("end"))
    if start is not None and end is not None:
        parts.append(f"字符 [{start}, {end})")
    return " · ".join(parts)


def complete_positive(row):
    return (row["verification_status"] == "FULLTEXT" and row["attribution"] == "ATTRIBUTED"
            and bool(POSITIVE.intersection(row["nature"])) and not row.get("same_use_as")
            and all(row.get(field) for field in ("quote", "in_text_marker", "reference", "display_location")))


def citing_evidence(work, names, papers, prominence, *, include_prominence=True, records=None):
    from ..positive_discovery import discovery_records

    records = discovery_records(work) if records is None else discovery_records(work, records)
    metadata = {r["work_id"]: r for r in records}
    cases = optional_rows(prominence / "prominence-evidence.jsonl") if include_prominence else []
    reviews = ({r["candidate_id"]: r for name in (REVIEW_FILE, AUTO_REVIEW_FILE)
                for r in optional_rows(prominence / name)} if cases else {})
    by_id = {}

    @cache
    def paragraphs(paper_id):
        path = work / "parsed" / f"{paper_id}.json"
        return {p["paragraph_number"]: p.get("pdf_page") for p in read_json(path)["paragraphs"]} if path.is_file() else {}

    for record, row in zip(records, citation_rows(records, metadata, names), strict=True):
        pid = record["work_id"]
        loc = row["location"]
        paragraph = loc.get("paragraph_number") if isinstance(loc, dict) else None
        pdf_page = loc.get("pdf_page") if isinstance(loc, dict) else None
        row.update(anchor_key=record["anchor_key"], paper_id=pid, publication_date=metadata[pid].get("publication_date"),
                   display_location=display_location(loc, pdf_page), source_url=web_link(row["source_url"]))
        if method := record.get("method_binding"):
            row["details"]["method_binding"] = method
        if citation := (record.get("evidence") or {}).get("citation_sentence"):
            citation_page = paragraphs(pid).get(citation["position"]["paragraph_number"])
            row["details"]["citation_sentence"] = {
                **citation, "display_location": display_location(citation["position"], citation_page)}
        if lead := (record.get("evidence") or {}).get("comparison_lead"):
            row["details"]["comparison_lead"] = {**lead, "display_location": display_location(lead["position"])}
        if objects := record.get("joint_objects"):
            row.update(joint_mention=True, joint_objects=objects, personal_evaluation=False,
                       evaluation_attribution=record["evaluation_attribution"])
        if binding := record.get("evaluation_binding"):
            row["details"]["evaluation_binding"] = binding
            row.update(evaluation_attribution=record["evaluation_attribution"], personal_evaluation=False)
        proof = record.get("evidence") or {}
        if proof.get("source_format") in ("XML", "HTML") and proof.get("source_file"):
            row["local_source"] = "../W-09/" + proof["source_file"]
            row["details"]["source_format"] = proof["source_format"]
        if pdf := proof.get("source_pdf"):
            if (work / pdf).is_file():
                row["local_pdf"] = f"../W-09/{pdf}" + (f"#page={pdf_page}" if pdf_page else "")
        if "classification_policy" in record:
            row["details"]["classification_policy"] = record["classification_policy"]
            row["details"]["uses"] = [{**use, "display_location": display_location(
                use, use.get("pdf_page"))}
                for use in record["uses"]]
        row["supports_positive"] = bool(is_confirmed_positive(record) and complete_positive(row))
        row["eligible_for_selection"] = True
        if row["id"] in by_id:
            raise ValueError(f"Duplicate citation evidence ID: {row['id']}")
        by_id[row["id"]] = row

    for case in cases:
        anchor, pid, eid = case["anchor"], case["paper_id"], case["id"]
        if anchor not in names:
            raise ValueError(f"Prominence evidence outside survey: {eid}")
        proof = case["proof"]
        row = by_id.get(eid)
        same_passage = (row and row["paper_id"] == pid and row["anchor_key"] == anchor
                        and (row.get("quote") or "").strip() == (proof.get("quote") or "").strip()
                        and row.get("in_text_marker") == proof.get("marker"))
        if not same_passage or not row["supports_positive"] or not row["eligible_for_selection"] or not case["positive_published"]:
            continue
        people = []
        for author in case["authors"]:
            if author["identity_status"] != "CONFIRMED" or not author["honors"]:
                continue
            if not (review := reviews.get(author["review_id"])):
                continue
            honors = review.get("honors", [])
            if review.get("cohort") == "AUTO":
                if review.get("evidence_policy") != HONOR_POLICY:
                    continue
                honors = [h for h in honors if h.get("subject_binding", {}).get("quote") == h["source"]["quote"]
                          and h["label"] in h["subject_binding"].get("labels", [])]
                if not honors:
                    continue
            identity = review.get("identity", {})
            proofs = [p for p in identity.get("evidence", []) if (p["anchor"], p["paper_id"]) == (anchor, pid)]
            people.append({**author, "level": review.get("level"), "identity_reason": next((p["reason"] for p in proofs if p.get("reason")),
                                                            identity.get("reason")),
                           "identity_sources": [p["source"] for p in proofs],
                           "official_identity_sources": [p["official_identity"] for p in proofs if p.get("official_identity")],
                           "honor_sources": honors, "honors": [h["label"] for h in honors] or author["honors"]})
        row["prominence"] = people
        row.update(joint_mention=case["joint_mention"], joint_objects=case["joint_objects"],
                   evaluation_attribution=case["evaluation_attribution"], personal_evaluation=False)
    return list(by_id.values())


def group_publications(rows, acquisition, papers):
    """Merge aliases while keeping evidence for each representative separate."""
    groups = []
    for row in rows:
        pid = row["paper_id"]
        meta = acquisition.get(pid, {}).get("work") or {}
        doi = meta.get("doi") or papers.get(pid, {}).get("doi")
        url = row.get("source_url") or ""
        keys = identity_keys({"id": pid, "display_name": row["citing_work"], "doi": doi,
                              "locations": [{"landing_page_url": url}]})
        if url.startswith("https://doi.org/"):
            keys.add(url.removeprefix("https://doi.org/").casefold())
        keys.update(meta.get("identity_keys", []))
        keys.update(wid.rsplit("/", 1)[-1] for wid in meta.get("version_work_ids", []))
        entries = [row]
        for group in [g for g in groups if keys & g[0]]:
            groups.remove(group)
            keys.update(group[0])
            entries.extend(group[1])
        groups.append((keys, entries))

    for _, records in groups:
        identifier = min(row["paper_id"] for row in records)
        for row in records:
            row["independent_work_id"] = identifier


def per_work(rows, papers):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["independent_work_id"]].append(row)
    articles = []
    for records in grouped.values():
        reviewed = {}
        for row in records:
            if row["supports_positive"]:
                passage = (" ".join(row["quote"].split()).casefold(), tuple(sorted(row["nature"])))
                if passage not in reviewed or any(author["positive_supported"] for author in row.get("prominence", [])):
                    reviewed[passage] = row
        observed = records
        articles.append({"title": observed[0]["citing_work"], "status": "POSITIVE" if reviewed else "UNCONFIRMED",
                         "positives": list(reviewed.values()), "records": observed, "all_records": records})
    return articles


def representative_evidence(work, selection):
    notes = {row["anchor_key"]: row for row in optional_rows(work / "representative-notes.jsonl")}
    rows = []
    for item in selection["representatives"]:
        key, title = item["key"], item["anchor"]["title"]
        rows.append({"id": f"R-{key}", "line": "REPRESENTATIVE", "record_type": "SELECTION",
                     "cited_work": title, "anchor_key": key, "verification_status": "REPRESENTATIVE",
                     "source_url": web_link(item["openalex_id"]), "source_record": "../W-09/selection.json", "source_id": key,
                     "details": {"role": item["role"], "indexed_citations": item.get("indexed_citations"),
                                 "publication_date": item["publication_date"]}})
        note = notes.get(key)
        if note:
            rows.append({"id": f"R-{key}-C", "line": "REPRESENTATIVE", "record_type": "CONTRIBUTION",
                         "cited_work": title, "anchor_key": key, "verification_status": "SOURCE_TEXT",
                         "quote": note["quote"], "display_location": note["location"], "statement": note["statement"],
                         "source_url": web_link(note["source_url"]), "source_record": "../W-09/representative-notes.jsonl",
                         "source_id": key, "details": {"version_read": note.get("version_read"),
                                                       "explanation_pending": note.get("explanation_pending"),
                                                       "source_snapshot": note.get("source_snapshot")}})
            if note.get("origin") == "AUTO" and (snapshot := note.get("source_snapshot", {}).get("path")):
                if (work / snapshot).is_file():
                    rows[-1]["local_pdf"] = f"../W-09/{snapshot}#page=1"
            if role := note.get("authorship"):
                rows.append({"id": f"R-{key}-A", "line": "REPRESENTATIVE", "record_type": "AUTHORSHIP",
                             "cited_work": title, "anchor_key": key, "verification_status": "SOURCE_TEXT",
                             "quote": role["quote"], "display_location": role["location"], "statement": role["statement"],
                             "source_url": web_link(note["source_url"]), "source_record": "../W-09/representative-notes.jsonl",
                             "source_id": key, "details": {"version_read": note.get("version_read"),
                                                           "source_snapshot": note.get("source_snapshot")}})
        elif item.get("abstract_excerpt"):
            rows.append({"id": f"R-{key}-C", "line": "REPRESENTATIVE", "record_type": "CONTRIBUTION",
                         "cited_work": title, "anchor_key": key, "verification_status": "ABSTRACT",
                         "quote": item["abstract_excerpt"], "display_location": "OpenAlex 索引中的原作摘要",
                         "source_url": web_link(item["openalex_id"]), "source_record": "../W-09/selection.json", "source_id": key})
    return rows


def summarize_representatives(selection, rows, representative_rows, papers):
    by_anchor = defaultdict(list)
    for row in rows:
        by_anchor[row["anchor_key"]].append(row)
    proof = {row["id"]: row for row in representative_rows}
    summaries = []
    for work in selection["representatives"]:
        key = work["key"]
        articles = per_work(by_anchor[key], papers)
        summaries.append({**work, "title": work["anchor"]["title"], "selection_id": f"R-{key}",
                          "contribution": proof.get(f"R-{key}-C"), "authorship": proof.get(f"R-{key}-A"),
                          "articles": articles,
                          "positive_papers": sum(bool(a["positives"]) for a in articles)})
    return summaries
