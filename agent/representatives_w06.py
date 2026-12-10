"""Merge W-06 index snapshots at work level and apply a reviewed role ranking."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import fitz

from .smoke_w03 import write_json


def load(path):
    return json.loads(path.read_bytes())


def norm_title(title):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", title).casefold()))


def doi_value(value):
    return (value or "").casefold().removeprefix("https://doi.org/")


def work_keys(title, doi=None, arxiv=None):
    keys = set()
    doi = doi_value(doi)
    if doi:
        keys.add(f"doi:{doi}")
    arxiv = arxiv or (doi.removeprefix("10.48550/arxiv.") if doi.startswith("10.48550/arxiv.") else None)
    if arxiv:
        keys.add(f"arxiv:{re.sub(r'v\d+$', '', arxiv.casefold())}")
    title = norm_title(title)
    if len(title.split()) >= 5:
        keys.add(f"title:{title}")
    return keys


def source_rows(raw, authors):
    items = {}
    counts = {}
    for aid in authors:
        files = sorted(raw.glob(f"s2-papers-{aid}-*.json"), key=lambda p: int(p.stem.rsplit("-", 1)[1]))
        if not files:
            raise ValueError(f"Missing source pages for {aid}")
        count = 0
        ids = set()
        expected_offset = 0
        for file in files:
            page = load(file)
            if int(file.stem.rsplit("-", 1)[1]) != expected_offset:
                raise ValueError(f"Pagination gap in {file}")
            expected_offset = page.get("next")
            for paper in page["data"]:
                ids.add(paper["paperId"])
                fid = "s2:" + paper["paperId"]
                item = items.setdefault(fid, {"index": "Semantic Scholar", "id": paper["paperId"],
                    "title": paper["title"], "year": paper.get("year"), "citation_count": paper.get("citationCount"),
                    "doi": paper["externalIds"].get("DOI"), "arxiv": paper["externalIds"].get("ArXiv"),
                    "s2_profile_ids": [], "snapshots": []})
                if aid not in item["s2_profile_ids"]:
                    item["s2_profile_ids"].append(aid)
                item["snapshots"].append(str(file.relative_to(raw.parent).as_posix()))
                count += 1
        if expected_offset is not None:
            raise ValueError(f"Unfinished pagination for {aid}")
        counts[aid] = {"returned_rows": count, "unique_s2_works": len(ids),
                       "profile_paper_count": load(raw / f"s2-author-{aid}.json")["paperCount"]}

    openalex = {}
    period_files = sorted(raw.glob("openalex-period-*.json"))
    if {int(f.stem.split("-")[2]) for f in period_files} != set(range(2020, 2027)):
        raise ValueError("Missing year in OpenAlex snapshot")
    total = 0
    for file in period_files:
        page = load(file)
        if page["meta"]["count"] != len(page["results"]):
            raise ValueError(f"Incomplete period snapshot: {file}")
        total += page["meta"]["count"]
        for row in page["results"]:
            wid = row["id"].rsplit("/", 1)[-1]
            openalex[wid] = row
            items[f"oa:{wid}"] = {
                "index": "OpenAlex", "id": wid, "title": row["display_name"], "year": row["publication_year"],
                "citation_count": row["cited_by_count"], "doi": row.get("doi"), "arxiv": None,
                "snapshots": [str(file.relative_to(raw.parent).as_posix())],
            }
    if total != len(openalex):
        raise ValueError("The OpenAlex snapshot is incomplete")
    return items, counts, openalex


def merge_works(items, shortlist, reviewed_exclusions):
    parents = {key: key for key in items}

    def root(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    index = {}
    for key, row in items.items():
        for alias in sorted(work_keys(row["title"], row["doi"], row["arxiv"])):
            if alias in index:
                parents[root(key)] = root(index[alias])
            else:
                index[alias] = key
    # Reviewed DOI/arXiv links cover cases where versions have different titles.
    for row in shortlist:
        doi_alias = "doi:" + doi_value(row.get("doi"))
        matches = [index[alias] for alias in [doi_alias, "arxiv:" + row.get("arxiv", "")] if alias in index]
        if row.get("id") and "oa:" + row["id"] in items:
            matches.append("oa:" + row["id"])
        for key in matches[1:]:
            parents[root(key)] = root(matches[0])

    groups = {}
    for key, row in items.items():
        groups.setdefault(root(key), []).append(row)
    shortlisted = {r["id"] for r in shortlist if r.get("id")}
    reviewed_dois = {doi_value(r["doi"]): r for r in reviewed_exclusions if r.get("doi")}
    pool = []
    for members in groups.values():
        oa = [m for m in members if m["index"] == "OpenAlex"]
        relevant = sorted({aid for m in members for aid in m.get("s2_profile_ids", [])})
        preferred = next((m for m in oa if m["id"] in shortlisted), None) or (oa or members)[0]
        excluded = next((reviewed_dois[doi_value(m["doi"])] for m in members
                         if doi_value(m["doi"]) in reviewed_dois), None)
        if excluded and "同名混挂" in excluded["reason"]:
            status = "HOMONYM_EXCLUDED"
        elif any(m["id"] in shortlisted for m in oa) or (excluded and excluded.get("identity_verified")):
            status = "PAPER_VERIFIED"
        elif oa:
            status = "OPENALEX_PROFILE_MATCH_REVIEW_PENDING"
        else:
            status = "S2_PROFILE_ONLY_UNVERIFIED"
        pool.append({"title": preferred["title"], "year": preferred["year"], "status": status,
                     "s2_profile_ids": relevant, "members": members, "exclusion_reason": excluded["reason"] if excluded else None})
    return sorted(pool, key=lambda p: (p["status"], norm_title(p["title"])))


def reviewed_shortlist(review, openalex, root):
    by_doi = {doi_value(row.get("doi")): row for row in openalex.values()}
    rows = []
    for item in review["shortlist"]:
        work = openalex[item["id"]] if item.get("id") else by_doi[doi_value(item["doi"])]
        pdf = root / "pdfs" / f'{item["key"]}.pdf'
        with fitz.open(pdf) as doc:
            first = " ".join(doc[0].get_text().split())
        if item["role_quote"] not in first or item["affiliation_quote"] not in first:
            raise ValueError(f'Original role evidence does not match {item["key"]}')
        if item["key"] == "vqtts" and "Corresponding author." not in first:
            raise ValueError("Missing VQTTS footnote for the author marker")
        if work["authorships"][item["author_index"] - 1]["author"]["id"] != review["target"]["openalex_id"]:
            raise ValueError(f'Author positions disagree for {item["key"]}')
        rows.append({**item, "title": work["display_name"], "openalex_id": work["id"],
                     "index_doi": work.get("doi"), "citation_count": work["cited_by_count"],
                     "fulltext_status": "PUBLIC_PDF_VERIFIED", "local_pdf": pdf.relative_to(root).as_posix(),
                     "pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(), "role_evidence_page": 1})
    return sorted(rows, key=lambda r: (-r["role_rank"], -r["citation_count"],
                                        not r["kind"].startswith("方法沿用型"),
                                        r["fulltext_status"] != "PUBLIC_PDF_VERIFIED", r["title"]))


def build(root):
    raw = root / "source-responses"
    review = load(root / "selection-review.json")
    items, counts, openalex = source_rows(raw, review["profile_anchors"])
    ranked = reviewed_shortlist(review, openalex, root)
    selected = ranked[:5]
    if len(selected) != 5 or not any(r["kind"].startswith("方法沿用型") for r in selected):
        raise ValueError("The W-06 shortlist does not meet the selection rule")
    pool = merge_works(items, [{**r, "id": r["openalex_id"].rsplit("/", 1)[-1]} for r in ranked],
                       review["other_exclusions"])
    with fitz.open(root / "pdfs/proton.pdf") as doc:
        method_page = " ".join(doc[2].get_text().split())
        bib_page = " ".join(doc[8].get_text().split())
    method_quote = "we adopt two representative graph-based models RAT-SQL [51] and LGESQL [5] as our base models"
    if method_quote not in method_page or "Ruisheng Cao, Lu Chen, Zhi Chen" not in bib_page:
        raise ValueError("The downstream method evidence does not match PROTON")
    write_json(root / "representatives.json", {
        "as_of": "2026-12-08", "target": review["target"], "ranking": review["ranking"],
        "selected": [{"rank": i, **r} for i, r in enumerate(selected, 1)],
        "excluded_or_reserve": ranked[5:] + review["other_exclusions"],
        "method_use_evidence": {"representative": "LGESQL", "citing_work": "PROTON (KDD 2022)",
            "publisher_url": "https://doi.org/10.1145/3534678.3539305", "pdf_url": "https://arxiv.org/pdf/2206.14017",
            "local_pdf": "pdfs/proton.pdf", "body_page": 3, "reference_page": 9,
            "quote": method_quote, "marker": "[5]", "scope": "独立下游论文将 LGESQL 作为方法底座，注入探测得到的关系。一例供选样核验。"},
    })
    original_ids = {"2325145997", "1736727"}
    gap = []
    for key in ("lgesql", "tpami", "scieval", "vqtts"):
        row = next(r for r in ranked if r["key"] == key)
        gap.append({"key": key, "belongs_to_target": True, "role_quote": row["role_quote"],
                    "w01_comparison_status": "W01 仅比较三篇手选候选，此篇未纳入，历史产物未见该篇独立检索记录。",
                    "covered_by_original_two_ids": bool(original_ids.intersection(row["s2_ids"])),
                    "verified_s2_profile_ids": row["s2_ids"], "openalex_id": row["openalex_id"],
                    "doi_note": "S2 按 AAAI 正式 DOI 返回 404；题名匹配到 2023 arXiv 记录，正式版仍按 2024 AAAI 发文统计。"
                                if key == "scieval" else None})
    write_json(root / "author-resolution.json", {
        "target": review["target"], "original_s2_ids": sorted(original_ids),
        "verified_paper_level_s2_ids": list(review["profile_anchors"]),
        "additional_verified_ids": [a for a in review["profile_anchors"] if a not in original_ids],
        "profile_anchors": review["profile_anchors"], "source_counts": counts,
        "scope": "候选并集按作品去重。已核作品按高校主页和原文作者证据确认归属，OpenAlex 对照用于补录与交叉匹配。S2 档案含同名混挂，未核档案成员保持候选状态。其他切分 ID 未穷尽。",
        "index_notes": [
            "S2 作者档案 47841301 含大量同名记录。实际分页行数与档案 paperCount 分别保留。",
            "OpenAlex 首轮被引量排序分页出现并列边界重复，改按年分区独立获取并核对分区计数。",
            "Reviewer 的 S2 题名请求超时，身份以正式 PDF 和 OpenAlex 记录交叉核实。",
            "DBLP 机器请求落在验证页，身份链接采用可浏览的 DBLP Kai Yu 0004 页面。"
        ],
        "s2_distinct_paper_ids": sum(r["index"] == "Semantic Scholar" for r in items.values()),
        "openalex_work_count_2020_2026": len(openalex), "index_reconciled_work_groups": len(pool),
        "pool_status_counts": dict(Counter(row["status"] for row in pool)), "known_gap_review": gap,
    })
    (root / "candidate-pool.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in pool), encoding="utf-8",
    )
    print(f"Reconciled {len(pool)} bibliographic groups; selected {len(selected)} verified papers.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/W-06"))
    build(parser.parse_args().run_dir)


if __name__ == "__main__":
    main()
