"""Configurable citation indexes and public full-text routes."""

import os
import re
from datetime import date
from urllib.parse import quote, urlencode

from .batch_sources import FULLTEXT_ROUTES
from .batch_w10 import S2
from .call_budget import BudgetExceeded
from .fetch import FetchError
from .representatives_w06 import doi_value, norm_title


def source_settings(settings=None):
    defaults = {"citation_indexes": ["openalex"], "fulltext_routes": list(FULLTEXT_ROUTES),
                "reuse_existing_pdfs": True, "openalex_grobid_fallback": False}
    if settings is None:
        return defaults
    if not isinstance(settings, dict) or settings.keys() - defaults.keys():
        raise ValueError(f"sources 仅支持 {', '.join(defaults)}。")
    result = {**defaults, **settings}
    for key, allowed in (("citation_indexes", {"openalex", "semantic_scholar"}), ("fulltext_routes", set(FULLTEXT_ROUTES))):
        items = result[key]
        if (not isinstance(items, list) or any(not isinstance(item, str) or item not in allowed for item in items)
                or len(set(items)) != len(items)):
            raise ValueError(f"sources.{key} 须为不重复的来源列表，可选 {', '.join(sorted(allowed))}。")
    if not result["citation_indexes"] or any(type(result[key]) is not bool for key in
                                             ("reuse_existing_pdfs", "openalex_grobid_fallback")):
        raise ValueError("sources 至少要有一个引用索引，复用及补查选项须为 true 或 false。")
    return result


def s2_headers():
    from dotenv import dotenv_values

    from .deepseek_config import ENV_FILE

    key = os.environ.get("S2_API_KEY") or os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
    if not key:
        file_values = dotenv_values(ENV_FILE, interpolate=False)
        key = file_values.get("S2_API_KEY") or file_values.get("SEMANTIC_SCHOLAR_API_KEY")
    return {"x-api-key": key} if key else None


def s2_identifiers(anchor):
    return [*(f"DOI:{doi}" for doi in anchor["dois"]), *(f"ARXIV:{arxiv}" for arxiv in anchor["arxiv"])]


def s2_citing_pool(client, directory, key, anchor, *, partial=False, include_abstract=False):
    from .survey import snapshot

    headers = s2_headers()
    edges, seen, attempts = {}, set(), []
    expected = {norm_title(name) for name in (anchor["title"], *anchor["alternative_titles"])}
    for i, identifier in enumerate(s2_identifiers(anchor), 1):
        record = {"identifier": identifier, "pages": []}
        attempts.append(record)
        try:
            meta = snapshot(client, directory / f"{key}-{i}-metadata.json",
                            S2 + quote(identifier, safe=":./") + "?fields=title,externalIds", headers=headers)
            pid = meta["paperId"]
            ids = meta.get("externalIds") or {}
            matches = {f"DOI:{doi_value(ids.get('DOI'))}".casefold(), f"ARXIV:{ids.get('ArXiv')}".casefold()}
            if identifier.casefold() not in matches and norm_title(meta["title"]) not in expected:
                record["status"] = "WORK_MISMATCH"
                continue
            if pid in seen:
                record["status"] = "SAME_WORK"
                continue
            offset = 0
            while offset is not None:
                fields = "contexts,citingPaper.title,citingPaper.year,citingPaper.publicationDate,citingPaper.externalIds,citingPaper.openAccessPdf,citingPaper.authors"
                if include_abstract:
                    fields += ",citingPaper.abstract"
                query = urlencode({"offset": offset, "limit": 100, "fields": fields})
                page_name = f"{key}-{i}-citations-{offset}.json"
                page = snapshot(client, directory / page_name, f"{S2}{pid}/citations?{query}", headers=headers)
                record["pages"].append(page_name)
                for item in page["data"]:
                    paper = item.get("citingPaper") or {}
                    if not re.fullmatch(r"[0-9a-f]{40}", paper.get("paperId") or "", re.I) or not paper.get("title"):
                        continue
                    edge = edges.setdefault(paper["paperId"], {"anchor": key, "citing": paper, "contexts": []})
                    for context in item.get("contexts") or []:
                        if isinstance(context, str) and context not in edge["contexts"]:
                            edge["contexts"].append(context)
                following = page.get("next")
                if following is not None and (type(following) is not int or following <= offset):
                    raise ValueError("Semantic Scholar 返回无效的引用分页。")
                offset = following
            seen.add(pid)
            record["status"] = "COMPLETE"
        except FetchError as exc:
            record.update(status="FAILED", reason=exc.reason, http=exc.status)
            if exc.status == 429:
                break
        except BudgetExceeded as exc:
            if not partial:
                raise
            record.update(status="FAILED", reason=str(exc))
            break
    if seen:
        status = "PARTIAL" if any(a["status"] in ("FAILED", "WORK_MISMATCH") for a in attempts) else "COMPLETE"
    else:
        status = "PARTIAL" if any(a["pages"] for a in attempts) else "FAILED"
    return list(edges.values()), {"status": status, "attempts": attempts, "retrieved": len(edges)}


def normalize_s2(edges, oa_rows, earliest, latest, cutoff):
    dates = {doi_value(row.get("doi")): row["publication_date"] for row in oa_rows
             if row.get("doi") and row.get("publication_date")}
    normalized, scoped_edges = [], []
    missing_date = 0
    for edge in edges:
        paper = edge["citing"]
        ids = paper.get("externalIds") or {}
        doi = doi_value(ids.get("DOI"))
        if not doi and ids.get("ArXiv"):
            doi = f"10.48550/arxiv.{ids['ArXiv']}"
        published = paper.get("publicationDate") or dates.get(doi)
        try:
            published = date.fromisoformat(published).isoformat() if isinstance(published, str) else None
        except ValueError:
            published = None
        if not published:
            missing_date += 1
            continue
        if not earliest <= published <= latest or published <= cutoff:
            continue
        title = paper["title"]
        pdf = (paper.get("openAccessPdf") or {}).get("url")
        locations = [{"pdf_url": pdf, "is_oa": True}] if pdf else []
        if arxiv := ids.get("ArXiv"):
            locations.append({"pdf_url": f"https://arxiv.org/pdf/{arxiv}", "is_oa": True})
        if acl := ids.get("ACL"):
            locations.append({"pdf_url": f"https://aclanthology.org/{acl}.pdf", "is_oa": True})
        normalized.append({"id": f"https://www.semanticscholar.org/paper/{paper['paperId']}", "display_name": title,
                           "publication_date": published, "type": "preprint" if doi.startswith("10.48550/arxiv.") else "article",
                           "doi": f"https://doi.org/{doi}" if doi else None, "locations": locations, "authorships": [],
                           "index_sources": ["semantic_scholar"]})
        if isinstance(paper.get("abstract"), str) and paper["abstract"].strip():
            normalized[-1]["abstract"] = paper["abstract"]
        scoped_edges.append(edge)
    return normalized, scoped_edges, missing_date
