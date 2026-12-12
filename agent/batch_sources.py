"""Rank citation candidates and retrieve a verified public PDF for each work."""

import hashlib
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlencode, urljoin, urlsplit

import fitz

from .fetch import FetchClient, FetchError
from .fetch.paper import PaperFetch
from .representatives_w06 import doi_value, norm_title
from .smoke_w03 import write_json


FIELDS = "id,doi,display_name,publication_date,publication_year,type,locations,best_oa_location,primary_location,open_access,authorships,cited_by_count,has_content"
PAPER_TYPES = {"article", "preprint", "book-chapter", "review", "dissertation", "proceedings-article",
               "conference-paper", "data-paper"}
ANCHOR_DATES = {"lgesql": "2021-08-01", "reviewer": "2024-05-20", "scieval": "2024-03-24",
                "chemdfm": "2025-04-16", "schema-dst": "2020-04-03"}
ARXIV = re.compile(r"(?:arxiv\.org/(?:abs|pdf)/|10\.48550/arxiv\.)(\d{4}\.\d{4,5})(v\d+)?", re.I)
FULLTEXT_ROUTES = ("ACL", "AAAI", "ISCA", "OTHER_PDF", "arXiv", "OA_LANDING")


def read_json(path):
    return json.loads(path.read_bytes())


def locations(work):
    return [l for l in [work.get("best_oa_location"), work.get("primary_location"), *work.get("locations", [])] if l]


def formats(work):
    doi = doi_value(work.get("doi"))
    urls = [url for p in locations(work) for key in ("pdf_url", "landing_page_url") if (url := p.get(key))]
    result = []
    if doi.startswith("10.18653/") or any("aclanthology.org/" in u for u in urls):
        result.append("ACL")
    if doi.startswith("10.1609/aaai.") or any("ojs.aaai.org/" in u for u in urls):
        result.append("AAAI")
    if ARXIV.search(doi) or any(ARXIV.search(u) for u in urls):
        result.append("arXiv")
    return result


def identity_keys(work):
    doi = doi_value(work.get("doi"))
    keys = {work["id"]}
    if doi:
        keys.add(doi)
    match = ARXIV.search(doi)
    if match:
        keys.add("arxiv:" + match[1])
    title = norm_title(work["display_name"])
    if len(title.split()) >= 5:
        keys.add("title:" + title)
    for loc in locations(work):
        for key in ("landing_page_url", "pdf_url"):
            match = ARXIV.search(loc.get(key) or "")
            if match:
                keys.add("arxiv:" + match[1])
    return keys


def ranked_candidates(results, cutoff, prominence):
    items = [w for w in results if w.get("display_name") and w.get("publication_date", "") > cutoff
             and w.get("type") in PAPER_TYPES and not re.match(r"^(?:proceedings of|front matter)\b", w["display_name"], re.I)]
    groups = []
    for work in items:
        keys = identity_keys(work)
        matches = [g for g in groups if g["keys"] & keys]
        members = [work]
        for group in matches:
            groups.remove(group)
            keys.update(group["keys"])
            members.extend(group["members"])
        groups.append({"keys": keys, "members": members})
    ranked = []
    for group in groups:
        members = group["members"]
        formal = [w for w in members if w["type"] != "preprint" and not ARXIV.search(doi_value(w.get("doi")))]
        w = dict(min(formal, key=lambda e: (e.get("index_sources") == ["semantic_scholar"], e["publication_date"], e["id"])) if formal else
                 min(members, key=lambda e: (e["publication_date"], e["id"])))
        sources = {source for member in members for source in member.get("index_sources", [])}
        if sources:
            w["index_sources"] = sorted(sources)
        w["locations"] = [loc for member in members for loc in locations(member)]
        w["version_work_ids"] = sorted({m["id"] for m in members})
        w["identity_keys"] = sorted(group["keys"])
        pairs = {(norm_title(a["author"]["display_name"]), norm_title(i["display_name"]))
                 for a in w.get("authorships", []) if (a.get("author") or {}).get("display_name")
                 for i in a.get("institutions", []) if i.get("display_name")}
        w["prominence_matches"] = sorted(pairs & prominence)
        w["formats"] = formats(w)
        w["oa_hint"] = bool(w["formats"] or any(l.get("is_oa") or l.get("pdf_url") for l in locations(w)))
        ranked.append(w)
    ranked.sort(key=lambda w: (not bool(w["prominence_matches"]), not w["oa_hint"],
                                -date.fromisoformat(w["publication_date"]).toordinal(), doi_value(w.get("doi")) or w["id"]))
    return ranked, {"date_and_type_eligible": len(items), "version_rows_merged": len(items) - len(ranked)}


class PDFLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "meta" and a.get("name", "").lower() == "citation_pdf_url" and a.get("content"):
            self.links.append(a["content"])
        if tag == "a" and "/article/download/" in a.get("href", ""):
            self.links.append(a["href"])


def routes(work, preferred=None):
    doi = doi_value(work.get("doi"))
    out = []
    if doi.startswith("10.18653/"):
        out.append(("ACL", "pdf", f'https://aclanthology.org/{doi.rsplit("/", 1)[-1]}.pdf'))
    if doi.startswith("10.1609/aaai.") and doi.rsplit(".", 1)[-1].isdigit():
        out.append(("AAAI", "landing", f'https://ojs.aaai.org/index.php/AAAI/article/view/{doi.rsplit(".", 1)[-1]}'))
    for location in locations(work):
        for key in ("pdf_url", "landing_page_url"):
            url = location.get(key) or ""
            host = urlsplit(url).hostname or ""
            if not host or not url.startswith(("http://", "https://")):
                continue
            if m := ARXIV.search(url):
                out.append(("arXiv", "pdf", f'https://arxiv.org/pdf/{m[1]}{m[2] or ""}'))
            elif host == "aclanthology.org":
                out.append(("ACL", "pdf", url.rstrip("/") + ("" if url.endswith(".pdf") else ".pdf")))
            elif host == "ojs.aaai.org":
                out.append(("AAAI", "pdf" if "/download/" in url or url.endswith(".pdf") else "landing", url))
            elif key == "pdf_url":
                out.append(("ISCA" if "isca-archive.org" in host else "OTHER_PDF", "pdf", url))
            elif location.get("is_oa"):
                out.append(("OA_LANDING", "landing", url))
    if m := ARXIV.search(doi):
        out.append(("arXiv", "pdf", f'https://arxiv.org/pdf/{m[1]}{m[2] or ""}'))
    order = {"ACL": 0, "AAAI": 0, "ISCA": 0, "OTHER_PDF": 1, "arXiv": 2, "OA_LANDING": 3}
    out.sort(key=lambda item: (item[0] != preferred, order[item[0]]))
    return list(dict.fromkeys(out))


def pdf_title_matches(doc, title):
    words = {t for t in norm_title(title).split() if len(t) >= 3}
    front = set(norm_title(doc[0].get_text()[:4300]).split())
    return bool(words) and len(words & front) / len(words) >= .67


def retrieve(client, candidate, output, *, version_family=None, source_order=None):
    if isinstance(client, PaperFetch):
        return _retrieve(client, candidate, output, version_family, source_order)
    fetch = PaperFetch(client, candidate["work"], source_order, family=version_family)
    cached = fetch.preferred()
    if cached:
        result = cached_pdf(fetch, candidate, output, cached)
        if result["status"] == "FULLTEXT":
            return fetch.finish(result, cached)
    return fetch.finish(_retrieve(fetch, candidate, output, version_family, source_order))


def cached_pdf(fetch, candidate, output, cached):
    return _retrieve(fetch, candidate, output, None, None, cached)


def _retrieve(client, candidate, output, version_family, source_order, cached=None):
    work, preferred = candidate["work"], candidate.get("format_slot")
    attempts = []
    queue = routes(work, preferred)
    if source_order is not None:
        priorities = {source: rank for rank, source in enumerate(source_order)}
        queue = sorted((route for route in queue if route[0] in priorities), key=lambda route: priorities[route[0]])
    if version_family is not None:
        queue = [route for route in queue if (route[0] == "arXiv") == (version_family == "preprint")]
    wid = work["id"].rsplit("/", 1)[-1]
    seen = set()
    if cached:
        queue = [(cached[0], "pdf", cached[1].url)]
    while queue and len(attempts) < 8 and not client.expired:
        source, mode, url = queue.pop(0)
        if url in seen:
            continue
        seen.add(url)
        attempt = {"source": source, "url": url}
        attempts.append(attempt)
        try:
            res = cached[1] if cached else client.get(url)
        except (FetchError, ValueError) as exc:
            status = getattr(exc, "status", None)
            attempt.update(outcome=f"HTTP_{status}" if status else getattr(exc, "reason", "INVALID_URL"), http_status=status)
            continue
        attempt.update(cache_hit=getattr(res, "from_cache", False), http_status=res.status, size=len(res.body), effective_url=res.url)
        if res.status == 202:
            attempt.update(outcome="HTTP_202_PENDING_EMPTY" if not res.body else "HTTP_202_PENDING")
            continue
        if res.status != 200 or not res.body:
            attempt.update(outcome="EMPTY_BODY" if not res.body else f"HTTP_{res.status}_UNSUPPORTED")
            continue
        if mode == "landing" and not res.body.lstrip().startswith(b"%PDF-"):
            parser = PDFLinks()
            parser.feed(res.body.decode("utf-8", errors="replace"))
            links = [urljoin(url, path) for path in parser.links]
            queue[:0] = [(source, "pdf", u) for u in dict.fromkeys(links) if urlsplit(u).scheme in {"http", "https"}]
            attempt.update(outcome="FOUND_PDF_LINK" if links else "HTML_WITHOUT_PDF_LINK")
            continue
        if not res.body.lstrip().startswith(b"%PDF-"):
            attempt.update(outcome="NON_PDF_BODY")
            continue
        try:
            with fitz.open(stream=res.body, filetype="pdf") as doc:
                usable = len(doc) > 1 and sum(len(page.get_text()) for page in doc) >= 500
                if not usable:
                    attempt.update(outcome="PDF_WITHOUT_TEXT")
                    continue
                if not pdf_title_matches(doc, work["display_name"]):
                    attempt.update(outcome="PDF_TITLE_MISMATCH")
                    continue
                pages = len(doc)
        except (RuntimeError, ValueError):
            attempt.update(outcome="PDF_PARSE_ERROR")
            continue
        path = output / "pdfs" / f"{wid}.pdf"
        path.write_bytes(res.body)
        attempt.update(outcome="FULLTEXT")
        suffix = ARXIV.search(res.url)
        version = ("arXiv:" + suffix[1] + (suffix[2] or "（URL 未标版本号，已冻存文件摘要）")) if suffix else (
            "已出版会议版" if source in {"ACL", "AAAI", "ISCA"} else "公开 PDF（版本未声明）")
        return {"status": "FULLTEXT", "source": source, "version_read": version, "format": "PDF", "pages": pages,
                "path": path.relative_to(output).as_posix(), "sha256": hashlib.sha256(res.body).hexdigest(), "attempts": attempts}
    return {"status": "NO_FULLTEXT", "reason": "PUBLIC_SOURCES_EXHAUSTED" if attempts else "NO_PUBLIC_ROUTE", "attempts": attempts}


def index_and_fetch(anchors, output, *, count, window, as_of, prominence):
    cache = output / "index"
    cache.mkdir(parents=True, exist_ok=True)
    (output / "pdfs").mkdir(exist_ok=True)
    client = FetchClient(output / "http-cache", output / "fetch-ledger.jsonl", timeout=15, max_attempts=2,
                         backoff=2, max_retry_wait=10, host_intervals={"arxiv.org": 1.3, "api.openalex.org": 1.4})
    pools, metadata = {}, {}
    for anchor in anchors:
        key = anchor["key"]
        cutoff = ANCHOR_DATES.get(key, f'{anchor["year"]}-12-31')
        date_filter = f"from_publication_date:{anchor['year']}-01-01,to_publication_date:{as_of}"
        query = urlencode({"filter": f'cites:{anchor["openalex_id"].rsplit("/", 1)[1]},{date_filter}', "per_page": window,
                           "page": 1, "sort": "publication_date:desc", "select": FIELDS})
        url = "https://api.openalex.org/works?" + query
        file = cache / f"{key}-openalex-1.json"
        if not file.exists():
            file.write_bytes(client.get(url).body)
        raw = read_json(file)
        pools[key], disposition = ranked_candidates(raw["results"], cutoff, prominence)
        metadata[key] = {**disposition, "cutoff": cutoff, "provider": "OpenAlex", "indexed_hits": raw["meta"]["count"],
                         "raw_rows": len(raw["results"]), "number_ranked": len(pools[key]), "query_url": url}
        print(key, "ranked", len(pools[key]), flush=True)

    selected = defaultdict(list)
    used_keys = set()

    def add(key, rank, work, slot=None):
        selected[key].append({"anchor_key": key, "rank_in_pool": rank, "format_slot": slot, "work": work})
        used_keys.update(work["identity_keys"])

    # Reserve the most highly ranked eligible source for each requested pilot layout.
    for slot in ("ACL", "AAAI", "arXiv"):
        choices = [(i, key, work) for key, pool in pools.items() for i, work in enumerate(pool, 1)
                   if len(selected[key]) < count and slot in work["formats"] and not used_keys.intersection(work["identity_keys"])]
        if choices:
            rank, key, work = min(choices, key=lambda item: (item[0], item[1]))
            add(key, rank, work, slot)
    for key, pool in pools.items():
        for rank, work in enumerate(pool, 1):
            if len(selected[key]) >= count:
                break
            if not used_keys.intersection(work["identity_keys"]):
                add(key, rank, work)
        selected[key].sort(key=lambda row: row["rank_in_pool"])
        if len(selected[key]) < count:
            raise ValueError(f"Only {len(selected[key])} eligible unique candidates for {key}")
    choices = [c for anchor in anchors for c in selected[anchor["key"]]]
    write_json(output / "selection.json", {"pools": metadata, "selected": choices,
        "policy": "§1.2 within each index window. Highest-ranked available ACL, AAAI, arXiv pilots reserved across the batch; remaining slots filled by rank; canonical papers unique across trial.",
        "prominence_seed_pairs": sorted(prominence)})

    def fetch_one(candidate):
        found = retrieve(client, candidate, output)
        print(candidate["anchor_key"], candidate["work"]["id"].rsplit("/", 1)[1],
              found["status"], found.get("source", found.get("reason")), flush=True)
        return {**candidate, "fulltext": found}

    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(fetch_one, choices))
    write_json(output / "acquisition.json", results)
    return results
