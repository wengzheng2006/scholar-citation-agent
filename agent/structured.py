"""Acquire a linked full text before falling back to the existing PDF routes."""
import gzip
import hashlib
import io
import re
import zlib
from collections import Counter
from urllib.parse import quote

from bs4 import BeautifulSoup
from lxml import etree

from .batch_sources import ARXIV, cached_pdf, retrieve, routes
from .fetch.paper import PaperFetch
from .fetch import FetchError
from .parse.attribution import compact, context_span, target_entries
from .representatives_w06 import doi_value

LIMIT = 12 * 1024**2
FORMATS = {"XML": "OpenAlex XML", "HTML": "arXiv HTML"}


def unpack(body):
    if body.startswith(b"\x1f\x8b"):
        with gzip.GzipFile(fileobj=io.BytesIO(body)) as stream:
            body = stream.read(LIMIT + 1)
    if len(body) > LIMIT:
        raise ValueError("BODY_TOO_LARGE")
    return body


def document(body, kind):
    xml = kind == "XML"
    if xml:
        if b"<!DOCTYPE" in body.upper() or b"\0" in body:
            raise ValueError("UNSAFE_XML")
        etree.fromstring(body, etree.XMLParser(resolve_entities=False, no_network=True))
    doc = BeautifulSoup(body.decode("utf-8-sig"), "xml" if xml else "html.parser")
    return doc


def byline(body, kind):
    doc = document(body, kind)
    nodes = doc.select("teiHeader sourceDesc analytic author" if kind == "XML" else ".ltx_authors")
    return " ".join(n.get_text(" ", strip=True) for n in nodes)[:2400]


def parse_structured(body, kind, title, anchor):
    xml = kind == "XML"
    doc = document(body, kind)
    heading = doc.title
    if not heading or not compact(title) or compact(title) != compact(heading.get_text(" ", strip=True)):
        raise ValueError("TITLE_MISMATCH")
    nodes = doc.find_all("biblStruct") if xml else doc.select(".ltx_bibitem")
    entries = [{"ref_id": node.get("xml:id" if xml else "id"), "text": node.get_text(" ", strip=True)}
               for node in nodes]
    counts = Counter(e["ref_id"] for e in entries)
    targets = {e["ref_id"]: e for e in target_entries(entries, anchor)
               if e["ref_id"] and counts[e["ref_id"]] == 1}
    abstract = doc.find("abstract") if xml else doc.select_one(".ltx_abstract")
    paragraphs, hits = [], []
    if not doc.body:
        raise ValueError("NO_BODY")
    for node in doc.body.find_all(["p", "td"]):
        if node.find(["p", "td"]) or node.find_parent(["back", "listBibl", "script", "style"]):
            continue
        if not xml and node.find_parent(class_=["ltx_bibliography", "ltx_bibitem"]):
            continue
        # Offsets refer to the same whitespace-normalized text supplied to the classifier.
        if "\ue000" in node.get_text() or "\ue001" in node.get_text():
            continue
        linked = []
        for link in node.select('ref[type="bibr"]' if xml else 'a[href^="#"]'):
            key = link.get("target" if xml else "href", "")
            if key.startswith("#") and key[1:] in targets and link.get_text(strip=True):
                linked.append(targets[key[1:]])
                link.insert_before("\ue000")
                link.insert_after("\ue001")
        raw = " ".join(node.get_text().split())
        marks = list(re.finditer("\ue000([^\ue000\ue001]+)\ue001", raw))
        text = raw.replace("\ue000", "").replace("\ue001", "")
        n = len(paragraphs) + 1
        paragraphs.append({"paragraph_number": n, "text": text})
        if len(marks) != len(linked):
            continue
        for i, (mark, entry) in enumerate(zip(marks, linked)):
            a = mark.start() - 2*i
            b = a + len(mark[1])
            lo, hi = context_span(text, a, b)
            hits.append({"marker": text[a:b], "quote": text[lo:hi], "ref_entries": [entry],
                         "location": {"paragraph_number": n, "char_start": lo, "char_end": hi,
                                      "marker_char_start": a, "marker_char_end": b, "ref_id": entry["ref_id"]}})
    return {"hits": hits, "paragraphs": paragraphs, "targets": list(targets.values()),
            "bibliography": {"status": "PARSED", "entries": entries},
            "abstract": abstract.get_text(" ", strip=True) if abstract else ""}


def structured_routes(client, work, order, key, attempts):
    if not order:
        return
    wid = work["id"].split("/")[-1]
    meta = work
    doi = doi_value(work.get("doi"))
    if key and not re.fullmatch(r"W[1-9]\d*", wid) and doi:
        url = "https://api.openalex.org/works/https://doi.org/" + quote(doi, safe="/")
        try:
            found = client.get(url, headers={"Authorization": "Bearer " + key}, max_bytes=2**20).json()
            if isinstance(found, dict) and compact(found.get("display_name") or "") == compact(work["display_name"]):
                wid = (found.get("id") or "").split("/")[-1]
                meta = found
        except (FetchError, ValueError):
            attempts.append({"source": "OpenAlex DOI", "outcome": "LOOKUP_FAILED"})
    if key and re.fullmatch(r"W[1-9]\d*", wid) and (meta.get("has_content") or {}).get("grobid_xml") is not False:
        yield "XML", f"https://content.openalex.org/works/{wid}.grobid-xml", {"Authorization": "Bearer " + key}
    if "arXiv" not in order:
        return
    ids = [m[1] + (m[2] or "") for _, _, url in routes(work) if (m := ARXIV.search(url))]
    ids.extend(k[6:] for k in work.get("identity_keys", []) if re.fullmatch(r"arxiv:\d{4}\.\d{4,5}(v\d+)?", k))
    for identifier in dict.fromkeys(ids):
        url = "https://arxiv.org/html/" + identifier
        yield "HTML", url, {}
        if "v" not in identifier and attempts[-1].get("outcome") == "HTTP_404":
            yield "HTML", url + "v1", {}


def acquire(client, row, output, order, anchor, key):
    fetch = PaperFetch(client, row["work"], order, key=key, structured=True, supplement=bool(row.get("supplement")))
    cached = fetch.preferred()
    if cached:
        if cached[0] in FORMATS.values():
            result = _acquire(fetch, row, output, order, anchor, key, cached)
        else:
            result = cached_pdf(fetch, row, output, cached)
        if result["status"] == "FULLTEXT":
            return fetch.finish(result, cached)
    return fetch.finish(_acquire(fetch, row, output, order, anchor, key))


def _acquire(client, row, output, order, anchor, key, cached=None):
    from .context_retry import NO_CONTEXT_FULLTEXT
    work, attempts = row["work"], []
    quotes = row.get("recovery_quotes") if row.get("context_recovery") else None
    hints = [compact(text) for text in (quotes or [row.get("fragment_quote") or ""])]
    if cached:
        kind = next(k for k, name in FORMATS.items() if name == cached[0])
        candidates = [(kind, cached[1].url, {})]
    else:
        candidates = structured_routes(client, work, order, key, attempts)
    for kind, url, headers in candidates:
        if client.expired:
            break
        attempt = {"source": FORMATS[kind], "url": url}
        attempts.append(attempt)
        try:
            res = cached[1] if cached else client.get(url, headers={**headers, "Accept-Encoding": "gzip"}, max_bytes=LIMIT)
            attempt.update(http_status=res.status, size=len(res.body), cache_hit=res.from_cache)
            if res.status != 200:
                attempt.update(outcome=f"HTTP_{res.status}")
                continue
            body = unpack(res.body)
            parsed = parse_structured(body, kind, work["display_name"], anchor)
        except FetchError as exc:
            attempt.update(outcome=f"HTTP_{exc.status}" if exc.status else exc.reason)
            continue
        except (ValueError, OSError, EOFError, zlib.error, etree.XMLSyntaxError, RecursionError) as exc:
            attempt.update(outcome=str(exc) if type(exc) is ValueError else "INVALID_BODY")
            continue
        if not parsed["hits"]:
            attempt.update(outcome="NO_LINKED_REFERENCE")
            continue
        linked = [compact(parsed["paragraphs"][h["location"]["paragraph_number"]-1]["text"])
                  for h in parsed["hits"]]
        matched = next((i for i, hint in enumerate(hints)
                        if len(hint) >= 12 and any(hint in text for text in linked)), None)
        if matched is None and row.get("screening_route") != NO_CONTEXT_FULLTEXT:
            attempt.update(outcome="FRAGMENT_MISMATCH")
            continue
        if quotes:
            attempt["matched_fragment"] = row["context_recovery"]["named_in"][matched]
        digest = hashlib.sha256(body).hexdigest()
        path = output / "texts" / f"{digest}.{kind.lower()}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        attempt.update(outcome="FULLTEXT", effective_url=url)
        return {"status": "FULLTEXT", "format": kind, "source": FORMATS[kind], "attempts": attempts,
                "version_read": FORMATS[kind] + " · " + url.split("/")[-1], "url": url,
                "path": path.relative_to(output).as_posix(), "sha256": digest}
    if cached or client.expired:
        return {"status": "NO_FULLTEXT", "attempts": attempts}
    result = retrieve(client, row, output, source_order=order)
    result["attempts"] = attempts + result["attempts"]
    return result
