"""Bounded lookup for selective academic honors missing from local rosters."""

import hashlib
import re
from datetime import date
from urllib.parse import parse_qs, quote, urlsplit

from bs4 import BeautifulSoup

from .fetch import FetchError
from .prominence_directories import DIRECTORIES, rows as directory_rows
from .representatives_w06 import norm_title


POLICY = "official-honor-search-v4"
SEARCH_BLOCKED_HTTP = {202, 403, 429}
LABELS = {
    "ACL_FELLOW": re.compile(r"\b(?:ACL\s+Fellow|Fellow\s+of\s+(?:the\s+)?ACL)\b", re.I),
    "IEEE_FELLOW": re.compile(r"\b(?:IEEE\s+Fellow|Fellow\s+of\s+(?:the\s+)?IEEE)\b", re.I),
    "ACM_FELLOW": re.compile(r"\b(?:ACM\s+Fellow|Fellow\s+of\s+(?:the\s+)?ACM)\b", re.I),
    "AAAI_FELLOW": re.compile(r"\b(?:AAAI\s+Fellow|Fellow\s+of\s+(?:the\s+)?AAAI)\b", re.I),
    "AIMBE_FELLOW": re.compile(r"\b(?:AIMBE\s+Fellow|Fellow\s+of\s+(?:the\s+)?AIMBE)\b", re.I),
    "ACM_DISTINGUISHED_MEMBER": re.compile(r"\b(?:ACM\s+Distinguished\s+Member|Distinguished\s+Member\s+of\s+(?:the\s+)?ACM)\b", re.I),
}
SOCIETIES = ("aclweb.org", "ieee.org", "acm.org", "aaai.org", "aimbe.org")
UNIVERSITIES = (".edu", ".edu.cn", ".ac.uk", ".ac.jp", ".edu.au", ".ac.cn")


def official_url(url):
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    return (parts.scheme == "https" and not parts.username and not parts.password
            and (host.endswith(UNIVERSITIES) or any(host == s or host.endswith("." + s) for s in SOCIETIES)))


def result_url(link):
    """Unwrap search-result redirects before checking the destination host."""
    if link.startswith("//duckduckgo.com/"):
        link = "https:" + link
    if (urlsplit(link).hostname or "").lower().endswith("duckduckgo.com"):
        link = parse_qs(urlsplit(link).query).get("uddg", [""])[0]
    return link if official_url(link) else ""


def page_sources(body, url, names):
    soup = BeautifulSoup(body, "html.parser")
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()
    text = " ".join(soup.stripped_strings)
    folded = text.casefold()
    names = [name for name in names if isinstance(name, str) and len(name.strip()) >= 5]
    if not any(name.casefold() in folded for name in names):
        return []
    sources = []
    for label, pattern in LABELS.items():
        for hit in pattern.finditer(text):
            start, end = max(0, hit.start() - 240), min(len(text), hit.end() + 160)
            excerpt = text[start:end].strip()
            preceding = text[max(0, hit.start() - 100):hit.start()]
            personal_names = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", preceding)
            matched = next((name for name in names if personal_names
                            and (personal_names[-1].casefold() == name.casefold()
                                 or personal_names[-1].casefold().endswith(" " + name.casefold()))), None)
            if not matched or re.search(r"\b(?:not|never|nominated for|candidate for)\b",
                                        preceding[preceding.casefold().rfind(matched.casefold()):], re.I):
                continue
            sources.append({"name": matched,
                            "label": label, "quote": excerpt, "url": url,
                            "captured_on": date.today().isoformat(), "origin": "WEB_SEARCH",
                            "sha256": hashlib.sha256(body).hexdigest()})
            break
    return sources


def lookup(client, names, *, max_pages=2, snapshot_dir=None, search_blocked_http=None):
    """Search one name and retain only fetched official pages with an exact excerpt."""
    name = next((n.strip() for n in names if isinstance(n, str) and 5 <= len(n.strip()) <= 90), "")
    if not name:
        return [], {"status": "NO_NAME", "query": None, "urls": []}
    query = f'"{name}" (Fellow OR "ACM Distinguished Member")'
    search_url = "https://lite.duckduckgo.com/lite/?q=" + quote(query)
    trace = {"status": "NO_SOURCE", "query": query, "urls": [], "directory_urls": [], "errors": []}
    links = []
    if search_blocked_http:
        trace.update(search_blocked_http=search_blocked_http, search_skipped=True)
        trace["errors"].append("SEARCH_BLOCKED_EARLIER_IN_RUN")
    else:
        try:
            response = client.get(search_url, max_bytes=250_000,
                                  headers={"User-Agent": "Mozilla/5.0 (compatible; ScholarCitationResearch/1.0)"})
            if response.status in SEARCH_BLOCKED_HTTP:
                trace["search_blocked_http"] = response.status
            if response.status != 200:
                raise ValueError(f"SEARCH_HTTP_{response.status}")
            soup = BeautifulSoup(response.body, "html.parser")
            links = [a.get("href", "") for a in soup.select("a.result-link")]
            if not links:
                raise ValueError("SEARCH_RESULTS_UNAVAILABLE")
        except (FetchError, ValueError) as exc:
            if isinstance(exc, FetchError) and exc.status in SEARCH_BLOCKED_HTTP:
                trace["search_blocked_http"] = exc.status
            trace["errors"].append(str(exc))
    sources = []
    for link in links:
        url = result_url(link)
        if not url or url in trace["urls"]:
            continue
        if len(trace["urls"]) >= max_pages:
            break
        trace["urls"].append(url)
        try:
            page = client.get(url, max_bytes=500_000)
            if page.status == 200 and official_url(page.url):
                found = page_sources(page.body, page.url, names)
                if found and snapshot_dir is not None:
                    snapshot_dir.mkdir(parents=True, exist_ok=True)
                    filename = hashlib.sha256(page.body).hexdigest() + ".html.txt"
                    (snapshot_dir / filename).write_bytes(page.body)
                    found = [{**source, "reference": "honor-web-pages/" + filename} for source in found]
                sources.extend(found)
        except (FetchError, ValueError) as exc:
            trace["errors"].append(str(exc))
    if not sources:
        normalized = {norm_title(n) for n in names if isinstance(n, str)} - {""}
        for label, url in DIRECTORIES.items():
            trace["directory_urls"].append(url)
            try:
                page = client.get(url, max_bytes=2_000_000)
                if page.status != 200 or page.url != url:
                    continue
                matches = [row for row in directory_rows(label, page.body)
                           if norm_title(row["name"]) in normalized]
                if matches:
                    digest = hashlib.sha256(page.body).hexdigest()
                    reference = None
                    if snapshot_dir is not None:
                        snapshot_dir.mkdir(parents=True, exist_ok=True)
                        filename = digest + ".html.txt"
                        (snapshot_dir / filename).write_bytes(page.body)
                        reference = "honor-web-pages/" + filename
                    sources.extend({"name": row["name"], "label": label, "quote": row["quote"],
                                    "url": url, "captured_on": date.today().isoformat(), "origin": "OFFICIAL_DIRECTORY",
                                    "heading": "Elected AAAI Fellows" if label == "AAAI_FELLOW"
                                               else "AIMBE College of Fellows directory",
                                    "sha256": digest, "reference": reference, "affiliation": row.get("affiliation"),
                                    "year": row.get("year")} for row in matches)
            except (FetchError, ValueError) as exc:
                trace["errors"].append(str(exc))
    trace["status"] = "SOURCES_FOUND" if sources else "SEARCH_FAILED" if trace["errors"] else "NO_SOURCE"
    return sources, trace
