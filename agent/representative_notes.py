"""Extract contribution and authorship evidence from a representative's original PDF."""

import hashlib
import re
from pathlib import Path

import fitz

from .batch_sources import pdf_title_matches, retrieve, routes
from .batch_w07 import write_jsonl
from .call_budget import BudgetExceeded
from .fetch import FetchClient
from .llm.anchored import as_object
from .llm.context import CitationClassifier
from .llm.evaluate import read_json, read_jsonl, write_json
from .representatives_w06 import doi_value, norm_title


NOTES = "representative-notes.jsonl"
PROMPT = Path(__file__).parent / "llm/representative_notes.prompt.txt"
ABSTRACT = re.compile(r"^\s*(?:abstract|摘要)\s*[—–:-]?\s*(?P<body>.*?)(?=^\s*(?:(?:1[.]?|I[.])\s*)?"
                      r"(?:Introduction|引言|Keywords|Index Terms)\b|\Z)", re.I | re.M | re.S)
CONTRIBUTION = re.compile(r"\b(?:we\s+(?:propose|present|introduce|develop|design|release)|"
                          r"this (?:paper|work) (?:proposes|presents|introduces|develops))\b|提出|构建|发布", re.I)
DETAIL = re.compile(r"^(?:By virtue of|Specifically|Furthermore|Our method|The proposed|We also|"
                    r"此外|具体而言|进一步)", re.I)
ROLE = re.compile(r"^[*⋆∗#†‡0-9 \t]*(?P<quote>(?:The )?corresponding authors?\s+(?:is|are|include)\s+[^.!?\n]+[.])",
                  re.I | re.M)
END_SENTENCE = re.compile(r"(?<!\bet al)\.(?=\s+[A-Z]|\Z)|[!?。！？]")


def sentences(text):
    start = 0
    for stop in END_SENTENCE.finditer(text):
        yield start, stop.end()
        start = stop.end()


def contribution(pdf, title):
    with fitz.open(pdf) as doc:
        if not pdf_title_matches(doc, title):
            return "", ""
        first_page = doc[0].get_text()
    if not (match := ABSTRACT.search(first_page)):
        return "", first_page
    abstract = " ".join(match["body"].split())
    spans = list(sentences(abstract))
    for n, (start, end) in enumerate(spans):
        if CONTRIBUTION.search(abstract[start:end]):
            last = n + 1
            while last < min(n + 3, len(spans)) and DETAIL.match(abstract[spans[last][0]:spans[last][1]].lstrip()):
                last += 1
            return abstract[start:spans[last - 1][1]].strip(), first_page
    return "", first_page


def validate_note(data, item):
    if (data["quote"] != item["quote"] or not isinstance(data["statement"], str)
            or not re.search(r"[\u3400-\u9fff]", data["statement"]) or len(data["statement"]) > 240):
        raise ValueError("SCHEMA_FIELDS")
    return data


def decode(raw, item):
    return validate_note(as_object(raw, {"quote", "statement"}), item)


def build(runs, work, sources, budget):
    selection = read_json(work / "selection.json")
    teacher_name = selection["teacher"]["index_name"]
    old = {row["anchor_key"]: row for row in read_jsonl(work / NOTES)} if (work / NOTES).is_file() else {}
    archived = runs / "W-06/representatives.json"
    frozen = {doi_value(row.get("doi")): row for row in read_json(archived)["selected"] if row.get("doi")} if archived.is_file() else {}
    index = {row["id"]: row for page in (work / "index").glob("teacher-works-*.json") for row in read_json(page)["results"]}
    client = FetchClient(work / "http-cache", work / "fetch-ledger.jsonl", shared=True, timeout=13, max_attempts=1,
                         host_intervals=budget.intervals({"arxiv.org": 1.25}) if budget else None, budget=budget)
    classifier = CitationClassifier(work / "api-ledger.jsonl", cache=work / "model-cache", prompt_path=PROMPT,
                                    input_validator=lambda item: None, decoder=decode, budget=budget)
    destination = work / "representatives"
    (destination / "pdfs").mkdir(parents=True, exist_ok=True)
    notes, attempts = [], {}
    for item in selection["representatives"]:
        key, anchor, wid = item["key"], item["anchor"], item["openalex_id"]
        if key in old and old[key].get("origin") != "AUTO":
            notes.append(old[key])
            continue
        meta = index.get(wid) or {"id": wid, "display_name": anchor["title"],
                                  "doi": next(iter(anchor.get("dois", [])), None)}
        pdf = destination / "pdfs" / f"{wid.rsplit('/', 1)[-1]}.pdf"
        try:
            reusable = next((frozen[doi] for doi in anchor.get("dois", []) if doi in frozen), None)
            if reusable and sources["reuse_existing_pdfs"] and any(
                    route in sources["fulltext_routes"] and url == reusable["fulltext_url"] for route, _, url in routes(meta)):
                original = archived.parent / reusable["local_pdf"]
                data = original.read_bytes() if original.is_file() else b""
                if hashlib.sha256(data).hexdigest() != reusable["pdf_sha256"]:
                    reusable = None
            else:
                reusable = None
            if reusable:
                pdf.write_bytes(data)
                url, version = reusable["fulltext_url"], reusable["version_read"]
            else:
                obtained = retrieve(client, {"work": meta}, destination, source_order=sources["fulltext_routes"])
                if obtained["status"] != "FULLTEXT":
                    attempts[key] = obtained
                    continue
                url = next(attempt["effective_url"] for attempt in obtained["attempts"] if attempt["outcome"] == "FULLTEXT")
                version = obtained["version_read"]
            quote, first_page = contribution(pdf, anchor["title"])
            if not quote:
                attempts[key] = {"status": "PENDING", "reason": "未在原作首页摘要中定位到可核实的贡献陈述。"}
                continue
            note = {"anchor_key": key, "origin": "AUTO", "quote": quote, "statement": "",
                    "location": "PDF 第 1 页 · 摘要", "source_url": url + "#page=1", "version_read": version,
                    "source_snapshot": {"path": pdf.relative_to(work).as_posix(),
                                        "sha256": hashlib.sha256(pdf.read_bytes()).hexdigest()}}
            if norm_title(teacher_name) and (role := next((m["quote"] for m in ROLE.finditer(first_page)
                    if f" {norm_title(teacher_name)} " in f" {norm_title(m['quote'])} "), None)):
                note["authorship"] = {"quote": role, "location": "PDF 第 1 页 · 通讯作者说明",
                                      "statement": f"原作首页通讯作者说明列出 {teacher_name}。"}
            try:
                payload = {"title": anchor["title"], "quote": quote}
                result = validate_note(classifier.classify(payload, run_id=f"{key}:contribution"), payload)
                note["statement"] = result["statement"]
            except (BudgetExceeded, RuntimeError, ValueError) as exc:
                note["explanation_pending"] = str(exc)
            notes.append(note)
            attempts[key] = {"status": "SOURCE_TEXT", "has_authorship": "authorship" in note}
        except (BudgetExceeded, OSError, RuntimeError, ValueError) as exc:
            attempts[key] = {"status": "PENDING", "reason": str(exc)}
    write_jsonl(work / NOTES, notes)
    write_json(work / "representative-source-status.json", attempts)
