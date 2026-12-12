"""Recover reference mappings from OpenAlex TEI for the same frozen PDF."""

import gzip
import hashlib
import re
from collections import defaultdict
from xml.etree import ElementTree as ET

from .attribution import attribute, target_entries
from .bibliography import YEAR


XML_ID = "{http://www.w3.org/XML/1998/namespace}id"
NUMBER = re.compile(r"[\s\[,;]*(\d{1,3})[\s\],;]*")


def visible_text(element):
    return " ".join("".join(element.itertext()).split()) if element is not None else ""


def read_bibliography(xml, anchor):
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise ValueError("OpenAlex 全文不是可解析的 TEI XML") from exc
    for node in root.iter():
        node.tag = node.tag.rsplit("}", 1)[-1].lower()
    text = root.find(".//text")
    if text is None or not (entries := text.findall(".//listbibl/biblstruct")):
        raise ValueError("OpenAlex TEI 缺少正文或参考文献表")
    references = defaultdict(set)
    linked = []
    numeric_count = 0
    for paragraph in text.findall(".//p"):
        for ref in paragraph.findall(".//ref"):
            target = ref.get("target", "")
            if ref.get("type") != "bibr" or not target.startswith("#"):
                continue
            linked.append(target[1:])
            if number := NUMBER.fullmatch(visible_text(ref)):
                references[target[1:]].add(int(number[1]))
                numeric_count += 1

    style = "NUMBERED" if numeric_count > len(linked) / 2 else "AUTHOR_YEAR"
    counts = defaultdict(set)
    for key, values in references.items():
        for value in values:
            counts[value].add(key)
    bibliography = []
    for entry in entries:
        key = entry.get(XML_ID) or entry.get("id")
        if not key:
            continue
        number = None
        if style == "NUMBERED":
            values = references[key]
            if len(values) != 1 or len(counts[next(iter(values))]) != 1:
                continue
            number = next(iter(values))
        raw = visible_text(entry.find("note[@type='raw_reference']"))
        if not raw:
            continue
        surname = visible_text(entry.find(".//author/persname/surname")).casefold()
        passage = f"[{number}] {raw}" if number is not None else raw
        bibliography.append({"number": number, "text": passage, "first_surname": surname,
                             "years": sorted({m[0].lower() for m in YEAR.finditer(raw)}), "tei_id": key})
    matched = target_entries(bibliography, anchor)
    ids = {entry["tei_id"] for entry in matched}
    return {"status": "PARSED", "style": style, "entries": bibliography,
            "tei_target_mentions": sum(key in ids for key in linked)}


def locate_with_tei(xml, anchor, native, *, classify_scope=True):
    bibliography = read_bibliography(xml, anchor)
    paragraphs = native["paragraphs"]
    # OpenAlex's archived TEI need not contain coordinates. Read the validated PDF's
    # paragraphs for the final quote, marker, page and offsets.
    targets, hits = attribute({**bibliography, "body": paragraphs}, anchor, classify_scope=classify_scope)
    return {"bibliography": bibliography, "paragraphs": paragraphs, "targets": targets, "hits": hits}


def recover(client, key, wid, source, output, anchor, native, *, classify_scope=True):
    url = f"https://content.openalex.org/works/{wid}"
    headers = {"Authorization": f"Bearer {key}"}
    directory = output / "grobid"
    snapshot = directory / f"{wid}-{source['sha256']}.tei.xml"
    if snapshot.is_file():
        xml = snapshot.read_bytes()
    else:
        pdf = client.get(url + ".pdf", headers=headers)
        if pdf.status != 200 or hashlib.sha256(pdf.body).hexdigest() != source["sha256"]:
            return {"status": "PDF_VERSION_MISMATCH", "source": url + ".pdf"}
        response = client.get(url + ".grobid-xml", headers=headers)
        if response.status != 200 or not response.body:
            return {"status": "NO_TEI", "source": url + ".grobid-xml"}
        xml = gzip.decompress(response.body) if response.body.startswith(b"\x1f\x8b") else response.body
        directory.mkdir(exist_ok=True)
        snapshot.write_bytes(xml)
    candidate = locate_with_tei(xml, anchor, native, classify_scope=classify_scope)
    return {"status": "LOCATED" if candidate["hits"] else "NO_VERIFIED_MARKER", "candidate": candidate,
            "source": url + ".grobid-xml", "path": snapshot.relative_to(output).as_posix(),
            "sha256": hashlib.sha256(xml).hexdigest(), "pdf_sha256": source["sha256"],
            "tei_target_mentions": candidate["bibliography"]["tei_target_mentions"]}
