"""Locate a PDF's bibliography and parse numbered or author–year entries."""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from statistics import median

import fitz


HEADING = re.compile(r"(?:(?:\d+|[IVXL]+)\.?\s+)?(?:references(?: and notes)?|bibliograph(?:y|ical references)|literature cited)", re.I)
AFTER = re.compile(r"(?:appendi(?:x|ces)(?:\s[:.\w–-]*)?|supplement(?:ary|al) (?:material|information)|"
                   r"[A-Z](?:\.\d+)*\.?\s+(?:appendix|additional|supplementary|implementation|experiment\w*|proof|details|datasets?|evaluation|prompts|limitations|hyperparameters|training|ablation).*|"
                   r"acknowledg(?:e)?ments?|acknowledgement|ethics statement|author contributions|author biographies|"
                   r"funding(?: information)?|conflict of interest|declaration of competing interests?|data availability)", re.I)
NUMBERED = re.compile(r"^(?:\[(\d{1,3})\]|(\d{1,3})[.)])\s*(.*)")
YEAR = re.compile(r"(?<![\w.])(?:19|20)\d{2}[a-z]?(?![\w.\d])|(?<![\w.])(?:19|20)\d{2}[a-z]?(?=\.(?:\s|$))", re.I)
NAME = re.compile(r"^[A-ZÀ-ÖØ-Þ][\w’'\-]+(?:[ .,'’\-]+[\w’'\-]+)?")
DIGIT_GROUP = r"\d{1,3}(?:\s*[,;–—-]\s*\d{1,3})*"
LETTER_HEADING = re.compile(r"[A-Z](?:\.\d+)*\.?\s+[A-Z][^.!?]{3,100}")
LOCATE_POLICY = "appendix-layout-v2"


@dataclass
class Line:
    text: str
    page: int
    block: int
    x: float
    y: float
    right: float
    column: int
    superscript_citations: list[tuple[int, int]] = field(default_factory=list)
    bold: bool = False


def line_content(spans):
    raw = "".join(span["text"] for span in spans)
    offset = -(len(raw) - len(raw.lstrip()))
    superscripts = []
    for span in spans:
        text = span["text"]
        citation = re.fullmatch(rf"\s*({DIGIT_GROUP})\s*", text) if span["flags"] & fitz.TEXT_FONT_SUPERSCRIPT else None
        if citation:
            lo, hi = citation.span(1)
            superscripts.append((offset + lo, offset + hi))
        offset += len(text)
    return raw.strip(), superscripts


def lines_from_pdf(pdf):
    pages = []
    margin_occurrences = defaultdict(set)
    for number, page in enumerate(pdf, 1):
        lines = []
        center = page.rect.width / 2
        blocks = page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT)["blocks"]
        for ib, block in enumerate(blocks):
            for line in block.get("lines", []):
                x, y, right, _ = line["bbox"]
                value, superscripts = line_content(line["spans"])
                if not value:
                    continue
                relative_y = y / page.rect.height
                is_page_number = (value.isdecimal() and abs((x + right) / 2 - center) < 28
                                  and (relative_y > .9 or (relative_y > .74 and int(value) == number)))
                if is_page_number:
                    continue
                margin = relative_y < .075 or relative_y > .925
                if margin:
                    margin_occurrences[value].add(number)
                col = int(x >= center - 8)
                bold = all(span["flags"] & fitz.TEXT_FONT_BOLD for span in line["spans"] if span["text"].strip())
                lines.append((Line(value, number, ib, x, y, right, col, superscripts, bold), margin))
        pages.append(lines)

    for raw_lines in pages:
        lines = []
        for line, margin in raw_lines:
            if margin and len(margin_occurrences[line.text]) >= 2:
                continue
            if (lines and line.column == lines[-1].column and abs(line.y - lines[-1].y) <= .9
                    and -1 < line.x - lines[-1].right < 19):
                previous = lines[-1]
                offset = len(previous.text) + 1
                previous.superscript_citations.extend((lo + offset, hi + offset) for lo, hi in line.superscript_citations)
                previous.text += " " + line.text
                previous.right = line.right
                previous.bold &= line.bold
            else:
                lines.append(line)
        yield from lines


def appendix_heading(lines, i):
    heading, previous = lines[i], lines[i - 1]
    if not (heading.bold and LETTER_HEADING.fullmatch(heading.text)):
        return False
    same_block = (heading.page, heading.block)
    if (previous.page, previous.block) == same_block:
        return False
    after = lines[i + 1:i + 4]
    # A layout heading introduces a column of prose. Bibliography initials
    # and continuation lines do not have this combination of signals.
    return (len(after) >= 2 and all(l.page == heading.page and l.column == heading.column for l in after[:2])
            and (after[0].page, after[0].block) != same_block
            and after[0].y - heading.y >= 12
            and all(not l.bold and not NUMBERED.match(l.text) and len(l.text.split()) >= 5 for l in after[:2])
            and YEAR.search(" ".join(l.text for l in after[:2])) is None)


def find_bounds(lines, *, recover_appendix=False):
    candidates = []
    for i, line in enumerate(lines):
        compact = " ".join(line.text.split())
        if HEADING.fullmatch(compact):
            glimpse = lines[i+1:i+24]
            score = sum(2 for candidate in glimpse if YEAR.search(candidate.text)) + sum(
                3 for candidate in glimpse if NUMBERED.match(candidate.text))
            if score >= 4:
                candidates.append((score, i))
    if not candidates:
        return None
    _, start = max(candidates)
    end = len(lines)
    for i in range(start + 5, len(lines)):
        line = lines[i]
        # A hanging continuation ("A dataset ...") can look like appendix A.
        prev = lines[i - 1]
        continuation = (not line.bold and re.match(r"^[A-Z]\.?\s", line.text)
                        and (line.page, line.column) == (prev.page, prev.column)
                        and (line.block == prev.block or any(
                            line.x > earlier.x + 5 and (earlier.page, earlier.column) == (line.page, line.column)
                            for earlier in lines[max(start + 1, i - 4):i])))
        numbered_appendix = re.fullmatch(r"\d+\.?\s+appendix(?:\s+.*|:.*)?", line.text, re.I)
        if (len(line.text) < 110 and not continuation and (AFTER.fullmatch(line.text) or numbered_appendix)
                or recover_appendix and appendix_heading(lines, i)):
            end = i
            break
    return start, end


def format_entry(lines, number=None):
    value = " ".join(line.text for line in lines)
    clean = NUMBERED.sub(lambda m: m[3], value, count=1) if number else value
    first = clean.split(",", 1)[0].split(" and ", 1)[0]
    first = YEAR.split(first, maxsplit=1)[0]
    names = re.findall(r"[\w’'\-]+", first.strip(". "))
    surname = names[-1].casefold() if names and len(first) < 90 else None
    return {"number": number, "text": value, "first_surname": surname,
            "years": sorted({m[0].lower() for m in YEAR.finditer(clean)}),
            "start_pdf_page": lines[0].page, "end_pdf_page": lines[-1].page}


def parse_numbered(lines, bracketed):
    entries = []
    active = []
    current = 0
    for line in lines:
        marker = NUMBERED.match(line.text)
        if marker and bool(marker[1]) != bracketed:
            marker = None
        if marker and (marker[1] or marker[2]):
            number = int(marker[1] or marker[2])
            if not active and number != 1:
                continue
            if active:
                entries.append(format_entry(active, current))
            active, current = [line], number
        elif active:
            active.append(line)
    if active:
        entries.append(format_entry(active, current))
    return entries


def parse_author_year(lines):
    margins = {}
    step_sizes = []
    for line, following in zip(lines, lines[1:]):
        if (line.page, line.column) == (following.page, following.column) and 5 <= following.y - line.y <= 18:
            step_sizes.append(following.y - line.y)
    usual_step = median(step_sizes or [11])
    for line in lines:
        if NAME.match(line.text) and len(line.text) >= 8:
            key = (line.page, line.column)
            margins.setdefault(key, []).append(round(line.x))
    # Ignore isolated outdents before estimating the left edge of a bibliography column.
    left = {key: min((x for x, n in Counter(xs).items() if n >= 2), default=min(xs)) for key, xs in margins.items()}
    entries = []
    active = []
    for line in lines:
        key = line.page, line.column
        plausible = bool(NAME.match(line.text)) and len(line.text) >= 8 and line.x <= left.get(key, line.x) + 3
        if active:
            prev = active[-1]
            same_column = (prev.page, prev.column) == key
            gap = same_column and line.y - prev.y > usual_step * 1.17
            closed = bool(re.search(r"[.)]$", prev.text)) and any(YEAR.search(p.text) for p in active)
            # APA references can have constant line spacing. Returning to the
            # left margin after an indented line signals a new author entry.
            hanging = (same_column and prev.x > line.x + 5 and
                       re.match(r"^[^,]{2,45},\s*[A-ZÀ-Þ]\.", line.text) and
                       any(YEAR.search(p.text) for p in active))
            if plausible and (gap or hanging or (not same_column and closed)):
                entries.append(format_entry(active))
                active = []
        if active or plausible:
            active.append(line)
    if active:
        entries.append(format_entry(active))
    return entries


def paragraphs(lines):
    output = []
    key = None
    for line in lines:
        if (line.page, line.block) != key:
            key = line.page, line.block
            output.append({"paragraph_number": len(output) + 1, "text": line.text, "pdf_page": line.page,
                           "superscript_citations": list(line.superscript_citations)})
        else:
            paragraph = output[-1]
            offset = len(paragraph["text"]) + 1
            paragraph["superscript_citations"].extend((lo + offset, hi + offset) for lo, hi in line.superscript_citations)
            paragraph["text"] += " " + line.text
    return output


def extract(pdf, *, recover_appendix=False):
    lines = list(lines_from_pdf(pdf))
    bounds = find_bounds(lines, recover_appendix=recover_appendix)
    if bounds is None:
        return {"status": "BIBLIOGRAPHY_HEADING_NOT_FOUND", "entries": [], "body": paragraphs(lines)}
    start, end = bounds
    content = lines[start + 1:end]
    n = sum(bool(re.match(r"^\[\d+\]", line.text)) for line in content)
    first_candidate = next((line for line in content if len(line.text) > 4), None)
    dotted = first_candidate and re.match(r"^1[.)]\s+", first_candidate.text)
    style = "NUMBERED" if n >= 3 or dotted else "AUTHOR_YEAR"
    entries = parse_numbered(content, n >= 3) if style == "NUMBERED" else parse_author_year(content)
    status = "PARSED"
    if len(entries) < 3:
        status = "BIBLIOGRAPHY_ENTRIES_NOT_RELIABLE"
    elif style == "NUMBERED" and [e["number"] for e in entries] != list(range(1, len(entries) + 1)):
        status = "NONCONSECUTIVE_REFERENCE_NUMBERS"
    elif style == "AUTHOR_YEAR" and sum(bool(e["years"]) for e in entries) / len(entries) < .72:
        status = "AUTHOR_YEAR_SEGMENTATION_UNCERTAIN"
    body = paragraphs(lines[:start])
    after = paragraphs(lines[end:])
    if recover_appendix and len(after):
        headings = {(line.page, line.text) for i, line in enumerate(lines[end:], end)
                    if appendix_heading(lines, i) or LETTER_HEADING.fullmatch(line.text) and AFTER.fullmatch(line.text)}
        section = None
        for para in after:
            if (para["pdf_page"], para["text"]) in headings:
                section = para["text"]
            if section:
                para["section"] = section
            para["paragraph_number"] += len(body)
    return {"status": status, "style": style, "heading": lines[start].text,
            "start_pdf_page": lines[start].page, "end_pdf_page": lines[end - 1].page,
            "entries": entries, "body": body + after if recover_appendix else paragraphs(lines[:start] + lines[end:])}
