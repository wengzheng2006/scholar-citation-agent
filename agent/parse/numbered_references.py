"""Extract numbered references from a reviewed range of PDF pages."""

from __future__ import annotations

import re

import fitz


_HEADING = re.compile(r"(?:\d+\.?\s+)?(?:references|bibliography)", re.IGNORECASE)
_NUMBER = re.compile(r"^\[(\d+)\]\s*(.*)$")


def page_text_blocks(page: fitz.Page) -> list[str]:
    """Keep the PDF's text order and strip its standalone page-number footer."""
    blocks = page.get_text("blocks", flags=fitz.TEXTFLAGS_TEXT)
    center = (page.rect.x0 + page.rect.x1) / 2
    return [
        block[4] for block in blocks
        if not (block[1] > page.rect.y1 - 0.10 * page.rect.height
                and abs((block[0] + block[2]) / 2 - center) < 0.04 * page.rect.width
                and block[4].strip().isdecimal())
    ]


def page_text(page: fitz.Page) -> str:
    return "".join(page_text_blocks(page))


def extract_numbered_references(
    pages: list[str], first_page: int, last_page: int, expected_count: int,
) -> list[dict]:
    """Validate a full sequence of references in a 1-based inclusive page span."""
    if not 1 <= first_page <= last_page <= len(pages) or expected_count < 1:
        raise ValueError("Invalid reference page span or count")
    entries = []
    found_heading = False
    for page_number in range(first_page, last_page + 1):
        for line in pages[page_number - 1].splitlines():
            line = line.strip()
            if not line:
                continue
            if not found_heading:
                found_heading = bool(_HEADING.fullmatch(line))
                continue
            marker = _NUMBER.fullmatch(line)
            if marker is not None:
                entries.append({
                    "number": int(marker[1]), "start_page": page_number, "end_page": page_number,
                    "lines": [marker[2]] if marker[2] else [],
                })
            elif entries:
                entries[-1]["lines"].append(line)
                entries[-1]["end_page"] = page_number

    if not found_heading:
        raise ValueError("Reference section heading not found")
    numbers = [entry["number"] for entry in entries]
    if numbers != list(range(1, expected_count + 1)):
        raise ValueError(f"Expected entries 1–{expected_count} in order, got {numbers}")
    for entry in entries:
        entry["text"] = " ".join(entry.pop("lines"))
        if not entry["text"]:
            raise ValueError(f"Reference [{entry['number']}] has no text")
    return entries
