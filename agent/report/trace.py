"""Render only exact, paragraph-local spans from a frozen citation record."""
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import quote

from ..llm.review_queue import POSITIVE


def segments(row, text, number, offset=0):
    """Partition overlapping ranges without replacing or normalizing the text."""
    spans = []

    def add(loc, expected, kind, prefix=""):
        if not expected or loc.get("paragraph_number") != number:
            return
        start, end = loc.get(prefix + "char_start"), loc.get(prefix + "char_end")
        if type(start) is not int or type(end) is not int:
            return
        a, b = start - offset, end - offset
        if 0 <= a < b <= len(text) and text[a:b] == expected:
            spans.append((a, b, kind))

    location = row["location"]
    add(location, row.get("quote"), "quote")
    for use in row.get("details", {}).get("uses", []):
        if use.get("label") in POSITIVE:
            add(use, use.get("quote"), "use")
    add(location, row.get("in_text_marker"), "marker", "marker_")
    bounds = sorted({0, len(text), *(i for a, b, _ in spans for i in (a, b))})
    result = []
    for a, b in zip(bounds, bounds[1:]):
        kind = next((k for left, right, k in reversed(spans) if left <= a and b <= right), "")
        if result and result[-1]["kind"] == kind:
            result[-1]["text"] += text[a:b]
        else:
            result.append({"text": text[a:b], "kind": kind})
    return result


def preview(row):
    loc = row.get("location")
    text = row.get("quote") or ""
    if not isinstance(loc, dict) or type(loc.get("char_start")) is not int:
        return [{"kind": "", "text": text}]
    return segments(row, text, loc.get("paragraph_number"), loc["char_start"])


def trace(work, row):
    """Read the matching anchor's parsed version. Never search other papers on a miss."""
    loc = row.get("location") or {}
    details = row.get("details") or {}
    number = loc.get("paragraph_number") if isinstance(loc, dict) else None
    result = {"paragraphs": [], "source": None, "warning": ""}
    anchor, pid = row.get("anchor_key"), row.get("paper_id")
    if type(number) is not int or not all(isinstance(x, str) and re.fullmatch(r"[A-Za-z0-9_-]+", x) for x in (anchor, pid)):
        return dict(result, warning="此记录没有可用的段落定位，以下为存档引文。")
    root = (work / "discovery").resolve()
    if not root.is_relative_to(work.resolve()):
        return dict(result, warning="原文目录无效，仅显示存档引文。")
    source = Path(details.get("source_file") or "")
    fmt = details.get("source_format") or "PDF"
    folder, suffix = ("pdfs", ".pdf") if fmt == "PDF" else ("texts", "." + fmt.lower() + ".txt")
    path = (work / source).resolve()
    if (fmt not in {"PDF", "XML", "HTML"} or path.parent != root / folder
            or not path.name.lower().endswith(suffix) or not path.is_file()):
        return dict(result, warning="未找到冻结原文，仅显示存档引文。")
    try:
        with path.open("rb") as stream:
            checksum = hashlib.sha256()
            for chunk in iter(lambda: stream.read(256 * 1024), b""):
                checksum.update(chunk)
            digest = checksum.hexdigest()
    except OSError:
        return dict(result, warning="冻结原文暂时无法读取。")
    if digest != details.get("source_sha256"):
        return dict(result, warning="原文校验未通过，已停用快照链接和上下文。")
    result["source"] = "discovery/" + folder + "/" + quote(path.name)
    parsed = (root / anchor / "parsed" / (pid + ".json")).resolve()
    try:
        if not parsed.is_relative_to(root):
            raise ValueError
        paragraphs = {p["paragraph_number"]: p for p in json.loads(parsed.read_bytes())["paragraphs"]}
        main = paragraphs[number]["text"]
        if (main[loc["char_start"]:loc["char_end"]] != row["quote"]
                or main[loc["marker_char_start"]:loc["marker_char_end"]] != row["in_text_marker"]):
            raise ValueError
    except (OSError, ValueError, TypeError, KeyError):
        return dict(result, warning="抽取段落缺失或与引文不一致，请核对冻结原文。")
    wanted = {number}
    for use in details.get("uses", []):
        if use.get("label") not in POSITIVE:
            continue
        n = use.get("paragraph_number")
        text = paragraphs.get(n, {}).get("text", "")
        a, b = use.get("char_start"), use.get("char_end")
        if type(a) is int and type(b) is int and 0 <= a < b <= len(text) and text[a:b] == use.get("quote"):
            wanted.add(n)
        else:
            result["warning"] = "部分用途短引无法按位置复核，未高亮这些短引。"
    for n in sorted(wanted | {number-1, number+1}):
        if n not in paragraphs:
            continue
        p = paragraphs[n]
        result["paragraphs"].append({"number": n, "page": p.get("pdf_page"),
            "role": "引文所在段" if n == number else "用途依据" if n in wanted else "上文" if n < number else "下文",
            "parts": segments(row, p["text"], n)})
    return result
