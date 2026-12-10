"""Extract complete evidence sentences for independent method-use review."""

import re
from pathlib import Path

from .llm.anchored import as_object, exact_in
from .llm.anchored_v2 import aliases
from .method_evidence import COMPARISON, LIMITATION, RESOURCE_ONLY
from .parse.attribution import NUMERIC, compact, numbers


PROMPT = Path(__file__).parent / "llm/contextual_method_review.prompt.txt"
FIELDS = {"nature", "passage_id", "component", "reason"}
METHOD_WORD = re.compile(r"\b(?:follow\w*|us(?:e|es|ed|ing)|adopt\w*|appl\w*|employ\w*|integrat\w*|leverag\w*|"
                         r"implement\w*|exten\w*|adapt\w*|modif\w*|replac\w*|substitut\w*|"
                         r"deriv\w*|inherit\w*|base[ds]?\s+on|build\w*\s+on|built\s+on|"
                         r"construct\w*|transform\w*|initializ\w*)\b|沿用|采用|改造|扩展|复现|替换|构建", re.I)
SENTENCE_END = re.compile(r"[!?]\s+|(?<!\bet al)\.\s+(?=[A-Z])|[。！？]\s*")
CONTINUATION = re.compile(r"^(?:using|with|by|via|taking|employing|applying)\b")
UNBOUND_REPRODUCTION = re.compile(r"\b(?:reproduced|replicated)\b.{0,80}\b(?:model|method)\s+from\s*$", re.I)
TERMINAL_ERRORS = ("CONTEXT_ACTION_UNQUALIFIED", "CONTEXT_LINK_UNVERIFIED")


def passages(paragraph):
    text = paragraph["text"]
    start = 0
    stops = [m.end() for m in SENTENCE_END.finditer(text)]
    for stop in [*stops, len(text)]:
        quote = text[start:stop].strip()
        if quote.endswith((".", "!", "?", "。", "！", "？")):
            lo = start + len(text[start:stop]) - len(text[start:stop].lstrip())
            yield {"id": f"P{paragraph['paragraph_number']}:{lo}", "quote": quote,
                   "position": {**{key: paragraph[key] for key in ("paragraph_number", "pdf_page", "section")
                                   if key in paragraph}, "char_start": lo, "char_end": lo + len(quote)}}
        start = stop


def payload_for(item, reference, paragraphs, sentence, bounds, *, force=False):
    target = item["target"]
    number = target["paragraph_number"]
    marker = item["in_text_marker"]
    current = paragraphs[number - 1]
    names = sorted({compact(name) for name in aliases(item["anchor"]) if len(compact(name)) >= 4})
    def named(text):
        normalized = compact(text)
        return any(name in normalized for name in names)

    marker_at = target["marker_char_start"] - bounds[0]
    complete = sentence.endswith((".", "!", "?", "。", "！", "？"))
    if not 0 <= marker_at < len(sentence) or not (complete or bounds[1] == len(current["text"].rstrip())):
        return None
    if not named(sentence) and (UNBOUND_REPRODUCTION.search(sentence[:marker_at]) or (
            NUMERIC.fullmatch(marker) and len(numbers(marker)) > 1)):
        return None
    # Nearby paragraphs retain their order. Distant ones must name the work
    # and contain a possible action, so an unrelated passage cannot be selected.
    near = [p for p in paragraphs[max(0, number - 3):number + 2]
            if len(p["text"]) <= 5000 or p["paragraph_number"] == number]
    distant = [p for p in paragraphs if abs(p["paragraph_number"] - number) > 2 and len(p["text"]) <= 3500
               and named(p["text"]) and METHOD_WORD.search(p["text"])]
    distant.sort(key=lambda p: (-len(METHOD_WORD.findall(p["text"])), abs(p["paragraph_number"] - number)))
    chosen = sorted([*near, *distant[:3]], key=lambda p: p["paragraph_number"])
    citation = {"id": f"P{number}:{bounds[0]}", "quote": sentence,
                "position": {**{key: current[key] for key in ("paragraph_number", "pdf_page", "section")
                                if key in current}, "char_start": bounds[0], "char_end": bounds[1],
                             "marker_char_start": target["marker_char_start"],
                             "marker_char_end": target["marker_char_end"]}}
    evidence = [citation] if complete else []
    for paragraph in chosen:
        for passage in passages(paragraph):
            if passage["id"] != citation["id"] and (paragraph["paragraph_number"] == number or
                    METHOD_WORD.search(passage["quote"])):
                if (not complete and sentence.endswith((",", "，")) and current.get("pdf_page") is not None
                        and paragraph.get("pdf_page") == current["pdf_page"]
                        and paragraph["paragraph_number"] == number + 1 and passage["position"]["char_start"] == 0
                        and CONTINUATION.match(passage["quote"])):
                    passage["continues_citation"] = True
                evidence.append(passage)
    if not evidence or not (force or any(METHOD_WORD.search(p["quote"]) for p in evidence)):
        return None
    return {"citing_title": item["citing_title"], "anchor": item["anchor"], "anchor_names": names,
            "target_marker": marker, "verified_references": reference["matched_entries"],
            "citation": citation, "passages": evidence, "paragraphs": [
                {key: p[key] for key in ("paragraph_number", "text", "section") if key in p} for p in chosen]}


def validate_verdict(result, item):
    nature, choice, component, reason = (result[key] for key in ("nature", "passage_id", "component", "reason"))
    if not isinstance(reason, str) or not reason.strip() or nature not in ("ADOPT", "EXTEND", "NONE"):
        raise ValueError("SCHEMA_FIELDS")
    if nature == "NONE":
        if choice is not None or component != "":
            raise ValueError("SCHEMA_FIELDS")
        return result
    passage = next((p for p in item["passages"] if p["id"] == choice), None)
    if passage is None or not isinstance(component, str) or not 3 <= len(compact(component)) <= 140:
        raise ValueError("SCHEMA_FIELDS")
    quote, citation = passage["quote"], item["citation"]["quote"]
    if not exact_in(component, quote):
        raise ValueError("QUOTE_NOT_EXACT_SUBSTRING")
    if LIMITATION.search(quote) or COMPARISON.search(quote) or RESOURCE_ONLY.search(quote):
        raise ValueError("CONTEXT_ACTION_UNQUALIFIED")
    # A separate action must carry an explicit link through the method name or
    # the same component. Proximity by itself cannot establish attribution.
    if choice != item["citation"]["id"] and not (passage.get("continues_citation") or
            compact(component) in compact(citation) or
            any(name in compact(quote) for name in item["anchor_names"])):
        raise ValueError("CONTEXT_LINK_UNVERIFIED")
    return result


def decode(raw, item):
    return validate_verdict(as_object(raw, FIELDS), item)
