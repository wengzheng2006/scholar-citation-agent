"""Resolve a citation marker against its bibliography and local wording."""

import re
import unicodedata


NUMERIC = re.compile(r"\[\s*\d{1,3}(?:\s*[,;–—-]\s*\d{1,3})*\s*\]")
GROUP = re.compile(r"\([^()\n]{3,320}\)|\[[^\[\]\n]{3,320}\]")
REF_YEAR = r"(?:19|20)\d{2}[a-z]?"


def compact(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def numbers(marker):
    found = set()
    for part in re.split(r"[,;]", marker.strip("[]")):
        values = [int(v) for v in re.split(r"[–—-]", part)]
        found.update(range(values[0], values[-1] + 1))
    return found


def reference_version(entry, anchor):
    text = entry["text"].casefold()
    for doi in anchor.get("dois", []):
        if doi.casefold() in text:
            return f"DOI:{doi}"
    for av in anchor.get("arxiv", []):
        if av.casefold() in text:
            return f"arXiv:{av}"
    return "arXiv（条目未标公开标识）" if "arxiv preprint" in text else "条目未声明版本"


def target_entries(entries, anchor):
    titles = [compact(t) for t in [anchor["title"], *anchor.get("alternative_titles", [])]]
    identifiers = [*anchor.get("dois", []), *anchor.get("arxiv", [])]
    return [e for e in entries if any(i.casefold() in e["text"].casefold() for i in identifiers)
            or any(len(title) >= 26 and title in compact(e["text"]) for title in titles)]


def citation_spans(paragraph, style, targets, entries, anchor):
    text = paragraph["text"]
    if style == "NUMBERED":
        by_number = {e["number"]: e for e in entries}
        matched = {e["number"] for e in targets}
        intervals = [m.span() for m in NUMERIC.finditer(text)]
        if entries[0]["text"].startswith(("1.", "1)")):
            intervals.extend((lo, hi) for lo, hi in paragraph.get("superscript_citations", ())
                             if lo > 0 and (text[lo - 1].isalpha() or text[lo - 1] == ")"))
        for lo, hi in sorted(intervals):
            group = numbers(text[lo:hi])
            if group & matched:
                yield lo, hi, [by_number.get(n) for n in sorted(group)], False
        return
    if not anchor["surname"]:
        return
    surname = re.escape(anchor["surname"])
    by_surname = [e for e in entries if e["first_surname"] == anchor["surname"].casefold() or e in targets]
    lead = re.compile(rf"\b{surname}(?:\s+(?:et\s+al\.?|and\s+[A-Z][\w-]+))?\s*,?\s*(?:\(\s*)?({REF_YEAR})(?:\s*\))?", re.I)
    for marker in lead.finditer(text):
        year = marker[1].lower()
        hit = [e for e in by_surname if year in e["years"]]
        if not any(e in targets for e in hit):
            continue
        group = next((g for g in GROUP.finditer(text) if g.start() <= marker.start() < g.end()), None)
        if group and group.end() >= marker.end() and (re.search(REF_YEAR, group[0]) or ";" in group[0]):
            others = [e for e in entries if e not in hit and e["first_surname"] and any(
                re.search(rf"\b{re.escape(e['first_surname'])}\b[^;]{{0,42}}\b{re.escape(y)}\b", group[0], re.I)
                for y in e["years"])]
            unresolved = [None] if len(re.findall(REF_YEAR, group[0], re.I)) > 1 and not others else []
            yield group.start(), group.end(), hit + others + unresolved, False
        else:
            narrative = match_parenthetic_year(marker[0])
            yield marker.start(), marker.end(), hit, narrative


def match_parenthetic_year(marker):
    return bool(re.search(r"\(\s*" + REF_YEAR + r"\s*\)$", marker, re.I))


def context_span(text, start, end):
    # Sentence breaks require whitespace followed by uppercase. This leaves et al. intact before years.
    stops = [m.end() for m in re.finditer(r"[!?]\s+|(?<!\bet al)\.\s+(?=[A-Z])", text)]
    return max([0, *[s for s in stops if s <= start]]), min([len(text), *[s for s in stops if s > end]])


def decide(text, start, end, refs, anchor, narrative):
    if len(refs) > 1:
        return "AMBIGUOUS", "COCITATION_REQUIRES_SEMANTIC_SCOPE"
    if not refs or refs[0] is None:
        return "UNRESOLVED", "MISSING_REFERENCE_ENTRY"
    lo, hi = context_span(text, start, end)
    left = text[max(lo, start - 64):start]
    right = text[end:min(hi, end + 64)]
    aliases = [compact(x) for x in anchor.get("aliases", []) if len(compact(x)) >= 4]
    if any(compact(left).endswith(a) or compact(right).startswith("in" + a) or compact(right).startswith(a) for a in aliases):
        return "ATTRIBUTED", "TARGET_EXPLICIT_ADJACENT_TO_MARKER"
    if narrative and re.match(r"\s*(?:propos|introduc|present|us(?:e|ing)|evaluat|show|report|demonstrat|observ|develop|train|argu|found|find|extend|describ|estimat|defin|provid|compar)", right, re.I):
        return "ATTRIBUTED", "CITING_AUTHOR_IS_EXPLICIT_SUBJECT"
    if re.search(r"\b(?:reproduced|reproduction of|replicated)\b.{0,48}\b(?:model\s+from|method\s+from)\s*$", left, re.I):
        return "AMBIGUOUS", "NAMED_REPRODUCTION_OBJECT_NEEDS_REVIEW"
    if aliases and any(a in compact(left[-42:]) for a in aliases) and not re.search(r"[;:]|\]\s+and\s+", left[-42:]):
        return "ATTRIBUTED", "TARGET_IN_LOCAL_CLAUSE"
    return "AMBIGUOUS", "BIBLIOGRAPHY_MATCH_WITH_WEAK_SEMANTIC_LINK"


def attribute(parsed, anchor, *, classify_scope=True):
    targets = target_entries(parsed["entries"], anchor)
    hits = []
    for para in parsed["body"] if targets else []:
        text = para["text"]
        seen = set()
        for start, end, refs, narrative in citation_spans(para, parsed["style"], targets, parsed["entries"], anchor):
            if (start, end) in seen:
                continue
            seen.add((start, end))
            lo, hi = context_span(text, start, end)
            qstart, qend = max(lo, start - 320), min(hi, end + 320)
            scope = {}
            if classify_scope:
                decision, reason = decide(text, start, end, refs, anchor, narrative)
                scope = {"attribution": decision, "reason": reason}
            hits.append({"marker": text[start:end], "quote": text[qstart:qend], **scope, "ref_entries": refs,
                         "matched_references": [reference_version(e, anchor) for e in refs if e in targets],
                         "location": {"paragraph_number": para["paragraph_number"], "char_start": qstart, "char_end": qend,
                                      "marker_char_start": start, "marker_char_end": end}})
    return targets, hits
