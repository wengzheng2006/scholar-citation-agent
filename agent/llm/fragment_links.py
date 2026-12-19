"""Paper-local reference hints. Fragment IDs do not imply reading order."""
import re
from collections import defaultdict


NUMBER = re.compile(r"\[\s*(\d{1,4})\s*\]")
NAME = re.compile(r"(?<![\w-])([A-Z][A-Za-z0-9_-]{2,})\s*[(（]?\s*$")
GAP = re.compile(r"^\s*(?:following|according to|based on|as in|沿用|遵循|按照)\b", re.I)
ACTION = re.compile(r"\b(?:we|our (?:method|model|approach)|this (?:work|paper))\b|我们|本文", re.I)


def reference_hints(target, fragments):
    """Collect explicit name-marker pairs before resolving indirect mentions."""
    surname = (target.get("surname") or "").strip()
    year = (target.get("publication_date") or "")[:4]
    names = {v.strip().casefold() for v in [target.get("title", ""), *target.get("aliases", []),
                                   *target.get("alternative_titles", [])] if v and len(v.strip()) >= 3}
    author = None
    if surname and year.isdigit() and len(year) == 4:
        author = re.compile(r"(?<![a-z])" + re.escape(surname) +
                            r"(?:\s+et\s+al\.?|\s*等)?\s*[,，]?\s*[(（]?\s*(" +
                            year + r"[a-z]?)(?![a-z0-9])", re.I)
    support, competing, mentions = defaultdict(set), defaultdict(set), defaultdict(set)
    issues = defaultdict(list)
    years = set()
    for ref, text in fragments.items():
        if text.strip().startswith(("…", "...")) or text.strip().endswith(("…", "...")):
            issues[ref].append("ellipsis")
        if any(text.count(a) != text.count(b) for a, b in ("()", "[]", "（）")):
            issues[ref].append("unbalanced")
        for pattern in (NUMBER, author):
            if pattern is None:
                continue
            for match in pattern.finditer(text):
                token = match[1].lower()
                if pattern is author:
                    years.add(token)
                    marker = f"{surname} {token}"
                    tail = text[match.end():]
                    lead = text[:match.start()].strip().rstrip("(（").strip()
                    if (GAP.fullmatch(lead) and "unbalanced" in issues.get(ref, ())
                            and not re.search(r"[)）]", tail)
                            and not ACTION.search(tail) and not re.search(r"[.!?。！？]\s*\S", tail)):
                        issues[ref].append("missing_action_after_broken_citation")
                else:
                    marker = f"[{token}]"
                mentions[marker].add(ref)
                prefix = text[:match.start()].rstrip().rstrip("(（").rstrip()
                if any(re.search(r"(?<![\w-])" + re.escape(name) + r"$", prefix.casefold()) for name in names):
                    support[marker].add(ref)
                elif (name := NAME.search(prefix)) and sum(c.isupper() for c in name[1]) >= 2:
                    competing[marker].add(name[1])

    links = {}
    for marker, refs in mentions.items():
        if marker.startswith("[") and not support[marker]:
            continue
        row = {"mentions": sorted(refs), "named_in": sorted(support[marker])}
        if competing[marker]:
            row["other_names"] = sorted(competing[marker])
        if marker == f"{surname} {year}" and len(years) > 1:
            row["ambiguous_year"] = True
        links[marker] = row
    return {"markers": links, "damage": dict(issues)}
