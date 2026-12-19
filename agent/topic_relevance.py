"""Pool-specific keyword statistics and auditable review hints. No evidence decisions."""
import math
import re
from collections import Counter
from functools import lru_cache

from .investigation_intent import contains, normalize, pattern

GOAL_LABELS = {
    "METHOD_BORROWING": {"ADOPT", "IMPLEMENTED_INSPIRATION"},
    "METHOD_EXTENSION": {"EXTEND"},
    "RESOURCE_REUSE": {"RESOURCE_REUSE"},
    "APPLICATION_TRANSFER": {"ADOPT", "EXTEND", "RESOURCE_REUSE"},
    "POSITIVE_EVALUATION": {"PRAISE"},
}
ACTION = re.compile(r"\b(?:adopt|borrow|follow|adapt|reuse|incorporat|integrat|implement|extend|build on|based on)\w*\b", re.I)
OBJECT = re.compile(r"\b(?:module|strategy|architecture|encoder|decoder|graph|linking|auxiliary task|component|design|approach|method)s?\b", re.I)
EXCLUDE = re.compile(r"\b(?:not|never|no|unlike|without|instead of|baseline|benchmark|compar\w*|base model|learning rate|batch size|hyperparameters?)\b", re.I)


def positive_fragments(record):
    if record.get("verdict") != "FRAGMENT_POSITIVE":
        return {}
    fragments = record.get("fragments", {})
    statuses = record.get("fragment_statuses", {})
    if statuses:
        return {ref: text for ref, text in fragments.items() if statuses.get(ref) == "POSITIVE"}
    evidence = record.get("evidence") or {}
    return {evidence.get("fragment_id") or "quote": evidence["quote"]} if evidence.get("quote") else {}


@lru_cache(maxsize=512)
def _patterns(terms):
    return [pattern(key) for term in terms if (key := normalize(term))]


def matches(groups, text):
    if not groups or not text:
        return set()
    value = normalize(text)
    return {i for i, g in enumerate(groups) if any(p.search(value) for p in _patterns(tuple(g["terms"])))}


def document(groups, title, abstract="", fragments=None):
    return {"title": matches(groups, title), "abstract": matches(groups, abstract),
            **{"fragment:" + ref: matches(groups, text) for ref, text in (fragments or {}).items()}}


def statistics(groups, docs):
    counts = Counter(i for doc in docs for i in set().union(*doc.values()))
    n = len(docs)
    return {"documents": n, "terms": [
        {"concept": g["originals"][0], "df": counts[i],
         "idf": round(min(2.0, 1 + math.log((n + 1) / (counts[i] + 1))), 6)}
        for i, g in enumerate(groups)]}


def score(groups, stats, doc, *, representative=False):
    # Use each concept once at its strongest location, including repeated aliases.
    title, abstract = (3, 2) if representative else (1, 0.5)
    weights = {"title": title, "abstract": abstract}
    core = general = 0
    hits = []
    for i, group in enumerate(groups):
        locations = [key for key, ids in doc.items() if i in ids]
        if not locations:
            continue
        term = stats["terms"][i]
        value = term["idf"] * max(weights.get(k, 3) for k in locations)
        if group["category"] == "GENERAL":
            value *= 0.25
            general += value
        else:
            core += value
        hits.append({"concept": term["concept"], "category": group["category"], "locations": locations,
                     "before_cap": round(value, 6)})
    return round(core + min(1, general), 6), hits


def rank_representatives(works, analysis, excerpt):
    groups = analysis["groups"]
    docs = [document(groups, w["display_name"], excerpt(w)) for w in works]
    stats = statistics(groups, docs)
    for work, doc in zip(works, docs):
        work["topic_score"], work["topic_hits"] = score(groups, stats, doc, representative=True)
    works.sort(key=lambda w: -w["topic_score"])
    return stats


def anchor_names(anchor):
    """Use known names and complete titles, never guessed title fragments."""
    return [v for v in (*anchor.get("aliases", []), anchor.get("title"),
                        *anchor.get("alternative_titles", [])) if v and v.strip()]


def linked_mentions(record):
    """Use only paper-local, intact references as indirect method cues."""
    hints = record.get("reference_hints") or {}
    damage = hints.get("damage", {})
    fragments = record.get("fragments", {})
    markers = hints.get("markers", {})
    # The fragment linker only emits author-year markers for the target author
    # and year. Distinct year suffixes need an explicit name to disambiguate.
    years = [key for key in markers if not key.startswith("[")]
    linked = set()
    for marker, link in markers.items():
        if link.get("other_names") or link.get("ambiguous_year"):
            continue
        named = any(ref in fragments and ref not in damage for ref in link.get("named_in", ()))
        if not named and (marker.startswith("[") or len(years) != 1):
            continue
        linked.update(ref for ref in link.get("mentions", ()) if ref not in damage)
    return linked


def goal_hints(goal, record, aliases):
    kind = goal["kind"]
    label = (record.get("evidence") or {}).get("label")
    if label not in GOAL_LABELS.get(kind, ()):
        return 0, []
    if kind not in {"METHOD_BORROWING", "METHOD_EXTENSION"}:
        return 1, []
    refs = []
    linked = linked_mentions(record)
    for ref, text in positive_fragments(record).items():
        if ((ref in linked or any(contains(text, a) for a in aliases if a))
                and ACTION.search(text) and OBJECT.search(text) and not EXCLUDE.search(text)):
            refs.append(ref)
    return (2 if refs else 0), refs


def pool_topics(rows, records, analysis, aliases, excerpt):
    groups, goal = analysis["groups"], analysis["goal"]
    docs, hints = {}, {}
    for row in rows:
        work = row["work"]
        pid = work["id"].rstrip("/").rsplit("/", 1)[-1]
        record = records[row["anchor_key"], pid]
        docs[pid] = document(groups, work["display_name"], excerpt(work) if groups else "",
                             positive_fragments(record))
        strength, refs = goal_hints(goal, record, aliases)
        hints[pid] = {"goal": goal["kind"], "goal_strength": strength, "method_fragments": refs,
                      "screening_label": (record.get("evidence") or {}).get("label"),
                      "requires_fulltext_verification": True}
    stats = statistics(groups, list(docs.values()))
    for pid, doc in docs.items():
        value, hits = score(groups, stats, doc)
        hints[pid].update(keyword_score=value, keyword_hits=hits)
    return stats, hints
