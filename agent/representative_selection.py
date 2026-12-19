"""Rank works by subject only, then check whether the requested survey is feasible."""
import re
from collections import Counter
from datetime import date, timedelta

from .investigation_intent import contains, interpret, normalize
from .topic_relevance import rank_representatives


def work_id(work):
    return work["id"].rsplit("/", 1)[-1]


def citation_filter(work, scope):
    # The citation pipeline already excludes same-day records.
    first = (date.fromisoformat(work["publication_date"]) + timedelta(days=1)).isoformat()
    start = max(first, scope.get("citing_from", first))
    ids = "|".join(wid.rsplit("/", 1)[-1] for wid in work["version_work_ids"])
    return f"cites:{ids},from_publication_date:{start},to_publication_date:{scope['citing_to']}"


def rank(works, focus, analysis, excerpt):
    """Keep the stable availability/date order within each relevance tie."""
    if focus.get("research_directions"):
        groups = (analysis or interpret(focus))["groups"]
        # A broad descriptor alone should not tie with a specific research topic.
        # Keep the original analysis unchanged for downstream citation screening.
        broad = {"benchmark", "benchmarks", "cross domain", "dataset", "datasets"}
        if any(normalize(g["originals"][0]) not in broad for g in groups):
            groups = [{**g, "category": "GENERAL"} if normalize(g["originals"][0]) in broad else g
                      for g in groups]
        rank_representatives(works, {"groups": groups}, excerpt)
    question = focus.get("question", "")
    terms = [question, *focus.get("research_directions", [])]
    aliases = {}
    for work in works:
        title = work["display_name"]
        prefix, sep, _ = title.partition(":")
        if sep and re.fullmatch(r"[A-Za-z][\w-]{2,39}", prefix.strip()):
            aliases[work_id(work)] = normalize(prefix)
    counts = Counter(aliases.values())
    for work in works:
        title = work["display_name"]
        alias = aliases.get(work_id(work))
        work["named"] = any(contains(text, work_id(work)) or contains(text, title)
                            or (alias and counts[alias] == 1 and contains(text, alias))
                            for text in terms if text)
    works.sort(key=lambda w: not w["named"])


def specified(works, ids):
    by_id = {wid.rsplit("/", 1)[-1]: work for work in works for wid in work["version_work_ids"]}
    missing = set(ids) - by_id.keys()
    if missing:
        raise ValueError(f"指定的代表作不在该教师及年份范围内: {sorted(missing)}。")
    result = [by_id[wid] for wid in ids]
    if len({w["id"] for w in result}) != len(result):
        raise ValueError("指定的代表作包含同一作品的多个版本。")
    return result


def recommend(works, scope, focus, discovery, *, probe=None, openalex_only=True):
    """Counts are eligibility checks, never sort keys. Keep named works visible on a miss."""
    asked = scope.get("representative_ids")
    requested = specified(works, asked) if asked else None
    count = scope["representative_count"]
    targeted = bool(focus.get("research_directions")) or any(w["named"] for w in works)
    result, warnings = [], []
    checked = 0
    for work in requested if requested is not None else works:
        key = work_id(work)
        goal = discovery.get("target_overrides", {}).get(key, discovery.get("target_per_work", 1))
        if not asked and targeted and not (work["named"] or work.get("topic_score")):
            continue
        outside = work["publication_date"] >= scope.get("citing_to", "9999-12-31")
        # Never infer a merged work's total from just its published version.
        total = work.get("cited_by_count") if len(work["version_work_ids"]) == 1 else None
        low = openalex_only and total is not None and total < goal
        if not asked and (outside or low):
            if work["named"]:
                warnings.append(f"《{work['display_name']}》在当前范围内可能无法满足 {goal} 篇目标，可手动选择。")
            continue
        if probe and not outside:
            if checked >= count + 8:
                warnings.append("已达到本次候选预查上限，可调整年份、目标或手动选篇。")
                break
            checked += 1
            available = probe(work)
            work["in_scope"] = available
            if not asked and openalex_only and available is not None and available < goal:
                if work["named"]:
                    warnings.append(f"《{work['display_name']}》区间内仅有 {available} 条候选，可手动选择。")
                continue
        result.append(work)
        if len(result) == count:
            break
    if not result and targeted and not any(w["named"] or w.get("topic_score") for w in works):
        warnings.append("没有作品命中关键词或题名。请调整关键词，或搜索并手动指定代表作。")
    elif len(result) < count:
        warnings.append(f"当前条件下仅推荐 {len(result)}/{count} 篇。可扩大范围、降低每篇目标或手动指定作品。")
    return result, warnings
