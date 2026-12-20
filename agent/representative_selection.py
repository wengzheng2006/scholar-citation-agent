"""Recommend eligible works while preserving the catalog and manual selection order."""
import json
import re
from collections import Counter
from pathlib import Path

from .investigation_intent import contains, interpret, normalize
from .topic_relevance import rank_representatives


GOLD_PAPERS = Path(__file__).resolve().parents[1] / "data/representatives/gold-papers.json"

# Only discard generic survey phrasing. Any remaining subject or identifier
# keeps the existing topic-based recommendation, even if we don't recognize it.
GENERAL_TERMS = re.compile(
    r"上海交通大学|俞凯|教授|老师|先生|学术|研究|代表作|代表性|成果|论文|贡献|影响力?|"
    r"重要|著名|知名|高声望|学者|团队|后续|同行|评价|引用|被引|正向|正面|肯定|认可|"
    r"方法|采用|扩展|应用|资源|复用|借鉴|启发|情况|证据|哪些|如何|获得|受到|"
    r"重点|综合|全面|整体|总体|主要|关注|侧重|调研|调查|分析|了解|展示|总结|具有|国际|"
    r"请|帮我|希望|一下|的|了|与|及|和|对|从|在|有|[\W_]+|"
    r"\b(?:kai yu|academic|scholarly|research|impact|influence|citations?|positive|"
    r"overall|general|survey|overview|of|on|the|and|adoption|extension|reuse|praise)\b"
)


def gold_order(works, teacher_id, *, only_gold=False):
    library = json.loads(GOLD_PAPERS.read_text(encoding="utf-8"))
    priority = {p["openalex_id"]: i for i, p in enumerate(library.get(teacher_id, []))}

    def position(work):
        # The catalog may select a different publication version as the main ID.
        ids = [work["id"], *work["version_work_ids"]]
        return min(priority.get(wid.rsplit("/", 1)[-1], len(priority)) for wid in ids)

    if only_gold:
        works = [w for w in works if position(w) < len(priority)]
    return sorted(works, key=position)


def work_id(work):
    return work["id"].rsplit("/", 1)[-1]


def citation_filter(work, scope):
    start = f",from_publication_date:{scope['citing_from']}" if scope.get("citing_from") else ""
    ids = "|".join(wid.rsplit("/", 1)[-1] for wid in work["version_work_ids"])
    return f"cites:{ids}{start},to_publication_date:{scope['citing_to']}"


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


def recommend(works, scope, focus, discovery, *, probe=None, openalex_only=True, teacher_id="A5043098653",
              preview_gold=None):
    """Counts are eligibility checks, never sort keys. Keep named works visible on a miss."""
    asked = scope.get("representative_ids")
    count = scope["representative_count"]
    targeted = bool(focus.get("research_directions")) or any(w["named"] for w in works)
    fallback_ids = set()
    if asked:
        works = specified(works, asked)
    elif preview_gold and focus.get("research_directions"):
        # Probe keyword matches first. Only unused slots reach the fallback papers.
        matches = [w for w in works if w["named"] or w.get("topic_score")]
        matched_ids = {work_id(w) for w in matches}
        fallback = [w for w in preview_gold if work_id(w) not in matched_ids]
        fallback_ids = {work_id(w) for w in fallback}
        works = matches + fallback
    elif preview_gold:
        targeted = False
        gold_ids = {work_id(w) for w in preview_gold}
        works = [*preview_gold, *(w for w in works if work_id(w) not in gold_ids)]
    elif not targeted and not GENERAL_TERMS.sub("", normalize(focus.get("question", ""))):
        works = gold_order(works, teacher_id)
    result, warnings = [], []
    checked = 0
    for work in works:
        key = work_id(work)
        goal = discovery.get("target_overrides", {}).get(key, discovery.get("target_per_work", 1))
        if not asked and targeted and key not in fallback_ids and not (work["named"] or work.get("topic_score")):
            continue
        # Never infer a merged work's total from just its published version.
        total = work.get("cited_by_count") if len(work["version_work_ids"]) == 1 else None
        low = openalex_only and total is not None and total < goal
        if not asked and low:
            if work["named"]:
                warnings.append(f"《{work['display_name']}》在当前范围内可能无法满足 {goal} 篇目标，可手动选择。")
            continue
        if probe:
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
    added = sum(work_id(w) in fallback_ids for w in result)
    if added:
        warnings.append(f"符合关键词或题名的推荐作品不足，已补充 {added} 篇其他代表作，供您选择。")
    if not result and targeted and not any(w["named"] or w.get("topic_score") for w in works):
        warnings.append("没有作品命中关键词或题名。请调整关键词，或搜索并手动指定代表作。")
    elif len(result) < count:
        warnings.append(f"当前条件下仅推荐 {len(result)}/{count} 篇。可扩大范围、降低每篇目标或手动指定作品。")
    return result, warnings
