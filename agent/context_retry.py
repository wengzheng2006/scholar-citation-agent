"""Recognize completed-looking runs whose citation source failed before screening."""

from pathlib import Path
import json
from shutil import copy2
from tempfile import mkdtemp


NO_CONTEXT_FULLTEXT = "NO_CONTEXT_FULLTEXT"


def source_interrupted(source):
    attempts = source.get("attempts", [source])
    if not attempts:
        return False
    return any(attempt.get("status") in {"FAILED", "PARTIAL"}
               and (attempt.get("http") in {None, 408, 429} or (attempt.get("http") or 0) >= 500)
               for attempt in attempts)


def citation_status(providers, pool_size):
    """An empty candidate pool is not sufficient evidence for an empty index."""
    if not providers:
        return "UNKNOWN", "缺少索引覆盖记录，无法确认引用数量。"
    labels = {"openalex": "OpenAlex", "semantic_scholar": "Semantic Scholar"}
    failed = [labels.get(name, name) for name, p in providers.items() if p.get("status") != "COMPLETE"]
    if failed:
        names = "、".join(failed)
        if not pool_size and all(p.get("status") == "FAILED" for p in providers.values()):
            return "FAILED", f"{names} 获取失败，引用数量未知。"
        return "PARTIAL", f"{names} 获取不完整，仅展示已取得的记录。"
    if pool_size:
        return "AVAILABLE", f"区间内有 {pool_size} 篇去重候选。"
    if any(p.get("unusable_records") or p.get("missing_publication_date") for p in providers.values()):
        return "UNKNOWN", "部分记录缺少有效元数据，无法确认区间内是否有引用。"
    if any(p.get("eligible", p.get("retrieved")) for p in providers.values()):
        return "FILTERED", "索引有记录，筛选后没有合格候选。"
    if any(p.get("retrieved") is None for p in providers.values()):
        return "UNKNOWN", "索引记录数未知。"
    return "EMPTY", "已查索引在指定引用区间内未发现引用记录。"


def missing_context_works(coverage, sources):
    return [key for key, row in coverage.items()
            if row.get("stop_reason") not in {"QUOTA_REACHED", "BUDGET_LIMIT"}
            and (row.get("retry_index") or source_interrupted(sources.get(key, {})))]


def pending_context_works(work):
    discovery = work / "discovery"
    try:
        coverage = json.loads((discovery / "coverage.json").read_bytes())
        sources = json.loads((discovery / "context-sources.json").read_bytes())
    except FileNotFoundError:
        return []
    return missing_context_works(coverage, sources)


def retry_message(works):
    return f"有 {len(works)} 篇代表作的引用来源中断且尚未达标。可继续调查补取缺页，或用现有资料生成阶段报告。"


def archive_context_attempt(output):
    history = output / "context-retry-history"
    history.mkdir(exist_ok=True)
    archive = Path(mkdtemp(prefix="attempt-", dir=history))
    for relative in ("pipeline.json", "call-budget.json", "W-09/source-coverage.json", "W-09/selection.json", "W-09/discovery/context-sources.json",
                     "W-09/discovery/coverage.json", "W-09/discovery/fragment-screening.jsonl",
                     "W-09/discovery/screened-queue.json", "W-09/discovery/keyword-statistics.json",
                     "W-09/discovery/acquisition.json", "W-09/discovery/decisions.jsonl",
                     "W-09/discovery/evidence-table.jsonl",
                     "W-11/report.html", "W-11/coverage.json"):
        source = output / relative
        if source.is_file():
            target = archive / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            copy2(source, target)
