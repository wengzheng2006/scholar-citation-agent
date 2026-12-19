"""Recognize completed-looking runs whose citation source failed before screening."""

from pathlib import Path
import json
from shutil import copy2
from tempfile import mkdtemp


NO_CONTEXT_FULLTEXT = "NO_CONTEXT_FULLTEXT"


def source_interrupted(source):
    return any(attempt.get("status") == "FAILED"
               and (attempt.get("http") in {None, 408, 429} or (attempt.get("http") or 0) >= 500)
               for attempt in source.get("attempts", []))


def missing_context_works(coverage, sources):
    return [key for key, row in coverage.items()
            if row.get("pool_size")
            and row.get("fragment_screening", {}).get("NO_CONTEXT") == row["pool_size"]
            and row.get("stop_reason") not in {"QUOTA_REACHED", "BUDGET_LIMIT"}
            and source_interrupted(sources.get(key, {}))]


def pending_context_works(work):
    discovery = work / "discovery"
    try:
        coverage = json.loads((discovery / "coverage.json").read_bytes())
        sources = json.loads((discovery / "context-sources.json").read_bytes())
    except FileNotFoundError:
        return []
    return missing_context_works(coverage, sources)


def retry_message(works):
    return f"有 {len(works)} 篇代表作的候选因引用片段来源暂时不可用而无法初筛。继续任务将从引用检索阶段补查。"


def archive_context_attempt(output):
    history = output / "context-retry-history"
    history.mkdir(exist_ok=True)
    archive = Path(mkdtemp(prefix="attempt-", dir=history))
    for relative in ("pipeline.json", "call-budget.json", "W-09/discovery/context-sources.json",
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
