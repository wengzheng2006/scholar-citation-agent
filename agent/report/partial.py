"""Offline reports read the current checkpoint without advancing the survey."""
import re
from collections import Counter
from datetime import datetime
from tempfile import TemporaryDirectory
from pathlib import Path

from ..llm.evaluate import read_json, read_jsonl


def checkpoint_data(directory, partial):
    """Use the assembled table if available, otherwise only the active batch plan."""
    from ..positive_discovery import discovery_evidence, positive_passage

    path = directory / "progress.json"
    progress = read_json(path) if path.is_file() else {}
    if partial["stage"] == "select":
        return [], [], {}
    phase = progress.get("phase")
    if phase == "screening":
        partial["screening"] = progress.get("screening_counts", {})
        return [], [], {}
    if phase != "batches":
        return None
    key = progress["batch_key"]
    if not re.fullmatch(r"[0-9a-f]{20}", key):
        raise ValueError("当前检索批次标识无效。")
    batches = directory / "batches" / key
    if not batches.resolve().is_relative_to(directory.resolve()):
        raise ValueError("当前检索批次目录无效。")
    records, acquisition, stats = [], [], {}
    counts = Counter()
    screening = directory / "fragment-screening.jsonl"
    if screening.exists():
        counts.update(r["anchor_key"] for r in read_jsonl(screening) if r["verdict"] == "FRAGMENT_POSITIVE")
    for anchor, target in progress["targets"].items():
        if not re.fullmatch(r"W[0-9]+", anchor):
            raise ValueError("代表作编号无效。")
        rows, positive, located = [], set(), 0
        for path in sorted(batches.glob(anchor + "-*.json")):
            batch = read_json(path)
            rows.extend(batch["acquisition"])
            located += batch["located"]
            for decision in batch["decisions"]:
                if positive_passage(decision):
                    records.append(discovery_evidence(decision))
                    positive.add(decision["work_id"])
        acquisition.extend(rows)
        stats[anchor] = dict(pool_size=progress["pool_sizes"][anchor], papers_selected=len(rows),
                             fragment_screening={"FRAGMENT_POSITIVE": counts[anchor]},
                             fulltexts=sum(r["fulltext"]["status"] == "FULLTEXT" for r in rows),
                             located=located, positive_papers=len(positive), target_positive_papers=target,
                             stop_reason="INTERRUPTED")
    return records, acquisition, stats


def generate(output):
    from run import reserve_output
    from ..context_retry import pending_context_works
    from .survey import build

    root = Path(output).resolve()
    path = root / "pipeline.json"
    if not path.is_file():
        raise ValueError("尚无调查断点，请先启动调查。")
    work = root / "W-09"
    target = root / "W-11-partial"
    if not all(p.resolve().is_relative_to(root) for p in (work, target, work / "discovery")):
        raise ValueError("任务目录无效。")
    with reserve_output(root):
        state = read_json(path)
        if state.get("mode") != "directed":
            raise ValueError("仅支持定向调查。")
        # An acquired output lock means a lingering 'running' checkpoint is interrupted.
        if state.get("status") not in {"paused", "failed", "running", "ready"} and not (
                state.get("status") == "completed" and pending_context_works(work)):
            raise ValueError("请在任务中断或暂停后生成阶段报告。")
        info = {"stage": state.get("current"), "completed": state.get("completed", []),
                "message": state.get("message"), "generated": datetime.now().isoformat(timespec="seconds")}
        with TemporaryDirectory(dir=root, prefix="partial-") as temp:
            dest = Path(temp)
            build(work, dest, partial=info)
            target.mkdir(exist_ok=True)
            # Publish the HTML last, after all of its local attachments are ready.
            for file in sorted(dest.iterdir(), key=lambda f: f.name == "report.html"):
                file.replace(target / file.name)
    return target / "report.html"
