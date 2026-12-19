"""Compare review orders on frozen queues without network, inference or task writes."""
import argparse
import hashlib
import json
from pathlib import Path

from .investigation_intent import interpret
from .positive_discovery import LEVEL_PRIORITY
from .review_priority import DEFAULT_PRIORITY, effective_priority, sort_reviews
from .survey import abstract_excerpt
from .topic_relevance import anchor_names, pool_topics
from .llm.fragment_links import reference_hints


def baseline(rows, records, focus):
    """Reproduce the three keys and tie breaks in 19c06da on the same candidates."""
    def key(row):
        pid = row["work"]["id"].rstrip("/").rsplit("/", 1)[-1]
        record = records[row["anchor_key"], pid]
        text = (row["work"]["display_name"] + " " + row["fragment_quote"]).casefold()
        scores = {"prestige": LEVEL_PRIORITY[row["screening_level"]],
                  "keywords": sum(t in text for t in {v.strip().casefold() for v in focus.get("research_directions", [])}),
                  "citation_types": int((record.get("evidence") or {}).get("label") in focus.get("citation_types", []))}
        return (*(-scores[k] for k in effective_priority(focus)), bool(row.get("context_recovery")), row["discovery_rank"])
    return sorted(rows, key=key)


def replay(work, focus=None):
    d = work / "discovery"
    paths = [work / "selection.json", *(d / name for name in (
        "ranked.json", "screened-queue.json", "fragment-screening.jsonl", "positive-evidence.jsonl", "decisions.jsonl"))]

    def hashes():
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

    before = hashes()
    selection, ranked, queues = [json.loads(p.read_bytes()) for p in paths[:3]]
    if focus is None:
        focus = selection.get("focus", {})
    effective_priority(focus)
    analysis = interpret(focus)
    targets = {r["key"]: {**r["anchor"], "publication_date": r.get("publication_date", "")}
               for r in selection["representatives"]}
    screening, positive, decisions = ([json.loads(line) for line in p.read_bytes().splitlines() if line] for p in paths[3:])
    records = {(r["anchor_key"], r["paper_id"]): r for r in screening}
    for (anchor, _), record in records.items():
        if "reference_hints" not in record and record.get("verdict") == "FRAGMENT_POSITIVE":
            record["reference_hints"] = reference_hints(targets[anchor], record["fragments"])
    known = {(r["anchor_key"], r["work_id"]) for r in positive}
    reviewed = {(r["anchor_key"], r["work_id"]) for r in decisions} | known
    results = []
    for anchor, queue in queues.items():
        if not queue:
            continue
        pool = ranked[anchor]
        raw = {r["work"]["id"].rstrip("/").rsplit("/", 1)[-1]: r for r in pool}
        rows = []
        for saved in queue:
            pid = saved["paper_id"]
            record = records[anchor, pid]
            fragment = saved.get("fragment_quote") or ""
            if fragment and not any(fragment in text for text in record["fragments"].values()):
                raise ValueError(f"引句与存档不符 {anchor}/{pid}")
            rows.append({**raw[pid], "paper_id": pid, "screening_level": saved["level"],
                         "fragment_quote": fragment, "context_recovery": saved.get("context_recovery")})
        stats, hints = pool_topics(pool, records, analysis, anchor_names(targets[anchor]), abstract_excerpt)
        if len({r["paper_id"] for r in rows}) != len(rows):
            raise ValueError("重复候选")
        priority = focus.get("priority", DEFAULT_PRIORITY)
        for first in priority:
            prefs = {**focus, "priority": [first, *(k for k in priority if k != first)]}
            order = effective_priority(prefs)
            if order[0] != first:
                continue
            old = [r["paper_id"] for r in baseline(rows, records, prefs)]
            new = [dict(r) for r in rows]
            sort_reviews(new, records, prefs, LEVEL_PRIORITY, hints)
            ids = [r["paper_id"] for r in new]
            if set(old) != set(ids):
                raise ValueError("候选集合发生变化")

            def metrics(pids):
                head = pids[:5]
                return {"top5": head, "unknown": sum((anchor, p) not in reviewed for p in head),
                        "known_positive": sum((anchor, p) in known for p in head),
                        "preferred_type": sum(hints[p]["screening_label"] in prefs.get("citation_types", []) for p in head),
                        "core_in_positive": sum(any(
                            h["category"] == "CORE" and any(loc.startswith("fragment:") for loc in h["locations"])
                            for h in hints[p]["keyword_hits"]) for p in head)}

            results.append({"anchor": anchor, "order": order, "count": len(ids),
                            "moved": sum(x != y for x, y in zip(old, ids)),
                            "replaced_top5": len(set(old[:5]) - set(ids[:5])),
                            "before": metrics(old), "after": metrics(ids), "statistics": stats,
                            "papers": [{"id": p, "title": raw[p]["work"]["display_name"],
                                        "level": raw[p]["screening_level"], "old": old.index(p) + 1, "new": i,
                                        "historical_status": "confirmed" if (anchor, p) in known else (
                                            "reviewed_without_positive" if (anchor, p) in reviewed else "unknown"),
                                        "reason": hints[p]} for i, p in enumerate(ids, 1)]})
    if hashes() != before:
        raise ValueError("回放期间源文件发生变化")
    return {"source": str(work), "input_sha256": before, "focus": focus, "analysis": analysis,
            "mode": "offline rules, frozen candidates, 19c06da vs current", "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="历史 W-09 目录")
    parser.add_argument("output", type=Path, help="独立的新 JSON 文件")
    parser.add_argument("--focus", type=Path, help="可选的 focus 对象，默认沿用历史偏好")
    args = parser.parse_args()
    root = args.work.resolve().parent
    if root.name == "output":
        root = root.parent
    if args.output.resolve().is_relative_to(root):
        parser.error("输出必须放在历史调查目录之外")
    result = replay(args.work, json.loads(args.focus.read_bytes()) if args.focus else None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    for row in result["results"]:
        print(row["anchor"], row["order"], row["count"], row["moved"], row["replaced_top5"])


if __name__ == "__main__":
    main()
