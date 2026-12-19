"""Decide whether linked citation fragments warrant downloading a citing paper."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..call_budget import BudgetExceeded
from .anchored import as_object
from .context import CitationClassifier, dump
from .review_queue import POSITIVE
from .fragment_links import reference_hints


PROMPT = Path(__file__).with_name("fragment_screen.prompt.txt")
FRAGMENT_STATUSES = {"POSITIVE", "BACKGROUND", "OTHER_NON_POSITIVE", "UNCERTAIN"}


def decode(raw, item):
    rows = as_object(raw, {"papers"})["papers"]
    papers = {p["paper_id"]: p for p in item["papers"]}
    if not isinstance(rows, list) or len(rows) != len(papers):
        raise ValueError("SCHEMA_FIELDS")
    result = {}
    for row in rows:
        if not isinstance(row, dict) or row.keys() != {"paper_id", "fragment_statuses", "evidence", "reason"}:
            raise ValueError("SCHEMA_FIELDS")
        pid, statuses, evidence, reason = (row[k] for k in ("paper_id", "fragment_statuses", "evidence", "reason"))
        if not isinstance(pid, str) or pid not in papers or pid in result or not isinstance(reason, str) or not reason.strip():
            raise ValueError("SCHEMA_FIELDS")
        fragments = papers[pid]["fragments"]
        hints = papers[pid].get("reference_hints", {})
        broken = {fid for fid, flags in hints.get("damage", {}).items()
                  if "missing_action_after_broken_citation" in flags}
        if (not isinstance(statuses, dict) or statuses.keys() != fragments.keys()
                or any(not isinstance(s, str) or s not in FRAGMENT_STATUSES | POSITIVE for s in statuses.values())):
            raise ValueError("SCHEMA_FIELDS")
        # Some responses use a specific positive label in the status field.
        statuses = {ref: "POSITIVE" if status in POSITIVE else status for ref, status in statuses.items()}
        labels = set(statuses.values())
        if "POSITIVE" in labels:
            if not isinstance(evidence, dict) or evidence.keys() != {"fragment_id", "label", "quote", "binding"}:
                raise ValueError("SCHEMA_FIELDS")
            ref, label, quote, binding = (evidence[k] for k in ("fragment_id", "label", "quote", "binding"))
            if (not all(isinstance(v, str) and v.strip() for v in (ref, label, quote, binding))
                    or statuses.get(ref) != "POSITIVE" or label not in POSITIVE):
                raise ValueError("SCHEMA_FIELDS")
            if quote not in fragments[ref]:
                raise ValueError("QUOTE_NOT_EXACT_SUBSTRING")
        elif evidence is not None:
            raise ValueError("SCHEMA_FIELDS")

        # Check the original response first. A missing predicate cannot be recovered
        # by substituting a background fragment or editing the evidence quote.
        statuses.update(dict.fromkeys(broken, "UNCERTAIN"))
        if evidence and evidence["fragment_id"] in broken:
            row = {**row, "evidence": None, "reason": "引文断裂且缺少明确行为，需补充语境。"}
            statuses = {fid: "UNCERTAIN" if value == "POSITIVE" else value
                        for fid, value in statuses.items()}
        labels = set(statuses.values())
        verdict = ("FRAGMENT_POSITIVE" if "POSITIVE" in labels else
                   "NEEDS_MORE_CONTEXT" if "UNCERTAIN" in labels else
                   "BACKGROUND_ONLY" if labels == {"BACKGROUND"} else "NON_POSITIVE_IN_FRAGMENTS")
        result[pid] = {**row, "fragment_statuses": statuses, "verdict": verdict}
    return result


def requests_for(target, papers):
    """Keep all fragments for each paper together in one request."""
    batch, size = [], 0
    for paper in papers:
        length = len(dump(paper))
        if batch and (len(batch) == 4 or size + length > 14000):
            yield {"target": target, "papers": batch}
            batch, size = [], 0
        batch.append({**paper, "reference_hints": reference_hints(target, paper["fragments"])})
        size += length
    if batch:
        yield {"target": target, "papers": batch}


def screen(output, work, budget):
    """Classify all nonempty inputs before making the download list available."""
    model = CitationClassifier(output / "fragment-model-ledger.jsonl", cache=output / "fragment-model-cache",
                               prompt_path=PROMPT, input_validator=lambda _: None,
                               decoder=decode, budget=budget, max_tokens=2100)
    model.raw_responses = output / "fragment-model-raw.jsonl"
    results = {}
    jobs = []
    for key, (target, papers) in work.items():
        with_context = [p for p in papers if p["fragments"]]
        for paper in papers:
            if not paper["fragments"]:
                results[key, paper["paper_id"]] = {"verdict": "NO_CONTEXT"}
        jobs.extend((key, batch) for batch in requests_for(target, with_context))

    def classify(job):
        key, batch = job
        try:
            decisions = model.classify(batch, run_id=f"fragment:{key}:{batch['papers'][0]['paper_id']}")
            for paper in batch["papers"]:
                decisions[paper["paper_id"]]["reference_hints"] = paper["reference_hints"]
            return key, decisions
        except BudgetExceeded as exc:
            state, reason = "BUDGET_LIMIT", str(exc)
        except (OSError, RuntimeError, ValueError) as exc:
            state, reason = "SCREEN_FAILED", str(exc)
            if len(batch["papers"]) > 1 and reason in {"SCHEMA_FIELDS", "QUOTE_NOT_EXACT_SUBSTRING", "INVALID_JSON"}:
                individual = {}
                for paper in batch["papers"]:
                    _, verdicts = classify((key, {**batch, "papers": [paper]}))
                    individual.update(verdicts)
                return key, individual
        return key, {p["paper_id"]: {"verdict": state, "reason": reason} for p in batch["papers"]}

    with ThreadPoolExecutor(max_workers=6) as pool:
        for key, decisions in pool.map(classify, jobs):
            results.update(((key, pid), verdict) for pid, verdict in decisions.items())
    counts = Counter(row["verdict"] for row in results.values())
    return results, bool(counts["BUDGET_LIMIT"])
