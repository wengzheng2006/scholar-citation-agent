"""Acquire and index the fixed fifty-paper W-09 pilot."""

import argparse
import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .batch_sources import ranked_candidates, read_json, retrieve
from .batch_w07 import anchor_specs, write_jsonl
from .batch_w07b import parse
from .call_budget import BudgetExceeded
from .fetch import FetchClient, FetchError
from .llm.anchored import window
from .llm.context import digest
from .llm.evaluate import abstract, read_jsonl
from .llm.evaluate_anchored import input_fields
from .llm.survey_citation import POLICY as CLASSIFICATION_POLICY, PROMPT, SurveyCitationClassifier
from .smoke_w03 import write_json
from .stratified_sampling import stratified_select


def select_candidates(runs, output):
    source_dir = runs / "W-07b"
    seed = read_json(source_dir / "stratified-selection.json")
    specs = anchor_specs(read_json(runs / "W-06/representatives.json")["selected"])
    prominence = set(map(tuple, seed["prominence_seed_pairs"]))
    cutoffs = {k: v["cutoff"] for k, v in seed["index_metadata"].items()}
    pools = {}
    for key, details in seed["index_metadata"].items():
        items = {w["id"]: w for q in details["queries"]
                 for w in read_json(source_dir / "index" / q["snapshot"])["results"]}
        pools[key], _ = ranked_candidates(list(items.values()), cutoffs[key], prominence)
    candidates, sampling = stratified_select(pools, cutoffs, 10)
    if Counter(c["anchor_key"] for c in candidates) != {k: 10 for k in specs}:
        raise ValueError("Selection did not produce ten distinct papers per representative")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "selection.json", {"index_snapshot": seed["as_of"], "sample_size": 50, "per_anchor": sampling, "selected": candidates})


def copy_frozen_pdf(source_path, target_path, sha256):
    data = source_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"Stored PDF changed: {source_path}")
    target_path.write_bytes(data)


def resume_rows(progress, jobs, input_id, output_id, run_job, *, reuse=lambda job, result: True):
    completed = {output_id(row): row for row in read_jsonl(progress)} if progress.is_file() else {}
    for job in jobs:
        key = input_id(job)
        if key not in completed or not reuse(job, completed[key]):
            result = run_job(job)
            with progress.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            completed[key] = result
        yield completed[key]


def fetch_fulltexts(runs, output, *, frozen=None, sources=None, budget=None, partial=False):
    candidates = read_json(output / "selection.json")["selected"]
    (output / "pdfs").mkdir(exist_ok=True)
    if frozen is not None:
        rows = read_json(frozen / "acquisition.json")
        if [{k: v for k, v in row.items() if k != "fulltext"} for row in rows] != candidates:
            raise ValueError("Selection differs from the frozen full-text batch")
        for row in rows:
            source = row["fulltext"]
            if source["status"] == "FULLTEXT":
                path = source["path"]
                copy_frozen_pdf(frozen / path, output / path, source["sha256"])
        return rows

    previous = {}
    source_order = sources["fulltext_routes"] if sources else None
    reuse = sources is None or sources["reuse_existing_pdfs"]
    for base in (runs / "W-07", runs / "W-08b" / "holdout", runs / "W-08b-r2" / "holdout"):
        manifest = base / "acquisition.json"
        if not reuse or not manifest.is_file():
            continue
        for r in read_json(manifest):
            info = r["fulltext"]
            if (info["status"] == "FULLTEXT" and (base / info["path"]).is_file()
                    and (source_order is None or info["source"] in source_order)):
                previous.setdefault(r["work"]["id"], (base / info["path"], info))
    pacing = {"arxiv.org": 1.25}
    client = FetchClient(output / "http-cache", output / "fetch-ledger.jsonl", timeout=13, max_attempts=2,
                         host_intervals=budget.intervals(pacing) if budget else pacing, budget=budget)

    def get(candidate):
        work = candidate["work"]
        wid = work["id"].rsplit("/", 1)[-1]
        known = previous.get(work["id"])
        if known:
            local, source = known
            copy_frozen_pdf(local, output / "pdfs" / f"{wid}.pdf", source["sha256"])
            info = {**source, "path": f"pdfs/{wid}.pdf", "reused_snapshot": local.relative_to(runs).as_posix()}
        else:
            info = retrieve(client, candidate, output, source_order=source_order)
        return {**candidate, "fulltext": info}

    if budget is not None:
        def work_id(row):
            return row["work"]["id"]

        rows = []
        try:
            rows.extend(resume_rows(output / "acquisition-progress.jsonl", candidates, work_id, work_id, get))
        except BudgetExceeded as exc:
            if not partial:
                raise
            progress = output / "acquisition-progress.jsonl"
            completed = {work_id(row): row for row in read_jsonl(progress)} if progress.is_file() else {}
            return [completed.get(work_id(candidate)) or {**candidate, "fulltext": {
                "status": "NO_FULLTEXT", "reason": "HTTP_BUDGET_PENDING", "attempts": [], "detail": str(exc)}}
                for candidate in candidates]
        return rows
    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(get, candidates))


def selected_anchor_specs(runs, output):
    selection = output / "selection.json"
    if selection.is_file() and (anchors := read_json(selection).get("representatives")) is not None:
        return {row["key"]: row["anchor"] for row in anchors}
    return anchor_specs(read_json(runs / "W-06/representatives.json")["selected"])


def locate_citations(runs, output, rows, *, partial=False, grobid=False, budget=None, classify_scope=True):
    specs = selected_anchor_specs(runs, output)
    (output / "parsed").mkdir(exist_ok=True)
    index = None
    if grobid:
        from .survey import OpenAlex

        client = FetchClient(output / "http-cache", output / "fetch-ledger.jsonl", timeout=18,
                             max_attempts=1, host_intervals=budget.intervals({}) if budget else None, budget=budget)
        index = OpenAlex(client, output / "index")

    def locate(row):
        key, work, source = row["anchor_key"], row["work"], row["fulltext"]
        wid = work["id"].rsplit("/", 1)[-1]
        if source["status"] != "FULLTEXT":
            print(wid, key, source["status"], flush=True)
            return
        pdf = output / source["path"]
        anchor = specs[key]
        verified_pdf = False
        try:
            if hashlib.sha256(pdf.read_bytes()).hexdigest() != source["sha256"]:
                raise ValueError("本地 PDF 与获取时的校验和不一致")
            verified_pdf = True
            parsed = parse(pdf, anchor, recover_appendix=partial, classify_scope=classify_scope)
        except (OSError, RuntimeError, ValueError) as exc:
            if not partial:
                raise
            parsed = {"hits": [], "targets": [], "paragraphs": [], "bibliography": {"status": "PARSE_FAILED"},
                      "failure": str(exc)}
        if index and verified_pdf and parsed["paragraphs"] and not parsed["hits"] and re.fullmatch(r"W[1-9]\d*", wid):
            from .parse.grobid import recover

            if not index.key:
                attempt = {"status": "NO_OPENALEX_KEY"}
            else:
                try:
                    attempt = recover(index.client, index.key, wid, source, output, anchor, parsed,
                                      classify_scope=classify_scope)
                    candidate = attempt.pop("candidate", None)
                    if attempt["status"] == "LOCATED":
                        parsed = candidate
                except BudgetExceeded as exc:
                    attempt = {"status": "BUDGET_LIMIT", "reason": str(exc)}
                except (FetchError, OSError, ValueError) as exc:
                    attempt = {"status": "NOT_COMPLETED", "reason": str(exc)}
            parsed["grobid"] = attempt
        write_json(output / "parsed" / f"{wid}.json", parsed)
        print(wid, key, source["status"], len(parsed["targets"]), len(parsed["hits"]), flush=True)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(locate, rows))


def acquire(runs, output):
    if (output / "acquisition.json").exists():
        raise ValueError("Use a new W-09 run directory")
    select_candidates(runs, output)
    rows = fetch_fulltexts(runs, output)
    locate_citations(runs, output, rows, classify_scope=False)
    write_json(output / "acquisition.json", rows)


def related_refs(quote, entries, targets):
    def words(t):
        names = set(re.findall(r"\b[A-Za-z]+\d+[A-Za-z0-9]*\b|\b[A-Z][A-Z0-9]+\b", t))
        return {s.lower() for s in names if s not in {"LLM", "LLMS", "TTS", "SQL", "ACL", "AAAI", "NLP", "DST"}}
    names = words(quote)
    return [e["text"] for e in entries if e not in targets and names.intersection(words(e["text"]))][:10]


def model_inputs(runs, output, *, candidates=None):
    specs = selected_anchor_specs(runs, output)
    if candidates is None:
        candidates = read_json(output / "acquisition.json")
    for candidate in candidates:
        key, w, source = candidate["anchor_key"], candidate["work"], candidate["fulltext"]
        wid = w["id"].rsplit("/", 1)[-1]
        base = {"work_id": wid, "anchor_key": key, "title": w["display_name"], "doi": w.get("doi"),
                "publication_date": w["publication_date"], "age_bin": candidate["age_bin"], "source": source}
        if source["status"] != "FULLTEXT":
            yield {**base, "id": f"{wid}-source", "reason": "NO_FULLTEXT"}, None, None
            continue
        d = read_json(output / "parsed" / f"{wid}.json")
        if not d["hits"]:
            unresolved = {**base, "id": f"{wid}-locate", "reason": "LOCATE_FAILED",
                          "bibliography_status": d["bibliography"]["status"], "target_reference_count": len(d["targets"])}
            if d.get("failure"):
                unresolved["location_failure"] = d["failure"]
            yield unresolved, None, None
            continue
        try:
            summary = abstract(output / source["path"])[:2600]
        except ValueError:
            summary = ""
        spec = specs[key]
        spec_id = {"title": spec["title"], "doi": "; ".join(spec["dois"]), "arxiv": "; ".join(spec["arxiv"]),
                   "aliases": spec["aliases"], "alternative_titles": spec.get("alternative_titles", [])}
        for i, hit in enumerate(d["hits"], 1):
            loc = hit["location"]
            n = loc["paragraph_number"]
            para = d["paragraphs"][n - 1]["text"]
            windows = []
            # Neighbors supply table headings or the end of a split paragraph without widening T.
            for b in d["paragraphs"][max(0, n - 3):n + 2]:
                pn, t = b["paragraph_number"], b["text"]
                if pn != n and t:
                    windows.append(window(f"P{pn}", t, 0, min(len(t), 950), pn, kind="正文邻段"))
            refs = [r["text"] for r in hit["ref_entries"] if r]
            item = input_fields(w["display_name"], summary, spec_id, hit["marker"], refs, para, loc, windows)
            item["related_references"] = related_refs(hit["quote"], d["bibliography"]["entries"], d["targets"])
            yield {**base, "id": f"{wid}-{i:02d}", "in_text_marker": hit["marker"], "ref_entries": refs,
                   "location": loc, "quote": item["quote"], "citation_input": item, "bibliography_status": d["bibliography"]["status"]}, item, d["paragraphs"]


def classify(runs, output, *, budget=None, ranking=None):
    ledger = output / "api-ledger.jsonl"
    if ledger.exists() and budget is None:
        raise ValueError("Use a new directory for another live model run")
    write_json(output / "model-protocol.json", {"temperature": 0, "policy": CLASSIFICATION_POLICY,
               "prompt_sha256": {PROMPT.name: digest(PROMPT.read_text(encoding="utf-8"))}})
    rank = None
    if ranking:
        from .passage_ranking import OpenScholar

        rank = OpenScholar(ranking["model_dir"], ranking["device"]).rank
    classifier = SurveyCitationClassifier(output, cache=output / "model-cache" if budget else None,
                                          budget=budget, rank=rank)

    def run(job):
        base, item, paragraphs = job
        if item is None:
            result = {"attribution": "UNRESOLVED", "nature": [], "reason": base["reason"], "trace": []}
        else:
            try:
                result = classifier.classify(item, paragraphs, run_id=base["id"])
            except (RuntimeError, ValueError) as exc:
                result = {"attribution": "UNRESOLVED", "nature": [],
                          "reason": str(exc), "trace": [{"event": "MODEL_FAILURE", "outcome": str(exc)}]}
        print(base["id"], result["attribution"], ",".join(result["nature"]), flush=True)
        return {**base, "automatic": {**result, "classification_policy": CLASSIFICATION_POLICY}}

    jobs = model_inputs(runs, output)
    if budget is not None:
        progress = output / "decisions-progress.jsonl"
        rows = []

        def matches(job, row):
            return (row["automatic"].get("classification_policy") == CLASSIFICATION_POLICY
                    and {k: v for k, v in row.items() if k != "automatic"} == job[0]
                    and not any(step["event"] == "MODEL_FAILURE" for step in row["automatic"]["trace"]))

        try:
            rows.extend(resume_rows(progress, jobs, lambda job: job[0]["id"], lambda row: row["id"], run, reuse=matches))
        except BudgetExceeded as exc:
            completed = {row["id"]: row for row in read_jsonl(progress)} if progress.is_file() else {}
            rows = []
            for job in model_inputs(runs, output):
                base, item, paragraphs = job
                row = completed.get(base["id"])
                if row is None or not matches(job, row):
                    row = run((base, None, paragraphs)) if item is None else {**base, "automatic": {
                        "attribution": "UNRESOLVED", "nature": [], "reason": str(exc),
                        "classification_policy": CLASSIFICATION_POLICY,
                        "trace": [{"event": "MODEL_BUDGET_PENDING", "outcome": str(exc)}]}}
                rows.append(row)
        write_jsonl(output / "raw-decisions.jsonl", rows)
    else:
        with ThreadPoolExecutor(max_workers=7) as pool:
            write_jsonl(output / "raw-decisions.jsonl", pool.map(run, jobs))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["acquire", "classify"])
    cli.add_argument("--runs", type=Path, default=Path("runs"))
    cli.add_argument("--output", type=Path, default=Path("runs/W-09"))
    args = cli.parse_args()
    if args.mode == "acquire":
        acquire(args.runs, args.output)
    else:
        classify(args.runs, args.output)


if __name__ == "__main__":
    main()
