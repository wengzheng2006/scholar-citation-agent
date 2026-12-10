"""Freeze the citation-instance benchmark, then run two independent live passes."""

import argparse
import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..batch_w07 import anchor_specs
from ..parse.recheck import review_hit
from .anchored import ATTR_PROMPT, NATURE_PROMPT, AnchoredClassifier, hit_match, primary_window, window
from .anchored_v2 import ATTR_V2, NATURE_V2, IndependentAnchoredClassifier, verify_reference
from .context import append, digest
from .evaluate import abstract, read_json, read_jsonl, reference_cases, write_json


def source_window(id_, parts, loc, *, kind):
    n = loc["paragraph_number"]
    return window(id_, parts[n - 1]["text"], loc["char_start"], loc["char_end"], n, kind=kind)


def input_fields(title, summary, anchor, marker, refs, para, loc, windows):
    target = primary_window(para, loc, marker)
    return {"citing_title": title, "citing_abstract": summary, "anchor": anchor, "in_text_marker": marker,
            "ref_entries": refs, "quote": target["text"], "context": para,
            "target": target, "windows": windows, "supplemental_context": [w["text"] for w in windows]}


def legacy(runs):
    parts = {d["sample_id"]: d["paragraphs"] for d in read_json(runs / "W-04/paragraphs.json")["documents"]}
    rows = {r["evidence_id"]: r for r in read_jsonl(runs / "W-05-v0.8/evidence.jsonl")}
    for id_, old, gold in reference_cases(runs):
        record = rows[id_]
        original = parts[record["sample_id"]]
        loc = record["location"]
        text = original[loc["paragraph_number"] - 1]["text"]
        windows = []
        for i, support in enumerate(record.get("support", []), 1):
            w = source_window(f"S{i}", original, support["location"], kind=support.get("section", "document_support"))
            if w["text"] != support["quote"]:
                raise ValueError(f"Original supplement changed: {id_}")
            windows.append(w)
        item = input_fields(old["citing_title"], old["citing_abstract"], old["anchor"], record["in_text_marker"],
                            old["ref_entries"], text, loc, windows)
        if item["quote"] != record["quote"]:
            raise ValueError(f"Original quotation changed: {id_}")
        yield {"id": id_, "cohort": "regression", "input": item, "gold": gold,
               "source_sha256": record["source_pdf_sha256"]}


def holdout(runs, output):
    root = output / "holdout"
    ann = read_json(root / "annotations.json")
    sources = {c["work"]["id"].rsplit("/", 1)[-1]: c for c in read_json(root / "acquisition.json")}
    specs = anchor_specs(read_json(runs / "W-06/representatives.json")["selected"])
    abstracts = {}
    for r in ann:
        wid = r["work_id"]
        c = sources[wid]
        source = c["fulltext"]
        pdf = root / source["path"]
        if wid not in abstracts:
            if hashlib.sha256(pdf.read_bytes()).hexdigest() != source["sha256"]:
                raise ValueError(f"Original PDF changed: {wid}")
            try:
                abstracts[wid] = abstract(pdf)
            except ValueError:
                abstracts[wid] = ""
        d = read_json(root / "parsed" / f"{wid}.json")
        h = d["hits"][r["hit"] - 1]
        loc = dict(h["location"])
        para = d["paragraphs"][loc["paragraph_number"] - 1]["text"]
        if r.get("target_start_text"):
            loc["char_start"] = para.index(r["target_start_text"], loc["char_start"])
        windows = []
        for i, n in enumerate(r.get("support_paragraphs", []), 1):
            t = d["paragraphs"][n - 1]["text"]
            windows.append(window(f"S{i}", t, 0, len(t), n, kind="document_support"))
        spec = specs[c["anchor_key"]]
        anchor = {"title": spec["title"], "doi": "; ".join(spec["dois"]), "arxiv": "; ".join(spec["arxiv"])}
        item = input_fields(c["work"]["display_name"], abstracts[wid], anchor, h["marker"],
                            [e["text"] for e in h["ref_entries"] if e], para, loc, windows)
        yield {"id": f"H-{wid}-{r['hit']}", "cohort": "holdout", "input": item,
               "gold": {"attribution": r["attribution"], "nature": r["nature"], "reason": r["basis"]},
               "source_sha256": source["sha256"], "recheck_source": {"work_id": wid, "hit": r["hit"], "anchor": spec}}


def adversarial():
    fake = [
        ("[4]", "We ran Atlas [4] as a standard comparison.", "The reproduced Harbor model from [4] is evaluated on the new task.",
         ["[4] A. Smith. Atlas: a model for structured predictions."]),
        ("[12]", "Atlas [12] was described in the previous section.", "For the deployment experiment, we replaced that system with Cedar [12] and report the latter's runtime.",
         ["[12] A. Smith. Atlas: a model for structured predictions."]),
        ("[4, 9]", "We review several previous methods.", "The Elm algorithm alone [4, 9] drives the synthetic corpus generator.",
         ["[4] A. Smith. Atlas: a model for structured predictions.", "[9] B. Jones. Elm: synthetic instance generation."]),
        ("[7]", "Atlas [7] uses a recurrent encoder.", "The entries below are reported for Falcon [7], the separate retrieval baseline.",
         ["[7] A. Smith. Atlas: a model for structured predictions."]),
    ]
    for i, (marker, before, quote, refs) in enumerate(fake, 1):
        para = before + " " + quote
        start = len(before) + 1
        m = para.index(marker, start)
        loc = {"paragraph_number": i, "char_start": start, "char_end": len(para), "marker_char_start": m, "marker_char_end": m + len(marker)}
        item = input_fields("Synthetic citation scope exercise", "Fictitious text constructed to test citation scope.",
                            {"title": "Atlas: a model for structured predictions"}, marker, refs, para, loc, [])
        yield {"id": f"A-{i:02d}", "cohort": "adversarial", "input": item,
               "gold": {"attribution": "AMBIGUOUS", "nature": [], "reason": "The named object is different from the anchor in the cited entry."}}


def freeze(runs, output, revision):
    path = output / "frozen-cases.json"
    if path.exists():
        raise ValueError("Benchmark has already been frozen")
    cases = [*legacy(runs), *holdout(runs, output), *adversarial()]
    prompts = (ATTR_PROMPT, NATURE_PROMPT) if revision == 1 else (ATTR_V2, NATURE_V2)
    if revision == 2:
        for c in cases:
            item = c["input"]
            if src := c.get("recheck_source"):
                item["anchor"]["aliases"] = src["anchor"]["aliases"]
                item["anchor"]["alternative_titles"] = src["anchor"].get("alternative_titles", [])
            c["reference_check_frozen"] = verify_reference(item)
    write_json(path, cases)
    write_json(output / "protocol.json", {"benchmark_sha256": digest(path.read_text(encoding="utf-8")),
        "prompt_sha256": {p.name: digest(p.read_text(encoding="utf-8")) for p in prompts}, "revision": revision,
        "counts": dict(Counter(c["cohort"] for c in cases)), "passes": 2, "model_cache": False,
        "repeat_gate_fields": ["attribution", "nature", "next_action"],
        "cost_basis": "USD upper-bound estimate based on W-08 peak-price snapshot"})


def make_followup(item, snapshot, hit, spec):
    def run(action):
        decision = review_hit(snapshot, hit, spec, lambda: {"outcome": "NO_VERIFIED_DISTINCT_VERSION"}, requested_action=action)
        evidence = decision.get("evidence", {})
        proof = [evidence] if "paragraph_number" in evidence else []
        if evidence.get("scope_bridge"):
            proof.append(evidence["scope_bridge"])
        windows = [source_window(f"R{i}", snapshot["paragraphs"], loc, kind="machine_recheck") for i, loc in enumerate(proof, 1)]
        existing = {item["target"]["text"], *(w["text"] for w in item["windows"])}
        return [w for w in windows if w["text"] not in existing], decision
    return run


def evaluate(output):
    protocol = read_json(output / "protocol.json")
    frozen = output / "frozen-cases.json"
    revision = protocol.get("revision", 1)
    prompts = (ATTR_PROMPT, NATURE_PROMPT) if revision == 1 else (ATTR_V2, NATURE_V2)
    if protocol["benchmark_sha256"] != digest(frozen.read_text(encoding="utf-8")) or any(
            protocol["prompt_sha256"][p.name] != digest(p.read_text(encoding="utf-8")) for p in prompts):
        raise ValueError("Frozen prompts or benchmark changed")
    if (output / "api-ledger.jsonl").exists():
        raise ValueError("This benchmark already has live API results")
    cases = read_json(frozen)
    if revision == 2 and any(c["reference_check_frozen"] != verify_reference(c["input"]) for c in cases):
        raise ValueError("A bibliographic mapping changed after freezing")
    classifier = AnchoredClassifier(output) if revision == 1 else IndependentAnchoredClassifier(output)

    def call(job):
        case, pass_ = job
        followup = None
        if src := case.get("recheck_source"):
            d = read_json(output / "holdout/parsed" / f"{src['work_id']}.json")
            followup = make_followup(case["input"], d, d["hits"][src["hit"] - 1], src["anchor"])
        try:
            result = classifier.classify(case["input"], run_id=f"{case['id']}:{pass_}", followup=followup)
            return case["id"], pass_, result, None
        except (RuntimeError, ValueError) as exc:
            return case["id"], pass_, None, str(exc)

    responses = {}
    with ThreadPoolExecutor(max_workers=7) as pool:
        for id_, pass_, result, error in pool.map(call, ((c, i) for i in (1, 2) for c in cases)):
            responses[id_, pass_] = result
            append(output / "predictions.jsonl", {"id": id_, "pass": pass_, "result": result, "error": error})

    rows = []
    counts = {}
    for c in cases:
        answers = [responses[c["id"], i] for i in (1, 2)]
        gold = c["gold"]
        valid = [bool(r and hit_match(r["evidence_quote"], c["input"]["target"])) for r in answers]
        matches = [bool(r and r["attribution"] == gold["attribution"]) for r in answers]
        label_matches = [bool(r and set(r["nature"]) == set(gold["nature"] or [])) for r in answers]
        stable = all(answers) and all(answers[0][k] == answers[1][k] for k in protocol["repeat_gate_fields"])
        model_bound = [bool(r and r.get("position")) for r in answers]
        rows.append({"id": c["id"], "cohort": c["cohort"], "gold": gold, "attribution_correct": matches,
                     "nature_set_correct": label_matches, "target_quote_valid": valid, "model_bound": model_bound,
                     "stable": stable})
        stats = counts.setdefault(c["cohort"], {"size": 0, "attribution": [0, 0], "nature": [0, 0],
                                                "target_quote": [0, 0], "model_bound": [0, 0], "decision_repeat": 0})
        stats["size"] += 1
        stats["decision_repeat"] += int(stable)
        for metric, observed in [("attribution", matches), ("nature", label_matches), ("target_quote", valid), ("model_bound", model_bound)]:
            for i, flag in enumerate(observed):
                stats[metric][i] += int(flag)
    ledger = read_jsonl(output / "api-ledger.jsonl")
    usage = {k: sum((r.get("usage") or {}).get(k) or 0 for r in ledger) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
    pass_gate = all(s["attribution"] == s["target_quote"] == [s["size"], s["size"]] for s in counts.values())
    pass_gate &= counts["regression"]["decision_repeat"] == counts["regression"]["size"]
    pass_gate &= all(s["nature"] == [s["size"], s["size"]] for s in counts.values())
    results = {"cohorts": counts, "automatic_gate_criteria_pass": pass_gate, "api_requests": len(ledger), "usage": usage,
               "estimate_peak_usd": round(sum(r.get("estimate_peak_usd") or 0 for r in ledger), 12), "rows": rows}
    write_json(output / "evaluation.json", results)
    print({k: v for k, v in results.items() if k != "rows"})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("freeze", "run"))
    cli.add_argument("--runs", type=Path, default=Path("runs"))
    cli.add_argument("--output", type=Path, default=Path("runs/W-08b"))
    cli.add_argument("--revision", type=int, choices=(1, 2), default=1)
    args = cli.parse_args()
    if args.mode == "freeze":
        freeze(args.runs, args.output, args.revision)
    else:
        evaluate(args.output)


if __name__ == "__main__":
    main()
