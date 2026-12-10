"""Run two uncached live passes against the existing eight-record M2 reference set."""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fitz

from .context import CitationClassifier, PEAK_USD_PER_MILLION, PRICING_URL, append, digest, evidence_sources


def read_json(path):
    return json.loads(path.read_bytes())


def read_jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def abstract(pdf_path):
    with fitz.open(pdf_path) as pdf:
        first_page = pdf[0].get_text()
    match = re.search(r"(?im)^abstract\s*[—–:-]?\s*(.+?)(?=^\s*(?:Index Terms|Keywords|(?:1\.?|I\.)\s+Introduction)\b|\Z)",
                      first_page, re.S)
    if not match:
        raise ValueError(f"Abstract not located in {pdf_path.name}")
    return " ".join(match[1].split())


def reference_cases(runs):
    samples = read_json(runs / "W-03/samples.json")
    papers = {r["id"]: r for r in samples["samples"]}
    m2 = read_jsonl(runs / "W-05-v0.8/evidence.jsonl")
    assert len(m2) == 8 and len({r["evidence_id"] for r in m2}) == 8
    original = {r["evidence_id"]: r["input"] for r in read_jsonl(runs / "W-04/w07-reference.jsonl")}
    paragraphs = {r["sample_id"]: r["paragraphs"] for r in read_json(runs / "W-04/paragraphs.json")["documents"]}
    abstracts = {name: abstract(runs / "W-03" / f"{name}.pdf") for name in {r["sample_id"] for r in m2}}
    anchor = {"title": samples["anchor"]["title"], "doi": samples["anchor"]["doi"], "arxiv": "2410.06885"}
    for row in m2:
        name, evidence_id = row["sample_id"], row["evidence_id"]
        existing = original.get(evidence_id, {})
        para = paragraphs[name][row["location"]["paragraph_number"] - 1]["text"]
        extra = existing.get("additional_context", []) + [s["quote"] for s in row.get("support", [])]
        if row.get("anchor_method_source"):
            extra.append(row["anchor_method_source"]["quote"])
        item = {"citing_title": papers[name]["title"], "citing_abstract": abstracts[name], "anchor": anchor,
                "in_text_marker": row["in_text_marker"], "ref_entries": [r["original_text"] for r in row["ref_entries"]],
                "quote": row["quote"], "context": existing.get("context", para),
                "supplemental_context": list(dict.fromkeys(extra))}
        yield evidence_id, item, {"attribution": row["attribution"], "nature": row["nature"], "reason": row["reason"]}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=Path("runs"))
    cli.add_argument("--output", type=Path, default=Path("runs/W-08"))
    args = cli.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    ledger = output / "api-ledger.jsonl"
    if ledger.exists():
        cli.error("Use a new output directory for a fresh run")
    classifier = CitationClassifier(ledger)
    write_json(output / "protocol.json", {
        "prompt_version": classifier.version, "prompt_sha256": classifier.prompt_sha256,
        "gold_path": "W-05-v0.8/evidence.jsonl", "gold_sha256": digest((args.runs / "W-05-v0.8/evidence.jsonl").read_text(encoding="utf-8")),
        "using_gold_to_tune": False, "num_passes": 2, "local_cache": False,
        "comparison": "Exact structured equality including reason, quote and confidence. Semantic equality compares nature, attribution and next_action.",
        "cost_basis": "USD conservative peak-price estimate, not the account invoice", "rates_per_million": PEAK_USD_PER_MILLION,
        "pricing_source": PRICING_URL, "rate_snapshot_date": "2026-12-09",
    })
    cases = list(reference_cases(args.runs))
    for id_, item, _ in cases:
        append(output / "acceptance-inputs.jsonl", {"id": id_, "input": item})

    def run(call):
        id_, item, round_ = call
        try:
            return id_, round_, classifier.classify(item, run_id=f"{id_}:{round_}"), None
        except (ValueError, RuntimeError) as exc:
            return id_, round_, None, str(exc)

    calls = [(id_, item, round_) for round_ in (1, 2) for id_, item, _ in cases]
    outcomes = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for id_, round_, result, error in pool.map(run, calls):
            outcomes[id_, round_] = (result, error)
            append(output / "predictions.jsonl", {"id": id_, "pass": round_, "result": result, "error": error})
    comparisons = []
    for id_, item, gold in cases:
        first, second = (outcomes[id_, n][0] for n in (1, 2))
        valid = all(outcomes[id_, n][0] is not None for n in (1, 2))
        nature = gold["nature"] or []
        exact_nature = bool(first is not None and set(first["nature"]) == set(nature))
        main_nature = first["nature"][:1] == nature[:1] if first is not None else False
        semantic = bool(valid and all(first[k] == second[k] for k in ("nature", "attribution", "next_action")))
        comparisons.append({"id": id_, "gold": gold, "passes_valid": valid,
                            "attribution_matches": [r is not None and r["attribution"] == gold["attribution"] for r in (first, second)],
                            "materially_equal": semantic, "exact_repeated": valid and first == second,
                            "nature_exact_set_pass_1": exact_nature, "nature_main_pass_1": main_nature,
                            "nature_exact_set_pass_2": second is not None and set(second["nature"]) == set(nature),
                            "nature_main_pass_2": second is not None and second["nature"][:1] == nature[:1]})
    entries = read_jsonl(ledger) if ledger.exists() else []
    valid_count = sum(result is not None for result, _ in outcomes.values())
    usage = [e["usage"] for e in entries if e.get("usage")]
    totals = {k: sum(u.get(k) or 0 for u in usage) for k in
              ("prompt_tokens", "completion_tokens", "total_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens")}
    report = {"records": len(cases), "intended_requests": 2 * len(cases), "attempts": len(entries),
              "json_schema_valid": valid_count, "quotes_exact": sum(result is not None and any(result["evidence_quote"] in s
                  for s in evidence_sources(item)) for id_, item, _ in cases for result, _ in (outcomes[id_, 1], outcomes[id_, 2])),
              "attribution_passes": [sum(r["attribution_matches"][i] for r in comparisons) for i in (0, 1)],
              "true_repeat_exact": sum(r["exact_repeated"] for r in comparisons),
              "true_repeat_material": sum(r["materially_equal"] for r in comparisons),
              "usage": totals, "known_cost_attempts": sum(e.get("estimate_peak_usd") is not None for e in entries),
              "estimate_total_peak_usd": round(sum(e.get("estimate_peak_usd") or 0 for e in entries), 12),
              "comparison": comparisons}
    write_json(output / "evaluation.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "comparison"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
