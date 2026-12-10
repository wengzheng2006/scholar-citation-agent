"""Run the W-03 public full-text smoke sample and export bibliography entries."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import fitz

from .fetch import FetchClient, FetchError
from .parse.numbered_references import extract_numbered_references, page_text


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def fetch_sample(client: FetchClient, sample: dict, output: Path) -> dict:
    result = {key: sample[key] for key in ("id", "category", "title", "year", "input_context", "identifier")}
    result["source_attempts"] = attempts = []
    for source in sample["fulltext_sources"]:
        attempt = {"url": source["url"], "source": source["name"]}
        attempts.append(attempt)
        try:
            response = client.get(source["url"])
        except FetchError as error:
            attempt.update(http_status=error.status, outcome=error.reason)
            continue
        attempt.update(http_status=response.status, bytes=len(response.body), cache_hit=response.from_cache)
        if not response.body:
            attempt["outcome"] = "EMPTY_RESPONSE"
            continue
        if not response.body.startswith(b"%PDF-"):
            attempt["outcome"] = "NON_PDF_RESPONSE"
            continue
        try:
            with fitz.open(stream=response.body, filetype="pdf") as pdf:
                pages = [page_text(page) for page in pdf]
        except (RuntimeError, ValueError) as error:
            attempt.update(outcome="PDF_PARSE_ERROR", detail=str(error))
            continue
        if not pages or not any(page.strip() for page in pages):
            attempt["outcome"] = "NO_EXTRACTABLE_TEXT"
            continue

        attempt["outcome"] = "PARSED_PDF"
        identity = sample["id"]
        pdf_file = f"{identity}.pdf"
        pages_file = f"{identity}.pages.json"
        (output / pdf_file).write_bytes(response.body)
        write_json(output / pages_file, [{"page": i, "text": text} for i, text in enumerate(pages, 1)])
        result.update(
            fulltext_status="SUCCESS", source=source["name"], source_url=source["url"],
            version_read=source["version"], pdf_file=pdf_file, pdf_page_count=len(pages),
            pdf_sha256=hashlib.sha256(response.body).hexdigest(), pages_file=pages_file,
        )
        spec = sample.get("references")
        if spec is None:
            result["references_status"] = "UNREVIEWED_VERSION"
            return result
        try:
            entries = extract_numbered_references(
                pages, spec["first_page"], spec["last_page"], spec["count"],
            )
        except ValueError as error:
            result.update(references_status="PARSE_ERROR", reference_error=str(error))
            return result
        refs_file = f"{identity}.references.json"
        write_json(output / refs_file, entries)
        result.update(references_status="COMPLETE", references_file=refs_file,
                      references_count=len(entries), reference_pages=[spec["first_page"], spec["last_page"]])
        return result

    empty_reasons = {attempt["outcome"] for attempt in attempts}
    if empty_reasons & {"PDF_PARSE_ERROR", "NO_EXTRACTABLE_TEXT"}:
        failure_reason = "PDF_UNPARSEABLE"
    else:
        failure_reason = sample.get("unavailable_reason", "PUBLIC_FETCH_FAILED")
    return {
        **result, "fulltext_status": "FAILED", "failure_reason": failure_reason,
        "references_status": "UNAVAILABLE_WITHOUT_FULLTEXT",
        "availability_evidence": sample.get("availability_evidence"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("runs/W-03/samples.json"))
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.manifest.read_bytes())
    if (args.out_dir / "results.json").exists():
        parser.error("Choose a new output directory to preserve the previous results")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    client = FetchClient(args.out_dir / "http-cache", args.out_dir / "fetch-ledger.jsonl",
                         timeout=15, max_attempts=2, backoff=2)
    results = [fetch_sample(client, sample, args.out_dir) for sample in config["samples"]]
    acquired = sum(row["fulltext_status"] == "SUCCESS" for row in results)
    refs_complete = sum(row["references_status"] == "COMPLETE" for row in results)
    summary = {
        "anchor": config["anchor"], "attempted_papers": len(results), "parsed_fulltexts": acquired,
        "fulltext_acquisition_rate": acquired / len(results), "complete_reference_lists": refs_complete,
        "samples": results,
    }
    write_json(args.out_dir / "results.json", summary)
    print(f"Full text {acquired}/{len(results)}, complete reference lists {refs_complete}/{acquired}")


if __name__ == "__main__":
    main()
