"""Retrieve full text for S2 keyword hits and freeze candidate evidence windows."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .batch_sources import read_json, retrieve
from .batch_w07 import anchor_specs, write_jsonl
from .batch_w07b import parse
from .batch_w10 import screen
from .fetch import FetchClient
from .llm.evaluate import read_jsonl, write_json
from .representatives_w06 import norm_title


def acquire(runs, out):
    (out / "pdfs").mkdir(exist_ok=True)
    (out / "parsed").mkdir(exist_ok=True)
    index = runs / "W-07b"
    details = read_json(index / "stratified-selection.json")["index_metadata"]
    works = {}
    for info in details.values():
        for query in info["queries"]:
            for w in read_json(index / "index" / query["snapshot"])["results"]:
                works[norm_title(w["display_name"])] = w
    client = FetchClient(out / "pdf-cache", out / "pdf-fetch-ledger.jsonl", timeout=12, max_attempts=2,
                         host_intervals={"arxiv.org": 1.2})
    specs = anchor_specs(read_json(runs / "W-06/representatives.json")["selected"])
    hits = read_jsonl(out / "keyword-hits.jsonl")
    cached = {}
    if (out / "hit-fulltext.jsonl").is_file():
        cached = {(r["anchor"], r["citing"]["paperId"]): r for r in read_jsonl(out / "hit-fulltext.jsonl")}

    def run(edge):
        paper, anchor = edge["citing"], edge["anchor"]
        if record := cached.get((anchor, paper["paperId"])):
            return record
        ext = paper.get("externalIds") or {}
        key = f"{anchor}-{paper['paperId']}"
        work = {**works.get(norm_title(paper["title"]), {}), "id": key, "display_name": paper["title"]}
        work["doi"] = ext.get("DOI") or work.get("doi")
        routes = list(work.get("locations") or [])
        if ext.get("ACL"):
            routes.append({"pdf_url": f'https://aclanthology.org/{ext["ACL"]}.pdf'})
        if ext.get("ArXiv"):
            routes.append({"pdf_url": f'https://arxiv.org/pdf/{ext["ArXiv"]}'})
        if url := (paper.get("openAccessPdf") or {}).get("url"):
            routes.append({"pdf_url": url})
        work["locations"] = routes
        if str(work.get("doi")).lower().endswith("3534678.3539305"):
            pdf = runs / "W-06/pdfs/proton.pdf"
            source = {"status": "FULLTEXT", "external_frozen_path": "W-06/pdfs/proton.pdf",
                      "sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(), "attempts": []}
        else:
            source = retrieve(client, {"work": work}, out)
            pdf = out / source.get("path", "pdfs")
        spans = []
        if source["status"] == "FULLTEXT":
            document = parse(pdf, specs[anchor])
            # Retain the parser's marker→entry and offsets alongside keyword-bearing paragraphs.
            snapshot = out / "parsed" / f"{key}.json"
            write_json(snapshot, document)
            for hit in document["hits"]:
                if tags := screen(hit["quote"]):
                    spans.append({**hit, "keywords": tags})
            source["parsed_snapshot"] = snapshot.relative_to(out).as_posix()
        print(anchor, paper["title"][:60], source["status"], len(spans), flush=True)
        return {**edge, "fulltext": source, "keyword_spans_from_fulltext": spans}

    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(run, hits))
    write_jsonl(out / "hit-fulltext.jsonl", rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=Path("runs"))
    cli.add_argument("--output", type=Path, default=Path("runs/W-10"))
    args = cli.parse_args()
    acquire(args.runs, args.output)
