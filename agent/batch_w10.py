"""Freeze all surfaced S2 citation contexts for the five W-06 works and screen them."""

import argparse
import os
import re
from collections import Counter
from pathlib import Path
from urllib.parse import quote, urlencode

from .batch_sources import read_json
from .batch_w07 import write_jsonl
from .fetch import FetchClient, FetchError
from .representatives_w06 import norm_title
from .smoke_w03 import write_json


S2 = "https://api.semanticscholar.org/graph/v1/paper/"
ALIASES = {
    "lgesql": ["DOI:10.18653/v1/2021.acl-long.198", "ARXIV:2106.01093"],
    "reviewer": ["ACL:2024.lrec-main.816", "DOI:10.63317/48d359hjdvog"],
    "scieval": ["DOI:10.1609/aaai.v38i17.29872", "ARXIV:2308.13149"],
    "chemdfm": ["DOI:10.1016/j.xcrp.2025.102523", "ARXIV:2401.14818"],
    "schema-dst": ["DOI:10.1609/aaai.v34i05.6250"],
}
PATTERNS = {name: re.compile(pattern, re.I) for name, pattern in {
    "we_adopt": r"\bwe\s+adopt(?:ed|ing)?\b", "we_follow": r"\bwe\s+follow(?:ed|ing)?\b",
    "based_on": r"\bbased\s+on\b", "built_upon": r"\bbuil[dt]\s+(?:up)?on\b",
    "use_as_base": r"\b(?:use|used|using|adopt|adopted)\b[^.!?]{0,165}\bas\s+(?:(?:our|the|a)\s+)?base(?:\s+models?)?\b",
    "framework_of": r"\bin\s+the\s+framework\s+of\b", "extending": r"\b(?:extending|we\s+extend(?:ed)?)\b",
    "implementation_follows": r"\bour\s+implementation\s+follows?\b",
}.items()}


def screen(text):
    cleaned = " ".join(text.replace("\u00ad", "").split())
    return [name for name, pattern in PATTERNS.items() if pattern.search(cleaned)]


def collect(runs, out):
    raw = out / "s2-snapshots"
    raw.mkdir(parents=True, exist_ok=True)
    client = FetchClient(out / "http-cache", out / "fetch-ledger.jsonl", timeout=24, max_attempts=3,
                         max_retry_wait=12, host_intervals={"api.semanticscholar.org": 1.2})
    key = os.environ.get("S2_API_KEY") or os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
    headers = {"x-api-key": key} if key else {}
    attempts, edges = [], {}
    reps = read_json(runs / "W-06/representatives.json")["selected"]
    for rep in reps:
        anchor = rep["key"]
        seen = set()
        for i, alias in enumerate(ALIASES[anchor], 1):
            m_path = raw / f"{anchor}-{i}-metadata.json"
            record = {"anchor": anchor, "alias": alias, "pages": []}
            attempts.append(record)
            try:
                if not m_path.exists():
                    url = S2 + quote(alias, safe=":./") + "?fields=title,externalIds,citationCount"
                    m_path.write_bytes(client.get(url, headers=headers).body)
                meta = read_json(m_path)
                record.update(meta=meta, snapshot=m_path.name)
                a, b = norm_title(rep["title"]), norm_title(meta["title"])
                if a != b and (anchor != "chemdfm" or "chemdfm" not in b):
                    record["status"] = "TITLE_MISMATCH"
                    continue
                pid = meta["paperId"]
                if pid in seen:
                    record["status"] = "SAME_S2_WORK"
                    continue
                offset, offsets = 0, set()
                while offset is not None:
                    if offset in offsets:
                        raise ValueError("Repeating citation cursor")
                    offsets.add(offset)
                    f = raw / f"{anchor}-{i}-citations-{offset}.json"
                    if not f.exists():
                        query = urlencode({"offset": offset, "limit": 1000,
                            "fields": "contexts,citingPaper.title,citingPaper.externalIds,citingPaper.openAccessPdf,citingPaper.authors,citingPaper.year"})
                        url = S2 + quote(alias, safe=":./") + "/citations?" + query
                        f.write_bytes(client.get(url, headers=headers).body)
                    page = read_json(f)
                    record["pages"].append(f.name)
                    for item in page["data"]:
                        paper = item.get("citingPaper") or {}
                        doi = (paper.get("externalIds") or {}).get("DOI")
                        ident = (doi.casefold() if doi else None) or paper.get("paperId") or norm_title(paper.get("title") or "")
                        if not ident:
                            record["uninformative_edges"] = record.get("uninformative_edges", 0) + 1
                            continue
                        entry = edges.setdefault((anchor, ident), {"anchor": anchor, "citing": paper, "contexts": [], "aliases": []})
                        entry["aliases"].append(alias)
                        for context in item.get("contexts") or []:
                            if isinstance(context, str) and context.strip() and context not in entry["contexts"]:
                                entry["contexts"].append(context)
                    offset = page.get("next")
                record["status"] = "SCANNED_TO_END"
                seen.add(pid)
            except FetchError as exc:
                record.update(status="FETCH_FAILED", http=exc.status, reason=exc.reason)
            print(anchor, alias, record["status"], flush=True)
    all_edges = list(edges.values())
    hits = []
    for edge in all_edges:
        matched = [{"context": c, "keywords": tags} for c in edge["contexts"] if (tags := screen(c))]
        if matched:
            hits.append({**edge, "hits": matched})
    write_jsonl(out / "s2-citing-pool.jsonl", all_edges)
    write_jsonl(out / "keyword-hits.jsonl", hits)
    summary = {}
    for rep in reps:
        k = rep["key"]
        pool = [e for e in all_edges if e["anchor"] == k]
        subset = [e for e in hits if e["anchor"] == k]
        summary[k] = {"citation_edges_from_s2": len(pool), "edges_with_context": sum(bool(e["contexts"]) for e in pool),
            "context_passages_screened": sum(len(e["contexts"]) for e in pool), "keyword_hit_edges": len(subset),
            "keyword_hit_passages": sum(len(e["hits"]) for e in subset)}
    write_json(out / "s2-coverage.json", {"sources": attempts, "by_anchor": summary,
        "note": "Search counts only. Citation edges are S2 records, with DOI or S2 ID dedup within each anchor. Missing contexts are unassessed."})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=Path("runs"))
    cli.add_argument("--output", type=Path, default=Path("runs/W-10"))
    args = cli.parse_args()
    collect(args.runs, args.output)
