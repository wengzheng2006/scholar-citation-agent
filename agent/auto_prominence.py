"""Name-first survey workflow. Only a source-backed model decision can publish a person."""
from datetime import datetime, timedelta, timezone

from .batch_w07 import write_jsonl
from .call_budget import BudgetExceeded
from .fetch import FetchClient
from .honor_web_search import POLICY as SEARCH_POLICY, lookup
from .llm.context import CitationClassifier
from .profile_review import (AFFILIATION, LEVEL_PRIORITY, POLICY, PROMPT, Papers, decode_affiliations,
                             decode_profile, material_level, review)


def classifier(destination, budget, prompt, decoder):
    model = CitationClassifier(destination / "profile-model.jsonl", cache=destination / "model-cache",
                               prompt_path=prompt, input_validator=lambda _: None, decoder=decoder,
                               budget=budget, max_tokens=1450)
    model.raw_responses = destination / "profile-model-raw.jsonl"
    return model


def check_affiliations(destination, rows, budget):
    model = classifier(destination, budget, AFFILIATION, decode_affiliations)
    checked = []
    for start in range(0, len(rows), 10):
        batch = rows[start:start+10]
        try:
            decisions = model.classify({"entries": batch}, run_id=f"affiliations:{start}")
        except (ValueError, RuntimeError, BudgetExceeded) as exc:
            decisions = [{"accepted": False, "reason": f"未完成机构复核 · {exc}"} for _ in batch]
        checked.extend({**row, "decision": decision} for row, decision in zip(batch, decisions, strict=True))
    write_jsonl(destination / "affiliation-attempts.jsonl", checked)
    return [r for r in checked if r["decision"]["accepted"]]


def schedule(candidates, settings):
    """Schedule authors backed by confirmed positive evidence."""
    def priority(candidate):
        auto = candidate["automatic"]
        ceiling = max((LEVEL_PRIORITY[material_level(m["label"])] for m in auto["roster_matches"]), default=0)
        return -ceiling, -len(auto["citation_leads"]), candidate["id"]

    positives = [c for c in candidates if c["queue"]["status"] == "PENDING" and c["automatic"]["citation_leads"]]
    positives.sort(key=priority)
    return [("positive", c) for c in positives[:settings.get("automatic_review_budget", 8)]]


def lookup_candidates(ordered, limit):
    """Use limited web lookups across different citing papers first."""
    eligible = [c for _, c in ordered if not any(
        source["label"] != "RESEARCH_METRICS" for source in c["automatic"]["roster_matches"])]
    selected, covered = [], set()
    while eligible and len(selected) < limit:
        index = next((i for i, c in enumerate(eligible)
                      if {p["paper_id"] for p in c.get("papers", [])} - covered), 0)
        candidate = eligible.pop(index)
        selected.append(candidate["id"])
        covered.update(p["paper_id"] for p in candidate.get("papers", []))
    return set(selected)


def verify(destination, work, candidates, linked, settings, budget):
    today = datetime.now(timezone(timedelta(hours=8))).date().isoformat()
    papers = Papers(work, linked)
    model = classifier(destination, budget, PROMPT, decode_profile)
    reviews, attempts = [], []
    lookup_limit = settings.get("online_honor_lookup_limit", 0)
    ordered = schedule(candidates, settings)
    lookup_ids = lookup_candidates(ordered, lookup_limit)
    client = None
    search_blocked_http = None
    for pool, c in ordered:
        cid = c["id"]
        materials = list(c["automatic"]["roster_matches"])
        selected = papers.select(c)
        if not selected:
            continue
        attempt = {"candidate_id": cid, "pool": pool, "status": "PENDING",
                   "model_reviewed": False, "level": "U", "roster_entries": len(materials),
                   "sources": [{"url": m["url"], "label": m["label"]} for m in materials]}
        attempts.append(attempt)
        if not any(m["label"] != "RESEARCH_METRICS" for m in materials):
            if cid in lookup_ids:
                if client is None:
                    client = FetchClient(destination / "honor-web-cache", destination / "honor-web-fetch.jsonl",
                                         timeout=10, max_attempts=1, budget=budget,
                                         host_intervals=budget.intervals({}) if budget else {})
                try:
                    found, trace = lookup(client, c["names"], snapshot_dir=destination / "honor-web-pages",
                                          search_blocked_http=search_blocked_http)
                except BudgetExceeded as exc:
                    attempt.update(outcome="BUDGET_LIMIT", reason=str(exc), web_lookup={"status": "BUDGET_LIMIT"})
                    break
                except (OSError, RuntimeError, ValueError) as exc:
                    found, trace = [], {"status": "SEARCH_FAILED", "errors": [str(exc)], "urls": []}
                search_blocked_http = trace.get("search_blocked_http", search_blocked_http)
                materials.extend(found)
                attempt["web_lookup"] = {**trace, "policy": SEARCH_POLICY,
                                         "sources": [{"url": m["url"], "label": m["label"],
                                                      "quote": m["quote"], "sha256": m["sha256"],
                                                      "reference": m.get("reference"),
                                                      "captured_on": m["captured_on"]} for m in found]}
                attempt["sources"].extend({"url": m["url"], "label": m["label"]} for m in found)
            else:
                attempt["web_lookup"] = {"status": "LOOKUP_LIMIT", "policy": SEARCH_POLICY}
        try:
            descriptions, refs = zip(*(papers.describe(p) for p in selected))
            identities = [p["verified_author_identity"] for p in descriptions if "verified_author_identity" in p]
            if identities:
                attempt["verified_author_identities"] = identities
            item = {"candidate_id": cid, "names": c["names"], "papers": descriptions, "sources": materials}
            decision = model.classify(item, run_id=cid + ":profile")
        except BudgetExceeded as exc:
            attempt.update(outcome="BUDGET_LIMIT", reason=str(exc))
            break
        except (OSError, RuntimeError, ValueError) as exc:
            attempt.update(outcome="REVIEW_FAILED", reason=f"终审未完成 · {exc}")
            continue
        level = decision["level"]
        pairs = [[selected[i]["anchor"], selected[i]["paper_id"]] for i in decision["papers"]]
        attempt.update(model_reviewed=True, level=level, decision=decision, reason=decision["reason"], paper_pairs=pairs)
        if level == "U":
            attempt["outcome"] = "UNRESOLVED" if materials else "NO_MATCH"
        elif level == "C":
            attempt["outcome"] = "INDICATORS_ONLY"
        else:
            reviews.append(review(c, selected, refs, papers, materials, decision, today))
            attempt.update(status="VERIFIED", outcome="VERIFIED")
    return reviews, attempts
