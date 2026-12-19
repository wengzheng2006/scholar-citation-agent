"""Render an auditable roster of positive-paper candidate records and the supporting papers."""
from .survey_evidence import web_link
from ..llm.review_queue import POSITIVE
from ..llm.evaluate import read_json, read_jsonl
from ..prominence import CANDIDATES_FILE, ATTEMPTS_FILE


def build_audit(destination, appendix, summary, environment, labels, nature):
    root = destination.parent
    stats = summary.get("prominence", {}).get("discovery", {})
    if "model_candidates" not in stats or summary["prominence"].get("automatic_results_pending_revalidation"):
        return
    candidates = read_jsonl(root / "prominence" / CANDIDATES_FILE)
    attempts = {row["candidate_id"]: row for row in read_jsonl(root / "prominence" / ATTEMPTS_FILE)}
    prior = read_json(root / "baseline.json") if (root / "baseline.json").is_file() else None
    rows = {r["id"]: r for r in appendix if r["line"] == "DIRECTED_DISCOVERY" and r["supports_positive"]}
    people, records = {}, []
    for c in candidates:
        cid = c["id"]
        leads = [key for key in c["automatic"]["citation_leads"] if key in rows]
        if not leads:
            continue
        attempt = attempts.get(cid, {})
        matches = []
        for eid in leads:
            row = rows[eid]
            for author in row.get("prominence", []):
                if not author["positive_supported"] or author["id"] != cid:
                    continue
                pid = author["person_id"]
                person = people.setdefault(pid, {"name": author["names"][0], "level": author.get("level"), "honors": {}, "papers": {},
                                                 "ids": set(), "previous": False})
                person["ids"].add(cid)
                person["previous"] |= bool(prior and cid in prior["prior_verified"])
                for h in author["honor_sources"]:
                    person["honors"][h["label"], h["source"]["quote"]] = h
                paper = person["papers"].setdefault((row["anchor_key"], row["paper_id"]),
                           {"row": row, "uses": {}, "author": author})
                paper["uses"][eid] = sorted(set(row["nature"]) & POSITIVE)
                matches.append(pid)
        indicators = [m for m in c["automatic"]["roster_matches"] if m["label"] == "RESEARCH_METRICS"]
        records.append({"id": cid, "name": " / ".join(c["names"]), "leads": leads,
                        "indicators": indicators,
                        "attempt": attempt, "person": matches[0] if matches else None,
                        "level": attempt.get("level") if attempt.get("model_reviewed")
                        else "U" if c["final"]["reviews"] else None,
                        "metrics": next(
                            (m for m in indicators if m.get("id") in c["aliases"]), {})})
    if prior and prior["authors"] != {r["id"]: r["leads"] for r in records}:
        raise ValueError("定向作者或证据编号与对照组不一致。")
    records.sort(key=lambda r: (not r["person"], r["name"].casefold(), r["id"]))
    ordered = sorted(people.values(), key=lambda a: (a["previous"], a["name"].casefold()))
    for i, person in enumerate(ordered, 1):
        person["section"] = f"person-{i}"
    if len(records) != stats["candidates"] or len(people) != stats["verified_people_with_positive_evidence"]:
        raise ValueError("声望核验明细与汇总不一致。")
    html = environment.get_template("author_audit.html").render(
        stats=stats, people=people, ordered=ordered, records=records, prior=prior,
        added=sum(not a["previous"] for a in ordered), labels=labels, nature=nature, web_link=web_link)
    (destination / "positive-authors.html").write_text(html, encoding="utf8")
