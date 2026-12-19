"""Apply recorded identity, honor and citation reviews to a regenerated queue."""

import hashlib
import re
from collections import Counter, defaultdict
from datetime import date
from urllib.parse import urlsplit

from .batch_w07 import write_jsonl
from .llm.context import LABELS
from .llm.evaluate import read_jsonl, write_json
from .llm.review_queue import POSITIVE
from .llm.survey_citation import is_confirmed_positive
from .field_roster import FIELD_FILES, IDENTITIES
from .prominence_candidates import generate, load_rules, positive_leads, short_id, survey_observations, survey_teacher_exclusions
from .representatives_w06 import norm_title


REVIEW_FILE = "prominence-review.jsonl"
AUTO_REVIEW_FILE = "prominence-auto-review.jsonl"
ATTEMPTS_FILE = "prominence-attempts.jsonl"
CANDIDATES_FILE = "prominence-candidates.jsonl"
EVIDENCE_FILE = "prominence-evidence.jsonl"
AFFILIATION_FILE = "prominence-affiliations.jsonl"
COVERAGE_FILE = "prominence-coverage.json"
POSITIVE_PAPER_SCOPE = "confirmed-positive-v1"


def nonempty_text(value):
    return isinstance(value, str) and bool(value.strip())


def valid_source(source):
    if not isinstance(source, dict) or not nonempty_text(source.get("quote")):
        return False
    if not nonempty_text(source.get("url")):
        return False
    url = urlsplit(source["url"])
    if url.scheme not in {"http", "https"} or not url.netloc:
        return False
    snapshot = source.get("snapshot")
    if not isinstance(snapshot, dict) or not (snapshot.get("reference") or snapshot.get("text")):
        return False
    if "text" in snapshot and (not nonempty_text(snapshot["text"]) or source["quote"] not in snapshot["text"]):
        return False
    if "captured_on" not in source:
        return False
    if source["captured_on"] is not None:
        date.fromisoformat(source["captured_on"])
    return True


def recognized_affiliations(candidates, roster):
    if not isinstance(roster, list):
        raise ValueError("affiliation_roster 须为团队与机构的证据条目列表。")
    result = {}
    for entry in roster:
        label, name = entry["label"], entry["name"]
        institution_id = short_id(entry.get("institution_id"))
        if (label not in {"TOP_TEAM", "TOP_INSTITUTION"} or not nonempty_text(name)
                or not nonempty_text(entry.get("field")) or not valid_source(entry.get("source"))
                or (label == "TOP_INSTITUTION" and not institution_id)
                or (institution_id and not re.fullmatch(r"I[1-9]\d*", institution_id))):
            raise ValueError("团队与机构条目须注明类别、名称、领域和来源。顶尖机构还须提供 OpenAlex 机构 ID。")
        names = {norm_title(value) for value in [name, *entry.get("aliases", [])]} - {""}
        for candidate in candidates:
            for paper in candidate["papers"]:
                if paper["source"] != "OpenAlex" or paper.get("identity_conflict"):
                    continue
                if institution_id and institution_id not in paper["institution_ids"]:
                    continue
                if label == "TOP_TEAM" and not any(
                        f" {term} " in f" {norm_title(affiliation)} " for term in names for affiliation in paper["raw_affiliation"]):
                    continue
                key = paper["anchor"], paper["paper_id"], label, name
                result.setdefault(key, {"anchor": paper["anchor"], "paper_id": paper["paper_id"],
                                       "label": label, "name": name, "field": entry["field"], "source": entry["source"],
                                       "authorship": {key: paper[key] for key in ("name", "position", "snapshot", "institutions",
                                                                                 "raw_affiliation")}})
    return list(result.values())


def check_review(review, candidate):
    cid = review["candidate_id"]
    date.fromisoformat(review["reviewed_on"])
    identity = review["identity"]
    if identity["status"] not in {"CONFIRMED", "CONFLICT", "UNRESOLVED"} or not nonempty_text(identity.get("reason")):
        raise ValueError(f"{cid} 的身份状态或依据无效。")
    papers = {(p["anchor"], p["paper_id"]) for p in candidate["papers"]}
    authenticated_papers = set()
    for proof in identity["evidence"]:
        pair = (proof["anchor"], proof["paper_id"])
        if pair not in papers or not valid_source(proof["source"]):
            raise ValueError(f"{cid} 的署名依据缺少候选论文或可回查的来源。")
        authenticated_papers.add(pair)
    if not authenticated_papers:
        raise ValueError(f"{cid} 缺少署名核对记录。")
    basis = identity.get("matched_on", {})
    if identity["status"] == "CONFIRMED" and not any(
            nonempty_text(basis.get(key)) for key in ("affiliation", "orcid", "personal_publications", "model_evidence")):
        raise ValueError(f"{cid} 的身份确认须注明可对应的机构、ORCID 或个人发表记录。")
    for attempt in review.get("followups", []):
        if not nonempty_text(attempt.get("action")) or not nonempty_text(attempt.get("outcome")) or not valid_source(attempt["source"]):
            raise ValueError(f"{cid} 的补查记录缺少动作、结果或来源。")
    if identity["status"] != "CONFIRMED" and review["honors"]:
        raise ValueError(f"{cid} 的身份仍待确认，不能发布头衔。")
    for honor in review["honors"]:
        year = honor.get("award_year")
        if (not nonempty_text(honor.get("label")) or not valid_source(honor["source"])
                or "award_year" not in honor or (year is not None and (type(year) is not int or not 1800 <= year <= 9999))):
            raise ValueError(f"{cid} 的头衔缺少标签、授予年份字段或可回查来源。")
    return authenticated_papers


def citation_evidence(check, linked, papers, eligible):
    pair = (check["anchor"], check["paper_id"])
    if pair not in papers or check["decision"] not in {"CONFIRMED", "UNRESOLVED", "REJECTED"} or not nonempty_text(check.get("reason")):
        raise ValueError(f"无效的正文复核记录: {pair}。")
    if check.get("linked_evidence_id"):
        record = linked.get(check["linked_evidence_id"])
        if not record or pair != (record["anchor_key"], record["work_id"]):
            raise ValueError(f"正文证据不在该论文或锚点下: {check['linked_evidence_id']}。")
        body = record.get("evidence") or {}
        proof = {"quote": body.get("quote"), "marker": body.get("marker"), "reference": body.get("ref_entries"),
                 "location": body.get("location"), "attribution": record["attribution"],
                 "verifiability": record["verifiability"],
                 "source": {"url": body.get("source_url"), "snapshot": {"reference": check["linked_evidence_id"]}}}
        tags = record["nature"]
    else:
        proof = check.get("proof") or {}
        tags = check.get("nature", [])
        if proof and (not valid_source(proof.get("source")) or proof.get("quote") != proof["source"]["quote"]):
            raise ValueError(f"正文证据缺少可回查来源: {pair}。")
    if not isinstance(tags, list) or any(tag not in LABELS for tag in tags):
        raise ValueError(f"无效的引用性质: {pair}。")
    wants_positive = bool(POSITIVE.intersection(tags)) and check["decision"] == "CONFIRMED"
    joint = check.get("joint_mention", False)
    objects = check.get("joint_objects", [])
    evaluation = check.get("evaluation_attribution")
    if not isinstance(objects, list) or any(not nonempty_text(obj) for obj in objects):
        raise ValueError(f"评价对象须为名称列表: {pair}。")
    if joint and (evaluation != "CITING_PAPER" or len(set(objects)) < 2):
        raise ValueError(f"并列评价须保留至少两个评价对象和论文级归属: {pair}。")
    if wants_positive and "PRAISE" in tags and evaluation != "CITING_PAPER":
        raise ValueError(f"论文评价须明确归于引用论文: {pair}。")
    complete = (nonempty_text(proof.get("quote")) and bool(proof.get("reference"))
                and bool(proof.get("marker")) and bool(proof.get("location"))
                and proof.get("verifiability") == "FULLTEXT" and proof.get("attribution") == "ATTRIBUTED")
    if wants_positive and not complete:
        raise ValueError(f"正向正文证据缺少短引、引用标记、参考条目、位置或归属: {pair}。")
    stable = "\n".join([*pair, str(proof.get("location")), str(proof.get("marker")), proof.get("quote") or ""])
    eid = check.get("evidence_id") or check.get("linked_evidence_id") or "PR-" + hashlib.sha256(stable.encode()).hexdigest()[:16]
    return {"id": eid, "anchor": pair[0], "paper_id": pair[1], "nature": tags,
            "decision": check["decision"], "proof": proof, "joint_mention": joint, "joint_objects": objects,
            "evaluation_attribution": evaluation, "personal_evaluation": False,
            "positive_published": bool(wants_positive and eligible)}


def replay(candidates, reviews, linked_records):
    aliases = {alias: candidate for candidate in candidates for alias in candidate["aliases"]}
    linked = {row["id"]: row for row in linked_records}
    reviewed = defaultdict(list)
    candidates_by_person = defaultdict(set)
    cases = {}
    seen = set()
    confirmed_people = set()
    for row in sorted(reviews, key=lambda r: r["candidate_id"]):
        alias = row["candidate_id"]
        if alias not in aliases or alias in seen:
            raise ValueError(f"声望复核 ID 重复或不在本批候选中: {alias}。")
        seen.add(alias)
        candidate = aliases[alias]
        papers = check_review(row, candidate)
        identity = row["identity"]
        verified = identity["status"] == "CONFIRMED" and bool(row["honors"])
        person_id = identity.get("person_id") or candidate["id"]
        if verified:
            confirmed_people.add(person_id)
        if identity["status"] == "CONFIRMED":
            candidates_by_person[person_id].add(candidate["id"])
        status = "VERIFIED" if verified else "UNKNOWN"
        reviewed[candidate["id"]].append({"candidate_id": alias, "status": status, "identity_status": identity["status"],
                                         "person_id": person_id if identity["status"] == "CONFIRMED" else None,
                                         "reason": identity["reason"], "cohort": row.get("cohort")})
        reviewed_author = {"id": candidate["id"], "review_id": alias,
                           "names": [identity["byline"]] if identity.get("byline") else candidate["names"],
                           "person_id": person_id, "honors": [h["label"] for h in row["honors"]],
                           "identity_status": identity["status"]}
        for check in row.get("citations", []):
            case = citation_evidence(check, linked, papers, verified)
            case_id = case.pop("id")
            published = case.pop("positive_published")
            paper = next(p for p in candidate["papers"] if (p["anchor"], p["paper_id"]) == (case["anchor"], case["paper_id"]))
            final = cases.setdefault(case_id, {"id": case_id, **case, "citing_title": paper["title"], "citing_url": paper["url"],
                                               "positive_published": False, "authors": [], "reviews": []})
            if any(final[k] != value for k, value in case.items()):
                raise ValueError(f"证据 ID {case_id} 重复并对应不同正文判定。")
            final["positive_published"] |= published
            final["authors"].append({**reviewed_author, "positive_supported": published, "authorships": [
                {key: p[key] for key in ("source", "position", "institutions", "snapshot")}
                for p in candidate["papers"] if (p["anchor"], p["paper_id"]) == (case["anchor"], case["paper_id"])]})
            final["reviews"].append({"candidate_id": alias, "reviewed_on": row["reviewed_on"], "reason": check["reason"]})

    for candidate in candidates:
        decisions = reviewed[candidate["id"]]
        people = sorted({r["person_id"] for r in decisions if r["person_id"]})
        related = {cid for person in people for cid in candidates_by_person[person]} - {candidate["id"]}
        status = "VERIFIED" if any(r["status"] == "VERIFIED" for r in decisions) else "UNKNOWN"
        candidate["final"] = {"status": status, "reviews": decisions,
                              "confirmed_person_ids": people, "related_candidate_ids": sorted(related),
                              "reason": ("REVIEW_RECORDED" if decisions else "AWAITING_REVIEW"
                                         if candidate["queue"]["status"] == "PENDING" else "DEFERRED_BUDGET")}
    return sorted(cases.values(), key=lambda case: case["id"]), confirmed_people


def build(output, observations, work, rules_path, *, previous_reviews=None, existence=None, auto_verify=None,
          excluded=frozenset(), verify_units=None, positive_only=False):
    rules, roster, snapshots, metrics = load_rules(rules_path)
    output.mkdir(parents=True, exist_ok=True)
    for key in FIELD_FILES:
        if rules.get(key):
            source = rules_path.parent / rules[key]
            (output / (key + ".json")).write_bytes(source.read_bytes())
    review_path = output / REVIEW_FILE
    if not review_path.exists():
        review_path.write_bytes(previous_reviews.read_bytes() if previous_reviews else b"")
    reviews = read_jsonl(review_path)
    linked_path = work / "evidence-table.jsonl"
    linked = read_jsonl(linked_path) if not positive_only and linked_path.is_file() else []
    directed_ids = set()
    if (work / "discovery/evidence-table.jsonl").is_file():
        from .positive_discovery import discovery_records

        for record in discovery_records(work):
            if not positive_only or is_confirmed_positive(record):
                directed_ids.add(record["id"])
                linked.append(record)
    if positive_only:
        linked = [record for record in linked if record["id"] in directed_ids and is_confirmed_positive(record)]
        leads = defaultdict(set)
        for record in linked:
            leads[record["anchor_key"], record["work_id"]].add(record["id"])
        rows = [row for row in observations if (row["anchor"], row["paper_id"]) in leads]
    else:
        rows = list(observations)
        leads = positive_leads(work)
        for record in linked:
            if record["id"] in directed_ids:
                leads[record["anchor_key"], record["work_id"]].add(record["id"])
        if existence:
            for record in read_jsonl(existence):
                leads[record["anchor"], record["paper_id"]].add("S2:" + record["paper_id"])
    candidates = generate(rows, rules, roster, metrics, leads, excluded=excluded)
    if excluded:
        reviews = [row for row in reviews if row["candidate_id"] not in excluded]
    if positive_only:
        candidate_papers = {alias: {(p["anchor"], p["paper_id"]) for p in c["papers"]}
                            for c in candidates for alias in c["aliases"]}
        scoped_reviews = []
        for row in reviews:
            eligible = candidate_papers.get(row["candidate_id"], set())
            identity = row["identity"]
            proofs = [p for p in identity["evidence"] if (p["anchor"], p["paper_id"]) in eligible]
            if proofs:
                citations = [c for c in row.get("citations", [])
                             if (pair := (c["anchor"], c["paper_id"])) in eligible
                             and c.get("linked_evidence_id") in leads.get(pair, ())]
                scoped_reviews.append({**row, "identity": {**identity, "evidence": proofs}, "citations": citations})
        reviews = scoped_reviews
    automatic = None
    if auto_verify is not None:
        manual_ids = {row["candidate_id"] for row in reviews}
        remaining = [row for row in candidates if manual_ids.isdisjoint(row["aliases"])]
        automatic, attempts = auto_verify(remaining, linked, rules)
        write_jsonl(output / AUTO_REVIEW_FILE, automatic)
        write_jsonl(output / ATTEMPTS_FILE, attempts)
        reviews += automatic
    evidence, confirmed_people = replay(candidates, reviews, linked)
    if "affiliation_roster" in rules:
        affiliations = recognized_affiliations(candidates, rules["affiliation_roster"])
        if FIELD_FILES.keys() & rules.keys():
            pairs = {(r["anchor_key"], r["work_id"]) for r in linked if r.get("positive_for_report")}
            relevant = [a for a in affiliations if (a["anchor"], a["paper_id"]) in pairs]
            affiliations = verify_units(relevant) if verify_units else []
        write_jsonl(output / AFFILIATION_FILE, affiliations)
    queue = [row for row in candidates if row["queue"]["status"] == "PENDING"]
    positives = [case for case in evidence if case["positive_published"]]
    stats = {
        "candidate_count": len(candidates), "authorship_observations": len(rows),
        "anchor_work_pairs": len({(p["anchor"], p["paper_id"]) for c in candidates for p in c["papers"]}),
        "by_source": dict(sorted(Counter(r["source"] for r in rows).items())),
        "queued": len(queue), "deferred": len(candidates) - len(queue),
        "roster_name_matches": sum(bool(row["automatic"]["roster_matches"]) for row in candidates),
        "roster_matches_reviewed": sum(bool(row["automatic"]["roster_matches"] and row["final"]["reviews"]) for row in candidates),
        "pending_in_queue": sum(not row["final"]["reviews"] for row in queue),
        "not_reviewed_outside_queue": sum(row["queue"]["status"] == "DEFERRED" and not row["final"]["reviews"]
                                          for row in candidates),
        "reviewed_candidates": sum(bool(row["final"]["reviews"]) for row in candidates),
        "review_records": len(reviews), "by_review_cohort": dict(sorted(Counter(r.get("cohort", "SURVEY") for r in reviews).items())),
        "identity_review_outcomes": dict(sorted(Counter(r["identity"]["status"] for r in reviews).items())),
        "verified_candidates": sum(row["final"]["status"] == "VERIFIED" for row in candidates),
        "verified_people": len(confirmed_people),
        "citation_evidence_reviewed": len(evidence), "positive_evidence": len(positives),
        "positive_citing_papers": len({case["paper_id"] for case in positives}),
        "verified_people_with_positive_evidence": len({author["person_id"] for case in positives
                                                      for author in case["authors"] if author["positive_supported"]}),
        "rules": {k: v for k, v in rules.items() if k != "rosters"}, "roster_snapshots": snapshots,
        "review_sha256": hashlib.sha256(review_path.read_bytes()).hexdigest(),
    }
    if positive_only:
        stats["paper_scope"] = POSITIVE_PAPER_SCOPE
        stats["confirmed_positive_pairs"] = len(leads)
    if automatic is not None:
        from .auto_prominence import POLICY as HONOR_POLICY

        identity_data = IDENTITIES.read_bytes()
        (output / IDENTITIES.name).write_bytes(identity_data)
        stats["verified_paper_authors_sha256"] = hashlib.sha256(identity_data).hexdigest()
        attempts_by_id = {row["candidate_id"]: row for row in attempts}
        for candidate in queue:
            if not candidate["final"]["reviews"]:
                attempt = attempts_by_id.get(candidate["id"])
                candidate["final"]["reason"] = attempt["reason"] if attempt else "AUTOMATIC_REVIEW_BUDGET"
        stats.update(automated_attempted=len(attempts),
                     online_honor_lookup_attempted=sum(a.get("web_lookup", {}).get("status") not in
                                                       (None, "LOOKUP_LIMIT", "NO_NAME") for a in attempts),
                     online_honor_sources=sum(len(a.get("web_lookup", {}).get("sources", [])) for a in attempts),
                     online_honor_search_skipped=sum(bool(a.get("web_lookup", {}).get("search_skipped")) for a in attempts),
                     online_honor_lookup_status=dict(sorted(Counter(a["web_lookup"]["status"] for a in attempts
                                                              if "web_lookup" in a).items())),
                     roster_matches_attempted=sum(row["id"] in attempts_by_id and bool(row["automatic"]["roster_matches"])
                                                  for row in candidates),
                     automated_verified=len(automatic),
                     automated_pending=sum(a.get("model_reviewed", False) and a["level"] == "U" for a in attempts),
                     automated_indicators_only=sum(a.get("model_reviewed", False) and a["level"] == "C" for a in attempts),
                     automated_without_decision=sum(not a.get("model_reviewed", False) for a in attempts),
                     automatic_evidence_policy=HONOR_POLICY,
                     queued_without_attempt=sum(not row["final"]["reviews"] and row["id"] not in attempts_by_id for row in queue),
                     automatic_review_sha256=hashlib.sha256((output / AUTO_REVIEW_FILE).read_bytes()).hexdigest())
    if directed_ids:
        directed = {row["id"]: directed_ids.intersection(row["automatic"]["citation_leads"])
                    for row in candidates if not directed_ids.isdisjoint(row["automatic"]["citation_leads"])}
        stats["discovery"] = {
            "evidence_count": len(directed_ids),
            "linked_evidence": len(set().union(*directed.values())),
            "candidates": len(directed),
            "queued": sum(row["id"] in directed for row in queue),
            "attempted": sum(cid in attempts_by_id for cid in directed) if automatic is not None else 0,
            "verified_people_with_positive_evidence": len({a["person_id"] for case in positives
                if case["id"] in directed_ids for a in case["authors"] if a["positive_supported"]}),
        }
        if automatic is not None and (FIELD_FILES.keys() & rules.keys()):
            active = [a for a in attempts if a["candidate_id"] in directed]
            stats["discovery"].update(
                roster_hits=sum(bool(a.get("roster_entries")) for a in active),
                levels=dict(Counter(a["level"] for a in active if a.get("model_reviewed"))),
                honor_candidates=sum(any(s["label"] != "RESEARCH_METRICS" for s in a["sources"]) for a in active),
                model_candidates=sum(a.get("model_reviewed", False) for a in active),
                verified_candidate_ids=sum(a["status"] == "VERIFIED" for a in active),
                outcomes=dict(Counter(a["outcome"] for a in active)),
                positive_works=len({e["paper_id"] for e in positives if e["id"] in directed_ids}))
            stats["attempts_by_pool"] = dict(Counter(a["pool"] for a in attempts))
    if "affiliation_roster" in rules:
        stats["verified_affiliation_work_pairs"] = dict(sorted(Counter(r["label"] for r in affiliations).items()))
    if automatic is not None or "affiliation_roster" in rules:
        stats["verified_personal_recognitions"] = dict(sorted(Counter(
            label for _, label in {(r["identity"].get("person_id") or r["candidate_id"], h["label"])
                                  for r in reviews if r["identity"]["status"] == "CONFIRMED" for h in r["honors"]}).items()))
    write_jsonl(output / CANDIDATES_FILE, candidates)
    write_jsonl(output / EVIDENCE_FILE, evidence)
    write_json(output / COVERAGE_FILE, stats)
    return stats


def build_survey(output, work, rules, *, auto_verify=None, verify_units=None):
    from .batch_sources import read_json

    teacher = read_json(work / "selection.json").get("teacher", {})
    excluded = survey_teacher_exclusions(work, teacher)
    return build(output, survey_observations(work), work, rules, auto_verify=auto_verify,
                 excluded=excluded, verify_units=verify_units, positive_only=True)
