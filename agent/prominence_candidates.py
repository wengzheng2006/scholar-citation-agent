"""Rebuild and prioritize citing authors from frozen index and roster records."""

import hashlib
import re
from collections import defaultdict

from bs4 import BeautifulSoup

from .batch_sources import PAPER_TYPES, read_json
from .llm.evaluate import read_jsonl
from .llm.review_queue import POSITIVE
from .field_roster import FIELD_FILES, load_fields, signature
from .representatives_w06 import doi_value, norm_title


ORDER = ("OFFICIAL_ROSTER_NAME", "POSITIVE_CITATION_LEAD", "PRIORITY_INSTITUTION", "FIELD_CITATION_PERCENTILE")


def short_id(value):
    return (value or "").rstrip("/").rsplit("/", 1)[-1]


def openalex_observations(anchor, work, snapshot):
    wid = short_id(work["id"])
    for position, authorship in enumerate(work.get("authorships") or [], 1):
        author = authorship.get("author") or {}
        aid = short_id(author.get("id"))
        orcid = short_id(author.get("orcid")).upper()
        institutions = authorship.get("institutions") or []
        yield {
            "anchor": anchor, "paper_id": wid, "title": work["display_name"], "url": work.get("doi") or work["id"],
            "doi": doi_value(work.get("doi")), "source": "OpenAlex", "snapshot": snapshot, "position": position,
            "openalex_id": aid if re.fullmatch(r"A[1-9]\d*", aid) and aid != "A9999999999" else "",
            "orcid": orcid if re.fullmatch(r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]", orcid) else "",
            "name": author.get("display_name") or authorship.get("raw_author_name") or "",
            "raw_name": authorship.get("raw_author_name"), "institutions": sorted({i["display_name"] for i in institutions if i.get("display_name")}),
            "institution_ids": sorted({short_id(i["id"]) for i in institutions if i.get("id")}),
            "raw_affiliation": authorship.get("raw_affiliation_strings") or [],
        }


def semantic_scholar_observations(path):
    for edge in read_jsonl(path):
        yield from semantic_scholar_authorships(edge, path.name)


def semantic_scholar_authorships(edge, snapshot):
    paper = edge["citing"]
    wid = paper["paperId"]
    doi = doi_value((paper.get("externalIds") or {}).get("DOI"))
    for position, author in enumerate(paper.get("authors") or [], 1):
        name = author.get("name") or ""
        yield {"anchor": edge["anchor"], "paper_id": wid, "title": paper["title"],
               "url": f"https://doi.org/{doi}" if doi else f"https://www.semanticscholar.org/paper/{wid}",
               "doi": doi, "source": "S2", "snapshot": snapshot, "position": position,
               "s2_author_id": author.get("authorId") or "", "name": name, "raw_name": name,
               "institutions": [], "institution_ids": [], "raw_affiliation": []}


def survey_teacher_exclusions(work, teacher):
    aid = short_id(teacher.get("openalex_id"))
    profile_path = work / "index" / "openalex-author.json"
    profile = read_json(profile_path) if aid and profile_path.is_file() else {}
    orcid = teacher.get("orcid") or (profile.get("orcid") if short_id(profile.get("id")) == aid else None)
    excluded = {aid} if aid else set()
    if orcid:
        excluded.add("orcid:" + short_id(orcid).upper())
    if sid := teacher.get("semantic_scholar_id"):
        excluded.add("s2:" + str(sid))
    return excluded


def legacy_observations(runs):
    source = runs / "W-07b"
    indexes = read_json(source / "stratified-selection.json")["index_metadata"]
    pairs = set()
    for anchor, meta in indexes.items():
        for query in meta["queries"]:
            snapshot = query["snapshot"]
            for work in read_json(source / "index" / snapshot)["results"]:
                pair = (anchor, work["id"])
                if pair not in pairs:
                    yield from openalex_observations(anchor, work, f"W-07b/index/{snapshot}")
                    pairs.add(pair)
    yield from semantic_scholar_observations(runs / "W-10/s2-citing-pool.jsonl")


def survey_observations(work):
    selection = read_json(work / "selection.json")
    scope = selection["scope"]
    for anchor in selection["representatives"]:
        key, cutoff = anchor["key"], anchor["publication_date"]
        snapshots = anchor.get("citation_snapshots")
        if snapshots is None:
            snapshots = sorted(p.name for p in (work / "index").glob(f"{key}-cursor-*.json"))
            if not snapshots:
                snapshots = sorted(p.name for p in (work / "index").glob(f"{key}-page-*.json"))
        seen = set()
        for name in snapshots:
            for row in read_json(work / "index" / name)["results"]:
                date = row.get("publication_date") or ""
                if (row["id"] in seen or date <= cutoff or not scope.get("citing_from", "") <= date <= scope["citing_to"]
                        or row.get("type") not in PAPER_TYPES or not row.get("display_name")
                        or re.match(r"^(?:proceedings of|front matter)\b", row["display_name"], re.I)):
                    continue
                seen.add(row["id"])
                yield from openalex_observations(key, row, f"W-09/index/{name}")
    if (path := work / "s2-citing-pool.jsonl").is_file():
        yield from semantic_scholar_observations(path)
    if (path := work / "discovery/s2-citing-pool.jsonl").is_file():
        for row in semantic_scholar_observations(path):
            yield {**row, "snapshot": "W-09/discovery/s2-citing-pool.jsonl"}


def identity_groups(rows):
    if iter(rows) is rows:
        rows = list(rows)
    people, roster_lookup = {}, defaultdict(set)
    oa_orcids, orcid_ids = defaultdict(set), defaultdict(set)
    for row in rows:
        aid, orcid = row.get("openalex_id"), row.get("orcid")
        if aid and orcid:
            oa_orcids[aid].add(orcid)
            orcid_ids[orcid].add(aid)

    def add(key, alias, record):
        person = people.setdefault(key, {"id": key, "aliases": set(), "names": set(), "papers": []})
        person["aliases"].add(alias)
        if record["name"]:
            person["names"].add(record["name"])
        person["papers"].append(record)

    for row in rows:
        if row["source"] != "OpenAlex":
            continue
        aid = row["openalex_id"]
        observed = oa_orcids.get(aid, set())
        orcid = next(iter(observed)) if len(observed) == 1 else row["orcid"] if not aid else ""
        alias = aid or (f"orcid:{orcid}" if orcid else f"{row['paper_id']}:{row['position']}")
        peers = sorted(i for i in orcid_ids.get(orcid, ()) if len(oa_orcids[i]) == 1)
        key = peers[0] if peers else alias
        record = {**row, "identity_conflict": len(observed) > 1}
        add(key, alias, record)
        if row["name"]:
            for field in {row["doi"], norm_title(row["title"])} - {""}:
                roster_lookup[row["anchor"], field, norm_title(row["name"])].add((key, row["paper_id"], row["position"]))

    for row in rows:
        if row["source"] != "S2":
            continue
        name, key = norm_title(row["name"]), f"s2:{row['s2_author_id'] or row['paper_id'] + ':' + str(row['position'])}"
        original = row["paper_id"]
        doi_matches = roster_lookup[row["anchor"], row["doi"], name]
        matches = doi_matches or roster_lookup[row["anchor"], norm_title(row["title"]), name]
        if len(matches) == 1 and row["s2_author_id"]:
            person, paper, _ = next(iter(matches))
            add(person, person, {**row, "s2_paper_id": original, "paper_id": paper})
        else:
            add(key, key, row)
    return people


def load_rules(path):
    config = read_json(path)
    budget, audit = config["review_budget"], config["audit_slots"]
    if type(budget) is not int or type(audit) is not int or not 0 <= audit <= budget:
        raise ValueError("声望核验预算须为整数，且 0 ≤ audit_slots ≤ review_budget。")
    limit = config.get("automatic_review_budget", 8)
    if type(limit) is not int or limit < 0:
        raise ValueError("automatic_review_budget 须为非负整数。")
    lookup_limit = config.get("online_honor_lookup_limit", 0)
    if type(lookup_limit) is not int or lookup_limit < 0:
        raise ValueError("online_honor_lookup_limit 须为非负整数。")
    if not isinstance(config["seed"], str) or not config["seed"]:
        raise ValueError("声望核验 seed 必须是非空字符串。")
    order = config.setdefault("priority_order", list(ORDER))
    if (not isinstance(order, list) or any(not isinstance(signal, str) for signal in order)
            or sorted(order) != sorted(ORDER)):
        raise ValueError("priority_order 须逐项列出已有的四种排队信号。")
    roster = {}
    snapshots = []
    load_fields(path, config, roster, snapshots)
    for spec in config["rosters"]:
        raw = (path.parent / spec["path"]).read_bytes()
        checksum = hashlib.sha256(raw).hexdigest()
        source = {k: spec[k] for k in ("label", "url", "version", "captured_on")}
        source["sha256"] = checksum
        snapshots.append(source)
        if spec["format"] == "isca_html":
            html = BeautifulSoup(raw, "html.parser")
            entries = []
            for row in html.select("tr"):
                cells = [" ".join(c.stripped_strings) for c in row.find_all("td", recursive=False)]
                if len(cells) == 8 and cells[5].isdigit():
                    entries.append({"name": f"{cells[1]} {cells[0]}", "year": int(cells[5]),
                                    "quote": f"{cells[0]} {cells[1]} {cells[5]}"})
        elif spec["format"] == "json":
            document = read_json(path.parent / spec["path"])
            if isinstance(document, dict):
                if document.get("captured_on") != spec["captured_on"] or document.get("source_url") != spec["url"]:
                    raise ValueError(f"名单快照的抓取日期或来源与配置不一致: {spec['path']}。")
                entries = document["entries"]
                source.update(coverage=document["coverage"], source_sha256=document["source_sha256"],
                              entry_count=len(entries))
                snapshots[-1] = dict(source)
            else:
                entries = document
        else:
            raise ValueError(f"不支持的名单格式: {spec['format']}。")
        if not entries:
            raise ValueError(f"名单快照没有可读条目: {spec['path']}。")
        for entry in entries:
            for name in {norm_title(name) for name in [entry["name"], *entry.get("aliases", [])]} - {""}:
                roster.setdefault(name, []).append({**source, **entry})
    metrics = {}
    if file := config.get("author_metrics"):
        metric_path = path.parent / file
        metrics = read_json(metric_path)
        for entry in metrics.values():
            score = entry.get("field_citation_percentile")
            if type(score) not in (int, float) or not 0 <= score <= 100:
                raise ValueError("作者指标快照中的 field_citation_percentile 须为 0 至 100 的数值。")
        config["author_metrics_sha256"] = hashlib.sha256(metric_path.read_bytes()).hexdigest()
    return config, roster, snapshots, metrics


def positive_leads(work):
    leads = defaultdict(set)
    for filename in ("raw-decisions.jsonl", "evidence-table.jsonl"):
        if (path := work / filename).is_file():
            for row in read_jsonl(path):
                if POSITIVE.intersection(row.get("automatic", row).get("nature", [])):
                    leads[row["anchor_key"], row["work_id"]].add(row["id"])
    return leads


def roster_matches(papers, names, ids, rules, roster):
    paper_ids = {paper["paper_id"] for paper in papers}
    names_for_matching = sorted({norm_title(name) for name in names if name})
    if FIELD_FILES.keys() & rules.keys():
        spellings = {*names, *(p.get("raw_name") for p in papers)}
        names_for_matching += sorted({"field:" + signature(n) for n in spellings if n})
        names_for_matching += ["id:" + cid for cid in ids]
        names_for_matching += sorted({"orcid:" + p["orcid"] for p in papers if p.get("orcid")})
    matches = []
    for name in names_for_matching:
        for entry in roster.get(name, []):
            verified_papers = entry.get("verified_paper_ids")
            if verified_papers is not None and paper_ids.isdisjoint(verified_papers):
                continue
            if entry not in matches:
                matches.append(entry)
    return matches


def generate(rows, rules, roster, metrics, leads, *, excluded=frozenset()):
    candidates = []
    preferred = {norm_title(i) for i in rules.get("priority_institutions", [])}
    for person in identity_groups(rows).values():
        ids = sorted(person["aliases"])
        if not excluded.isdisjoint(ids) or any(
                paper.get("orcid") and "orcid:" + paper["orcid"] in excluded for paper in person["papers"]):
            continue
        names = sorted(person["names"])
        papers = sorted(person["papers"], key=lambda p: (p["anchor"], p["paper_id"], p["source"], p["position"]))
        matches = roster_matches(papers, names, ids, rules, roster)
        evidence_ids = sorted({eid for paper in papers for pid in (paper["paper_id"], paper.get("s2_paper_id"))
                               for eid in leads.get((paper["anchor"], pid), [])})
        institutions = {norm_title(i) for paper in papers for i in paper["institutions"]}
        score = max((metrics[alias].get("field_citation_percentile", -1) for alias in ids if alias in metrics), default=-1)
        signals = [signal for signal, present in (
            ("OFFICIAL_ROSTER_NAME", matches), ("POSITIVE_CITATION_LEAD", evidence_ids),
            ("PRIORITY_INSTITUTION", institutions & preferred), ("FIELD_CITATION_PERCENTILE", score >= 0)) if present]
        priority = 0 if matches else 1 if evidence_ids else 2
        candidates.append({"id": person["id"], "aliases": ids, "names": names, "papers": papers,
                           "automatic": {"status": "UNKNOWN", "priority": priority, "signals": signals,
                                         "roster_matches": matches, "citation_leads": evidence_ids,
                                         "field_citation_percentile": score if score >= 0 else None}})

    def rank(row):
        auto = row["automatic"]
        score = auto["field_citation_percentile"]
        scores = {signal: signal not in auto["signals"] for signal in ORDER}
        scores["FIELD_CITATION_PERCENTILE"] = -score if score is not None else 1
        return (*[scores[signal] for signal in rules["priority_order"]], row["id"])

    candidates.sort(key=rank)
    remainder = [row for row in candidates if row["automatic"]["priority"] == 2]
    budget = min(rules["review_budget"], len(candidates))
    audit_count = min(rules["audit_slots"], len(remainder), budget)
    seed = rules["seed"]
    audit = sorted(remainder, key=lambda row: hashlib.sha256(f"{seed}\n{row['id']}".encode()).hexdigest())[:audit_count]
    sampled = {row["id"] for row in audit}
    main = [row for row in candidates if row["id"] not in sampled][:budget - audit_count]
    if FIELD_FILES.keys() & rules.keys():
        # All positive authors and roster hits bypass the ordinary review cap.
        protected = [row for row in candidates if row["automatic"]["priority"] < 2]
        main = protected + [row for row in remainder if row["id"] not in sampled][:budget - audit_count]
    selected = {row["id"]: i for i, row in enumerate([*main, *audit], 1)}
    for row in candidates:
        cid = row["id"]
        row["queue"] = {"position": selected.get(cid), "status": "PENDING" if cid in selected else "DEFERRED",
                        "reason": "FIXED_SEED_AUDIT" if cid in sampled else "WITHIN_BUDGET" if cid in selected else "REVIEW_BUDGET"}
    return sorted(candidates, key=lambda row: (row["queue"]["position"] is None, row["queue"]["position"] or 0, rank(row)))
