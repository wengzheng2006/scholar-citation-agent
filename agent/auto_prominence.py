"""Find official evidence for prioritized citing authors and record uncertain cases."""

import hashlib
import re
from datetime import datetime, timedelta, timezone
from functools import cache
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import fitz
from bs4 import BeautifulSoup

from .auto_review import PUBLISHABLE_POLICIES
from .batch_sources import pdf_title_matches, retrieve
from .call_budget import BudgetExceeded
from .fetch import FetchClient, FetchError
from .llm.anchored import as_object
from .llm.context import CitationClassifier
from .llm.evaluate import read_json, read_jsonl
from .prominence_candidates import short_id
from .representatives_w06 import norm_title
from .survey import OpenAlex


PROMPT = Path(__file__).parent / "llm/prominence_review.prompt.txt"
HINTS = Path(__file__).resolve().parents[1] / "data/prominence/w10-review.jsonl"
SOCIETIES = {"ACM": "acm.org", "IEEE": "ieee.org", "ISCA": "isca-speech.org", "AAAI": "aaai.org",
             "ACL": "aclweb.org", "AAAS": "aaas.org", "SIAM": "siam.org"}
EMAIL = re.compile(r"[\w.-]+@[\w.-]+\.[a-z]{2,}", re.I)
FELLOW = re.compile(r"\bfellows?\b|会士", re.I)
POLICY = "same-person-honor-v2"
ORGANIZATION = r"(?:" + "|".join(SOCIETIES) + r")"
HONOR_PREDICATE = re.compile(
    rf"(?:is|was|has been|was named|was elected)\s+(?:as\s+)?(?:a[n]?\s+)?"
    rf"(?P<title>Fellow of (?:the )?{ORGANIZATION}(?:(?:,\s*(?:and\s+)?|\s+and\s+)(?:the )?{ORGANIZATION})*"
    rf"|{ORGANIZATION}\s+Fellow)"
    r"(?:\s+(?:since|in)\s+\d{4}|\s*\(\d{4}\))?[.!]?", re.I)
SENTENCE_BREAK = re.compile(r"(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!Prof)(?<!\b[A-Z])\.(?=\s+[A-Z])|[!?。！？]")


def host(url):
    try:
        parts = urlsplit(url or "")
        return (parts.hostname or "") if parts.scheme == "https" and not parts.username and parts.port in (None, 443) else ""
    except ValueError:
        return ""


def under(domain, allowed):
    return bool(domain and any(domain == root or domain.endswith("." + root) for root in allowed))


def words(text):
    return " " + norm_title(text) + " "


def institution_words(text):
    return " " + " ".join(t for t in norm_title(text).split() if t not in {"at", "the", "of"}) + " "


def name_match(name, text):
    tokens = norm_title(name).split()
    if len(tokens) < 2:
        return False
    subject = words(text)
    return any(" " + " ".join(order) + " " in subject
               for order in (tokens, tokens[-1:] + tokens[:-1]))


def name_prefix(name):
    return r"[\s.,'-]+".join(map(re.escape, norm_title(name).split())) + r"\.?(?=\s|[’']|,|$)"


def honor_sentences(text):
    start = 0
    for stop in SENTENCE_BREAK.finditer(text):
        yield text[start:stop.end()].strip()
        start = stop.end()
    if text[start:].strip():
        yield text[start:].strip()


def honor_claim(sentence, names, biography=None):
    for name in names:
        subjects = [name_prefix(name)]
        if biography and name == names[0] and len(norm_title(name).split()) >= 2:
            subjects.append(r"(?:Dr\.|Prof\.|Professor)\s+" + re.escape(norm_title(name).split()[-1]))
        subject = re.match(rf"(?:{'|'.join(subjects)})\s+", sentence, re.I)
        if not subject or not (predicate := HONOR_PREDICATE.fullmatch(sentence[subject.end():])):
            continue
        title = predicate["title"]
        labels = [society + "_FELLOW" for society in SOCIETIES if re.search(rf"\b{society}\b", title, re.I)]
        year = re.search(r"\b\d{4}\b", sentence[predicate.end("title") + subject.end():])
        return {"quote": sentence, "labels": labels, "subject": subject[0].strip(),
                "binding": "PROFILE_BIOGRAPHY" if biography else "EXPLICIT_SUBJECT",
                "antecedent": biography or subject[0].strip(), "award_year": int(year[0]) if year else None}
    return None


def author_block(pdf, paper, names):
    with fitz.open(pdf) as doc:
        if not pdf_title_matches(doc, paper["title"]):
            return "", [], [], False
        front = doc[0].get_text()[:3500]
    block = re.split(r"(?im)^\s*(?:abstract|摘要)\b", front, maxsplit=1)[0]
    block = block if block != front else "\n".join(block.splitlines()[:14])
    # Strip affiliation markers for the name test while retaining them in the snapshot.
    markers = re.sub(r"(?<=[^\W\d_])[\d¹²³⁴⁵⁶⁷⁸⁹]+", " ", block)
    matched_name = any(name_match(name, markers) for name in names)
    deindexed = re.sub(r"(?m)^\s*[\d¹²³⁴⁵⁶⁷⁸⁹]+(?=[^\W\d_])", "", block)
    institutions = [name for name in paper["institutions"] if institution_words(name) in institution_words(deindexed)]
    # The final match is just an identity signal for the model. It must check
    # whether the source attributes this address/affiliation to the named author.
    emails = EMAIL.findall(block)
    for email in list(emails):
        # PDF extraction can join an affiliation superscript to the address.
        if re.match(r"[1-9][a-z]", email, re.I) and re.search(rf"(?m)^\s*{email[0]}[A-Z]", block):
            emails.append(email[1:])
    return " ".join(block.split()), institutions, emails, matched_name


def validate_verdict(obj, item):
    if (type(obj["same_person"]) is not bool or not isinstance(obj["identity_quote"], str)
            or not isinstance(obj["reason"], str) or not obj["reason"].strip()
            or not isinstance(obj["honors"], list) or (not obj["same_person"] and obj["honors"])):
        raise ValueError("SCHEMA_FIELDS")
    if obj["same_person"]:
        quote = obj["identity_quote"]
        if not quote or not any(quote in text for text in item["official"]):
            raise ValueError("QUOTE_NOT_EXACT_SUBSTRING")
    for honor in obj["honors"]:
        if not isinstance(honor, dict) or set(honor) != {"label", "quote", "award_year"}:
            raise ValueError("SCHEMA_FIELDS")
        label, quote, year = honor["label"], honor["quote"], honor["award_year"]
        if not isinstance(label, str) or label not in item["allowed_honors"] or not isinstance(quote, str):
            raise ValueError("SCHEMA_FIELDS")
        if not any(quote in text for text in item["official"]):
            raise ValueError("QUOTE_NOT_EXACT_SUBSTRING")
        claim = next((claim for claim in item["honor_assertions"] if quote == claim["quote"] and label in claim["labels"]), None)
        if not claim:
            raise ValueError("HONOR_SUBJECT_NOT_BOUND")
        if year is not None and (type(year) is not int or not 1800 <= year <= 9999
                                 or year != claim["award_year"]):
            raise ValueError("QUOTE_NOT_EXACT_SUBSTRING")
    return obj


def decode(raw, item):
    return validate_verdict(as_object(raw, {"same_person", "honors", "identity_quote", "reason"}), item)


def search_links(client, name, domains, orcid):
    term = f'(Fellow OR "{orcid}")' if orcid else "Fellow"
    query = f'"{name}" {term} (' + " OR ".join("site:" + d for d in sorted(domains)) + ")"
    res = client.get("https://html.duckduckgo.com/html/?" + urlencode({"q": query}))
    soup = BeautifulSoup(res.body, "html.parser")
    return list(dict.fromkeys(
        url for a in soup.select("a.result__a[href]")
        if under(host(url := parse_qs(urlsplit(a["href"]).query).get("uddg", [a["href"]])[0]), domains)
    ))


def official_material(raw, names, institutions, emails, orcid, *, profile):
    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup.select("script, style, noscript, nav, footer, aside"):
        tag.decompose()

    def text(node):
        return " ".join(node.stripped_strings)

    def overlap(identity):
        return {"affiliation": next((n for n in institutions if institution_words(n) in institution_words(identity)), ""),
                "orcid": orcid if orcid and orcid in identity else "",
                "email": next((e for e in emails if e.casefold() in identity.casefold()), "")}

    headings = soup.select("h1")
    heading = headings[0] if profile and len(headings) == 1 and any(
        norm_title(n) == norm_title(text(headings[0])) for n in names) else None
    profile_container = (heading.find_parent(["article", "main"]) or soup.body or soup) if heading else None
    intro_sections = {}
    profile_identity = ""
    if heading:
        identity_nodes = [heading, *profile_container.select("address, a[href^='mailto:']")]
        if intro := profile_container.find("p"):
            if any(re.match(name_prefix(n), text(intro), re.I) for n in names):
                identity_nodes.append(intro)
        profile_identity = "\n".join(dict.fromkeys(text(n) for n in identity_nodes))
        for section in profile_container.select("section"):
            title, first = section.find(["h2", "h3"]), section.find("p")
            if (title and first and norm_title(text(title)) in {"about", "biography", "bio", "about me"}
                    and any(re.match(name_prefix(n), text(first), re.I) for n in names)):
                other_mentions = text(section)
                for name in names:
                    other_mentions = re.sub(name_prefix(name), "", other_mentions, flags=re.I)
                surname = norm_title(names[0]).split()[-1]
                competing = re.search(rf"\b(?!Professor\b)[A-Z][a-z]+(?:\s+[A-Z]\.)?\s+(?i:{re.escape(surname)})\b",
                                      other_mentions)
                if not competing:
                    intro_sections[id(section)] = next(honor_sentences(text(first)))
                    profile_identity += "\n" + text(first)
    matches = overlap(profile_identity)
    scopes = [text(heading)] if heading else []
    for value in matches.values():
        if value and (ix := profile_identity.casefold().find(value.casefold())) >= 0:
            scopes.append(profile_identity[max(0, ix - 55):ix + len(value) + 55])
    assertions = []
    for table in soup.select("table"):
        header = table.find("tr")
        if not header or [norm_title(text(cell)) for cell in header.find_all("th", recursive=False)] != [
                "name", "affiliation", "honor"]:
            continue
        for row in table.select("tr"):
            cells = [text(cell) for cell in row.find_all("td", recursive=False)]
            if len(cells) != 3 or not any(norm_title(cells[0]) == norm_title(n) for n in names):
                continue
            row_matches = overlap(cells[1])
            if any(row_matches.values()) and (claim := honor_claim(f"{cells[0]} is {cells[2]}", names)):
                claim.update(quote=" ".join(cells), binding="ROSTER_ROW")
                assertions.append(claim)
                scopes.append(claim["quote"])
                matches = row_matches
    for node in soup.select("p, li, td, dd"):
        block = text(node)
        if not FELLOW.search(block):
            continue
        biography = intro_sections.get(id(node.find_parent("section")))
        in_profile = heading is not None and any(parent is profile_container for parent in node.parents)
        if not in_profile or not any(matches.values()):
            row_matches = overlap(block)
            if not any(row_matches.values()):
                continue
        else:
            row_matches = matches
        for sentence in honor_sentences(block):
            if claim := honor_claim(sentence, names, biography):
                assertions.append(claim)
                scopes.extend((block, claim["antecedent"]))
                matches = row_matches if not any(matches.values()) else matches
    if not any(matches.values()):
        return None
    return list(dict.fromkeys(scopes)), matches, assertions


def source(url, quote, today, snapshot):
    return {"url": url, "quote": quote, "captured_on": today, "snapshot": snapshot}


def linked_citations(linked, paper):
    for row in linked.get((paper["anchor"], paper["paper_id"]), []):
        objects = row.get("joint_objects", [])
        yield {"anchor": paper["anchor"], "paper_id": paper["paper_id"], "linked_evidence_id": row["id"],
               "decision": "CONFIRMED", "reason": "正文有已复核的短引、标记与参考条目，作者署名和头衔已另行核验。",
               "joint_mention": bool(objects), "joint_objects": objects,
               "evaluation_attribution": "CITING_PAPER" if "PRAISE" in row["nature"] else None}


def verify(destination, work, candidates, linked, settings, budget, sources):
    limit = settings.get("automatic_review_budget", 8)
    if not limit:
        return [], []
    today = datetime.now(timezone(timedelta(hours=8))).date().isoformat()
    client = FetchClient(work / "http-cache", destination / "fetch-ledger.jsonl", timeout=8, max_attempts=1,
                         host_intervals=budget.intervals({}) if budget else None, budget=budget)
    classifier = CitationClassifier(work / "api-ledger.jsonl", cache=work / "model-cache", prompt_path=PROMPT,
                                    decoder=decode, input_validator=lambda item: None, budget=budget)
    oa = OpenAlex(client, destination / "index")
    hints = {row["candidate_id"]: [h["source"]["url"] for h in row["honors"]]
             for row in read_jsonl(HINTS)} if HINTS.is_file() else {}
    selected = {short_id(r["work"]["id"]): r["fulltext"] for r in read_json(work / "acquisition.json")} if (
        work / "acquisition.json").exists() else {}
    available = {}
    for row in linked:
        reviewed = (row["review_status"] == "REVIEWED" or
                    row["review_status"] == "AUTO_VERIFIED" and row.get("evidence_policy") in PUBLISHABLE_POLICIES)
        if (reviewed and row["attribution"] == "ATTRIBUTED" and row["evidence"]
                and row["verifiability"] == "FULLTEXT" and row["nature"]):
            available.setdefault((row["anchor_key"], row["work_id"]), []).append(row)

    @cache
    def get_pdf(pid, snapshot):
        meta = selected.get(pid)
        if meta and meta["status"] == "FULLTEXT":
            return work / meta["path"], meta
        path = work / "index" / Path(snapshot).name
        if not path.is_file():
            return None, {}
        original = next((w for w in read_json(path)["results"] if short_id(w["id"]) == pid), None)
        if not original:
            return None, {}
        (destination / "pdfs").mkdir(exist_ok=True)
        meta = retrieve(client, {"work": original}, destination, source_order=sources["fulltext_routes"] if sources else None)
        return (destination / meta["path"], meta) if meta["status"] == "FULLTEXT" else (None, meta)

    @cache
    def institution_host(iid):
        try:
            return host(oa.get("institutions/" + iid, iid, select="id,homepage_url").get("homepage_url"))
        except (FetchError, OSError, ValueError):
            return ""

    reviews, attempts = [], []
    queued = [candidate for candidate in candidates if candidate["queue"]["status"] == "PENDING"]
    priority = [candidate for candidate in queued if candidate["queue"]["reason"] != "FIXED_SEED_AUDIT"]
    audits = [candidate for candidate in queued if candidate["queue"]["reason"] == "FIXED_SEED_AUDIT"]
    main_slots = limit - 1 if limit >= 3 and audits else limit
    main = priority[:main_slots]
    scheduled = main + audits[:limit - len(main)]
    for candidate in scheduled:
        cid = candidate["id"]
        attempt = {"candidate_id": cid, "status": "PENDING", "sources": [], "reason": "未取得足以核实身份和头衔的原始材料。"}
        attempts.append(attempt)
        papers = sorted(candidate["papers"], key=lambda p: (
            not any(r["positive_for_report"] for r in available.get((p["anchor"], p["paper_id"]), [])),
            p["paper_id"] not in selected, p["source"] != "OpenAlex", p["paper_id"]))
        try:
            seen_pairs = set()
            for paper in papers:
                pair = (paper["anchor"], paper["paper_id"])
                if pair in seen_pairs:
                    continue
                if len(seen_pairs) == 2:
                    break
                seen_pairs.add(pair)
                if paper.get("identity_conflict"):
                    attempt["reason"] = "索引中的 ORCID 相互冲突。"
                    continue
                pdf, meta = get_pdf(paper["paper_id"], paper["snapshot"])
                if not pdf:
                    attempt["sources"].append({"url": paper["url"], "outcome": meta.get("reason", "NO_PRIMARY_PAPER"),
                                               "attempts": meta.get("attempts", [])})
                    continue
                names = list(dict.fromkeys(filter(None, [paper["name"], paper.get("raw_name")])))
                block, institutions, emails, matched_name = author_block(pdf, paper, names)
                original = {"reference": pdf.relative_to(destination.parent).as_posix(),
                            "sha256": meta["sha256"], "page": 1, "text": block}
                if not matched_name:
                    attempt["sources"].append({"url": paper["url"], "outcome": "AUTHOR_NOT_MATCHED" if block else "PAPER_TITLE_MISMATCH",
                                               "snapshot": original})
                    attempt["reason"] = "索引署名与公开论文首页未能对应。"
                    continue
                domains = {domain.removeprefix("www.") for iid in paper["institution_ids"][:2]
                           if re.fullmatch(r"I\d+", iid) and (domain := institution_host(iid))}
                societies = set(SOCIETIES.values())
                allowed = domains | societies
                urls = [url for alias in candidate["aliases"] for url in hints.get(alias, [])]
                urls += [match["url"] for match in candidate["automatic"]["roster_matches"]]
                urls = list(dict.fromkeys(url for url in urls if under(host(url), allowed)))

                def official_pages():
                    yield from urls[:3]
                    if len(urls) < 3 and names:
                        links = [url for url in search_links(client, names[0], allowed, paper["orcid"]) if url not in urls]
                        attempt["sources"].append({"discovery": "OFFICIAL_DOMAIN_SEARCH", "name": names[0],
                                                   "domains": sorted(allowed), "orcid": paper["orcid"], "results": links[:3]})
                        yield from links[:3 - len(urls)]

                for url in official_pages():
                    checked = {"url": url}
                    attempt["sources"].append(checked)
                    try:
                        result = client.get(url)
                        if not under(host(result.url), allowed):
                            checked["outcome"] = "REDIRECT_OUTSIDE_OFFICIAL_DOMAINS"
                            continue
                        material = official_material(result.body, names, institutions, emails, paper["orcid"],
                                                     profile=under(host(result.url), domains))
                        if material is None:
                            checked["outcome"] = "NO_MATCHED_OFFICIAL_MATERIAL"
                            continue
                        scopes, matches, assertions = material
                        if not assertions:
                            checked.update(outcome="HONOR_SUBJECT_NOT_BOUND", sha256=hashlib.sha256(result.body).hexdigest())
                            attempt["reason"] = "官方材料中的头衔未能绑定到该署名作者，身份与头衔关联仍待核。"
                            continue
                        document = {"sha256": hashlib.sha256(result.body).hexdigest(), "text": scopes,
                                    "honor_assertions": assertions}
                        checked.update(outcome="OFFICIAL_MATERIAL", snapshot=document)
                        payload = {"names": names, "paper": block, "official": scopes, "identity_matches": matches,
                                   "honor_assertions": assertions, "allowed_honors": [s + "_FELLOW" for s in SOCIETIES]}
                        try:
                            model = validate_verdict(classifier.classify(payload, run_id=f"{cid}:honors"), payload)
                        except (RuntimeError, ValueError) as exc:
                            checked.update(outcome="HONOR_REVIEW_UNVERIFIED", reason=str(exc))
                            attempt["reason"] = f"头衔自动核验未通过 · {exc}"
                            continue
                        checked["decision"] = model
                        if not model["same_person"] or not model["honors"]:
                            attempt["reason"] = model["reason"]
                            continue
                        link = next((a["effective_url"] for a in meta.get("attempts", [])
                                     if a.get("outcome") == "FULLTEXT" and a.get("effective_url")), paper["url"])
                        def official_proof(quote):
                            return source(result.url, quote, today, {"sha256": document["sha256"],
                                          "text": next(text for text in scopes if quote in text)})

                        honors = {h["label"]: {"label": h["label"], "award_year": h["award_year"],
                                               "source": official_proof(h["quote"]),
                                               "subject_binding": next(claim for claim in assertions if
                                                   claim["quote"] == h["quote"] and h["label"] in claim["labels"])}
                                  for h in model["honors"]}
                        reviews.append({"candidate_id": cid, "reviewed_on": today, "cohort": "AUTO", "evidence_policy": POLICY,
                                        "identity": {"status": "CONFIRMED", "reason": model["reason"],
                                                     "matched_on": {**matches, "personal_publications": matches["email"]},
                                                     "evidence": [{"anchor": paper["anchor"], "paper_id": paper["paper_id"],
                                                                   "source": source(link, block, None, original)}]},
                                        "honors": list(honors.values()), "citations": list(linked_citations(available, paper)),
                                        "followups": [{"action": "核对官方来源中的身份", "outcome": model["reason"],
                                                       "source": official_proof(model["identity_quote"])}]})
                        attempt.update(status="VERIFIED", reason=model["reason"])
                        break
                    except FetchError as exc:
                        checked.update(outcome=exc.reason, http_status=exc.status)
                if attempt["status"] == "VERIFIED":
                    break
        except (BudgetExceeded, FetchError, OSError, RuntimeError, ValueError) as exc:
            attempt["reason"] = f"自动核验暂未完成 · {getattr(exc, 'reason', str(exc))}"
    return reviews, attempts
