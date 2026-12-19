"""Find positive citation evidence from the entire eligible citing pool."""

import argparse
import hashlib
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from pathlib import Path
from time import monotonic

from .batch_sources import identity_keys, ranked_candidates
from .structured import acquire
from .batch_w07 import write_jsonl
from .batch_w09 import locate_citations, model_inputs
from .batch_w10 import ALIASES
from .call_budget import BudgetExceeded, CallBudget
from .context_retry import NO_CONTEXT_FULLTEXT, citation_status, missing_context_works, source_interrupted
from .review_priority import LABELS, effective_priority, sort_reviews
from .topic_relevance import anchor_names, pool_topics
from .fetch import FetchClient
from .field_roster import roster_digest
from .llm.anchored import window
from .llm.evaluate import read_json, read_jsonl, write_json
from .llm.fragment_screen import screen
from .llm.review_queue import POSITIVE
from .llm.survey_citation import CLASSIFIED, POLICY as CLASSIFICATION_POLICY, SurveyCitationClassifier
from .parse.attribution import NUMERIC, compact
from .profile_review import LEVELS, LEVEL_PRIORITY, material_level
from .prominence_candidates import (load_rules, openalex_observations, roster_matches, semantic_scholar_authorships,
                                    short_id, survey_teacher_exclusions)
from .report.w09_evidence import selected_evidence
from .representatives_w06 import doi_value, norm_title
from .survey_sources import normalize_s2, s2_citing_pool, s2_identifiers, source_settings


DISCOVERY_POLICY = "directed-review-v11-supplement"
SUPPLEMENT_PER_WORK = 3
SUPPLEMENT_TOTAL = 5
SUPPLEMENT_ROUTES = {"NEEDS_MORE_CONTEXT": "UNCERTAIN_FULLTEXT",
                     "NO_CONTEXT": NO_CONTEXT_FULLTEXT, "BACKGROUND_ONLY": "BACKGROUND_FULLTEXT"}
PROBES_PER_WORK = 3
PROBES_TOTAL = 5
SIGNALS = {
    "adoption": (6, r"\b(?:we|our\s+(?:study|method|evaluation|framework|system|experiments?))\b[^.!?]{0,85}\b(?:adopt|use|employ|implement|apply|utilize|utilise|follow|incorporat|integrat|reproduc|replicat|leverage|replace|build|choos|chose|select|sample)\w*\b"),
    "extension": (5, r"\b(?:build(?:ing|s|t)?\s+(?:up)?on|extend(?:s|ed|ing)?|adapt(?:s|ed|ing)?|based\s+on|replace\w*[^.!?]{0,65}\bwith)\b"),
    "resource": (5, r"\b(?:evaluat\w*|test\w*|train\w*|experiment\w*|perform\w*|results?)(?:\s+(?:results?|performance|models?))?\s+(?:on|using|with|across)\b|\b(?:official|public(?:ly\s+available)?|released)\s+(?:benchmark|dataset|data|code|checkpoint|weights|model)\b"),
    "praise": (5, r"\b(?:achiev\w*|deliver\w*|demonstrat\w*|show\w*|obtain\w*)\s+(?:(?:a|an|the|consistently|relatively|very)\s+){0,3}(?:excellent|strong|impressive|promising|robust|competitive|superior|state[- ]of[- ]the[- ]art|sota)\b|\b(?:outperform\w*|effective(?:ness)?|sota performance|reliable performance|superior results)\b"),
    "design": (2, r"\b(?:base\s+models?|downstream|ablation|benchmark|dataset|checkpoints?|baseline|methodology|experimental settings?|evaluation protocol|implementation)\b"),
    "limitation": (-2, r"\b(?:did\s+not|do\s+not|fails?\s+to|unable\s+to|was\s+not)\b"),
}
PATTERNS = {key: (weight, re.compile(pattern, re.I)) for key, (weight, pattern) in SIGNALS.items()}
STOP = set("the a an is on with for of to in and how what using through from their this can llm large language model models enhanced based".split())
SUBSTANTIVE = {"adoption", "extension", "resource", "praise"}
IMPLEMENTATION_CUE = re.compile(
    r"\bfollowing\s+(?:(?:the|a)\s+)?(?:setup|protocol|approach|settings?|procedure|design)\b"
    r"|\b(?:built|building)\s+(?:up)?on\b|\b(?:released|official)\s+test\s+set\b", re.I)


def keyword_hits(text):
    # Remove PDF line-break hyphenation only for keyword matching. Evidence is verbatim.
    text = re.sub(r"(?<=\w)-\s+(?=\w)", "", text.replace("\u00ad", ""))
    text = " ".join(text.split())
    return [name for name, (_, pattern) in PATTERNS.items() if pattern.search(text)]


def signal_score(hits):
    return sum(PATTERNS[key][0] for key in hits)


def context_keys(paper):
    ids = paper.get("externalIds") or {}
    keys = {f"title:{norm_title(paper.get('title') or '')}"}
    if doi := doi_value(ids.get("DOI")):
        keys.add(doi)
    if arxiv := ids.get("ArXiv"):
        keys.add("arxiv:" + arxiv.split("v", 1)[0])
    if pid := paper.get("paperId"):
        keys.add("https://www.semanticscholar.org/paper/" + pid)
    return keys


def representative_edges(edges, representative):
    key, anchor = representative["key"], representative["anchor"]
    identifiers = {i.casefold() for i in s2_identifiers(anchor)}
    for edge in edges:
        edge_anchor = edge.get("anchor")
        if edge_anchor == key or identifiers.intersection(i.casefold() for i in ALIASES.get(edge_anchor, ())):
            yield edge


def context_index(edges, representative):
    index = defaultdict(set)
    for edge in representative_edges(edges, representative):
        matched = {tuple(hits) for text in edge.get("contexts", ()) if (hits := keyword_hits(text))}
        for identity in context_keys(edge.get("citing") or {}):
            index[identity].update(matched)
    return index


def fragment_inputs(ranked, representatives, edges):
    inputs = {}
    for key, ranking in ranked.items():
        rep = representatives[key]
        texts = defaultdict(set)
        for edge in representative_edges(edges, rep):
            fragments = {s for s in edge.get("contexts", ()) if isinstance(s, str) and s.strip()}
            for identity in context_keys(edge.get("citing") or {}):
                texts[identity].update(fragments)
        papers = []
        for row in ranking:
            work = row["work"]
            keys = work.get("identity_keys") or identity_keys(work)
            fragments = sorted(set().union(*(texts.get(identity, ()) for identity in keys)))
            papers.append({"paper_id": short_id(work["id"]), "title": work["display_name"],
                           "fragments": {f"F{i}": text for i, text in enumerate(fragments, 1)}})
        inputs[key] = ({**rep["anchor"], "publication_date": rep["publication_date"]}, papers)
    return inputs


def words(text):
    return set(norm_title(text).split()) - STOP


def rank_papers(papers, representative, context_leads, exclusions):
    title_words = words(representative["anchor"]["title"])
    ranked = []
    for original_rank, work in enumerate(papers, 1):
        keys = set(work["identity_keys"])
        if keys & exclusions:
            continue
        signals = set().union(*(context_leads.get(key, set()) for key in keys))
        strongest = max((signal_score(hits) for hits in signals), default=0)
        title_match = len(title_words & words(work["display_name"]))
        # Eligibility and open access come from the survey; context signals and topic overlap provide extra priority.
        score = 7 * max(strongest, 0) + 3 * min(title_match, 7) + int(work["oa_hint"])
        ranked.append({"anchor_key": representative["key"], "rank_in_pool": original_rank,
                       "format_slot": None, "work": work, "score": score, "title_overlap": title_match,
                       "index_keyword_signals": sorted(set().union(*map(set, signals)))})
    ranked.sort(key=lambda row: (-row["score"], row["rank_in_pool"]))
    return [{**row, "discovery_rank": rank} for rank, row in enumerate(ranked, 1)]


def add_named_support(item, paragraphs):
    aliases = [alias for alias in item.get("anchor", {}).get("aliases", []) if len(alias) >= 4]
    if not aliases:
        return item
    names = re.compile(r"\b(?:" + "|".join(map(re.escape, aliases)) + r")\b", re.I)
    number = item["target"]["paragraph_number"]
    candidates = []
    # A page break or float can separate the citation from a continuous explanation.
    for paragraph in paragraphs[max(0, number - 13):number + 12]:
        pn, text = paragraph["paragraph_number"], paragraph["text"]
        if pn == number or not names.search(text):
            continue
        hits = keyword_hits(text)
        candidates.append((-signal_score(hits), abs(number - pn), pn, text))
    additions = [window(f"D{pn}", text, 0, len(text), pn, kind="同方法邻段")
                 for _, _, pn, text in sorted(candidates)[:2]]
    numbers = {w["paragraph_number"] for w in additions}
    windows = [w for w in item["windows"] if w["paragraph_number"] not in numbers]
    return {**item, "windows": [*windows, *additions],
            "supplemental_context": [w["text"] for w in [*windows, *additions]]}


def recovery_trigger(record):
    """Only recover damaged, undecidable mentions with an unambiguous local link."""
    if record["verdict"] != "NEEDS_MORE_CONTEXT":
        return None
    hints = record.get("reference_hints", {})
    fragments = record.get("fragments", {})
    damage = hints.get("damage", {})
    for marker, link in hints.get("markers", {}).items():
        if link.get("other_names") or link.get("ambiguous_year"):
            continue
        named = [ref for ref in link["named_in"] if ref in fragments and ref not in damage
                 and len(compact(fragments[ref])) >= 12]
        if not named:
            continue
        for ref in link["mentions"]:
            if (ref in fragments and damage.get(ref)
                    and record.get("fragment_statuses", {}).get(ref) == "UNCERTAIN"):
                return {"fragment_id": ref, "marker": marker,
                        "named_in": named}
    return None


def screened_candidates(ranking, verdicts):
    for row in ranking:
        record = verdicts[row["anchor_key"], short_id(row["work"]["id"])]
        if record["verdict"] == "FRAGMENT_POSITIVE":
            yield {**row, "fragment_quote": record["evidence"]["quote"]}
        elif trigger := recovery_trigger(record):
            # The intact index sentence checks source identity only. The classifier
            # receives actual linked paragraphs, never a reconstructed quotation.
            yield {**row, "context_recovery": trigger,
                   "fragment_quote": record["fragments"][trigger["named_in"][0]]}


def supplemental_candidates(rows, records, hints, focus):
    """Use only local index signals to propose additional checks, never to grant evidence."""
    groups = {kind: [] for kind in SUPPLEMENT_ROUTES}
    for row in rows:
        work = row["work"]
        pid = short_id(work["id"])
        record = records[row["anchor_key"], pid]
        kind = record["verdict"]
        if kind not in groups or recovery_trigger(record):
            continue
        if not (work.get("oa_hint") or (work.get("has_content") or {}).get("grobid_xml")):
            continue
        related = row.get("title_overlap", 0) >= 2 or any(
            hit["category"] == "CORE" for hit in hints[pid]["keyword_hits"])
        quote = ""
        if kind == "NO_CONTEXT":
            if not related:
                continue
        else:
            # Prefer an intact sentence. Preserve the original fragment verbatim for source matching.
            damage = record.get("reference_hints", {}).get("damage", {})
            status = "UNCERTAIN" if kind == "NEEDS_MORE_CONTEXT" else "BACKGROUND"
            options = []
            for ref, text in record.get("fragments", {}).items():
                if (ref in damage or len(compact(text)) < 12
                        or record.get("fragment_statuses", {}).get(ref) != status):
                    continue
                signals = keyword_hits(text)
                action = bool(SUBSTANTIVE.intersection(signals) or IMPLEMENTATION_CUE.search(text))
                if kind == "BACKGROUND_ONLY" and not (related and action):
                    continue
                if related or action:
                    options.append((action, signal_score(signals), text))
            if not options:
                continue
            quote = max(options)[2]
        groups[kind].append({**row, "fragment_quote": quote, "supplement": kind,
                             "screening_route": SUPPLEMENT_ROUTES[kind]})
    ordered = []
    for candidates in groups.values():
        sort_reviews(candidates, records, focus, LEVEL_PRIORITY, hints)
        ordered.extend(candidates)
    return ordered


def review_queue(ranked, records, focus, *, analysis=None, aliases=None, statistics=None):
    """Append a bounded fallback after normal checks. Preserve the all-missing probe policy."""
    from .investigation_intent import interpret
    from .survey import abstract_excerpt

    analysis = analysis or interpret(focus)
    queue = {}
    probes = {}
    for key, rows in ranked.items():
        stats, hints = pool_topics(rows, records, analysis, (aliases or {}).get(key, []), abstract_excerpt)
        if statistics is not None:
            statistics[key] = stats
        queue[key] = list(screened_candidates(rows, records))
        if rows and all(records[key, short_id(r["work"]["id"])]["verdict"] == "NO_CONTEXT" for r in rows):
            candidates = [{**r, "fragment_quote": "", "screening_route": NO_CONTEXT_FULLTEXT}
                          for r in rows if r["work"].get("oa_hint")
                          or (r["work"].get("has_content") or {}).get("grobid_xml")]
            sort_reviews(candidates, records, focus, LEVEL_PRIORITY, hints)
            probes[key] = candidates[:PROBES_PER_WORK]
        else:
            sort_reviews(queue[key], records, focus, LEVEL_PRIORITY, hints)
            for row in supplemental_candidates(rows, records, hints, focus):
                row["discovery_rank"] = len(queue[key]) + 1
                queue[key].append(row)
    # Allocate the shared allowance round-robin across representative works.
    remaining = PROBES_TOTAL
    for group in zip_longest(*probes.values()):
        for row in group:
            if row is not None and remaining:
                queue[row["anchor_key"]].append(row)
                remaining -= 1
    return queue


def fragment_match_text(text):
    return compact(NUMERIC.sub("", text))


def rank_paragraphs(jobs, limit, *, fragment_quote=""):
    hint = fragment_match_text(fragment_quote)
    proposals = {}
    for base, item, paragraphs in jobs:
        if item is None:
            continue
        hits = keyword_hits(item["context"])
        target = item["target"]
        marker = (target["paragraph_number"], target.get("marker_char_start"), target.get("marker_char_end"))
        local_hits = SUBSTANTIVE.intersection(keyword_hits(item["quote"]))
        score = signal_score(hits) + 3 * len(local_hits)
        if IMPLEMENTATION_CUE.search(item["quote"]):
            score += 3
        proposal = (score, base["id"], hits, (base, item, paragraphs))
        # Match against full text only. The index fragment controls priority
        # and is never passed to the full-text classifier as evidence.
        match = 0
        if hint:
            if hint in fragment_match_text(item["quote"]):
                match = 3
            elif hint in fragment_match_text(item["context"]):
                match = 2
            elif any(hint in fragment_match_text(w["text"]) for w in item.get("windows", [])):
                match = 1
        priority = (-match, -score, base["id"])
        if marker not in proposals or priority < proposals[marker][0]:
            proposals[marker] = (priority, proposal)

    # Rank distinct paragraphs first. A second marker may describe a different use.
    primary, additional = {}, []
    for _, proposal in sorted(proposals.values(), key=lambda row: row[0]):
        number = proposal[3][1]["target"]["paragraph_number"]
        if number in primary:
            additional.append(proposal)
        else:
            primary[number] = proposal
    return [(score, uid, hits, (base, add_named_support(item, paragraphs), paragraphs))
            for score, uid, hits, (base, item, paragraphs) in [*primary.values(), *additional][:limit]]


def paper_pool(survey_work, selection, rep, edges=()):
    scope = selection["scope"]
    earliest, latest = scope.get("citing_from", "0001-01-01"), scope["citing_to"]
    rows = [{**work, "index_sources": ["openalex"]} for name in rep["citation_snapshots"]
            for work in read_json(survey_work / "index" / name)["results"]
            if earliest <= (work.get("publication_date") or "") <= latest]
    semantic_rows, _, _ = normalize_s2(list(edges), rows, earliest, latest)
    rows.extend(semantic_rows)
    candidates, _ = ranked_candidates(list({row["id"]: row for row in rows}.values()), "", set())
    if selection.get("focus", {}).get("research_directions"):
        from .survey import abstract_excerpt

        # Preserve a usable excerpt from a merged version, without carrying full
        # abstracts or inverted indexes through the queue and acquisition files.
        excerpts = {row["id"]: text for row in rows if (text := abstract_excerpt(row))}
        for work in candidates:
            text = excerpts.get(work["id"]) or next(
                (excerpts[wid] for wid in work["version_work_ids"] if excerpts.get(wid)), "")
            work.pop("abstract_inverted_index", None)
            work.pop("abstract", None)
            if text:
                work["abstract_excerpt"] = text
    return candidates


def has_openalex_id(work, pid):
    return any(version.endswith("/" + pid) for version in work["version_work_ids"])


def discovery_evidence(row):
    """Publish a checked positive passage with an anchor-specific, stable ID."""
    auto = row["automatic"]
    if (row["source"]["status"] != "FULLTEXT" or auto["attribution"] != "ATTRIBUTED"
            or not auto.get("reference") or not POSITIVE.intersection(auto["nature"])
            or not any(u["label"] in POSITIVE and u["quote"].strip() for u in auto["uses"])):
        raise ValueError(f"定向引用缺少正向用途或原文证据：{row['id']}")
    proof = selected_evidence(row, reviewed=False, frozen_review=False)
    fmt = row["source"].get("format", "PDF")
    if fmt in ("XML", "HTML"):
        proof["source_file"] = "texts/" + Path(proof.pop("source_pdf")).name
        proof["source_format"] = fmt
        proof["location"].update(kind=fmt.lower() + "_paragraph", ref_id=row["location"]["ref_id"])
    else:
        proof["location"]["pdf_page"] = row["pdf_page"]
        proof["source_pdf"] = "pdfs/" + Path(proof["source_pdf"]).name
    proof["source_url"] = row.get("doi") or next((a.get("effective_url") for a in row["source"].get("attempts", [])
                                                 if a.get("outcome") == "FULLTEXT"), None)
    return {"id": f"D-{row['anchor_key']}-{row['id']}", "anchor_key": row["anchor_key"],
            "work_id": row["work_id"], "title": row["title"], "publication_date": row["publication_date"],
            "attribution": auto["attribution"], "nature": auto["nature"], "evidence": proof,
            "verifiability": "FULLTEXT", "review_status": CLASSIFIED, "positive_for_report": True,
            "classification_policy": CLASSIFICATION_POLICY, "classification_reason": auto["reason"],
            "uses": auto["uses"], "joint_objects": auto.get("joint_objects", []),
            "evaluation_attribution": "CITING_PAPER" if "PRAISE" in auto["nature"] else None}


def discovery_records(work, records=None):
    directory = work / "discovery"
    path = directory / "evidence-table.jsonl"
    if records is None:
        if not path.is_file():
            return []
        records = read_jsonl(path)
    verified = set()
    for record in records:
        proof = record["evidence"]
        field = "source_file" if proof.get("source_file") else "source_pdf"
        pdf = directory / proof[field]
        if not pdf.resolve().is_relative_to(directory.resolve()):
            raise ValueError("定向检索正文文件路径无效")
        key = (pdf, proof["source_sha256"])
        if key not in verified:
            if hashlib.sha256(pdf.read_bytes()).hexdigest() != proof["source_sha256"]:
                raise ValueError(f"定向检索 {proof.get('source_format', 'PDF')} 校验失败：{pdf}")
            verified.add(key)
        proof[field] = pdf.relative_to(work).as_posix()
    return records


def positive_passage(record):
    return (record["automatic"]["attribution"] == "ATTRIBUTED"
            and any(use["label"] in POSITIVE for use in record["automatic"]["uses"]))


def screening_rank(rows, edges, rules, roster, metrics, excluded):
    s2 = {edge["citing"]["paperId"]: edge for edge in edges}
    for row in rows:
        work = row["work"]
        byline = list(openalex_observations(row["anchor_key"], work, ""))
        # OpenAlex provides stable identifiers. Use Semantic Scholar names for papers without that byline.
        if not byline:
            ids = {short_id(value) for value in work.get("version_work_ids", [work["id"]])}
            for pid in sorted(ids & s2.keys()):
                byline.extend(semantic_scholar_authorships(s2[pid], ""))
        levels = {"U"}
        for p in byline:
            aid = p.get("openalex_id") or ("s2:" + str(p["s2_author_id"]) if p.get("s2_author_id") else "")
            if aid in excluded or "orcid:" + p.get("orcid", "") in excluded:
                continue
            matches = roster_matches([p], [p["name"]], [aid] if aid else [], rules, roster)
            levels.update(material_level(m["label"]) for m in matches)
            if aid in metrics:
                levels.add("C")
        row["screening_level"] = max(levels, key=LEVEL_PRIORITY.__getitem__)
    rows.sort(key=lambda row: (-LEVEL_PRIORITY[row["screening_level"]], -row["score"], row["rank_in_pool"]))
    return [{**row, "discovery_rank": rank} for rank, row in enumerate(rows, 1)]


def scan_batches(ranked, targets, batch_size, directory, inspect):
    """Persist each batch and advance only once the whole batch is checked."""
    directory.mkdir(exist_ok=True)
    history = {key: [] for key in ranked}
    cursors = dict.fromkeys(ranked, 0)
    positive = {key: set() for key in ranked}
    stops, budget_stop = {}, False
    extra = Counter()
    while len(stops) < len(ranked):
        # Finish the primary queues first, including any pending budget checkpoint.
        primary = any(k not in stops and cursors[k] < len(rows)
                      and not rows[cursors[k]].get("supplement") for k, rows in ranked.items())
        for key, ranking in ranked.items():
            if key in stops:
                continue
            start = cursors[key]
            if len(positive[key]) >= targets[key]:
                stops[key] = "QUOTA_REACHED"
            elif start >= len(ranking):
                stops[key] = "CANDIDATES_EXHAUSTED"
            else:
                supplement = ranking[start].get("supplement")
                if supplement:
                    if primary:
                        continue
                    if extra[key] >= SUPPLEMENT_PER_WORK or sum(extra.values()) >= SUPPLEMENT_TOTAL:
                        stops[key] = "BACKFILL_LIMIT"
                        continue
                level = ranking[start]["screening_level"]
                batch = []
                remaining = targets[key] - len(positive[key])
                size = 1 if supplement else min(batch_size, 3, remaining)
                for row in ranking[start:start + size]:
                    if (row["screening_level"] != level or row.get("supplement") != supplement or
                            bool(row.get("context_recovery")) != bool(ranking[start].get("context_recovery"))):
                        break
                    batch.append(row)
                path = directory / f"{key}-{start:06d}.json"
                saved = read_json(path) if path.is_file() else {}
                if saved and (budget_stop or not saved["paused"]):
                    result = saved
                elif budget_stop:
                    stops[key] = "BUDGET_LIMIT"
                    continue
                else:
                    result = inspect(key, batch, saved)
                    temp = path.with_suffix(".tmp")
                    write_json(temp, result)
                    temp.replace(path)
                if supplement:
                    extra[key] += 1
                history[key].append(result)
                positive[key].update(row["work_id"] for row in result["decisions"] if positive_passage(row))
                if result["paused"]:
                    budget_stop = True
                    stops[key] = "QUOTA_REACHED" if len(positive[key]) >= targets[key] else "BUDGET_LIMIT"
                else:
                    cursors[key] += len(batch)
    return history, cursors, stops


def assess(proposal, classifier, focus, *, review=False, abstract=""):
    score, _, hits, (base, item, paragraphs) = proposal
    try:
        name = f"{base['anchor_key']}:{base['id']}"
        if focus:
            item = {**item, "调查偏好（仅选择相关证据，不改变判定标准）": focus}
        if review:
            decision = classifier.review(item, paragraphs, run_id=name, abstract=abstract)
        else:
            decision = classifier.classify(item, paragraphs, run_id=name, full_paragraph=True)
    except BudgetExceeded as exc:
        return None, str(exc)
    except (RuntimeError, ValueError) as exc:
        decision = {"attribution": "UNRESOLVED", "nature": [], "reason": str(exc), "uses": []}
    uses = [{**use, "pdf_page": paragraphs[use["paragraph_number"] - 1].get("pdf_page")}
            for use in decision["uses"]]
    return {**base, "citation_input": item, "keyword_signals": hits, "keyword_score": score,
            "pdf_page": paragraphs[base["location"]["paragraph_number"] - 1].get("pdf_page"),
            "automatic": {**decision, "uses": uses, "classification_policy": CLASSIFICATION_POLICY}}, None

def judge_papers(proposals, classifier, focus, rep, previous=None):
    """Review all located windows only for papers with no confirmed use."""
    from functools import partial

    prior = {row["id"]: row for row in (previous or {}).get("decisions", [])}
    pauses = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        first = partial(assess, classifier=classifier, focus=focus)
        for row, pause in pool.map(first, [p for p in proposals if p[1] not in prior]):
            if pause:
                pauses.append(pause)
            else:
                prior[row["id"]] = row
        if not pauses:
            confirmed = {r["work_id"] for r in prior.values() if positive_passage(r)}
            retry = [p for p in proposals if prior[p[1]]["work_id"] not in confirmed
                     and "second_review" not in prior[p[1]]]
            second = partial(first, review=True, abstract=rep.get("abstract_excerpt", ""))
            for row, pause in pool.map(second, retry):
                if pause:
                    pauses.append(pause)
                    continue
                original = prior[row["id"]]
                # Only validated, attributed, verbatim evidence can promote a paper.
                promoted = positive_passage(row)
                chosen = row if promoted else original
                prior[row["id"]] = {**chosen, "second_review": {
                    "initial": original["automatic"], "review": row["automatic"], "promoted": promoted}}
    return [prior[p[1]] for p in proposals if p[1] in prior], pauses


def discover(args, *, budget=None, rules_path=None):
    from .prominence_w10 import SURVEY_RULES

    started = monotonic()
    survey_work = (args.survey_run / "W-09").resolve()
    output = args.output.resolve()
    selection = read_json(survey_work / "selection.json")

    # Identify the active queue so an interrupted survey never mixes old batches.
    checkpoint = {"phase": "screening"}

    def progress(message):
        temp = output / "progress.tmp"
        write_json(temp, {"message": message, **checkpoint})
        temp.replace(output / "progress.json")
        print(message, flush=True)

    output.mkdir(parents=True, exist_ok=True)
    progress("正在合并候选论文和引用语境")
    preferences = selection.get("focus", {})
    focus = {key: value for key, value in preferences.items() if key != "priority"}
    if selection.get("mode") != "directed":
        raise ValueError("请先使用 select 为定向检索建立新索引")
    target_per_work = getattr(args, "target_per_work", 5)
    overrides = getattr(args, "target_overrides", {})
    identity = {"source": str(survey_work), "per_work": args.per_work, "paragraphs": args.paragraphs,
                "contexts": [str(p.resolve()) for p in args.contexts], "live_contexts": args.live_contexts,
                "expect": args.expect, "target_per_work": target_per_work, "target_overrides": overrides}
    state = output / "discovery-input.json"
    if state.is_file():
        previous = read_json(state)
        previous.setdefault("target_per_work", 5)
        previous.setdefault("target_overrides", {})
        if previous != identity:
            raise ValueError("该目录已用于不同的定向检索输入。")
    write_json(state, identity)
    sources = source_settings(selection.get("sources"))
    if budget is None:
        budget = CallBudget(output / "call-budget.json", {})
    client = FetchClient(output / "http-cache", output / "fetch-ledger.jsonl", shared=True, timeout=13,
                         max_attempts=2, budget=budget, host_intervals=budget.intervals({
                             "arxiv.org": 1.25, "api.semanticscholar.org": 1.3}))
    offline_edges = [edge for path in args.contexts for edge in read_jsonl(path)]
    existing = survey_work / "s2-citing-pool.jsonl"
    configured_edges = read_jsonl(existing) if existing.is_file() else []
    index_path = survey_work / "source-coverage.json"
    indexes = read_json(index_path) if index_path.is_file() else {}
    extra_path = survey_work / "s2-context-only.jsonl"
    context_only = read_jsonl(extra_path) if args.live_contexts and extra_path.is_file() else []
    ranked = {}
    online_authors = []
    expected = dict(item.split("=", 1) for item in args.expect)
    reps = {rep["key"]: rep for rep in selection["representatives"]}
    if unknown := overrides.keys() - reps.keys():
        raise ValueError(f"正向配额指定了未入选的代表作：{sorted(unknown)}")
    rules_path = rules_path or SURVEY_RULES
    ranking_identity = {"policy": DISCOVERY_POLICY, "roster_sha256": roster_digest(rules_path),
                        "selection_sha256": hashlib.sha256((survey_work / "selection.json").read_bytes()).hexdigest()}
    if index_path.is_file():
        ranking_identity["index_sha256"] = hashlib.sha256(index_path.read_bytes()).hexdigest()
    rank_state = output / "ranking-state.json"
    contexts_path = output / "context-sources.json"
    context_status = read_json(contexts_path) if contexts_path.is_file() else {}
    interrupted = any(source_interrupted(source) for source in context_status.values())
    if not interrupted and rank_state.is_file() and read_json(rank_state) == ranking_identity:
        ranked = read_json(output / "ranked.json")
        online_authors = read_jsonl(output / "ranking-s2.jsonl")
    else:
        context_status = {}
        rules, roster, _, metrics = load_rules(rules_path)
        excluded = survey_teacher_exclusions(survey_work, selection["teacher"])
        for key, rep in reps.items():
            survey_edges = [edge for edge in configured_edges if edge["anchor"] == key]
            online_edges = []
            indexed_s2 = indexes.get(key, {}).get("providers", {}).get("semantic_scholar")
            if indexed_s2 is not None:
                # Selection already paged this work. Reuse its frozen edges even if the API is down.
                context_status[key] = indexed_s2
                online_edges = [edge for edge in context_only if edge["anchor"] == key]
            elif args.live_contexts:
                # A budget pause must leave this ranking uncommitted. On resume
                # the pool reader reuses every saved page and requests the missing pages.
                try:
                    online_edges, context_status[key] = s2_citing_pool(
                        client, output / "s2-snapshots", key, rep["anchor"],
                        include_abstract=bool(preferences.get("research_directions")))
                except BudgetExceeded as exc:
                    raise BudgetExceeded(f"代表作 {key} 的引用语境获取暂停。{exc}") from exc
            edges = [*survey_edges, *online_edges]
            leads = context_index([*offline_edges, *edges], rep)
            rows = rank_papers(paper_pool(survey_work, selection, rep, edges), rep, leads, set())
            ranked[key] = screening_rank(rows, edges, rules, roster, metrics, excluded)
            online_authors.extend(online_edges)
        write_json(output / "ranked.json", ranked)
        write_json(output / "context-sources.json", context_status)
        write_jsonl(output / "ranking-s2.jsonl", online_authors)
        pending = rank_state.with_suffix(".tmp")
        write_json(pending, ranking_identity)
        pending.replace(rank_state)
    pool_sizes = {key: len(rows) for key, rows in ranked.items()}
    targets = {key: overrides.get(key, target_per_work) for key in ranked}
    if expected:
        ranked = {key: [row for row in rows if any(has_openalex_id(row["work"], pid) for pid in expected)]
                  for key, rows in ranked.items()}
        found = {pid for rows in ranked.values() for row in rows for pid in expected if has_openalex_id(row["work"], pid)}
        if found != expected.keys():
            raise ValueError("回归目标未在定向候选中全部找到。")
        targets = {key: len(rows) for key, rows in ranked.items()}
    ranked_at = monotonic()
    screen_inputs = fragment_inputs(ranked, reps, [*offline_edges, *configured_edges, *online_authors])
    if focus:
        for target, _ in screen_inputs.values():
            target["调查偏好（仅供选择证据，不能放宽正向标准）"] = focus
    progress(f"正在按论文初筛引用片段，共 {sum(pool_sizes.values())} 个候选关系")
    verdicts, screening_paused = screen(output, screen_inputs, budget)
    screening_counts = {key: Counter(verdicts[key, paper["paper_id"]]["verdict"] for paper in papers)
                        for key, (_, papers) in screen_inputs.items()}
    screening_rows = {(key, paper["paper_id"]): {"anchor_key": key, **paper, **verdicts[key, paper["paper_id"]]}
                      for key, (_, papers) in screen_inputs.items() for paper in papers}
    if screening_paused:
        write_jsonl(output / "fragment-screening-progress.jsonl", screening_rows.values())
        checkpoint["screening_counts"] = screening_counts
        progress("初筛尚未完成，已保存片段判定进度")
        reason = next(row["reason"] for row in verdicts.values() if row["verdict"] == "BUDGET_LIMIT")
        raise BudgetExceeded(f"引用片段初筛暂停，保留已核实的全文结果。{reason}")
    write_jsonl(output / "fragment-screening.jsonl", screening_rows.values())
    statistics = {}
    queue = review_queue(ranked, screening_rows, preferences, analysis=selection.get("keyword_analysis"),
                         aliases={k: anchor_names(rep["anchor"]) for k, rep in reps.items()},
                         statistics=statistics)
    write_json(output / "keyword-statistics.json", statistics)
    order = effective_priority(preferences)
    write_json(output / "screened-queue.json", {key: [
        {"paper_id": short_id(row["work"]["id"]), "level": row["screening_level"],
          "discovery_rank": row["discovery_rank"], "priority_scores": row["priority_scores"],
          "title": row["work"]["display_name"], "ranking_reason": row["ranking_reason"],
          "screening_route": row.get("screening_route") or (
              "CONTEXT_RECOVERY" if row.get("context_recovery") else "FRAGMENT_POSITIVE"),
          "supplement": row.get("supplement"),
          "fragment_quote": row.get("fragment_quote"), "context_recovery": row.get("context_recovery")}
        for row in rows] for key, rows in queue.items()})
    screened_at = monotonic()
    (output / "pdfs").mkdir(exist_ok=True)
    manifest = output / "acquisition.json"
    from .survey import OpenAlex
    api_key = OpenAlex(client, output / "index").key

    def acquisition_key(row):
        trigger = row.get("context_recovery") or {}
        return (row["anchor_key"], row["work"]["id"], row.get("screening_route"), row.get("fragment_quote"),
                trigger.get("fragment_id"), trigger.get("marker"), tuple(trigger.get("named_in", ())))

    acquired = ({acquisition_key(row): row["fulltext"] for row in read_json(manifest)}
                if manifest.is_file() else {})

    classifier = SurveyCitationClassifier(output, cache=output / "model-cache", budget=budget)

    def fetch(row):
        record = screening_rows[row["anchor_key"], short_id(row["work"]["id"])]
        probe = row.get("screening_route") == NO_CONTEXT_FULLTEXT and record["verdict"] == "NO_CONTEXT"
        supplement = row.get("supplement")
        if supplement:
            if (supplement not in SUPPLEMENT_ROUTES or supplement != record["verdict"]
                    or row.get("screening_route") != SUPPLEMENT_ROUTES[supplement]
                    or (not probe and row["fragment_quote"] not in record["fragments"].values())):
                raise ValueError("补查候选与初筛记录不一致")
        elif not probe and record["verdict"] != "FRAGMENT_POSITIVE" and not recovery_trigger(record):
            raise ValueError(f"候选不符合全文核查条件：{row['work']['id']}")
        if trigger := row.get("context_recovery"):
            row = {**row, "recovery_quotes": [record["fragments"][ref] for ref in trigger["named_in"]]}
        try:
            return acquire(client, row, output, sources["fulltext_routes"],
                           reps[row["anchor_key"]]["anchor"], api_key), None
        except BudgetExceeded as exc:
            return {"status": "NO_FULLTEXT", "reason": "HTTP_BUDGET_PENDING", "attempts": []}, str(exc)

    def inspect(key, batch, previous):
        batch_started = monotonic()
        level = batch[0]["screening_level"]
        stage = "补取语境并复判" if batch[0].get("context_recovery") else "全文核查"
        if batch[0].get("screening_route") == NO_CONTEXT_FULLTEXT:
            stage = "无片段全文探查"
        if batch[0].get("supplement"):
            stage = "配额不足，补查全文"
        progress(f"{key} · {stage} · 暂定 {level} 档第 {batch[0]['discovery_rank']} 位起的 {len(batch)} 篇")
        for row in previous.get("acquisition", []):
            if row["fulltext"].get("reason") != "HTTP_BUDGET_PENDING":
                acquired[acquisition_key(row)] = row["fulltext"]
        remaining = [row for row in batch if acquisition_key(row) not in acquired
                     or acquired[acquisition_key(row)].get("reason") == "HTTP_BUDGET_PENDING"]
        pauses = []
        with ThreadPoolExecutor(max_workers=6) as pool:
            for row, (fulltext, pause) in zip(remaining, pool.map(fetch, remaining), strict=True):
                acquired[acquisition_key(row)] = fulltext
                if pause:
                    pauses.append(pause)
        acquisition = [{**row, "fulltext": acquired[acquisition_key(row)]} for row in batch]
        fetched_at = monotonic()
        # Parsing is anchor-specific, so isolate parsed snapshots even for shared citing works.
        anchor_output = output / key
        anchor_output.mkdir(exist_ok=True)
        write_json(anchor_output / "selection.json", {"representatives": [reps[key]]})
        rows = [{**row, "fulltext": {**row["fulltext"], "path": "../" + row["fulltext"]["path"]}}
                if row["fulltext"]["status"] == "FULLTEXT" else row for row in acquisition]
        locate_citations(survey_work.parent, anchor_output, rows, partial=True, classify_scope=False,
                         grobid=sources["openalex_grobid_fallback"], budget=budget)
        if sources["openalex_grobid_fallback"]:
            for row in rows:
                if row["fulltext"]["status"] == "FULLTEXT":
                    wid = row["work"]["id"].rsplit("/", 1)[-1]
                    recovery = read_json(anchor_output / "parsed" / f"{wid}.json").get("grobid", {})
                    if recovery.get("status") == "BUDGET_LIMIT":
                        pauses.append(recovery["reason"])
        grouped = defaultdict(list)
        for job in model_inputs(survey_work.parent, anchor_output, candidates=rows):
            grouped[job[0]["work_id"]].append(job)
        hints = {short_id(row["work"]["id"]): "" if row.get("context_recovery") else row["fragment_quote"]
                 for row in batch}
        proposals = [proposal for pid, jobs in grouped.items()
                     for proposal in rank_paragraphs(jobs, args.paragraphs, fragment_quote=hints[pid])]
        located_at = monotonic()
        decisions, pending_pauses = judge_papers(proposals, classifier, focus, reps[key], previous)
        pauses.extend(pending_pauses)
        return {"acquisition": acquisition, "decisions": decisions,
                "screening_level": level,
                "timing_seconds": {"fulltext": fetched_at - batch_started, "locate": located_at - fetched_at,
                                   "analysis": monotonic() - located_at},
                "located": sum(any(job[1] is not None for job in jobs) for jobs in grouped.values()),
                "paragraphs": len(proposals), "paused": bool(pauses), "budget_reason": next(iter(pauses), None)}

    queue_plan = {key: [acquisition_key(row) for row in rows] for key, rows in queue.items()}
    batch_key = hashlib.sha256(repr((ranking_identity, queue_plan)).encode()).hexdigest()[:20]
    batches_dir = output / "batches"
    batches_dir.mkdir(exist_ok=True)
    checkpoint.update(phase="batches", batch_key=batch_key, targets=targets, pool_sizes=pool_sizes)
    progress("正在核查全文")
    history, cursors, stops = scan_batches(queue, targets, args.per_work, batches_dir / batch_key, inspect)
    results, acquisition, coverage = [], [], {}
    for key, batches in history.items():
        rows = [row for batch in batches for row in batch["acquisition"]]
        outcomes = [decision for batch in batches for decision in batch["decisions"]]
        positive_ids = {r["work_id"] for r in outcomes if positive_passage(r)}
        positive_by_level = {level: set() for level in LEVELS}
        for batch in batches:
            positive_by_level[batch["screening_level"]].update(
                r["work_id"] for r in batch["decisions"] if positive_passage(r))
        counts = Counter(row["screening_level"] for row in queue[key])
        checked = Counter(row["screening_level"] for row in queue[key][:cursors[key]])
        batch_counts = Counter(batch["screening_level"] for batch in batches)
        results.extend(outcomes)
        acquisition.extend(rows)
        recovered = {short_id(r["work"]["id"]) for r in rows if r.get("context_recovery")}
        recovery_batches = [b for b in batches if b["acquisition"] and b["acquisition"][0].get("context_recovery")]
        coverage[key] = {"pool_size": pool_sizes[key], "papers_selected": len(rows),
                         "by_format": dict(Counter(r["fulltext"].get("format", "PDF") for r in rows
                                                   if r["fulltext"]["status"] == "FULLTEXT")),
                         "paper_source_hits": sum(a.get("paper_source_hit", False) for r in rows
                                                  for a in r["fulltext"].get("attempts", [])),
                         "paper_timeouts": sum(r["fulltext"].get("reason") == "PAPER_TIMEOUT" for r in rows),
                         "fulltext_cache_hits": sum(a.get("cache_hit", False) for r in rows
                                                    for a in r["fulltext"].get("attempts", [])
                                                    if a.get("outcome") == "FULLTEXT"),
                         "fulltexts": sum(row["fulltext"]["status"] == "FULLTEXT" for row in rows),
                         "located": sum(batch["located"] for batch in batches),
                         "keyword_papers": len({r["work_id"] for r in outcomes if SUBSTANTIVE.intersection(r["keyword_signals"])}),
                         "fallback_contexts": sum(not SUBSTANTIVE.intersection(r["keyword_signals"]) for r in outcomes),
                         "paragraphs": sum(batch["paragraphs"] for batch in batches),
                         "attributed": sum(r["automatic"]["attribution"] == "ATTRIBUTED" for r in outcomes),
                         "outcomes": dict(Counter(r["automatic"]["attribution"] for r in outcomes)),
                         "reviewed_papers": len({r["work_id"] for r in outcomes if "second_review" in r}),
                         "promoted_papers": len({r["work_id"] for r in outcomes if r.get("second_review", {}).get("promoted")}),
                         "positive_papers": len(positive_ids),
                         "total_positive_papers": len(positive_ids), "target_positive_papers": targets[key],
                         "fragment_screening": dict(screening_counts[key]),
                         "context_recovery": {
                             "eligible": sum(bool(r.get("context_recovery")) for r in queue[key]),
                             "attempted": len(recovered), "positive": len(recovered & positive_ids),
                             "located": sum(b["located"] for b in recovery_batches),
                             "seconds": round(sum(sum(b["timing_seconds"].values()) for b in recovery_batches), 3)},
                         "review_priority": order, "priority_labels": [LABELS[k] for k in order],
                         "fragment_quote_priority": True,
                         "timing_seconds": {phase: round(sum(b["timing_seconds"][phase] for b in batches), 3)
                                            for phase in ("fulltext", "locate", "analysis")},
                         "by_level": {level: {"candidates": counts[level], "checked": checked[level],
                                              "batches": batch_counts[level], "positive_papers": len(positive_by_level[level])}
                                      for level in LEVELS},
                         "batches": len(batches), "completed_candidates": cursors[key], "stop_reason": stops[key]}
        supplemental = [b for b in batches if b["acquisition"] and b["acquisition"][0].get("supplement")]
        extras = [r for r in rows if r.get("supplement") and r["fulltext"].get("reason") != "HTTP_BUDGET_PENDING"]
        eligible = sum(bool(r.get("supplement")) for r in queue[key])
        if eligible:
            coverage[key]["supplement"] = {
                "eligible": eligible, "checked": len(extras),
                "by_verdict": dict(Counter(r["supplement"] for r in extras)),
                "fulltexts": sum(r["fulltext"]["status"] == "FULLTEXT" for r in extras),
                "located": sum(b["located"] for b in supplemental),
                "positive": len({short_id(r["work"]["id"]) for r in extras} & positive_ids),
                "http_requests": sum(r["fulltext"].get("supplement_requests", 0) for r in extras),
                "seconds": round(sum(sum(b["timing_seconds"].values()) for b in supplemental), 3)}
        if queue[key] and not queue[key][0].get("supplement") and queue[key][0].get("screening_route") == NO_CONTEXT_FULLTEXT:
            coverage[key]["no_context_fulltext"] = {
                "queued": len(queue[key]), "checked": sum(
                    r["fulltext"].get("reason") != "HTTP_BUDGET_PENDING" for r in rows),
                "fulltexts": coverage[key]["fulltexts"], "located": coverage[key]["located"],
                "positive": len(positive_ids)}
            if stops[key] == "CANDIDATES_EXHAUSTED":
                coverage[key]["stop_reason"] = "FULLTEXT_PROBE_LIMIT"
        providers = dict(indexes.get(key, {}).get("providers", {}))
        retry_index = any(source_interrupted(p) for p in providers.values())
        if key in context_status:
            providers["semantic_scholar"] = context_status[key]
            if "semantic_scholar" not in indexes.get(key, {}).get("providers", {}) and not pool_sizes[key]:
                scope = selection.get("scope", {})
                eligible, _, missing = normalize_s2(
                    [e for e in online_authors if e["anchor"] == key], [],
                    scope.get("citing_from", "0001-01-01"), scope.get("citing_to", "9999-12-31"))
                providers["semantic_scholar"] = dict(context_status[key], eligible=len(eligible),
                                                     missing_publication_date=missing)
        status, message = citation_status(providers, pool_sizes[key])
        coverage[key].update(citation_status=status, citation_message=message, retry_index=retry_index)
        if not pool_sizes[key] and stops[key] == "CANDIDATES_EXHAUSTED":
            coverage[key]["stop_reason"] = "CITATIONS_" + status
    for key in missing_context_works(coverage, context_status):
        coverage[key]["stop_reason"] = "CONTEXT_SOURCE_UNAVAILABLE"
    candidates = [{k: v for k, v in row.items() if k != "fulltext"} for row in acquisition]
    write_json(output / "selection.json", {**selection, "selected": candidates, "candidate_count": len(candidates)})
    write_json(manifest, acquisition)
    selected_ids = {(row["anchor_key"], row["work"]["id"].rsplit("/", 1)[-1]) for row in candidates}
    indexed = {(edge["anchor"], edge["citing"]["paperId"]) for edge in configured_edges}
    additional_ids = selected_ids - indexed
    write_jsonl(output / "s2-citing-pool.jsonl", (edge for edge in online_authors
                if (edge["anchor"], edge["citing"]["paperId"]) in additional_ids))
    positive = [r for r in results if positive_passage(r)]
    write_jsonl(output / "decisions.jsonl", results)
    write_jsonl(output / "positive-evidence.jsonl", positive)
    write_jsonl(output / "evidence-table.jsonl", (discovery_evidence(r) for r in positive))
    write_json(output / "coverage.json", coverage)
    write_json(output / "timing.json", {"ranking_seconds": round(ranked_at - started, 3),
                                       "fragment_screen_seconds": round(screened_at - ranked_at, 3),
                                       "download_and_review_seconds": round(monotonic() - screened_at, 3),
                                       "discovery_seconds": round(monotonic() - started, 3)})
    checkpoint = {"phase": "saved"}
    progress("本轮检索记录已保存")
    for key, row in coverage.items():
        print(f"{key} · {row['citation_message']} · 取得全文 {row['fulltexts']} · 正向 {row['positive_papers']}/{row['target_positive_papers']} · {row['stop_reason']}", flush=True)
    if missing := {pid: label for pid, label in expected.items() if not any(
            pid == row["work_id"] and label in row["automatic"]["nature"] for row in positive)}:
        raise ValueError(f"正向引用回归未通过：{missing}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--survey-run", type=Path, required=True, help="已完成选篇和索引的调查的根目录")
    parser.add_argument("--output", type=Path, required=True, help="独立的定向检索输出目录")
    parser.add_argument("--per-work", type=int, default=16, help="每篇代表作每批候选数")
    parser.add_argument("--target-per-work", type=int, default=5, help="每篇代表作的正向论文目标")
    parser.add_argument("--prominence-config", type=Path, help="用于候选分档的声望名册配置")
    parser.add_argument("--paragraphs", type=int, default=4, help="每篇引用论文的完整段落候选数")
    parser.add_argument("--contexts", type=Path, action="append", default=[], help="既有 Semantic Scholar 引用语境 JSONL 快照")
    parser.add_argument("--live-contexts", action="store_true", help="增查 Semantic Scholar 在线引用语境")
    parser.add_argument("--expect", action="append", default=[], metavar="OPENALEX_ID=LABEL",
                        help="只复跑指定正例，并校验预期用途")
    args = parser.parse_args()
    if not (args.per_work > 0 and args.paragraphs > 0 and args.target_per_work > 0 and
            all(re.fullmatch(r"W[1-9]\d*=[A-Z_]+", item) and item.split("=")[1] in POSITIVE for item in args.expect)):
        parser.error("候选上限须为正数，回归用例须为 OpenAlex 作品 ID 和正向标签。")
    from run import reserve_output

    output, survey = args.output.resolve(), args.survey_run.resolve()
    if output.is_relative_to(survey) or survey.is_relative_to(output):
        parser.error("定向检索须使用独立输出目录。")
    try:
        with reserve_output(output):
            discover(args, rules_path=args.prominence_config)
    except BudgetExceeded as exc:
        parser.exit(1, f"运行暂停：{exc}\n")


if __name__ == "__main__":
    main()
