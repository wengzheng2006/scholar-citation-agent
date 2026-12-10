"""Independently review citation passages and retain unresolved outcomes."""

import hashlib
import re
from functools import cache
from pathlib import Path

from . import contextual_review
from .batch_w07 import write_jsonl
from .call_budget import BudgetExceeded
from .llm.anchored import anchored_input, as_object, exact_in, hit_match
from .llm.anchored_v2 import aliases, verify_reference
from .llm.context import ATTRIBUTIONS, LABELS, CitationClassifier
from .llm.evaluate import read_json, read_jsonl
from .llm.review_queue import POSITIVE
from .method_evidence import (LIMITATION, METHOD_ACTIONS, action_binding, baseline_list, inspiration_binding,
                              numbered_objects, reference_named)
from .parse.attribution import compact, context_span


PROMPT = Path(__file__).parent / "llm/independent_review.prompt.txt"
SELECTION_PROMPT = Path(__file__).parent / "llm/method_evidence.prompt.txt"
LEAD = re.compile(r"\b(?:adopt\w*|extend\w*|build(?:s|ing)?\s+on|built\s+(?:on|upon)|based\s+on|"
                  r"follow\w*|integrat\w*|employ\w*|implement\w*|outperform\w*|excel\w*|"
                  r"superior|impressive|effective|successful\w*|state[- ]of[- ]the[- ]art|"
                  r"strong\s+(?:results|performance)|highly\s+effective|we\s+us(?:e|ed|ing))\b"
                  r"|采用|沿用|基于.{0,30}(?:扩展|改进)|优异|优秀|出色|显著优于|表现优良", re.I)
FIELDS = {"attribution", "nature", "quote", "cue", "joint_objects", "reason"}
POLICY = "bound-citation-method-spans-v6"
PUBLISHABLE_POLICIES = {POLICY, "bound-citation-method-spans-v5"}
PRAISE_QUALITY = r"(?:excellent|impressive|strong|superior|outstanding|remarkable|state[- ]of[- ]the[- ]art)"
PRAISE_PREDICATES = (
    (r"(?:(?:has|have)\s+)?(?:achiev(?:e[sd]?)|deliver(?:s|ed)?|obtain(?:s|ed)?|demonstrat(?:e[sd]?)|"
     r"show(?:s|ed|n)?|yield(?:s|ed)?)\s+(?:consistently\s+)?",
     rf"{PRAISE_QUALITY}\s+(?:results?|performance|accuracy|effectiveness)"),
    (r"(?:(?:has|have)\s+)?(?:perform(?:s|ed)?|generaliz(?:e[sd]?))\s+(?:consistently\s+)?",
     r"(?:well|exceptionally well)"),
    (r"(?:is|are|was|were)\s+(?:particularly\s+|highly\s+)?", rf"(?:{PRAISE_QUALITY}|effective|accurate|robust)"),
    (r"(?:(?:has|have)\s+)?(?:significantly\s+)?", r"outperform(?:s|ed)?"),
)
PRAISE_MATCHERS = tuple(re.compile(rf"\b{verb}(?P<evaluation>{quality})\b", re.I) for verb, quality in PRAISE_PREDICATES)
PRAISE_ADJUNCT = re.compile(r"^(?:On|In|Under|Across|For)\s+(?:\([^()]*\)|\[[^\[\]]*\]|[^,;()[\]])+,\s*", re.I)
PRAISE_GROUP = re.compile(r"^(?:both\s+|(?:(?:many|several|two|the)\s+)?"
                          r"(?:(?:classic|prior|previous|existing|recent|representative)\s+){0,2}"
                          r"(?:works|methods|models|approaches|systems)\s+(?:such as|including)\s+)", re.I)
PRAISE_MEMBER = re.compile(r"(?P<name>[A-Z0-9][\w.-]*(?:[- ][A-Z0-9][\w.-]*){0,4})"
                           r"(?:\s+(?:model|method|system|approach))?"
                           r"(?P<refs>(?:\s*(?:\([^()\n]*\b(?:19|20)\d{2}[a-z]?\b[^()\n]*\)"
                           r"|\[\s*\d+(?:\s*[,;–—-]\s*\d+)*\s*\]))*)")
PRAISE_SEPARATOR = re.compile(r"(?:,\s*(?:and\s+)?|\s+and\s+)")


def citation_sentence(item):
    target, text = item["target"], item["context"]
    a, b = target["marker_char_start"], target["marker_char_end"]
    lo, hi = context_span(text, a, b)
    for stop in re.finditer(r"[。！？]\s*", text[lo:hi]):
        end = lo + stop.end()
        if end <= a:
            continue
        hi = end
        break
    preceding = [m.end() for m in re.finditer(r"[。！？]\s*", text[lo:a])]
    lo += preceding[-1] if preceding else 0
    span = text[lo:hi]
    start = lo + len(span) - len(span.lstrip())
    end = lo + len(span.rstrip())
    return text[start:end], (start, end)


def has_method_use(nature, sentence, cue, marker_at, item):
    return all(action_binding(label, sentence, item, marker_at, cue)
               for label in set(nature) & METHOD_ACTIONS.keys())


def praise_binding(sentence, cue, marker_at, item):
    """Bind the citation marker to a named subject of the affirmative predicate."""
    names = {compact(name) for name in aliases(item["anchor"]) if len(compact(name)) >= 3}
    marker_end = marker_at + len(item["in_text_marker"])
    cue_spans = [m.span() for m in re.finditer(re.escape(cue), sentence)]
    for matcher in PRAISE_MATCHERS:
        for predicate in matcher.finditer(sentence):
            start, end = predicate.span("evaluation")
            if not any(lo <= start < end <= hi for lo, hi in cue_spans) or marker_end >= predicate.start():
                continue
            subject = sentence[:predicate.start()].rstrip()
            adjunct = PRAISE_ADJUNCT.match(subject)
            start = adjunct.end() if adjunct else 0
            group = PRAISE_GROUP.match(subject[start:])
            start += group.end() if group else 0
            members = list(PRAISE_MEMBER.finditer(subject, start))
            if not members or members[0].start() != start or members[-1].end() != len(subject):
                continue
            separators = [subject[a.end():b.start()] for a, b in zip(members, members[1:])]
            if any(not PRAISE_SEPARATOR.fullmatch(sep) for sep in separators):
                continue
            if any(compact(m["name"]) in names and m.start("refs") <= marker_at < marker_end <= m.end("refs")
                   for m in members):
                return {"objects": [m["name"] for m in members], "subject": subject[start:],
                        "predicate": predicate[0]}
    return None


def is_lead(row, *, contextual=False):
    if LEAD.search(row.get("quote") or ""):
        return True
    if item := row.get("citation_input"):
        if contextual and contextual_review.METHOD_WORD.search(item["context"]):
            return True
        return any(use for use in method_candidates(item))
    return False


def following_sentence(text, end):
    start = end + len(text[end:]) - len(text[end:].lstrip())
    if start == len(text) or start == end:
        return "", (start, start)
    _, stop = context_span(text, start, start)
    quote = text[start:stop].rstrip()
    return quote, (start, start + len(quote))


def method_candidates(item):
    sentence, bounds = citation_sentence(item)
    marker_at = item["target"]["marker_char_start"] - bounds[0]
    if not sentence.endswith((".", "!", "?")):
        return None, None
    for label in METHOD_ACTIONS:
        if binding := action_binding(label, sentence, item, marker_at):
            return (label, sentence, bounds, binding), None
    if binding := inspiration_binding(sentence, item, marker_at):
        return ("INSPIRATION", sentence, bounds, binding), None
    if reference_named(sentence, item, marker_at):
        following, span = following_sentence(item["context"], bounds[1])
        if following.endswith((".", "!", "?")) and (binding := action_binding("ADOPT", following, item)):
            return None, ("ADOPT", following, span, binding)
    return None, None


def decode_choice(raw, item):
    result = as_object(raw, {"candidate_id", "reason"})
    if (result["candidate_id"] not in ("NONE", item["candidate"]["id"])
            or not isinstance(result["reason"], str) or not result["reason"].strip()):
        raise ValueError("SCHEMA_FIELDS")
    return result


def verify_candidate(row, item, paragraph, reference, bibliography, selector, candidate, *, adjacent=False):
    nature, quote, bounds, binding = candidate
    id_ = row["id"] + "-method" if adjacent else row["id"]
    sentence, citation_bounds = citation_sentence(item)
    target = item["target"]
    common = {"paragraph_number": paragraph["paragraph_number"]}
    if paragraph.get("section"):
        common["section"] = paragraph["section"]
    citation_position = {**common, "char_start": citation_bounds[0], "char_end": citation_bounds[1],
                         "marker_char_start": target["marker_char_start"], "marker_char_end": target["marker_char_end"]}
    action_position = {**common, "char_start": bounds[0], "char_end": bounds[1]} if adjacent else citation_position
    context = {"quote": sentence, "position": citation_position, "marker": item["in_text_marker"]}
    proof = {"id": id_, "nature": nature, "quote": quote, "position": action_position, "binding": binding}
    payload = {"citing_title": item["citing_title"], "anchor": item["anchor"], "candidate": proof,
               "citation_sentence": context, "verified_references": reference["matched_entries"]}
    fields = {"id": id_, "quote": quote, "position": action_position, "citation_sentence": context if adjacent else None,
              "method_binding": binding, "matched_references": reference["matched_entries"], "joint_objects": []}
    if nature in METHOD_ACTIONS:
        if (resolved := numbered_objects(binding, bibliography)) is None:
            return {**pending({"id": id_}, "并列方法名与各自的数字参考条目未能绑定。", source_verified=True), **fields}
        binding["numbered_references"] = resolved
    try:
        decision = selector.classify(payload, run_id=f"{id_}:select-evidence")
        if decision["candidate_id"] not in ("NONE", id_):
            raise ValueError("SCHEMA_FIELDS")
    except (BudgetExceeded, RuntimeError, OSError, ValueError) as exc:
        return {**pending({"id": id_}, f"动作或启发证据待独立复核 · {exc}", source_verified=True), **fields}
    trace = [{"action": "SELECT_FROZEN_EVIDENCE", "decision": decision}]
    if decision["candidate_id"] == "NONE":
        return {**pending({"id": id_}, decision["reason"], trace, source_verified=True), **fields}
    reason = decision["reason"]
    if component := binding.get("component"):
        reason = f"引用论文沿用了 {binding['target']} 的 {component}。"
    return {**fields, "status": "AUTO_VERIFIED", "attribution": "ATTRIBUTED", "nature": [nature], "reason": reason,
            "cue": binding["verb"], "evidence_policy": POLICY, "trace": trace}


def verify_baseline_list(row, item, snap, ref):
    """Preserve a cited baseline when the explicit comparison spans PDF blocks."""
    original = row["automatic"]
    if original["attribution"] != "ATTRIBUTED" or "BASELINE" not in original["nature"]:
        return None
    number = item["target"]["paragraph_number"]
    sentence, (start, end) = citation_sentence(item)
    lead = None
    if not baseline_list(sentence) and start == 0 and number > 1:
        previous, current = snap["paragraphs"][number - 2:number]
        text = previous["text"]
        if previous["pdf_page"] == current["pdf_page"] and not text.endswith((".", "!", "?")):
            a, b = context_span(text, len(text) - 1, len(text) - 1)
            fragment = text[a:b]
            if baseline_list(fragment + " " + sentence):
                lead = {"quote": fragment, "position": {"paragraph_number": number - 1, "pdf_page": previous["pdf_page"],
                                                        "char_start": a, "char_end": b}}
    if not (lead or baseline_list(sentence)):
        return None
    target = item["target"]
    return {"id": row["id"], "status": "AUTO_VERIFIED", "attribution": "ATTRIBUTED", "nature": ["BASELINE"],
            "quote": sentence, "joint_objects": [], "evidence_policy": POLICY, "matched_references": ref["matched_entries"],
            "position": {"paragraph_number": number, "char_start": start, "char_end": end,
                         "marker_char_start": target["marker_char_start"], "marker_char_end": target["marker_char_end"]},
            "reason": "引用论文明确将目标方法列入用于对比的基线名单。相邻的实际采用另列证据。",
            "reviewer": "程序核对比较动作、基线名单和参考条目",
            "comparison_lead": lead, "trace": [{"action": "VERIFY_COMPARISON_LIST", "comparison_lead": lead}]}


def validate_verdict(result, item):
    status, nature, quote = result["attribution"], result["nature"], result["quote"]
    cue, objects, reason = result["cue"], result["joint_objects"], result["reason"]
    if (not isinstance(status, str) or status not in ATTRIBUTIONS or not isinstance(nature, list)
            or any(not isinstance(tag, str) or tag not in LABELS for tag in nature)
            or len(set(nature)) != len(nature)
            or (status != "ATTRIBUTED" and nature) or not isinstance(reason, str) or not reason.strip()
            or not isinstance(cue, str) or not isinstance(objects, list)
            or any(not isinstance(obj, str) or not obj.strip() for obj in objects)):
        raise ValueError("SCHEMA_FIELDS")
    if not hit_match(quote, item["target"]):
        raise ValueError("EVIDENCE_OUTSIDE_TARGET")
    if POSITIVE.intersection(nature):
        sentence, (start, _) = citation_sentence(item)
        if quote.strip() != sentence or not sentence.endswith((".", "!", "?", "。", "！", "？")):
            raise ValueError("POSITIVE_SCOPE_INCOMPLETE")
        if not exact_in(cue, quote):
            raise ValueError("QUOTE_NOT_EXACT_SUBSTRING")
        if LIMITATION.search(sentence):
            raise ValueError("POSITIVE_SCOPE_QUALIFIED")
        marker_at = item["target"]["marker_char_start"] - start
        if set(nature) & METHOD_ACTIONS.keys() and not has_method_use(nature, sentence, cue, marker_at, item):
            raise ValueError("METHOD_ACTION_NOT_BOUND")
        if "PRAISE" in nature:
            bound = praise_binding(sentence, cue, marker_at, item)
            if not bound:
                raise ValueError("PRAISE_OBJECT_NOT_BOUND")
            expected = bound["objects"] if len(bound["objects"]) > 1 else []
            if objects != expected:
                raise ValueError("INVALID_ATTRIBUTION")
        elif objects:
            raise ValueError("INVALID_ATTRIBUTION")
    elif objects:
        raise ValueError("INVALID_ATTRIBUTION")
    return result


def decode(raw, item):
    return validate_verdict(as_object(raw, FIELDS), item)


def pending(row, reason, trace=None, *, source_verified=False):
    return {"id": row["id"], "status": "PENDING", "attribution": "UNRESOLVED",
            "nature": [], "reason": reason, "trace": trace or [], "source_verified": source_verified}


def signature(row):
    return row["attribution"], frozenset(row["nature"])


def review_row(row, work, classifier, source_matches, selector, contextual=None):
    item = row.get("citation_input")
    if not item:
        if row.get("location_failure"):
            return pending(row, f"已取得全文，解析未能完成 · {row['location_failure']}")
        reason = "缺可核查正文。" if row["source"]["status"] != "FULLTEXT" else "已有全文，尚未定位可核验的正文章节。"
        return pending(row, reason)
    anchored_input(item)
    ref = verify_reference(item)
    snap = read_json(work / "parsed" / f"{row['work_id']}.json")
    target = item["target"]
    number = target["paragraph_number"]
    if number > len(snap["paragraphs"]):
        return pending(row, "原文段落编号不在冻结快照中。")
    paragraph = snap["paragraphs"][number - 1]
    if (not source_matches(row["source"]["path"], row["source"]["sha256"])
            or paragraph["paragraph_number"] != number or paragraph["text"] != item["context"]
            or paragraph["text"][target["char_start"]:target["char_end"]] != target["text"]
            or paragraph["text"][target["marker_char_start"]:target["marker_char_end"]] != item["in_text_marker"]
            or not set(ref["matched_entries"]) <= {r["text"] for r in snap["targets"]}):
        return pending(row, "引文输入与冻结的正文或参考条目快照不一致。")
    if ref["status"] != "MATCH":
        return pending(row, "引用标记与目标代表作的参考条目未能相互核对。", source_verified=True)
    direct, adjacent = method_candidates(item)
    bibliography = snap.get("bibliography", {}).get("entries", [])
    if direct:
        return verify_candidate(row, item, paragraph, ref, bibliography, selector, direct)
    if adjacent:
        baseline = verify_baseline_list(row, item, snap, ref)
        result = baseline or review_passage(row, item, ref, snap, classifier)
        result["adjacent"] = verify_candidate(row, item, paragraph, ref, bibliography, selector, adjacent, adjacent=True)
        return result
    result = review_passage(row, item, ref, snap, classifier)
    if contextual and not POSITIVE.intersection(result["nature"]) and not result.get("stop_contextual"):
        return review_context(row, item, ref, snap, contextual, result)
    return result


def review_passage(row, item, ref, snap, classifier):
    # Never supply the first classification or its rationale to the verifier.
    sentence, (sentence_start, _) = citation_sentence(item)
    target = item["target"]
    number = target["paragraph_number"]
    payload = {**item, "verified_references": ref["matched_entries"], "complete_citation_sentence": sentence}
    try:
        result = validate_verdict(classifier.classify(payload, run_id=f"{row['id']}:independent"), payload)
    except (BudgetExceeded, RuntimeError, OSError, ValueError) as exc:
        if str(exc) == "PRAISE_OBJECT_NOT_BOUND":
            return {**pending(row, "原句的肯定谓词未能绑定到目标作品，评价归属待核。", source_verified=True),
                    "stop_contextual": True}
        return pending(row, f"独立复核暂未完成 · {exc}", source_verified=True)
    trace = [{"action": "INDEPENDENT_VERDICT", "decision": result}]
    if signature(result) != signature(row["automatic"]):
        extra = snap["paragraphs"][max(0, number - 5):number + 4]
        expanded = [{**p, "text": p["text"][:1400]} for p in extra]
        try:
            stronger = validate_verdict(classifier.classify({**payload, "expanded_context": expanded},
                                                           run_id=f"{row['id']}:expanded"), payload)
        except (BudgetExceeded, RuntimeError, OSError, ValueError) as exc:
            trace.append({"action": "EXPAND_CONTEXT", "outcome": str(exc)})
            return pending(row, f"分歧补查暂未完成 · {exc}", trace, source_verified=True)
        trace.append({"action": "EXPAND_CONTEXT", "paragraphs": [p["paragraph_number"] for p in expanded], "decision": stronger})
        if signature(stronger) != signature(result) or {compact(n) for n in stronger["joint_objects"]} != {compact(n) for n in result["joint_objects"]}:
            return pending(row, "两次独立复核在扩展上下文后仍有分歧。", trace, source_verified=True)
        result = stronger
    if result["attribution"] != "ATTRIBUTED" or not result["nature"]:
        return pending(row, result["reason"], trace, source_verified=True)
    lo, hi = hit_match(result["quote"], target)
    evaluation = (praise_binding(sentence, result["cue"], target["marker_char_start"] - sentence_start, payload)
                  if "PRAISE" in result["nature"] else None)
    return {"id": row["id"], "status": "AUTO_VERIFIED", "attribution": result["attribution"],
            "nature": result["nature"], "reason": result["reason"], "quote": result["quote"], "cue": result["cue"],
            "evidence_policy": POLICY, "evaluation_binding": evaluation,
            "joint_objects": result["joint_objects"], "matched_references": ref["matched_entries"], "trace": trace,
            "position": {"paragraph_number": number, "char_start": lo, "char_end": hi,
                         "marker_char_start": target["marker_char_start"], "marker_char_end": target["marker_char_end"]}}


def review_context(row, item, ref, snap, classifier, prior):
    sentence, bounds = citation_sentence(item)
    method_lead = bool(set(row["automatic"]["nature"]) & METHOD_ACTIONS.keys()) or "METHOD_ACTION_NOT_BOUND" in prior["reason"]
    payload = contextual_review.payload_for(item, ref, snap["paragraphs"], sentence, bounds, force=method_lead)
    if payload is None:
        return prior
    trace = list(prior["trace"])
    if prior["status"] == "PENDING":
        trace.append({"action": "DIRECT_REVIEW_PENDING", "outcome": prior["reason"]})
    decisions = []
    for task in ("判定引用的具体方法用途", "独立核对实施者、对应方法与可见限定"):
        data = {**payload, "review_task": task}
        try:
            decision = contextual_review.validate_verdict(classifier.classify(
                data, run_id=f"{row['id']}:context:{len(decisions) + 1}"), data)
        except (BudgetExceeded, RuntimeError, OSError, ValueError) as exc:
            trace.append({"action": "REVIEW_METHOD_CONTEXT", "outcome": str(exc)})
            if decisions:
                return pending(row, "文段方法证据的独立核对暂未完成。", trace, source_verified=True)
            return {**prior, "trace": trace}
        trace.append({"action": "REVIEW_METHOD_CONTEXT", "decision": decision})
        decisions.append(decision)
        if decision["nature"] == "NONE":
            if len(decisions) == 2:
                return pending(row, "两轮文段复核对用途有分歧。", trace, source_verified=True)
            return {**prior, "trace": trace}
    first, second = decisions
    if (first["nature"], first["passage_id"]) != (second["nature"], second["passage_id"]):
        return pending(row, "两轮文段复核对用途或实施句有分歧。", trace, source_verified=True)
    action = next(p for p in payload["passages"] if p["id"] == first["passage_id"])
    citation = payload["citation"]
    separate = action["id"] != citation["id"]
    preserve = separate and prior["status"] == "AUTO_VERIFIED" and bool(prior["nature"])
    verb = "扩展" if first["nature"] == "EXTEND" else "采用"
    verdict = {"id": row["id"] + "-method" if preserve else row["id"], "status": "AUTO_VERIFIED",
               "attribution": "ATTRIBUTED", "nature": [first["nature"]],
               "reason": f"引用论文{verb}了与目标参考条目对应的方法或组件。实施句中的相关短语为“{second['component']}”。",
               "quote": action["quote"], "position": action["position"], "joint_objects": [],
               "method_binding": {"component_quote": second["component"], "context_review": True},
               "citation_sentence": {**citation, "marker": item["in_text_marker"]} if separate else None,
               "contextual_review": True, "matched_references": ref["matched_entries"],
               "evidence_policy": POLICY, "trace": trace}
    return {**prior, "trace": trace, "adjacent": verdict} if preserve else verdict


def build(work, queue, manual_ids, budget, *, contextual=False):
    classifier = CitationClassifier(work / "api-ledger.jsonl", cache=work / "model-cache", prompt_path=PROMPT,
                                    decoder=decode, terminal_errors=("EVIDENCE_OUTSIDE_TARGET", "PRAISE_OBJECT_NOT_BOUND",
                                                                    "METHOD_ACTION_NOT_BOUND"),
                                    budget=budget)
    selector = CitationClassifier(work / "api-ledger.jsonl", cache=work / "model-cache", prompt_path=SELECTION_PROMPT,
                                  decoder=decode_choice, input_validator=lambda _: None, budget=budget)
    classifier.raw_responses = selector.raw_responses = work / "auto-review-raw.jsonl"
    contextual_classifier = None
    if contextual:
        contextual_classifier = CitationClassifier(work / "api-ledger.jsonl", cache=work / "model-cache",
                                                   prompt_path=contextual_review.PROMPT, decoder=contextual_review.decode,
                                                   input_validator=lambda _: None,
                                                   terminal_errors=contextual_review.TERMINAL_ERRORS, budget=budget)
        contextual_classifier.raw_responses = work / "auto-review-raw.jsonl"
    scheduled = dict.fromkeys(queue["positive_full_review"] + queue["positive_language_screen"]
                              + queue["pending_full_review"] + queue["other_attributed_audit"])
    rows = {row["id"]: row for row in read_jsonl(work / "raw-decisions.jsonl")}

    @cache
    def source_matches(path, expected):
        return hashlib.sha256((work / path).read_bytes()).hexdigest() == expected

    results = {}
    for eid in scheduled:
        if eid in manual_ids:
            continue
        row = rows[eid]
        try:
            results[eid] = review_row(row, work, classifier, source_matches, selector, contextual_classifier)
        except (BudgetExceeded, RuntimeError, ValueError, OSError) as exc:
            results[eid] = pending(row, f"自动复核暂未完成 · {exc}")
    write_jsonl(work / "auto-review.jsonl", (entry for result in results.values() for entry in (
        [{k: v for k, v in result.items() if k != "adjacent"}, result["adjacent"]]
        if "adjacent" in result else [result])))
    return results
