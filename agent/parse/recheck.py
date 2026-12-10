"""Attempt one logged machine review before returning unresolved citation evidence."""

import re
from difflib import SequenceMatcher

from .attribution import citation_spans, compact, context_span, target_entries


APPENDIX = re.compile(r"^(?:(?:appendix|supplement(?:ary|al)?|footnotes?)\b|[A-Z](?:\.\d+)+\.?\s+[A-Z])", re.I)
SECTION = re.compile(r"^(?:\d+(?:\.\d+)*\.?\s+[A-Z]|[IVX]+\.\s+[A-Z])")
STOP = set("their these those through between previous present including provides based using model models method methods".split())
EVALUATION = re.compile(r"\b(?:evalua\w*|benchmarks?|test(?:ing| set| split)?)\b", re.I)
TRAINING = re.compile(r"\b(?:train(?:ing)?|distill\w*)\b", re.I)
TRAINING_LINK = re.compile(r"\bsame\b[^.!?]{1,110}\bas\b[^.!?]{0,75}\btrain(?:ing)?\b[^.!?]*[.!?]?", re.I)
RECHECK_ACTIONS = ("EXPAND_CONTEXT", "READ_APPENDIX", "VERIFY_REFERENCE", "SWITCH_VERSION")


def scope_words(text):
    return {word.rstrip("s") for word in re.findall(r"[a-z]{5,}", text.lower()) if word not in STOP}


def excerpt(paragraph, start, end):
    return {"paragraph_number": paragraph["paragraph_number"], "char_start": start, "char_end": end,
            "quote": paragraph["text"][start:end]}


def scoped_named_reference(paragraphs, bibliography, targets, anchor, hit, *, use_appendix_headings=False):
    words = scope_words(hit["quote"])
    heading = ""
    for para in paragraphs:
        text = para["text"]
        if use_appendix_headings and len(text) < 140 and APPENDIX.match(text):
            heading = text
        for start, end, refs, _ in citation_spans(para, bibliography["style"], targets, bibliography["entries"], anchor):
            if len(refs) != 1 or refs[0] not in targets:
                continue
            lo, hi = context_span(text, start, end)
            preceding = compact(text[max(lo, start - 65):start])
            if not any(preceding.endswith(compact(alias)) for alias in anchor["aliases"]):
                continue
            local_start = max(0, lo - 170)
            shared = sorted(words & scope_words(text[local_start:hi]))
            if len(shared) >= 2:
                proof = {**excerpt(para, local_start, hi), "matched_scope_words": shared,
                         "support_section": heading or None, "target_marker": text[start:end], "target_ref": refs[0]}
                if EVALUATION.search(hit["quote"]) and TRAINING.search(heading) and not EVALUATION.search(heading):
                    for other in paragraphs:
                        link = TRAINING_LINK.search(other["text"])
                        if not link:
                            continue
                        lo_link, hi_link = context_span(other["text"], *link.span())
                        common_object = scope_words(link[0]) & scope_words(text[local_start:hi])
                        if common_object and words & scope_words(other["text"][lo_link:hi_link]):
                            proof["scope_bridge"] = excerpt(other, lo_link, hi_link)
                            return proof
                    continue
                return proof
    return None


def review_hit(snapshot, hit, anchor, alternate, *, requested_action=None):
    body = snapshot["paragraphs"]
    bib = snapshot["bibliography"]
    position = hit["location"]
    index = position["paragraph_number"] - 1
    near = body[max(0, index - 2):index + 3]
    earlier = [i for i, p in enumerate(body[:index + 1]) if SECTION.match(p["text"]) and len(p["text"]) < 95]
    later = next((i for i in range(index + 1, len(body)) if SECTION.match(body[i]["text"]) and len(body[i]["text"]) < 95), len(body))
    same_section = body[max(earlier[-1] if earlier else 0, index - 12):min(later, index + 13)]
    named = [i for i, p in enumerate(body) if len(p["text"]) < 140 and APPENDIX.match(p["text"])
             and p["pdf_page"] >= bib.get("end_pdf_page", 1)]
    appendix = body[named[0]:] if named else []
    targets = target_entries(bib["entries"], anchor)
    complete = len(hit["ref_entries"]) > 0 and all(ref in bib["entries"] for ref in hit["ref_entries"])
    target_mapped = complete and any(ref in targets for ref in hit["ref_entries"])
    actions = list(RECHECK_ACTIONS)
    if requested_action in actions:
        actions.remove(requested_action)
        actions.insert(0, requested_action)
    trace = []
    result = {"before": hit["attribution"], "after": "AMBIGUOUS", "marker": hit["marker"],
              "location": position, "reason": "EVIDENCE_INSUFFICIENT_AFTER_RECHECK", "steps": trace}
    block = hit["reason"] == "NAMED_REPRODUCTION_OBJECT_NEEDS_REVIEW"
    for action in actions:
        details = {"action": action}
        proof = None
        if action == "EXPAND_CONTEXT":
            details.update(neighbor_paragraphs=[p["paragraph_number"] for p in near],
                           same_section_paragraphs=[p["paragraph_number"] for p in same_section])
            if (target_mapped and len(hit["ref_entries"]) == 1 and not block
                    and any(compact(alias) in compact(hit["quote"]) for alias in anchor["aliases"])):
                proof = excerpt(body[index], position["char_start"], position["char_end"])
            details["outcome"] = "TARGET_NAMED_IN_CITED_CLAUSE" if proof else "CLAUSE_BINDING_NOT_CONFIRMED"
            if not proof and target_mapped and not block:
                proof = scoped_named_reference([p for p in same_section if p is not body[index]], bib, targets, anchor, hit)
                if proof:
                    details["outcome"] = "SCOPED_REFERENCE_IN_SAME_SECTION"
        elif action == "READ_APPENDIX":
            details.update(appendix_headings=[body[i]["paragraph_number"] for i in named], scanned_paragraphs=len(appendix))
            if not block and target_mapped:
                proof = scoped_named_reference(appendix, bib, targets, anchor, hit, use_appendix_headings=True)
            details["outcome"] = ("APPENDIX_DISAMBIGUATES" if proof else
                                  "APPENDIX_NO_SCOPED_MATCH" if appendix else "APPENDIX_NOT_LOCATED")
        elif action == "VERIFY_REFERENCE":
            details.update(outcome="TARGET_CONFIRMED" if target_mapped else "TARGET_NOT_VERIFIED",
                           entries=hit["ref_entries"], expected_title=anchor["title"])
        else:
            selection = alternate()
            details.update({k: v for k, v in selection.items() if k != "hits"})
            for candidate in selection.get("hits", []) if not block and target_mapped else []:
                similarity = SequenceMatcher(None, compact(hit["quote"]), compact(candidate["quote"]), autojunk=False).ratio()
                if candidate["attribution"] == "ATTRIBUTED" and similarity >= .85:
                    proof = {"location": candidate["location"], "quote": candidate["quote"],
                             "marker": candidate["marker"], "similarity": round(similarity, 3),
                             "ref_entries": candidate["ref_entries"]}
                    details["outcome"] = "ALTERNATE_VERSION_CONFIRMS"
                    break
        trace.append(details)
        if proof:
            result.update(after="ATTRIBUTED", reason=details["outcome"], evidence=proof)
            break
    if block:
        result["reason"] = "REFERENCE_AND_NAMED_REPRODUCTION_OBJECT_CONFLICT"
    return result
