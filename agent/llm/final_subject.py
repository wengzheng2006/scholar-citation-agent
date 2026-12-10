"""Final five-way attribution with source-local evidence windows."""

import re

from ..parse.attribution import compact
from .anchored import ATTR_FIELDS, ATTR_PROMPT, AnchoredClassifier, all_windows, as_object, attribution_response, exact_in
from .anchored_v2 import NATURE_V2, aliases, nature_v2, verify_reference
from .context import dump


FINAL_PROMPT = ATTR_PROMPT.with_name("subject_five.prompt.txt")
SUBJECTS = ("ANCHOR_WORK", "ANCHOR_COMPONENT", "INCLUDES_ANCHOR", "OTHER_NAMED_WORK", "UNKNOWN")
BOUND_FIELDS = (ATTR_FIELDS - {"reference", "scope"}) | {"subject_class", "independent_origin"}
VERSIONED_NAME = re.compile(r"\b[A-Z][A-Z0-9-]*\d[A-Z0-9-]*\s+[A-Z][A-Z-]{1,12}\b|\b[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+\b")


def independently_named_origin(subject_text, item):
    target = item["target"]
    if not exact_in(subject_text, target["text"]):
        return ""
    known = [compact(s) for s in aliases(item["anchor"])]
    marker_start = target["marker_char_start"] - target["char_start"]
    subject_start = target["text"].index(subject_text)
    for match in VERSIONED_NAME.finditer(subject_text):
        if not 0 <= marker_start - subject_start - match.end() <= 75:
            continue
        name = compact(match[0])
        if len(name) < 4 or any(name in canonical or canonical in name for canonical in known if canonical):
            continue
        for ref in item.get("related_references", []):
            if name in compact(ref) and ref not in item["reference_check"]["matched_entries"]:
                return ref
    return ""


def five_way(raw, item):
    reply = as_object(raw, BOUND_FIELDS)
    subject = reply["subject_class"]
    origin = reply["independent_origin"]
    if subject not in SUBJECTS or not isinstance(origin, str):
        raise ValueError("SCHEMA_FIELDS")
    verified = item["reference_check"]
    sources = [*item.get("related_references", []), *(w["text"] for k, w in all_windows(item).items() if k != "T")]
    status = "TARGET"
    action = reply["next_action"]
    independent = independently_named_origin(reply["semantic_target"], item) if subject in ("ANCHOR_WORK", "ANCHOR_COMPONENT") else ""
    if independent:
        subject, origin = "OTHER_NAMED_WORK", independent
        reply["reason"] = "目标位置中的具名对象匹配另一条独立的参考文献，目标标记对应的锚点条目另外保留。"
    if subject == "OTHER_NAMED_WORK":
        if (any(exact_in(origin, s) for s in sources)
                and not any(exact_in(origin, s) for s in verified["matched_entries"])):
            status, action = "OTHER", "NONE"
        else:
            subject, status, action = "UNKNOWN", "UNCLEAR", "VERIFY_REFERENCE"
    elif subject == "UNKNOWN":
        status = "UNCLEAR"
    base = {k: v for k, v in reply.items() if k not in {"subject_class", "independent_origin"}}
    base.update(reference=verified["status"], scope=status, next_action=action)
    try:
        bound = attribution_response(dump(base), item)
    except ValueError as exc:
        if str(exc) == "SEMANTIC_OBJECT_OUTSIDE_TARGET":
            raise ValueError("QUOTE_NOT_EXACT_SUBSTRING") from exc
        raise
    return {**bound, "subject_class": subject, "independent_origin": origin if status == "OTHER" else ""}


class FinalSubjectClassifier(AnchoredClassifier):
    def __init__(self, output, *, cache=None, budget=None):
        super().__init__(output, attribute_prompt=FINAL_PROMPT, nature_prompt=NATURE_V2,
                         binding_decoder=five_way, nature_decoder=nature_v2, terminal=("EVIDENCE_OUTSIDE_TARGET",),
                         cache=cache, budget=budget)
        self.binding.raw_responses = output / "model-raw.jsonl"
        self.nature.raw_responses = output / "model-raw.jsonl"

    def classify(self, item, *, run_id, followup=None):
        return super().classify({**item, "reference_check": verify_reference(item)}, run_id=run_id, followup=followup)
