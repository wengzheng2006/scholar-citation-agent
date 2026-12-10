"""Separate the bibliographic check from the semantic model's output."""

import re

from ..parse.attribution import compact, numbers
from .anchored import (ATTR_FIELDS, ATTR_PROMPT, AnchoredClassifier, NATURE_PROMPT, all_windows, as_object,
                       attribution_response, exact_in, nature_response)
from .context import dump


ATTR_V2 = ATTR_PROMPT.with_name("anchored_attribution_v2.prompt.txt")
NATURE_V2 = NATURE_PROMPT.with_name("anchored_nature_v2.prompt.txt")
OBJECT_KINDS = ("NAMED_WORK", "TECHNICAL_STEP", "WORK_CLASS", "OTHER_TEXT")
ACTORS = ("CITING_STUDY", "OTHER_STUDY", "DESCRIPTIVE")
USAGE_MECHANISMS = {"FOLLOW_METHOD", "MODIFY_METHOD", "USE_RELEASED_RESOURCE", "EXPERIMENT_COMPARISON"}
NUMERIC_MARKER = re.compile(r"\[?\d{1,3}(?:\s*[,;—–-]\s*\d{1,3})*\]?")
ENTRY_NUMBER = re.compile(r"^\s*(?:\[(\d+)\]|(\d+)[.)])")
YEAR = re.compile(r"\b(?:19|20)\d{2}[a-z]?\b", re.I)


def aliases(anchor):
    return [*anchor.get("aliases", []), anchor["title"].partition(":")[0]]


def names_match(semantic_target, anchor):
    label = compact(semantic_target)
    return any(len(name) >= 3 and name in label for name in map(compact, aliases(anchor)))


def verify_reference(item):
    anchor = item["anchor"]
    ids = [compact(s) for field in ("doi", "arxiv") for s in anchor.get(field, "").split(";") if s.strip()]
    titles = [compact(s) for s in [anchor["title"], *anchor.get("alternative_titles", [])] if len(compact(s)) >= 20]
    marker = item["in_text_marker"].strip()
    matched = []
    for entry in item["ref_entries"]:
        key = compact(entry)
        if not any(identifier in key for identifier in [*ids, *titles]):
            continue
        numbered = ENTRY_NUMBER.match(entry)
        if NUMERIC_MARKER.fullmatch(marker):
            linked = numbered and int(numbered[1] or numbered[2]) in numbers(marker)
        else:
            years = set(YEAR.findall(marker)) & set(YEAR.findall(entry))
            reference_lead = YEAR.split(entry, maxsplit=1)[0].split(".", 1)[0].split(";", 1)[0].split(" and ", 1)[0]
            names = {s.lower() for s in re.findall(r"[\w'-]{3,}", reference_lead)}
            linked = bool(years and (names & {s.lower() for s in re.findall(r"[\w'-]{3,}", marker)}))
        if linked:
            matched.append(entry)
    return {"status": "MATCH" if matched else "UNVERIFIED", "matched_entries": matched}


def binding_v2(raw, item):
    fields = (ATTR_FIELDS - {"reference"}) | {"object_kind"}
    r = as_object(raw, fields)
    if r["object_kind"] not in OBJECT_KINDS:
        raise ValueError("SCHEMA_FIELDS")
    checked = {k: v for k, v in r.items() if k != "object_kind"}
    checked["reference"] = item["reference_check"]["status"]
    try:
        result = attribution_response(dump(checked), item)
    except ValueError as exc:
        if str(exc) == "SEMANTIC_OBJECT_OUTSIDE_TARGET":
            raise ValueError("QUOTE_NOT_EXACT_SUBSTRING") from exc
        raise
    if r["object_kind"] == "NAMED_WORK" and not names_match(r["semantic_target"], item["anchor"]):
        result.update(scope="OTHER", next_action="NONE",
                      reason="目标位置点名了别的工作，且没有已核实的同一作品标识。" if r["scope"] != "OTHER" else r["reason"])
    return result


def nature_v2(raw, item):
    r = as_object(raw, {"uses"})
    if not isinstance(r["uses"], list):
        raise ValueError("INVALID_NATURE")
    uses = []
    windows = all_windows(item)
    scope_support = item["confirmed_scope"]["support"]
    required = [s for s in scope_support if s["role"] in ("SCOPE_LINK", "IDENTITY")]
    for use in r["uses"]:
        if not isinstance(use, dict) or use.keys() != {"use", "actor", "mechanism", "evidence"} or use["actor"] not in ACTORS:
            raise ValueError("INVALID_NATURE")
        mechanism = use["mechanism"]
        if isinstance(mechanism, str) and mechanism in USAGE_MECHANISMS and use["actor"] == "OTHER_STUDY":
            mechanism = "BACKGROUND_DISCUSSION"
        entry = {k: v for k, v in use.items() if k != "actor"}
        entry["mechanism"] = mechanism
        if isinstance(entry["evidence"], list) and mechanism == "USE_RELEASED_RESOURCE" and required:
            entry["evidence"] = list(entry["evidence"])
            for s in required:
                proof = {"window_id": s["window_id"], "trigger_quote": s["quote"]}
                if proof not in entry["evidence"] and exact_in(s["quote"], windows[s["window_id"]]["text"]):
                    entry["evidence"].append(proof)
        uses.append(entry)
    return nature_response(dump({"uses": uses}), item)


class IndependentAnchoredClassifier(AnchoredClassifier):
    def __init__(self, output):
        super().__init__(output, attribute_prompt=ATTR_V2, nature_prompt=NATURE_V2,
                         binding_decoder=binding_v2, nature_decoder=nature_v2, terminal=("EVIDENCE_OUTSIDE_TARGET",))

    def classify(self, item, *, run_id, followup=None):
        return super().classify({**item, "reference_check": verify_reference(item)}, run_id=run_id, followup=followup)
