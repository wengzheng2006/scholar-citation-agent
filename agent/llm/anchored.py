"""Bind a model decision and each usage label to immutable original-text windows."""

import json
from pathlib import Path

from .context import ACTIONS, CitationClassifier, validate_input


ATTR_PROMPT = Path(__file__).with_name("anchored_attribution_v1.prompt.txt")
NATURE_PROMPT = Path(__file__).with_name("anchored_nature_v1.prompt.txt")
ATTR_FIELDS = {"reference", "scope", "semantic_target", "evidence_quote", "support", "confidence", "reason", "next_action"}
SUPPORT_ROLES = ("IDENTITY", "USAGE", "SCOPE_LINK", "TABLE_CONTEXT")
MECHANISMS = {"FOLLOW_METHOD": "ADOPT", "MODIFY_METHOD": "EXTEND", "POSITIVE_ASSESSMENT": "PRAISE",
              "USE_RELEASED_RESOURCE": "RESOURCE_REUSE", "EXPERIMENT_COMPARISON": "BASELINE",
              "BACKGROUND_DISCUSSION": "BACKGROUND", "LIMITATION_ASSESSMENT": "NEGATIVE"}
TERMINAL = ("EVIDENCE_OUTSIDE_TARGET", "SEMANTIC_OBJECT_OUTSIDE_TARGET")


def window(id_, text, start, end, paragraph, *, kind):
    if not isinstance(text, str) or not 0 <= start < end <= len(text):
        raise ValueError("INVALID_WINDOW")
    return {"window_id": id_, "kind": kind, "paragraph_number": paragraph, "char_start": start,
            "char_end": end, "text": text[start:end]}


def primary_window(para, loc, marker):
    t = window("T", para, loc["char_start"], loc["char_end"], loc["paragraph_number"], kind="body_target")
    a, b = loc["marker_char_start"], loc["marker_char_end"]
    if not t["char_start"] <= a < b <= t["char_end"] or para[a:b] != marker:
        raise ValueError("MARKER_OFFSET_MISMATCH")
    return {**t, "marker_char_start": a, "marker_char_end": b}


def anchored_input(item):
    validate_input(item)
    t = item.get("target", {})
    if (t.get("window_id") != "T" or t.get("text") != item["quote"]
            or t["char_end"] - t["char_start"] != len(t["text"]) or t["paragraph_number"] < 1):
        raise ValueError("INVALID_TARGET_WINDOW")
    start, end = t["marker_char_start"] - t["char_start"], t["marker_char_end"] - t["char_start"]
    if not 0 <= start < end <= len(t["text"]) or t["text"][start:end] != item["in_text_marker"]:
        raise ValueError("MARKER_OFFSET_MISMATCH")
    windows = item.get("windows", [])
    if len({w["window_id"] for w in windows}) != len(windows) or any(
            w["window_id"] == "T" or w["char_end"] - w["char_start"] != len(w["text"]) for w in windows):
        raise ValueError("INVALID_SUPPORT_WINDOWS")


def as_object(raw, fields):
    try:
        result = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("INVALID_JSON") from exc
    if not isinstance(result, dict) or result.keys() != fields:
        raise ValueError("SCHEMA_FIELDS")
    return result


def exact_in(quote, text):
    return isinstance(quote, str) and bool(quote.strip()) and quote in text


def all_windows(item):
    return {w["window_id"]: w for w in [item["target"], *item["windows"]]}


def hit_match(quote, target):
    if not exact_in(quote, target["text"]):
        return None
    at = target["text"].find(quote)
    while at != -1:
        start, end = target["char_start"] + at, target["char_start"] + at + len(quote)
        if start <= target["marker_char_start"] < target["marker_char_end"] <= end:
            return start, end
        at = target["text"].find(quote, at + 1)
    return None


def attribution_response(raw, item):
    r = as_object(raw, ATTR_FIELDS)
    if (r["reference"] not in ("MATCH", "UNVERIFIED") or r["scope"] not in ("TARGET", "OTHER", "UNCLEAR")
            or not isinstance(r["support"], list)):
        raise ValueError("INVALID_ATTRIBUTION")
    if not hit_match(r["evidence_quote"], item["target"]):
        raise ValueError("EVIDENCE_OUTSIDE_TARGET")
    if not exact_in(r["semantic_target"], item["target"]["text"]):
        raise ValueError("SEMANTIC_OBJECT_OUTSIDE_TARGET")
    if r["next_action"] not in tuple(ACTIONS):
        raise ValueError("INVALID_NEXT_ACTION")
    if type(r["confidence"]) not in (int, float) or not 0 <= r["confidence"] <= 1:
        raise ValueError("INVALID_CONFIDENCE")
    if not isinstance(r["reason"], str) or not r["reason"].strip():
        raise ValueError("MISSING_REASON")
    windows = all_windows(item)
    r["support"] = [s for s in r["support"] if isinstance(s, dict) and s.keys() == {"window_id", "role", "quote"}
                    and isinstance(s["window_id"], str) and s["window_id"] in windows and s["role"] in SUPPORT_ROLES
                    and exact_in(s["quote"], windows[s["window_id"]]["text"])]
    return r


def nature_response(raw, item):
    r = as_object(raw, {"uses"})
    if not isinstance(r["uses"], list):
        raise ValueError("INVALID_NATURE")
    windows = all_windows(item)
    kept = []
    for use in r["uses"]:
        if (not isinstance(use, dict) or use.keys() != {"use", "mechanism", "evidence"}
                or not isinstance(use["use"], str) or not use["use"].strip()
                or not isinstance(use["mechanism"], str) or use["mechanism"] not in MECHANISMS
                or not isinstance(use["evidence"], list)):
            raise ValueError("INVALID_NATURE")
        evidence = [e for e in use["evidence"] if isinstance(e, dict) and e.keys() == {"window_id", "trigger_quote"}
                    and isinstance(e["window_id"], str) and e["window_id"] in windows
                    and exact_in(e["trigger_quote"], windows[e["window_id"]]["text"])]
        if evidence and len(evidence) == len(use["evidence"]) and any(e["window_id"] == "T" for e in evidence):
            kept.append({**use, "evidence": evidence})
    return {"uses": kept}


class AnchoredClassifier:
    def __init__(self, output, *, cache=None, post=None, attribute_prompt=ATTR_PROMPT, nature_prompt=NATURE_PROMPT,
                 binding_decoder=attribution_response, nature_decoder=nature_response, terminal=TERMINAL, budget=None):
        self.binding = CitationClassifier(output / "api-ledger.jsonl", cache=cache, post=post, prompt_path=attribute_prompt,
                                          input_validator=anchored_input, decoder=binding_decoder,
                                          terminal_errors=terminal, budget=budget)
        self.nature = CitationClassifier(output / "api-ledger.jsonl", cache=cache, post=post, prompt_path=nature_prompt,
                                         input_validator=anchored_input, decoder=nature_decoder, budget=budget)

    def classify(self, item, *, run_id, followup=None):
        anchored_input(item)
        target = item["target"]
        trace = []
        fallback = {"nature": [], "attribution": "AMBIGUOUS", "evidence_quote": target["text"], "confidence": 0,
                    "next_action": "EXPAND_CONTEXT", "uses": [], "support": []}
        active = item
        for i in range(2 if followup else 1):
            try:
                binding = self.binding.classify(active, run_id=f"{run_id}:attribution:{i + 1}")
            except RuntimeError as exc:
                trace.append({"event": "attribution_rejected", "reason": str(exc)})
                return {**fallback, "reason": str(exc), "trace": trace}
            status = "UNRESOLVED" if binding["reference"] != "MATCH" else (
                "ATTRIBUTED" if binding["scope"] == "TARGET" else "AMBIGUOUS")
            if binding.get("subject_class") == "UNKNOWN":
                status = "UNRESOLVED"
            action = binding["next_action"]
            if status != "ATTRIBUTED" and binding["scope"] != "OTHER" and action == "NONE":
                action = "VERIFY_REFERENCE" if status == "UNRESOLVED" else "EXPAND_CONTEXT"
            trace.append({"event": "bound_attribution", "status": status, "next_action": action, "raw": binding})
            if status == "ATTRIBUTED" or action == "NONE" or not followup or i == 1:
                break
            windows, decision = followup(action)
            trace.append({"event": "machine_recheck", "action": action, "decision": decision})
            if not windows:
                break
            active = {**item, "windows": [*item["windows"], *windows]}
        nature, uses = [], []
        if status == "ATTRIBUTED":
            classified = self.nature.classify({**active, "confirmed_scope": binding}, run_id=f"{run_id}:nature")
            for use in classified["uses"]:
                label = MECHANISMS[use["mechanism"]]
                if label not in nature:
                    nature.append(label)
                uses.append({"label": label, **use})
        lo, hi = hit_match(binding["evidence_quote"], target)
        windows = all_windows(active)
        supporting = []
        for proof in binding["support"]:
            grant = windows[proof["window_id"]]
            start = grant["char_start"] + grant["text"].index(proof["quote"])
            supporting.append({**proof, "source": grant["kind"], "paragraph_number": grant["paragraph_number"],
                               "char_start": start, "char_end": start + len(proof["quote"])})
        return {"nature": nature, "attribution": status, "evidence_quote": binding["evidence_quote"],
                "confidence": binding["confidence"], "reason": binding["reason"], "next_action": action,
                "semantic_target": binding["semantic_target"], "support": binding["support"], "uses": uses, "trace": trace,
                "subject_class": binding.get("subject_class"), "supporting_evidence": supporting,
                "position": {"paragraph_number": target["paragraph_number"], "char_start": lo, "char_end": hi,
                             "marker_char_start": target["marker_char_start"], "marker_char_end": target["marker_char_end"]}}
