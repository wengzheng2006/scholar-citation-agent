"""Classify a citation with the model and bind its evidence to the supplied text."""

from pathlib import Path

from ..parse.attribution import compact, target_entries
from ..passage_ranking import REMOTE_SLOTS, method_query, shortlist
from .anchored import all_windows, anchored_input, as_object, exact_in, window
from .context import ATTRIBUTIONS, LABELS, CitationClassifier
from .review_queue import POSITIVE


POLICY = "llm-citation-v5"
PROMPT = Path(__file__).with_name("survey_citation.prompt.txt")
CLASSIFIED = "MODEL_CLASSIFIED"
LEGACY_REVIEWED = {"REVIEWED", "AUTO_VERIFIED"}
FIELDS = {"attribution", "reference", "uses", "joint_objects", "reason", "next_action"}


def is_confirmed_positive(record):
    """Gate downstream survey work on the published citation evidence."""
    evidence = record.get("evidence") or {}
    return (record.get("positive_for_report") is True
            and record.get("review_status") in LEGACY_REVIEWED | {CLASSIFIED}
            and record.get("attribution") == "ATTRIBUTED"
            and record.get("verifiability") == "FULLTEXT"
            and bool(POSITIVE.intersection(record.get("nature") or []))
            and not record.get("same_use_as")
            and all(evidence.get(field) for field in ("quote", "marker", "ref_entries", "location")))


def matched_reference(ref, item):
    if not isinstance(ref, str) or not ref.strip():
        return False
    entries = item["ref_entries"]
    if not any(ref in entry for entry in entries):
        return False
    # A co-citation contains other papers too. Check the identity of the
    # returned text itself, even when it is an entire bibliography entry.
    anchor = dict(item["anchor"])
    for field, value in (("dois", anchor.get("dois", anchor.get("doi"))), ("arxiv", anchor.get("arxiv"))):
        if isinstance(value, str):
            value = [part.strip() for part in value.split(";") if part.strip()]
        anchor[field] = value or []
    if target_entries([{"text": ref}], anchor):
        return True
    # Short titles alone cannot identify a slice of a merged bibliography.
    title = compact(anchor["title"])
    return ref in entries and 0 < len(title) < 26 and title in compact(ref)


def decode(raw, item):
    result = as_object(raw, FIELDS)
    status, ref, uses, objects = (result[k] for k in ("attribution", "reference", "uses", "joint_objects"))
    if (status not in tuple(ATTRIBUTIONS) or result["next_action"] not in ("NONE", "EXPAND_CONTEXT")
            or not isinstance(uses, list) or not isinstance(objects, list)
            or not isinstance(result["reason"], str) or not result["reason"].strip()):
        raise ValueError("SCHEMA_FIELDS")
    if status == "ATTRIBUTED":
        if not matched_reference(ref, item):
            raise ValueError("REFERENCE_NOT_IN_SOURCE")
    elif ref is not None or uses:
        raise ValueError("INVALID_ATTRIBUTION")
    if uses and result["next_action"] != "NONE":
        raise ValueError("INCOMPLETE_CLASSIFICATION")
    target = item["target"]
    windows = all_windows(item)
    evidence = []
    for use in uses:
        if (not isinstance(use, dict) or use.keys() != {"label", "window_id", "quote"}
                or use["label"] not in tuple(LABELS) or not isinstance(use["window_id"], str)):
            raise ValueError("INVALID_NATURE")
        source = windows.get(use["window_id"])
        # Resolve a misplaced T window reference against the same paragraph.
        paragraph = windows.get("C")
        if (source == target and not exact_in(use["quote"], source["text"]) and paragraph
                and exact_in(use["quote"], paragraph["text"]) and paragraph["text"].count(use["quote"]) == 1):
            source = paragraph
        if not source or not exact_in(use["quote"], source["text"]):
            raise ValueError("QUOTE_NOT_EXACT_SUBSTRING")
        start = source["char_start"] + source["text"].index(use["quote"])
        evidence.append({**use, "window_id": source["window_id"], "paragraph_number": source["paragraph_number"], "source": source["kind"],
                         "char_start": start, "char_end": start + len(use["quote"])})
    nature = list(dict.fromkeys(row["label"] for row in evidence))
    if objects and ("PRAISE" not in nature or len(objects) < 2
                    or any(not exact_in(name, target["text"]) for name in objects)
                    or len(set(objects)) != len(objects)):
        raise ValueError("INVALID_EVALUATION_OBJECTS")
    return {**result, "nature": nature, "uses": evidence, "evidence_quote": target["text"],
            "position": {key: target[key] for key in ("paragraph_number", "char_start", "char_end",
                                                     "marker_char_start", "marker_char_end")}}


def expand_context(item, paragraphs, rank=None):
    number = item["target"]["paragraph_number"]
    near = paragraphs[max(0, number - 7):number + 6]
    seen = {number, *(w["paragraph_number"] for w in item["windows"])}
    remote = []
    if rank is not None:
        anchor = item["anchor"]
        query = method_query(next(iter(anchor["aliases"]), anchor["title"]))
        try:
            candidates = [p for p in paragraphs if 45 <= len(p["text"]) <= 4000]
            ranked = rank(query, shortlist(candidates, near, query))
            excluded = seen | {p["paragraph_number"] for p in near}
            remote = [p for p in ranked if p["paragraph_number"] not in excluded][:REMOTE_SLOTS]
        except (ImportError, OSError, RuntimeError, ValueError):
            pass
    return [window(f"X{p['paragraph_number']}", p["text"], 0, min(len(p["text"]), 1200),
                   p["paragraph_number"], kind="正文补充段落")
            for p in [*near, *remote] if p["paragraph_number"] not in seen and p["text"].strip()]


class SurveyCitationClassifier:
    def __init__(self, output, *, cache=None, budget=None, rank=None):
        self.model = CitationClassifier(output / "api-ledger.jsonl", cache=cache, prompt_path=PROMPT,
                                        input_validator=anchored_input, decoder=decode, budget=budget, max_tokens=1200)
        self.model.raw_responses = output / "model-raw.jsonl"
        self.rank = rank

    def review(self, item, paragraphs, *, run_id, abstract=""):
        """Re-read the source without exposing initial labels, reasoning or screening verdict."""
        extra = expand_context(item, paragraphs, self.rank)
        instruction = ("独立核查目标引用。检查跨页续句、图注、并引对象与实施主体。"
                       "原作摘要仅用于识别贡献，不能作为引用论文的实施证据。"
                       "区分实际沿用、跨场景验证、已实施的设计启发和一般背景。"
                       "证据不足保留非正向或不确定，不能从相似性推定归属。")
        enriched = {**item, "windows": [*item["windows"], *extra],
                    "review_task": instruction, "original_abstract": abstract}
        return self.classify(enriched, paragraphs, run_id=run_id + ":review", full_paragraph=True)

    def classify(self, item, paragraphs, *, run_id, full_paragraph=False):
        target = item["target"]
        text = item["context"]
        start = 0 if full_paragraph else max(0, target["char_start"] - 1600)
        end = len(text) if full_paragraph else min(len(text), target["char_end"] + 1600)
        paragraph = window("C", text, start, end, target["paragraph_number"], kind="引文所在段落")
        item = {**item, "windows": [paragraph, *item["windows"]]}
        result = self.model.classify(item, run_id=f"{run_id}:classification")
        trace = [{"event": "model_classification", "result": result}]
        if result["next_action"] == "EXPAND_CONTEXT":
            extra = expand_context(item, paragraphs, self.rank)
            trace.append({"event": "model_requested_context", "action": "EXPAND_CONTEXT", "windows": extra})
            if extra:
                result = self.model.classify({**item, "windows": [*item["windows"], *extra]},
                                             run_id=f"{run_id}:expanded")
                trace.append({"event": "model_classification", "result": result})
        return {**result, "trace": trace}
