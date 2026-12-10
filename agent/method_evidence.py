"""Bind an explicit implementation action to the named methods it governs."""

import re

from .llm.anchored_v2 import aliases
from .parse.attribution import NUMERIC, compact, numbers


METHOD_ACTIONS = {
    "ADOPT": r"(?:us(?:e|es|ed)|adopt(?:s|ed)?|employ(?:s|ed)?|integrat(?:e|es|ed)|implement(?:s|ed)?|apply|applies|applied)",
    "EXTEND": r"(?:extend(?:s|ed)?|adapt(?:s|ed)?|modif(?:y|ies|ied)|build(?:s)?\s+(?:on|upon)|built\s+(?:on|upon))",
}
SUBJECT = r"(?:we|this (?:study|work|paper)|our (?:approach|method|model|system|study|experiments))"
COMPARISON = re.compile(r"\b(?:as (?:a |an |the |our )?(?:baselines?|benchmarks?|comparison|reference|example)|"
                        r"for (?:our |a )?(?:comparisons?|benchmarking|illustration|illustrative purposes)|"
                        r"compare(?:d)? (?:with|against))\b", re.I)
LIMITATION = re.compile(
    r"\b(?:not(?!\s+only\b)|never|neither|nor|cannot|unable|without|would|could|might|may|"
    r"if|plan(?:s|ned)? to|intend(?:s|ed)? to|future work|rather than|instead of|avoid(?:s|ed|ing)?|"
    r"fail(?:s|ed)? to|lack(?:s|ed)?)\b|[’']t\b|未采用|没有采用|不采用|未使用|不使用|不能|如果|拟采用", re.I)
RESOURCE_ONLY = re.compile(r"\b(?:released|off-the-shelf|off the shelf|publicly available|official(?:ly released)?|"
                           r"downloaded)\s+(?:pre[- ]?trained\s+)?(?:checkpoints?|weights?)\b|"
                           r"\b(?:load\w*|download\w*)\b[^.!?]{0,90}\b(?:checkpoints?|weights?)\b|"
                           r"(?:加载|下载|调用).{0,35}(?:检查点|模型权重)", re.I)
ADJUNCT = r"(?:In this (?:paper|work|study)|For (?:[A-Za-z0-9 -]{1,45})|Since [^,;.!?]{1,150}),\s*"
METHOD_PREFIX = re.compile(r"\s*(?:both\s+|(?:a|an|the)\s+|"
                           r"(?:(?:two|three|several|multiple)\s+)(?:[a-z-]+\s+){0,3}"
                           r"(?:models?|methods?|approaches?|systems?)\s+(?:(?:such as|including)\s+)?)?", re.I)
REFERENCE = (r"\([^()\n]*\b(?:19|20)\d{2}[a-z]?\b[^()\n]*\)"
             r"|\[\s*\d+(?:\s*[,;–—-]\s*\d+)*\s*\]")
METHOD_MEMBER = re.compile(rf"(?P<name>[A-Z0-9][\w.-]*(?:[- ]+[A-Z0-9][\w.-]*){{0,4}})"
                           rf"(?:\s+(?:method|approach|algorithm|architecture|framework|encoder|model))?"
                           rf"(?P<refs>(?:\s*(?:{REFERENCE}))*)")
SEPARATOR = re.compile(r"(?:,\s*(?:and\s+)?|\s+and\s+)")
SUFFIX = re.compile(r"(?:\s*,\s+which\s+[^;.!?]+,)?\s*(?:(?:as|to|for|in|on|given|with)\s+[^;]+|[.!?])\Z", re.I)
BASE_ROLE = re.compile(r"\bas\s+(?:our|the|an?)\s+(?:base|foundation)\s+models?\b", re.I)
SWAY_SETTING = re.compile(
    r"\s+(?:(?:(?:the|an?)\s+)?(?:[A-Za-z0-9-]+\s+){0,3}solver\s+with\s+)?"
    r"(?P<setting>(?:time[- ]?step scaling\s+(?:based on|using)\s+)?(?:the\s+)?"
    r"sway sampling(?:\s+strategy)?(?:\s+with\s+(?:a|the)\s+coefficient of\s+[-+−]?\d+(?:\.\d+)?)?)"
    r"\s*,\s+following\s+", re.I)
INSPIRATION = re.compile(r"\b(?:is|are|was|were)\s+inspired by\s+", re.I)
BASELINE_LIST = re.compile(rf"^{SUBJECT}\s+compar(?:e|es|ed)\s+[^,;.!?]{{1,75}}\s+(?:with|against)\s+"
                           r"(?:[a-z-]+\s+){0,5}baselines?(?:\s+methods?)?\s*,\s+(?:including|such as)\b", re.I)


def target_names(item):
    return {compact(name) for name in aliases(item["anchor"]) if len(compact(name)) >= 3}


def cited_member(members, names, marker_at, marker_end):
    return next((m for m in members if compact(m["name"]) in names
                 and m.start("refs") <= marker_at < marker_end <= m.end("refs")), None)


def action_binding(label, sentence, item, marker_at=None, cue=None):
    """Verify direct objects of an affirmative action in an isolated sentence."""
    if LIMITATION.search(sentence) or COMPARISON.search(sentence) or label == "ADOPT" and RESOURCE_ONLY.search(sentence):
        return None
    names = target_names(item)
    action = re.match(rf"(?:{ADJUNCT})?{SUBJECT}\s+(?:(?:have|has)\s+)?(?P<verb>{METHOD_ACTIONS[label]})\b",
                      sentence, re.I)
    if not action or cue is not None and not any(
            m.start() <= action.start("verb") < m.end() for m in re.finditer(re.escape(cue), sentence)):
        return None
    if label == "ADOPT" and marker_at is not None and (
            binding := sway_setting_binding(sentence, action, names, marker_at, item["in_text_marker"])):
        return binding
    cursor = METHOD_PREFIX.match(sentence, action.end()).end()
    members = []
    while member := METHOD_MEMBER.match(sentence, cursor):
        members.append(member)
        cursor = member.end()
        sep = SEPARATOR.match(sentence, cursor)
        if not sep or not METHOD_MEMBER.match(sentence, sep.end()):
            break
        cursor = sep.end()
    tail = sentence[cursor:]
    if not members or not SUFFIX.fullmatch(tail):
        return None
    if marker_at is not None:
        target = cited_member(members, names, marker_at, marker_at + len(item["in_text_marker"]))
    elif BASE_ROLE.search(tail) and all(not m["refs"] for m in members):
        target = next((m for m in members if compact(m["name"]) in names), None)
    else:
        target = None
    if target is None:
        return None
    return {"verb": action["verb"], "target": target["name"], "objects": [m["name"] for m in members],
            "cited_objects": [{"name": m["name"], "markers": [hit[0] for hit in re.finditer(REFERENCE, m["refs"])]}
                              for m in members if m["refs"]]}


def sway_setting_binding(sentence, action, names, marker_at, marker):
    """Bind actual use of a named Sway Sampling setting to its trailing F5-TTS citation."""
    setting = SWAY_SETTING.match(sentence, action.end())
    if "f5tts" not in names or not setting or (NUMERIC.fullmatch(marker) and len(numbers(marker)) != 1):
        return None
    source = METHOD_MEMBER.match(sentence, setting.end())
    if (not source or sentence[source.end():] not in {".", "!", "?"}
            or source["refs"].strip() != marker
            or not cited_member([source], {"f5tts"}, marker_at, marker_at + len(marker))):
        return None
    component = "Sway Sampling 设置"
    return {"verb": action["verb"], "target": source["name"], "objects": [component], "component": component,
            "component_quote": setting["setting"], "cited_objects": [{"name": source["name"], "markers": [marker]}]}


def numbered_objects(binding, bibliography):
    """Resolve each explicit numbered object against its own bibliography entry."""
    entries = {entry["number"]: entry["text"] for entry in bibliography if entry["number"] is not None}
    resolved = []
    for method in binding.get("cited_objects", []):
        pattern = r"[\s-]*".join(map(re.escape, re.split(r"[\s-]+", method["name"])))
        for marker in method["markers"]:
            if not NUMERIC.fullmatch(marker):
                continue
            references = [entries[n] for n in sorted(numbers(marker)) if n in entries
                          and re.search(rf"(?<!\w){pattern}(?!\w)", entries[n], re.I)]
            if not references:
                return None
            resolved.append({"name": method["name"], "marker": marker, "references": references})
    return resolved


def reference_named(sentence, item, marker_at):
    return cited_member(METHOD_MEMBER.finditer(sentence), target_names(item), marker_at,
                        marker_at + len(item["in_text_marker"])) is not None


def inspiration_binding(sentence, item, marker_at):
    if LIMITATION.search(sentence) or not (verb := INSPIRATION.search(sentence)):
        return None
    member = METHOD_MEMBER.match(sentence, verb.end())
    if member and cited_member([member], target_names(item), marker_at, marker_at + len(item["in_text_marker"])):
        return {"verb": verb[0].strip(), "target": member["name"], "objects": [member["name"]]}
    return None


def baseline_list(sentence):
    return BASELINE_LIST.match(sentence) is not None and not LIMITATION.search(sentence)
