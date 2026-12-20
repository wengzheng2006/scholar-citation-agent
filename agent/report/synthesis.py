"""Write evidence-bound Chinese analyses for a configured survey."""

import json
from collections import defaultdict
from pathlib import Path

from ..call_budget import BudgetExceeded
from ..llm.context import CitationClassifier, digest, dump
from ..llm_config import model_config
from ..llm.evaluate import read_json, write_json
from ..llm.review_queue import POSITIVE
from .survey_evidence import CLASSIFIED_STATUSES, NATURE, complete_positive

PROMPT = Path(__file__).parents[1] / "llm/report_synthesis.prompt.txt"
LEAD_PROMPT = PROMPT.with_name("report_lead.prompt.txt")
POLICY = "survey-writing-v2-" + digest(PROMPT.read_text(encoding="utf-8"))[:12]
REPORT_POLICY = POLICY + "-compact-v1-" + digest(LEAD_PROMPT.read_text(encoding="utf-8"))[:12]


def publishable(row):
    """Publish only reviewed positive evidence with a traceable passage."""
    return (row.get("supports_positive") is True
            and row.get("eligible_for_selection", True)
            and row.get("details", {}).get("review_status") in CLASSIFIED_STATUSES
            and bool(row.get("nature")) and set(row["nature"]) <= NATURE.keys()
            and complete_positive(row))


def visible_articles(representatives):
    """Filter the rendered report, leaving the original coverage denominators intact."""
    visible = set()
    for work in representatives:
        articles = []
        for article in work["articles"]:
            eligible = [r for r in article["positives"] if r.get("eligible_for_selection", True)]
            if not eligible:
                continue
            rows = [r for r in article["all_records"] if publishable(r)]
            row_ids = {r["id"] for r in rows}
            positives = [r for r in eligible if r["id"] in row_ids]
            if not positives:
                raise ValueError("正向论文缺少可发布的核查证据。")
            visible.update(row_ids)
            articles.append({**article, "records": rows, "all_records": rows, "positives": positives,
                             "status": "POSITIVE"})
        work["articles"] = articles
    return visible


def evidence_card(row):
    if not publishable(row):
        return None
    labels = POSITIVE.intersection(row["nature"])
    supports = defaultdict(list)
    for use in row["details"].get("uses", []):
        if use["label"] in labels and use["quote"].strip():
            supports[use["label"]].append(use["quote"])
    if not row["details"].get("uses"):
        supports.update({label: [row["quote"]] for label in sorted(labels)})
    if not supports:
        return None
    people = [a for a in row.get("prominence", []) if a.get("positive_supported") and a.get("honors")]
    units = list(dict.fromkeys(a["name"] for a in row["details"].get("prominence_affiliations", [])))
    byline = ""
    if people:
        a = people[0]
        titles = "、".join(label.replace("_FELLOW", " Fellow") for label in a["honors"])
        byline = f"{a['names'][0]}（{titles}）参与署名的论文"
    elif units:
        byline = "署名单位包括" + "、".join(units) + "的论文"
    return {"work": row["anchor_key"], "original": row["cited_work"], "paper": row["citing_work"],
            "context": row["quote"][:450],
            "supports": dict(supports), "joint": row.get("joint_objects") or [],
            "honored": bool(people), "byline": byline, "teacher_signed": bool(row["details"].get("teacher_openalex_id"))}


def read_sentences(raw, item):
    """Format model prose for the report, skipping only unusable text or broken links."""
    draft = json.loads(raw or "null")
    sentences = draft.get("sentences") if isinstance(draft, dict) else None
    if not isinstance(sentences, list):
        return []
    result = []
    for sentence in sentences:
        if not isinstance(sentence, dict):
            continue
        ref, text = sentence.get("ref"), sentence.get("text")
        if not isinstance(ref, str) or ref not in item["evidence"] or not isinstance(text, str) or not text.strip():
            continue
        card = item["evidence"][ref]
        kind = sentence.get("kind")
        if not isinstance(kind, str):
            kind = ""
        support = sentence.get("support")
        result.append({"ref": ref, "kind": kind, "support": support if isinstance(support, str) else "",
                       "text": text.strip().replace("{署名}", card["byline"] or "该论文")})
    return result[:item["limit"]]


def read_lead(raw, item):
    lead = json.loads(raw or "null")
    if not isinstance(lead, dict) or not isinstance(lead.get("text"), str) or not lead["text"].strip():
        return {}
    refs = lead.get("refs")
    links = [r for r in refs if isinstance(r, str) and r in item] if isinstance(refs, list) else []
    return {"text": lead["text"].strip(), "refs": links} if links else {}


def synthesize(destination, representatives, rows, budget, focus=None, *, compact=False):
    destination.mkdir(parents=True, exist_ok=True)
    ids = {f"E{i:02d}": r["id"] for i, r in enumerate(rows, 1)}
    cards = {ref: card for ref, row in zip(ids, rows, strict=True) if (card := evidence_card(row))}
    contributions = {w["key"]: (w.get("contribution") or {}).get("statement") for w in representatives}
    if compact:
        for ref, row in zip(ids, rows, strict=True):
            if ref in cards:
                cards[ref]["study"] = row["independent_work_id"]
                cards[ref]["byline"] = ""
    config = model_config()
    fingerprint = digest(dump([config.identity, cards, focus, contributions, compact]))
    previous = {}
    path = destination / "synthesis.json"
    if path.is_file():
        saved = read_json(path)
        if (saved.get("policy") == POLICY and saved.get("model") == config.model and
                saved.get("input_sha256") == fingerprint and saved.get("evidence_ids") == ids):
            previous = saved
    model = CitationClassifier(destination / "writing-ledger.jsonl", cache=destination / "writing-cache",
                               prompt_path=PROMPT, input_validator=lambda item: None, decoder=read_sentences,
                               terminal_errors=("INVALID_JSON",), budget=budget, max_tokens=4000)
    model.raw_responses = destination / "writing-raw.jsonl"

    omissions = {}

    def write(task, key, subset, limit):
        if not subset:
            return []
        item = {"task": task, "evidence": subset, "limit": min(limit, len(subset)),
                "required_honors": [r for r, c in subset.items() if c["honored"]]}
        if focus:
            item["调查偏好与问题（仅依据已核实材料回答，不得改变证据约束）"] = focus
        if compact:
            item["原作贡献"] = contributions[key]
            item["写作要求"] = ("按 study 区分各篇后续论文，每篇优先写一句简短中文。若另有不同的正向用途，可另选证据说明。"
                            "仅说明该研究评价、采用、扩展或复用了什么，保留适用条件。"
                            "标题及已核实的署名由程序另列，省略人名、头衔和署名占位符。")
            item["required_honors"] = []
        elif task == "overview":
            groups = defaultdict(list)
            for ref, card in subset.items():
                groups[card["work"]].append(ref)
            item["每组至少选一句，各组对应不同代表作"] = list(groups.values())
            item["写作要求"] = "按代表作组织为连贯短摘要。用不同于逐篇段落的表述，突出用途差异，减少技术细节。点明原作的简称或研究主题，每句约四十字。"
        elif len(subset) > 1 and any(POSITIVE.intersection(c["supports"]) for c in subset.values()):
            item["min_sentences"] = 2
        saved = previous.get("overview") if task == "overview" else previous.get("analyses", {}).get(key)
        if saved and key not in previous.get("rejected_sentences", {}):
            result = read_sentences(dump({"sentences": saved}), item)
            if result:
                return [{**s, "id": ids[s["ref"]]} for s in result]
        try:
            result = model.classify(item, run_id=f"writing:{key}")
        except (BudgetExceeded, RuntimeError, ValueError) as exc:
            omissions[key] = [str(exc)]
            return []
        if not result:
            omissions[key] = ["未取得可展示的分析句"]
        return [{**s, "id": ids[s["ref"]]} for s in result]

    analyses, excerpts = {}, {}
    for work in representatives:
        pool = {ref: c for ref, c in cards.items() if c["work"] == work["key"]}
        # Bound the model input and preserve verified authors and different uses.
        ordered = sorted(pool, key=lambda ref: (not pool[ref]["honored"], not pool[ref]["byline"],
                                                 pool[ref]["teacher_signed"]))
        chosen = {}
        for ref in ordered:
            for kind in pool[ref]["supports"]:
                chosen.setdefault(kind, ref)
        subset = {r: pool[r] for r in dict.fromkeys([*chosen.values(), *ordered])}
        limit = 4
        if compact:
            first = {}
            for ref, card in subset.items():
                first.setdefault(card["study"], ref)
            refs = list(dict.fromkeys([*first.values(), *subset]))[:40]
            selected = {ref: subset[ref] for ref in refs}
            limit = len({(card["study"], kind) for card in selected.values() for kind in card["supports"]})
        else:
            selected = {ref: subset[ref] for ref in list(subset)[:40]}
        sentences = write("work", work["key"], selected, limit)
        analyses[work["key"]] = sentences
        if compact:
            continue
        for s in sentences:
            ref = s["ref"]
            excerpts[ref] = {**cards[ref], "draft": s["text"]}
    overview = [] if compact else write("overview", "overview", excerpts, max(5, len(representatives) + 2))
    lead = None
    if not compact and not overview:
        overview = [sentences[0] for sentences in analyses.values() if sentences]
    elif len({s["kind"] for s in overview if s["kind"] in POSITIVE}) > 1:
        writer = CitationClassifier(destination / "writing-ledger.jsonl", cache=destination / "writing-cache",
                                    prompt_path=LEAD_PROMPT, decoder=read_lead, terminal_errors=("INVALID_JSON",),
                                    input_validator=lambda item: None, budget=budget, max_tokens=500)
        writer.raw_responses = destination / "writing-raw.jsonl"
        facts = {s["ref"]: {"kind": s["kind"], "finding": s["text"], "original": cards[s["ref"]]["original"]}
                 for s in overview if s["kind"] in POSITIVE}
        try:
            lead = writer.classify(facts, run_id="writing:lead") or None
        except (BudgetExceeded, RuntimeError, ValueError) as exc:
            omissions["lead"] = [str(exc)]
    result = {"policy": POLICY, "report_policy": REPORT_POLICY, "model": config.model, "input_sha256": fingerprint,
              "lead": lead,
              "overview": overview, "analyses": analyses, "evidence_ids": ids, "rejected_sentences": omissions}
    write_json(destination / "synthesis.json", result)
    return result
