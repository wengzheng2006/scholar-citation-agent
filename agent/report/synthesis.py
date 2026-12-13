"""Write evidence-bound Chinese analyses for a configured survey."""

import re
from collections import defaultdict
from pathlib import Path

from ..call_budget import BudgetExceeded
from ..llm.anchored import as_object
from ..llm.context import CitationClassifier, MODEL, digest, dump
from ..llm.evaluate import read_json, write_json
from ..llm.review_queue import POSITIVE
from .survey_evidence import CLASSIFIED_STATUSES, NATURE, complete_positive

PROMPT = Path(__file__).parents[1] / "llm/report_synthesis.prompt.txt"
LEAD_PROMPT = PROMPT.with_name("report_lead.prompt.txt")
POLICY = "survey-writing-v1-" + digest(PROMPT.read_text(encoding="utf-8"))[:12]
REPORT_POLICY = POLICY + "-" + digest(LEAD_PROMPT.read_text(encoding="utf-8"))[:12]
INVALID = "REPORT_INVALID_CLAIM"
PROHIBITED = re.compile(
    r"[<>{}\[\]【】；;：:\n]|https?://|Fellow|院士|诺贝尔|图灵奖|教授|大学|研究院|实验室|团队|本人|"
    r"首次|唯一|一致认可|广泛|证明了|全面超越|显著提[升高]|提升了|提高了|倍增|"
    r"(?<!另)[一二三四五六七八九十百千万几两]+(?:篇|项|人|位|次|个|种研究)|百分之|[%％]", re.I)
CUES = {
    "ADOPT": r"采用|沿用|沿袭|引入|使用|借用|选用|接入|作为|用作|按照|遵循|继承|沿着|依照|选取|替换|依据|用于|借鉴|选为|保留",
    "EXTEND": r"扩展|拓展|延伸|改进|改造|推广|迁移|拓宽|基础上|改写|发展|扩充|新增|增设|引入新",
    "PRAISE": r"肯定|评价|出色|突出|优异|优秀|领先|认可|优越|良好|卓越|先进|称赞|表现|赞赏|赞扬",
    "IMPLEMENTED_INSPIRATION": r"启发|启示",
    "RESOURCE_REUSE": r"数据|题|基准|代码|资源|权重|样本|工具|评测集|测试集|检查点|语料|模型文件",
}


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


def check_sentence(sentence, cards):
    if not isinstance(sentence, dict) or sentence.keys() != {"ref", "kind", "text", "support"}:
        raise ValueError("应逐句提供 ref、kind、text、support 四个字段")
    if not all(isinstance(v, str) and v.strip() for v in sentence.values()):
        raise ValueError("四个字段都必须是非空文本")
    ref, kind, text, quote = (sentence[k] for k in ("ref", "kind", "text", "support"))
    card = cards.get(ref)
    if not card or kind not in card["supports"]:
        raise ValueError(f"{ref} 缺少对应的 {kind} 判定，请按原标签引用")
    sources = card["supports"][kind]
    # Strip bibliographic years copied along with a verified author mention.
    for author_year in re.findall(r"[A-Za-z-]+ et al\. \(\d{4}\)", text):
        if any(author_year in source for source in sources):
            text = text.replace(author_year, author_year.split()[0] + " 等人")
    text = re.sub(r"([A-Za-z-]+) et al\.", r"\1 等人", text).replace("等人 的", "等人的")
    if not any(quote in source and len(quote.strip()) >= min(8, len(source.strip())) for source in sources):
        raise ValueError(f"{ref} 的 support 必须是 {kind} 下的逐字原文")
    if text.count("{署名}") > 1 or ("{署名}" in text and not card["byline"]):
        raise ValueError(f"{ref} 缺少已核署名或重复使用署名")
    prose = text.replace("{署名}", "")
    if len(text) > 200 or not re.search(r"[\u4e00-\u9fff]", prose) or PROHIBITED.search(prose):
        raise ValueError(f"{ref} 请使用简短中文，去掉人物、机构、夸张表述、额外数字和特殊符号")
    allowed = " ".join([card["original"], card["paper"], *sources, *card["joint"]]).casefold()
    for token in re.findall(r"[a-zA-Z][a-zA-Z0-9]*(?:-[a-zA-Z0-9]+)*|\d+(?:[.,]\d+)*", prose):
        if token[0].isdigit() or not re.search(r"(?<![a-z0-9])" + re.escape(token.casefold()) + r"(?![a-z0-9])", allowed):
            raise ValueError(f"{ref} 请删除未核实的数字或专名 {token}")
    if kind in CUES and not re.search(CUES[kind], prose):
        raise ValueError(f"{ref} 请在句中明确写出{NATURE[kind]}")
    if "综述" in prose and not re.search(r"survey|review of|综述", card["paper"], re.I):
        raise ValueError(f"{ref} 未核实综述体裁，请直接描述引文内容")
    if kind != "PRAISE" and re.search(r"肯定|赞扬|优异|优越|领先|SOTA", prose, re.I):
        raise ValueError(f"{ref} 不能在非评价句中加入性能肯定")
    if kind == "PRAISE" and any(n.casefold() not in prose.casefold() for n in card["joint"]):
        raise ValueError(f"{ref} 并列肯定必须写清全部对象，保持原拼写")
    if kind == "RESOURCE_REUSE" and re.search(r"(?:采用|沿用|引入|使用).{0,14}(?:方法|架构|算法|流程)|扩展|肯定|赞扬|改进了", prose):
        raise ValueError(f"{ref} 资源复用不得推断采用或改进原方法")
    if kind not in POSITIVE and re.search(r"肯定|赞扬|沿用|采[纳用]|扩展|复用|认可|优异", prose):
        raise ValueError(f"{ref} 背景、比较或局限讨论不能写成正向引用")
    return {**sentence, "text": text.replace("{署名}", card["byline"])}


def validate_draft(raw, item, *, rejected=None):
    sentences = as_object(raw, {"sentences"})["sentences"]
    if not isinstance(sentences, list) or not 1 <= len(sentences) <= max(len(item["evidence"]), item["limit"]):
        raise ValueError("句数超出范围")
    cards = item["evidence"]
    result = []
    for sentence in sentences:
        try:
            result.append(check_sentence(sentence, cards))
        except ValueError as exc:
            if rejected is None:
                raise
            rejected.append(str(exc))
    if not result:
        raise ValueError("没有可发布语句，请改用其他证据。请去掉中文数字、统计和额外专名")
    refs = {s["ref"] for s in result}
    if len(refs) != len(result):
        raise ValueError("同一证据编号只写一次")
    expected = {c["work"] for c in cards.values() if POSITIVE.intersection(c["supports"])}
    missing = expected - {cards[r]["work"] for r in refs}
    if missing:
        choices = [r for r, card in cards.items() if card["work"] in missing]
        raise ValueError("遗漏代表作，请从这些编号中补充证据：" + "、".join(choices))
    if item.get("require_resource") and not any(s["kind"] == "RESOURCE_REUSE" for s in result):
        raise ValueError("请补充 RESOURCE_REUSE 实例，只说明复用了哪些资料，不提供任何数量")
    if item.get("min_sentences", 1) > len(result):
        raise ValueError("请保留至少两条不同证据。去掉作者年份、数字和数量，只说明做法")
    if len(result) > item["limit"]:
        # Keep the model's order and preserve each work before taking extra examples.
        anchors = {}
        for s in sorted(result, key=lambda s: not cards[s["ref"]]["honored"]):
            anchors.setdefault(cards[s["ref"]]["work"], s["ref"])
        keep = set(anchors.values())
        if item.get("require_resource"):
            keep.add(next(s["ref"] for s in result if s["kind"] == "RESOURCE_REUSE"))
        for s in result:
            if len(keep) >= item["limit"]:
                break
            keep.add(s["ref"])
        result = [s for s in result if s["ref"] in keep]
    if any(c["honored"] for c in cards.values()) and not any(
            cards[s["ref"]]["honored"] and cards[s["ref"]]["byline"] in s["text"] for s in result):
        raise ValueError("请优先选有已核头衔的论文，并在该句用 {署名} 作主语")
    return result


def validate_lead(raw, item):
    lead = as_object(raw, {"text", "refs"})
    text, refs = lead["text"], lead["refs"]
    if (not isinstance(text, str) or not 8 <= len(text) <= 80 or PROHIBITED.search(text)
            or re.search(r"[a-zA-Z0-9]|代表性|增益|突破|获奖|成功|全部|均已|国际|公认|证明|推动|主导|普及|奠定|广受", text)
            or not isinstance(refs, list) or not refs or any(not isinstance(r, str) or r not in item for r in refs)):
        raise ValueError("SCHEMA_FIELDS")
    kinds = {item[r]["kind"] for r in refs}
    patterns = {"ADOPT": "沿用|采用", "EXTEND": "扩展|拓展", "PRAISE": "肯定|赞扬|认可",
                "RESOURCE_REUSE": "复用", "IMPLEMENTED_INSPIRATION": "启发|启示"}
    mentioned = {label for label, pattern in patterns.items() if re.search(pattern, text)}
    if kinds != mentioned or kinds != {v["kind"] for v in item.values()} or len(kinds) != len(refs):
        raise ValueError("INVALID_NATURE")
    return lead


def synthesize(destination, representatives, rows, budget, focus=None):
    destination.mkdir(parents=True, exist_ok=True)
    ids = {f"E{i:02d}": r["id"] for i, r in enumerate(rows, 1)}
    cards = {ref: card for ref, row in zip(ids, rows, strict=True) if (card := evidence_card(row))}
    fingerprint = digest(dump([cards, focus]))
    previous = {}
    path = destination / "synthesis.json"
    if path.is_file():
        saved = read_json(path)
        if (saved.get("policy") == POLICY and saved.get("model") == MODEL and
                saved.get("input_sha256") == fingerprint and saved.get("evidence_ids") == ids):
            previous = saved
    issue, rejected = [], []

    def decode(raw, item):
        try:
            rejected.clear()
            return validate_draft(raw, item, rejected=rejected)
        except ValueError as exc:
            issue.extend([*rejected, str(exc)])
            raise ValueError(INVALID) from exc

    model = CitationClassifier(destination / "writing-ledger.jsonl", cache=destination / "writing-cache",
                               prompt_path=PROMPT, input_validator=lambda item: None, decoder=decode,
                               terminal_errors=(INVALID,), budget=budget, max_tokens=4000)
    model.raw_responses = destination / "writing-raw.jsonl"

    omissions = {}

    def write(task, key, subset, limit):
        if not subset:
            return []
        item = {"task": task, "evidence": subset, "limit": min(limit, len(subset)),
                "required_honors": [r for r, c in subset.items() if c["honored"]]}
        if focus:
            item["调查偏好与问题（仅依据已核实材料回答，不得改变证据约束）"] = focus
        if task == "overview":
            groups = defaultdict(list)
            for ref, card in subset.items():
                groups[card["work"]].append(ref)
            item["每组至少选一句，各组对应不同代表作"] = list(groups.values())
            item["写作要求"] = "按代表作组织为连贯短摘要。用不同于逐篇段落的表述，突出用途差异，减少技术细节。点明原作的简称或研究主题，每句约四十字。"
        elif len(subset) > 1 and any(POSITIVE.intersection(c["supports"]) for c in subset.values()):
            item["min_sentences"] = 2
        if any("RESOURCE_REUSE" in c["supports"] for c in subset.values()) and (
                task == "overview" or sum("RESOURCE_REUSE" in c["supports"] for c in subset.values()) >= len(subset) / 2):
            item["require_resource"] = True
            item["请选至少一项资源复用，只写用了什么，禁止任何数量词"] = [
                ref for ref, card in subset.items() if "RESOURCE_REUSE" in card["supports"]]
            item["资源描述规则"] = "只按 supports 和 context 写用途，不能仅从标题推断用于训练、构造语料或评测。存在 ADOPT 时也应选一条体现不同用法。"
        # Revalidate the final draft even if the original request needed correction.
        saved = previous.get("overview") if task == "overview" else previous.get("analyses", {}).get(key)
        if saved:
            try:
                sentences = []
                for s in saved:
                    byline = subset[s["ref"]]["byline"]
                    prose = s["text"].replace(byline, "{署名}", 1) if byline else s["text"]
                    sentences.append({"text": prose, **{field: s[field] for field in ("ref", "kind", "support")}})
                checked = validate_draft(dump({"sentences": sentences}), item)
            except (KeyError, ValueError, TypeError, AttributeError):
                pass
            else:
                if key in previous.get("rejected_sentences", {}):
                    omissions[key] = previous["rejected_sentences"][key]
                return [{**s, "id": ids[s["ref"]]} for s in checked]
        issue.clear()
        for attempt in range(4):
            try:
                result = model.classify(item, run_id=f"writing:{key}")
                if rejected:
                    omissions[key] = list(rejected)
                return [{**s, "id": ids[s["ref"]]} for s in result]
            except BudgetExceeded as exc:
                omissions[key] = [str(exc)]
                return []
            except RuntimeError as exc:
                if str(exc) != INVALID:
                    raise
                item["correction"] = list(dict.fromkeys(issue))
        raise ValueError(f"报告 {key} 未通过证据校验，已暂停发布。{issue[-1]}")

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
        selected = {ref: subset[ref] for ref in list(subset)[:40]}
        sentences = write("work", work["key"], selected, 4)
        analyses[work["key"]] = sentences
        for s in sentences:
            ref = s["ref"]
            excerpts[ref] = {**cards[ref], "draft": s["text"], "supports": {s["kind"]: [s["support"]]}}
    overview = write("overview", "overview", excerpts, max(5, len(representatives) + 2))
    lead = None
    if len({s["kind"] for s in overview if s["kind"] in POSITIVE}) > 1:
        writer = CitationClassifier(destination / "writing-ledger.jsonl", cache=destination / "writing-cache",
                                    prompt_path=LEAD_PROMPT, decoder=validate_lead,
                                    input_validator=lambda item: None, budget=budget, max_tokens=500)
        writer.raw_responses = destination / "writing-raw.jsonl"
        facts = {s["ref"]: {"kind": s["kind"], "finding": s["text"], "original": cards[s["ref"]]["original"]}
                 for s in overview if s["kind"] in POSITIVE}
        try:
            lead = writer.classify(facts, run_id="writing:lead")
        except BudgetExceeded as exc:
            omissions["lead"] = [str(exc)]
        except RuntimeError as exc:
            if str(exc) not in {"INVALID_JSON", "INVALID_NATURE", "SCHEMA_FIELDS"}:
                raise
            # The checked model-written overview stands alone if its optional
            # opening sentence introduces an unsupported claim.
            omissions["lead"] = [str(exc)]
    result = {"policy": POLICY, "report_policy": REPORT_POLICY, "model": MODEL, "input_sha256": fingerprint,
              "lead": lead,
              "overview": overview, "analyses": analyses, "evidence_ids": ids, "rejected_sentences": omissions}
    write_json(destination / "synthesis.json", result)
    return result
