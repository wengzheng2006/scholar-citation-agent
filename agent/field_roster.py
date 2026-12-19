"""Build topical discovery leads from OpenAlex. Publication counts are not awards."""
import argparse
import hashlib
import json
import re
from collections import defaultdict
from datetime import date
from pathlib import Path
from urllib.parse import urlencode, urlsplit

from .representatives_w06 import norm_title


ASSET_DIR = Path(__file__).resolve().parents[1] / "data/prominence"
FIELD_FILES = {"manual_honors": "人工增补的学者荣誉", "field_honors": "领域荣誉证据", "field_leads": "OpenAlex 领域作者线索",
               "field_supplement": "学会名册、会议奖项与作者档案"}


IDENTITIES = ASSET_DIR / "verified-paper-authors.json"


def check_source(source, where):
    if (not isinstance(source, dict)
            or any(not isinstance(source.get(k), str) or not source[k].strip()
                   for k in ("url", "quote", "captured_on"))
            or not source["url"].startswith("https://") or not urlsplit(source["url"]).hostname):
        raise ValueError(f"{where} 须含完整 HTTPS 地址、原文和日期")
    date.fromisoformat(source["captured_on"])


def load_verified_authors():
    rows = json.loads(IDENTITIES.read_bytes())
    if not isinstance(rows, list):
        raise ValueError("论文作者身份材料须为列表")
    identities = {}
    for i, row in enumerate(rows, 1):
        where = f"{IDENTITIES.name} 第 {i} 条"
        if (not isinstance(row, dict)
                or any(not isinstance(row.get(k), str) or not row[k].strip()
                       for k in ("doi", "name", "openalex_id", "orcid", "reason"))
                or not re.fullmatch(r"10\.\d{4,9}/\S+", row["doi"])
                or type(row.get("position")) is not int or row["position"] < 1
                or not re.fullmatch(r"A[1-9]\d*", row["openalex_id"])
                or not re.fullmatch(r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]", row["orcid"])
                or not isinstance(row.get("sources"), list) or not row["sources"]):
            raise ValueError(f"{where} 作者身份或来源不完整")
        for source in row["sources"]:
            check_source(source, where)
        key = (row["doi"].lower(), row["position"])
        if key in identities:
            raise ValueError(f"{where} 论文与署名位置重复")
        identities[key] = row
    return identities


def roster_digest(path):
    """Invalidate resumed reviews after a local roster or rules refresh."""
    raw = path.read_bytes()
    config = json.loads(raw)
    digest = hashlib.sha256(raw)
    files = [config.get(k) for k in (*FIELD_FILES, "author_metrics")]
    files.extend(spec["path"] for spec in config.get("rosters", []))
    for file in files:
        if file:
            digest.update(hashlib.sha256((path.parent / file).read_bytes()).digest())
    return digest.hexdigest()


def signature(name):
    return " ".join(sorted(norm_title(name).split()))


def validate_manual(records, filename):
    """Check the hand-edited file before indexing or spending any review budget."""
    for pos, row in enumerate(records, 1):
        where = f"{filename} 第 {pos} 条"
        if not isinstance(row, dict):
            raise ValueError(f"{where} 须为对象")
        for key in ("name", "field", "label", "quote", "url", "captured_on"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"{where} 缺少 {key} 或不是有效文本")
        if not row["url"].startswith("https://") or not urlsplit(row["url"]).hostname:
            raise ValueError(f"{where} 的 url 须为完整的 HTTPS 来源地址")
        try:
            row["captured_on"] = date.fromisoformat(row["captured_on"]).isoformat()
        except ValueError as exc:
            raise ValueError(f"{where} 的 captured_on 须为有效日期 YYYY-MM-DD") from exc
        aliases = row.get("aliases", [])
        if not isinstance(aliases, list) or not all(isinstance(n, str) and n.strip() for n in aliases):
            raise ValueError(f"{where} 的 aliases 须为姓名列表")
        if row.get("year") is not None and (type(row["year"]) is not int or not 1800 <= row["year"] <= 9999):
            raise ValueError(f"{where} 的 year 须为四位年份数字")
        if "verified_paper_ids" in row and (not isinstance(row["verified_paper_ids"], list)
                or not row["verified_paper_ids"] or any(not isinstance(pid, str) or not pid.strip()
                                                       for pid in row["verified_paper_ids"])):
            raise ValueError(f"{where} 的 verified_paper_ids 须为非空论文 ID 列表")
        identity = row.get("identity_source")
        if row.get("origin") == "MANUAL_VERIFIED_REVIEW" and (not row.get("verified_paper_ids") or not identity):
            raise ValueError(f"{where} 人工复核荣誉须注明已核论文和身份依据")
        if identity is not None:
            check_source(identity, f"{where} identity_source")
        for key, pattern in (("id", r"A[1-9]\d*"), ("orcid", r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]")):
            if row.get(key) is not None and (not isinstance(row[key], str) or not re.fullmatch(pattern, row[key])):
                raise ValueError(f"{where} 的 {key} 格式无效")


def load_fields(path, config, roster, snapshots):
    """Index homonyms together. Keep every source distinct until model review."""
    for key in FIELD_FILES:
        if not config.get(key):
            continue
        raw = (path.parent / config[key]).read_bytes()
        try:
            doc = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{config[key]} 第 {exc.lineno} 行第 {exc.colno} 列的 JSON 有误") from exc
        if not isinstance(doc, dict) or not isinstance(doc.get("entries"), list):
            raise ValueError(f"{config[key]} 缺少 entries 列表")
        records = doc["entries"]
        if key == "manual_honors":
            validate_manual(records, config[key])
            if not records:
                continue
            doc["captured_on"] = max(row["captured_on"] for row in records)
        digest = hashlib.sha256(raw).hexdigest()
        if not records:
            raise ValueError("领域名册为空")
        snapshots.append({"label": key, "coverage": FIELD_FILES[key],
                          "url": "../prominence/" + key + ".json", "sha256": digest,
                          "entry_count": len(records), "captured_on": doc["captured_on"]})
        for row in records:
            if key == "field_leads":
                groups = [(doc["groups"][i]["field"], n) for i, n in row["groups"]]
                row = {**row, "label": "RESEARCH_METRICS", "field": [f for f, _ in groups],
                       "url": "https://openalex.org/" + row["id"], "captured_on": doc["captured_on"],
                       "quote": f'{row["name"]} · h_index={row["h_index"]} · cited_by_count={row["citations"]}',
                       "groups": groups}
            if not row["url"].startswith("https://") or not row["quote"].strip() or not row["field"]:
                raise ValueError("领域证据缺少来源、原文或研究领域")
            for name in {signature(n) for n in [row["name"], *row.get("aliases", [])] if n}:
                roster.setdefault("field:" + name, []).append(row)
            if row.get("id"):
                roster.setdefault("id:" + row["id"], []).append(row)
            if row.get("orcid"):
                roster.setdefault("orcid:" + row["orcid"].upper(), []).append(row)

TOPICS = {
    "语音识别": ["speech recognition", "speech separation", "speaker verification"],
    "语音合成": ["text-to-speech", "speech synthesis", "voice conversion"],
    "自然语言处理": ["natural language processing", "machine translation", "language understanding"],
    "对话系统": ["dialogue system", "dialogue state tracking", "task-oriented dialogue", "spoken dialogue"],
    "语义解析与数据库": ["text-to-sql", "semantic parsing", "natural language interfaces to databases"],
    "大模型及评测": ["large language model", "LLM evaluation", "language model evaluation"],
    "多模态智能体": ["multimodal large language", "vision-language", "multimodal agent", "GUI agent"],
    "科学智能": ["molecular property prediction", "chemical language model", "scientific language model",
                 "molecular generation", "protein language model"],
    "语音与音频大模型": ["audio language model", "speech language model", "audio captioning", "audio tagging"],
    "信息检索与问答": ["question answering", "retrieval augmented generation", "dense retrieval"],
    "文本与知识推理": ["natural language inference", "relation extraction", "knowledge graph reasoning"],
}


def collect(api, until):
    groups, people = [], defaultdict(list)
    for field, terms in TOPICS.items():
        query = " OR ".join(f'"{t}"' for t in terms)
        params = dict(filter=f"from_publication_date:2016-01-01,to_publication_date:{until},"
                             f"cited_by_count:>50,title.search:{query}",
                      group_by="authorships.author.id", per_page=200)
        key = hashlib.sha256(str(params).encode()).hexdigest()[:16]
        result = api.get("works", "field-" + key, **params)
        if not result.get("group_by"):
            raise ValueError(f"无分组结果 {field}")
        groups.append({"field": field, "url": "https://api.openalex.org/works?" + urlencode(params)})
        for row in result["group_by"]:
            aid = row["key"].split("/")[-1]
            if row["count"] >= 2 and row.get("key_display_name") and aid != "A9999999999":
                people[aid].append([len(groups) - 1, row["count"]])
        print(field, len(people), flush=True)
    entries = []
    for offset in range(0, len(people), 50):
        batch = sorted(people)[offset:offset+50]
        key = hashlib.sha256("|".join(batch).encode()).hexdigest()[:16]
        data = api.get("authors", "people-" + key, filter="openalex:" + "|".join(batch),
                       select="id,display_name,orcid,last_known_institutions,cited_by_count,summary_stats", per_page=50)
        for author in data["results"]:
            aid = author["id"].split("/")[-1]
            if aid not in batch:
                raise ValueError("Unexpected author ID")
            entries.append({"id": aid, "name": author["display_name"],
                            "orcid": (author.get("orcid") or "").split("/")[-1],
                            "institutions": [i["display_name"] for i in author.get("last_known_institutions") or []],
                            "h_index": (author.get("summary_stats") or {}).get("h_index"),
                            "citations": author["cited_by_count"],
                            "groups": people[aid]})
    return {"captured_on": date.today().isoformat(), "until": str(until), "groups": groups, "entries": entries}


def main():
    from .fetch import FetchClient
    from .survey import OpenAlex

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--until", type=date.fromisoformat, default=date.today())
    args = parser.parse_args()
    dest = args.output / "field-leads.json"
    if dest.resolve().is_relative_to(ASSET_DIR.resolve()):
        parser.error("请选择项目名册目录以外的导出目录。")
    args.output.mkdir(parents=True, exist_ok=True)
    client = FetchClient(args.output / "http-cache", args.output / "ledger.jsonl", timeout=24,
                         host_intervals={"api.openalex.org": 0.55})
    doc = collect(OpenAlex(client, args.output / "index"), args.until)
    dest.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")), encoding="utf8")
    print(dest, len(doc["entries"]))


if __name__ == "__main__":
    main()
