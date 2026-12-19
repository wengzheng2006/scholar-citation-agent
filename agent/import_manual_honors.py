"""Import verified author/honor pairs from a saved manual review."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .field_roster import validate_manual


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROSTER = ROOT / "data/prominence/manual-honors.json"
FIELD_ROSTER = ROOT / "data/prominence/field-honors.json"
FIELDS = {
    "Min Zhang": "自然语言处理", "Yefeng Zheng": "人工智能与医学影像",
    "Ruifeng Xu": "自然语言处理", "Min Yang": "自然语言处理",
    "Luo Si": "信息检索与自然语言处理", "Lijie Wen": "自然语言处理与语义解析",
    "Zhoujun Li": "自然语言处理", "Chenghu Zhou": "人工智能与地理信息",
    "Patrick Mäder": "软件工程与人工智能", "Zhifeng Hao": "人工智能与数据挖掘",
    "Ruichu Cai": "人工智能与数据挖掘",
}
NEW_HONOR_TERMS = {
    "CAS_ACADEMICIAN": "院士",
    "THURINGIAN_RESEARCH_AWARD_APPLIED": "Thuringian Research Award for Applied Research",
    "GUANGDONG_SCI_TECH_FIRST_PRIZE": "广东省科学技术",
    "NSFC_EXCELLENT_YOUNG": "国家优秀青年科学基金",
}


def rows_from_review(review, existing, review_ref):
    by_person = defaultdict(list)
    for record in review["records"]:
        if record["status"] == "VERIFIED":
            by_person[record["author"]].append(record)
    field_by_key = {(r["name"], r["label"]): r for r in existing["entries"]}
    output = []
    for name, records in sorted(by_person.items()):
        if name not in FIELDS:
            raise ValueError(f"未设置研究领域：{name}")
        honors = sorted({honor for record in records for honor in record["honors"]})
        for honor in honors:
            supporting = [record for record in records if honor in record["honors"]]
            paper_ids = sorted({record["paper_id"] for record in supporting})
            source = field_by_key.get((name, honor))
            if source:
                url, quote = source["url"], source["quote"]
            else:
                term = NEW_HONOR_TERMS.get(honor)
                matches = [src for record in supporting for src in record["sources"]
                           if term and term in src["quote"]]
                if not matches:
                    raise ValueError(f"缺少 {name} 的 {honor} 来源摘录")
                url, quote = matches[0]["url"], matches[0]["quote"]
            byline = next((src for record in supporting for src in record["sources"]
                           if src["url"] != url and (name in src["quote"] or "@" in src["quote"])), None)
            if not byline:
                raise ValueError(f"缺少 {name} 的独立署名/身份材料")
            identity = {"url": byline["url"], "quote": byline["quote"],
                        "captured_on": review["reviewed_on"], "snapshot": {"text": byline["quote"]},
                        "match_reason": byline["match_reason"]}
            row = {"name": name, "field": FIELDS[name], "label": honor,
                   "url": url, "quote": quote, "captured_on": review["reviewed_on"],
                   "verified_paper_ids": paper_ids, "identity_source": identity,
                   "source_review": review_ref, "origin": "MANUAL_VERIFIED_REVIEW"}
            if source and source.get("year"):
                row["year"] = source["year"]
            output.append(row)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_ROSTER)
    args = parser.parse_args()
    review = json.loads(args.review.read_text(encoding="utf-8"))
    field = json.loads(FIELD_ROSTER.read_text(encoding="utf-8"))
    review_ref = args.review.as_posix()
    entries = rows_from_review(review, field, review_ref)
    if args.output.is_file():
        previous = json.loads(args.output.read_text(encoding="utf-8"))["entries"]
        entries = [row for row in previous if row.get("source_review") != review_ref] + entries
    validate_manual(entries, args.output.name)
    body = json.dumps({"entries": entries}, ensure_ascii=False, indent=2) + "\n"
    temp = args.output.with_suffix(".json.tmp")
    temp.write_bytes(body.encode("utf-8"))
    temp.replace(args.output)
    print(f"{len(entries)} verified honor entries -> {args.output}")


if __name__ == "__main__":
    main()
