"""Build the M2 evidence table, coverage statistics, and offline HTML report."""

import argparse
import json
import os
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from string import Template
from urllib.parse import quote as url_quote

from .marker_audit import reconcile


_LABELS = {
    "ADOPT": "方法或模块沿用",
    "BASELINE": "基线比较",
    "RESOURCE_REUSE": "资源复用",
    "BACKGROUND": "背景提及",
    "EXTEND": "扩展",
    "PRAISE": "明确正面评价",
    "NEGATIVE": "局限或批评",
}
_M2_NATURE = {
    "W04-A01-01": ["BASELINE", "RESOURCE_REUSE"],
    "W04-A01-02": ["ADOPT"],
    "W04-A01-03": ["BACKGROUND"],
    "W04-B01-01": ["RESOURCE_REUSE"],
    "W04-C01-01": ["BASELINE"],
}


def read_json(path):
    return json.loads(path.read_bytes())


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def relative_path(path, output):
    return Path(os.path.relpath(path, output)).as_posix()


def rate(numerator, denominator, denominator_label):
    return {"numerator": numerator, "denominator": denominator, "denominator_label": denominator_label,
            "rate": numerator / denominator if denominator else None}


def load_evidence(w04, output):
    main = read_jsonl(w04 / "evidence.jsonl")
    exclusions = read_jsonl(w04 / "attribution-exceptions.jsonl")
    judgments = {r["evidence_id"]: r["reference"] for r in read_jsonl(w04 / "w07-reference.jsonl")}
    snapshot_path = w04 / "paragraphs.json"
    snapshot = {doc["sample_id"]: doc for doc in read_json(snapshot_path)["documents"]}
    if {r["evidence_id"] for r in main} != set(_M2_NATURE):
        raise ValueError("The HTML summary requires the five reviewed M2 evidence records")
    if [r["evidence_id"] for r in exclusions] != ["W04-A01-X01"]:
        raise ValueError("The HTML summary requires the reviewed E2 TTS exclusion")
    if exclusions[0]["attribution"] != "AMBIGUOUS":
        raise ValueError("The E2 TTS exclusion must have AMBIGUOUS attribution")
    for row in main + exclusions:
        eid = row["evidence_id"]
        nature = judgments[eid]["suggested_nature"]
        if nature != _M2_NATURE.get(eid) or judgments[eid]["attribution"] != row["attribution"]:
            raise ValueError(f"Human review records disagree for {eid}")
        text = snapshot[row["sample_id"]]
        if text["source_pdf_sha256"] != row["source_pdf_sha256"] or not row["ref_entries"]:
            raise ValueError(f"Missing source evidence for {eid}")
        for excerpt in [row, *row.get("support", [])]:
            loc = excerpt["location"]
            para = text["paragraphs"][loc["paragraph_number"] - 1]
            if para["paragraph_number"] != loc["paragraph_number"] or (
                para["text"][loc["char_start"]:loc["char_end"]] != excerpt["quote"]
            ):
                raise ValueError(f"Unreproducible quote for {eid}")
            if excerpt is row and (
                para["text"][loc["marker_char_start"]:loc["marker_char_end"]] != row["in_text_marker"]
            ):
                raise ValueError(f"Unreproducible citation marker for {eid}")
            loc["snapshot"] = relative_path(snapshot_path, output)
        row["scope"] = "MAIN" if eid in _M2_NATURE else "EXCLUDED"
        row["nature"] = nature
        row["nature_source"] = "W-04 human reference, compiled in W-05" if nature else None
        row["resource_type"] = judgments[eid].get("resource_type")
        row["positive_evidence"] = (
            row["scope"] == "MAIN" and row["verifiability"] == "FULLTEXT" and row["attribution"] == "ATTRIBUTED"
            and bool({"ADOPT", "EXTEND", "PRAISE"}.intersection(nature or []))
        )
    return main + exclusions


def make_coverage(w03, w04, rows, audit, output):
    acquisition = read_json(w03 / "results.json")
    locator = read_json(w04 / "summary.json")
    decisions = read_jsonl(w04 / "decisions.jsonl")
    main = [row for row in rows if row["scope"] == "MAIN"]
    attempted = len(acquisition["samples"])
    parsed_ids = {row["id"] for row in acquisition["samples"] if row["fulltext_status"] == "SUCCESS"}
    if set(s["sample_id"] for s in locator["scans"]) != parsed_ids:
        raise ValueError("W-04 scans do not cover all parsed W-03 papers")
    located_ids = {s["sample_id"] for s in locator["scans"] if s["scan_status"] == "LOCATED"}
    attribution_count = sum(row["attribution"] == "ATTRIBUTED" for row in rows)
    positive_ids = [row["evidence_id"] for row in rows if row["positive_evidence"]]
    added = sum(hit["decision"] == "ADDED" for hit in audit)
    if attempted != 4 or locator["main_evidence_count"] + added != len(main):
        raise ValueError("M2 report copy does not match the reviewed sample")
    verified_ids = {row["evidence_id"] for row in rows}
    retained_decisions = [d["evidence_id"] for d in decisions
                          if d["evidence_id"] in verified_ids and d.get("trigger") and d.get("support")]
    return {
        "sample_selection": "手选，2025 年和 2026 年各 2 篇",
        "fulltext_acquisition": rate(len(parsed_ids), attempted, "尝试获取全文的论文"),
        "citation_location": rate(len(located_ids), len(parsed_ids), "成功解析全文的论文"),
        "attribution": {**rate(attribution_count, len(rows), "已定位并人工核验的证据记录"),
                        "excluded_records": len(rows) - len(main),
                        "raw_marker_hits": sum(len(scan["hits"]) for scan in locator["scans"])},
        "nature_distribution": {
            label: rate(sum(label in (row["nature"] or []) for row in main), len(main), "主证据记录")
            for label in _LABELS
        },
        "nature_is_multilabel": True,
        "positive_evidence": {**rate(len(positive_ids), len(main), "主证据记录"), "evidence_ids": positive_ids},
        "positive_over_all_normalized_records": rate(len(positive_ids), len(rows), "合并后全部记录，含归属反例"),
        "marker_reconciliation": {
            "raw_hits": len(audit), "merged_occurrences": sum(hit["decision"] == "MERGED" for hit in audit),
            "added_records": added, "normalized_records": len(rows), "main_records": len(main),
            "mapping_file": "marker-mapping.jsonl",
        },
        "source_files": {"sample_results": relative_path(w03 / "results.json", output),
                         "localization": relative_path(w04 / "summary.json", output),
                         "decisions": relative_path(w04 / "decisions.jsonl", output)},
        "m2_criteria": {
            "located_at_least_three_fulltext_papers": 3 <= attempted <= 5 and len(located_ids) >= 3,
            "reviewed_records_traceable_including_ambiguous": bool(rows) and {h["evidence_id"] for h in audit} == verified_ids,
            "single_page_html_generated": False,
            "evidence_triggered_decision_recorded": "W04-B01-01" in retained_decisions,
        },
        "decision_evidence_ids": retained_decisions,
    }


def link(eid):
    return f'<a class="evidence-link" href="#{escape(eid)}">{escape(eid)}</a>'


def record_html(row, samples):
    sample = samples[row["sample_id"]]
    tag = "、".join(_LABELS[n] for n in row["nature"]) if row["nature"] else "归属反例"
    loc = row["location"]
    refs = "".join(f'<li>{escape(ref["original_text"])}</li>' for ref in row["ref_entries"])
    supporting = "".join(
        f'<p>补核短引 · 段落 {extra["location"]["paragraph_number"]} '
        f'· <code>[{extra["location"]["char_start"]}, {extra["location"]["char_end"]})</code></p>'
        f'<blockquote>{escape(extra["quote"])}</blockquote>'
        for extra in row.get("support", [])
    )
    return (
        f'<details id="{escape(row["evidence_id"])}"><summary><code>{escape(row["evidence_id"])}</code>'
        f'{escape(row["label"])} · {escape(tag)}</summary><div class="record-body">'
        f'<p><a href="{escape(sample["source_url"])}">{escape(sample["title"])}</a></p>'
        f'<p><code>{escape(row["attribution"])}</code> · 段落 {loc["paragraph_number"]} '
        f'· 字符 <code>[{loc["char_start"]}, {loc["char_end"]})</code></p>'
        f'<blockquote>{escape(row["quote"])}</blockquote><p>{escape(row["reason"])}</p>'
        f'<ul>{refs}</ul>{supporting}</div></details>'
    )


class _LocalAnchors(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.links = []

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        if tag == "a" and attrs.get("href", "").startswith("#"):
            self.links.append(attrs["href"][1:])


def render(rows, coverage, w01, w03, w04, output):
    def metric(metric_key, display_name):
        item = coverage[metric_key]
        return (f'<div class="metric"><dt>{display_name}</dt><dd><strong>{item["numerator"]}/{item["denominator"]}'
                f'</strong><small>分母为{item["denominator_label"]}</small></dd></div>')

    samples = {s["id"]: s for s in read_json(w03 / "results.json")["samples"]}
    missing = samples["C02-IEEE-SVR"]
    if missing["fulltext_status"] != "FAILED" or missing["failure_reason"] != "NO_PUBLIC_FULLTEXT_FOUND":
        raise ValueError("The C02 lookup outcome changed")
    failure = "、".join(f'HTTP {a["http_status"]}（{a["bytes"]} 字节）' for a in missing["source_attempts"])
    anchor = read_json(w01 / "anchor-record.json")["anchor"]
    distribution = "".join(
        f'<tr><th scope="row">{_LABELS[key]}</th><td>{item["numerator"]}/{item["denominator"]}</td>'
        f'<td>{item["rate"]:.1%}</td></tr>'
        for key, item in coverage["nature_distribution"].items() if item["numerator"]
    )
    observations = (
        '<li><strong>基线比较</strong>　EPSS 将 F5-TTS Base 作为基线，SonicRender 将 F5-TTS 列入评测比较。'
        f'{link("W04-A01-01")}{link("W04-C01-01")}</li>'
        '<li><strong>模型资源复用</strong>　EPSS 使用官方发布的模型。SIMB 使用 F5-TTS 分别合成训练、评测语音。'
        f'{link("W04-A01-01")}{link("W04-B01-01")}{link("W05-B01-02")}</li>'
        '<li><strong>背景提及</strong>　EPSS 在引言中把 F5-TTS 放在语音合成技术演进中介绍。'
        f'{link("W04-A01-03")}</li>'
    )
    records = "".join(record_html(row, samples) for row in rows)
    records += (
        '<details id="C02-IEEE-SVR"><summary><code>C02-IEEE-SVR</code>公开全文获取记录</summary>'
        f'<div class="record-body"><p>{escape(missing["title"])}</p>'
        f'<p>{escape(failure)}。OpenAlex 标记为 <code>{escape(missing["availability_evidence"]["openalex_oa_status"])}</code>。'
        f'原因分类为 <code>{escape(missing["failure_reason"])}</code>。</p>'
        f'<p><a href="{url_quote(relative_path(w03 / "results.json", output), safe="/")}">获取记录原件</a></p></div></details>'
    )
    template = Template(Path(__file__).with_name("m2.html").read_text(encoding="utf-8"))
    mapping = coverage["marker_reconciliation"]
    main_rate = coverage["positive_evidence"]
    all_rate = coverage["positive_over_all_normalized_records"]
    return template.substitute(
        anchor_url=escape(anchor["publication_source"]), indexed_citations=anchor["semantic_scholar_citation_count"],
        main_count=coverage["positive_evidence"]["denominator"], positive_count=coverage["positive_evidence"]["numerator"],
        positive_link="".join(link(eid) for eid in main_rate["evidence_ids"]),
        mapping_summary=(f'{mapping["raw_hits"]} 处命中合并 {mapping["merged_occurrences"]} 处重复用途，'
                         f'得到 {mapping["normalized_records"]} 条记录，其中补录 {mapping["added_records"]} 条不同用途。'
                         f'按全部记录计，正向 {all_rate["numerator"]}/{all_rate["denominator"]}（{all_rate["rate"]:.1%}）。'
                         f'排除归属反例后的主证据口径为 {main_rate["numerator"]}/{main_rate["denominator"]}（{main_rate["rate"]:.1%}）。'),
        metrics="".join(metric(key, name) for key, name in (("fulltext_acquisition", "全文获取率"),
                        ("citation_location", "定位成功率"), ("attribution", "归属可判定率"))),
        observations=observations, distribution=distribution, exception_link=link("W04-A01-X01"),
        b_link=link("W04-B01-01") + link("W05-B01-02"), paragraphs_url=url_quote(relative_path(w04 / "paragraphs.json", output), safe="/"),
        records=records,
    )


def build(runs, output, review_file):
    w01, w03, w04 = (runs / work_id for work_id in ("W-01", "W-03", "W-04"))
    rows = load_evidence(w04, output)
    rows, audit = reconcile(read_json(review_file), read_json(w04 / "summary.json")["scans"],
                            read_json(w04 / "paragraphs.json")["documents"], rows)
    coverage = make_coverage(w03, w04, rows, audit, output)
    report = render(rows, coverage, w01, w03, w04, output)
    parser = _LocalAnchors()
    parser.feed(report)
    record_ids = {row["evidence_id"] for row in rows}
    if len(set(parser.ids)) != len(parser.ids) or set(parser.links) - set(parser.ids) or record_ids - set(parser.links):
        raise ValueError("The HTML report has unresolved or duplicate evidence anchors")

    output.mkdir(parents=True, exist_ok=True)
    (output / "evidence.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8",
    )
    (output / "marker-mapping.jsonl").write_text(
        "".join(json.dumps(hit, ensure_ascii=False) + "\n" for hit in audit), encoding="utf-8",
    )
    (output / "report.html").write_text(report, encoding="utf-8")
    coverage["m2_criteria"]["single_page_html_generated"] = True
    coverage["m2_decision"] = "GO" if all(coverage["m2_criteria"].values()) else "NO_GO"
    (output / "coverage.json").write_text(json.dumps(coverage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f'M2 {coverage["m2_decision"]}: {len(rows)} evidence records, {coverage["positive_evidence"]["numerator"]} positive.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--marker-review", type=Path, default=Path("runs/W-05-v0.8/marker-review.json"))
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if (args.out_dir / "coverage.json").exists():
        parser.error("Choose a new output directory to preserve the previous report")
    build(args.runs, args.out_dir, args.marker_review)


if __name__ == "__main__":
    main()
