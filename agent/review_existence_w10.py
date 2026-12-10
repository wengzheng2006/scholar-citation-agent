"""Publish the manually reviewed W-10 existence evidence against the frozen run."""

import argparse
from collections import Counter
from pathlib import Path

from .batch_sources import read_json
from .batch_w07 import write_jsonl
from .llm.evaluate import read_jsonl, write_json


METHOD = {
    "Proton:": (106, "we adopt two representative graph-based models RAT-SQL [51] and LGESQL [5] as our base models",
                "https://doi.org/10.1145/3534678.3539305", "PROTON（KDD 2022）", "用作方法底座，正文 [5] 对应 LGESQL。"),
    "TP-Link:": (198, "we replace the original ELECTRA in LGESQL with our pre-trained TP-Link",
                 "https://aclanthology.org/2024.lrec-main.1451/", "TP-Link（LREC-COLING 2024）",
                 "沿用 LGESQL 下游架构并替换其中的编码模块，§3.3 第 188 段直接给出作者年标记。"),
    "SUN:": (167, "we adopt LGESQL and PICARD", "https://arxiv.org/abs/2209.06442", "SUN",
             "将 LGESQL 和 PICARD 分别作为方法底座，前文 Cao et al., 2021 的条目对应 LGESQL。"),
    "QURG:": ("§4.3.3，Grammar-based Decoder 首段", "We follow Wang et al. (2020) and Cao et al. (2021), using a grammar-based syntactic neural decoder",
              "https://arxiv.org/html/2305.06655#:~:text=We%20follow%20Wang", "QURG",
              "两篇工作共同作为解码器采用的出处，Cao et al. (2021) 链至 LGESQL。"),
    "G³R:": ("§4.1，图引导 SQL 生成器首段", "We leverage LGESQL (Cao et al., 2021)",
             "https://aclanthology.org/2023.findings-acl.23.pdf#:~:text=We%20leverage%20LGESQL", "G³R（Findings of ACL 2023）",
             "正文方法段与附录 A.1 共同确认沿用 LGESQL 编码器。S2 命中片段本身说的是评测指标。"),
}

WEB_REVIEW = {
    "Pi-SQL:": ("https://arxiv.org/html/2506.00912",
                "引言中作为既有 Text-to-SQL 工作。based on 出现在下一段对 LLM 方法的概述。"),
    "MageSQL:": ("https://arxiv.org/html/2504.02055",
                 "命中段以解码方式划分既有工作。"),
    "CatSQL:": ("https://www.vldb.org/pvldb/vol16/p1534-fu.pdf",
                "引言把被引工作列作序列到树的例子。CatSQL 正文说明自己采用 sketch-based 方法。"),
    "Towards Learning a Generalist Model": (
        "https://openaccess.thecvf.com/content/CVPR2024/papers/Zheng_Towards_Learning_a_Generalist_Model_for_Embodied_Navigation_CVPR_2024_paper.pdf",
        "§4.1 的 built upon 指向 Vicuna-7B-v0，与被引锚点无关。"),
    "Mol-LLM:": ("https://arxiv.org/html/2502.02810", "附录表格将 ChemDFM 列为比较对象。"),
    "End-to-End Task-Oriented Dialogue": ("https://aclanthology.org/2023.findings-acl.645.pdf",
                                         "§2.2 将被引工作列入一组既有 schema 方法。"),
    "Task-Oriented Clustering": ("https://aclanthology.org/2021.findings-emnlp.368.pdf",
                                "§2 介绍既有图神经网络观点。"),
    "ChemDFM-R:": ("https://arxiv.org/html/2507.21990#:~:text=based%20on%20the%20instruction%20tuning",
                   "数据沿用。原句的直接对象是 ChemDFM 的指令数据集，且署名与原作重叠。"),
}

REVIEW = {
    "Text2VectorSQL:": "命中所在句介绍基于 LLM 的方法谱系，LGESQL 是更早的一组图方法。",
    "CoreGuard:": "follow 所指是 Spider 上的匹配判分设置。",
    "Before Generation, Align it!": "based on 所指作者自己的对齐策略。",
    "FinSQL:": "命中句中的 based on 修饰以 LLM 做数据增强，不能归属于 LGESQL。",
    "Text-to-ESQ:": "based on them 所指是前面的数据集。",
    "CSS:": "采用 LGESQL 作对比基线。",
    "CQR-SQL:": "作者注明采用 RAT-SQL 架构和 ELECTRA；LGESQL 是对照。",
    "S^2SQL:": "命中段介绍既有模型，关键词并未直接修饰 LGESQL 的方法采用。",
    "SADGA:": "命中介绍序列及图编码的相关工作。",
    "Re-appraising": "指出一批方法采用相同解码形式且都出现某个错误，没有声明采用 LGESQL 架构。",
    "RIGOURATE:": "采用自己的审稿信息标注策略，引用前人结果作为动机。",
    "Unveiling the Merits": "借被引工作指出审稿模型存在的局限。",
    "A Multi-Task Evaluation": "命中描述模型类别，未指称沿用被引方法。",
    "Mind the Blind Spots:": "以相关工作并引介绍比较生成审稿与人工审稿的思路。",
    "Evaluating the predictive capacity": "论文明确称结果与 Zhou 等先前分析一致并有所推进，涉及研究发现及评测场景。",
    "Position Paper:": "转述被引研究的评测发现。",
    "Rewarding What Matters:": "命中中的 based on 附近是自身奖励定义。",
    "Dialogue State Distillation": "Chen et al. 2020b 指另一篇工作；Chen et al. 2020a 在命中段作为前人图建模例证。",
    "“Do you follow me?”": "综述描述 Chen 等自己的 schema graph 实现。",
    "Dynamic Schema Graph": "相关工作对预定义 schema 图的描述。",
    "TSCAN": "命中介绍使用数据驱动信念追踪的文献。",
    "Dialogue State Tracking with Incremental": "命中讨论比较实验结果。",
    "A Sequence-to-Sequence Approach": "概述既有任务建模。",
    "DSTEA:": "具体实现依据 SOM-DST 与 Zhu et al. 的设置，SST 被另外引用作图模型例证。",
}


def by_title(mapping, title):
    return next((v for k, v in mapping.items() if title.startswith(k)), None)


def adjudicate(out):
    decisions = []
    for row in read_jsonl(out / "hit-fulltext.jsonl"):
        paper = row["citing"]
        decision = {"anchor": row["anchor"], "paper_id": paper["paperId"], "title": paper["title"],
                    "source_status": row["fulltext"]["status"]}
        if evidence := by_title(METHOD, paper["title"]):
            where, quote, url, label, reason = evidence
            decision.update(status="VERIFIED_METHOD_USE", label=label, quote=quote, url=url, reason=reason)
            if isinstance(where, int):
                snapshot = row["fulltext"]["parsed_snapshot"]
                doc = read_json(out / snapshot)
                paragraph = next(p for p in doc["paragraphs"] if p["paragraph_number"] == where)["text"]
                start = paragraph.index(quote)
                decision["location"] = {"snapshot": snapshot, "paragraph": where,
                                        "start": start, "end": start + len(quote)}
                decision["reference"] = doc["targets"][0]["text"]
            else:
                decision.update(source_status="PUBLIC_FULLTEXT", location={"section": where})
                decision["reference"] = "Cao et al. (2021), LGESQL: Line Graph Enhanced Text-to-SQL Model with Mixed Local and Non-Local Relations"
        elif evidence := by_title(WEB_REVIEW, paper["title"]):
            url, reason = evidence
            decision.update(status="FULLTEXT_REVIEWED_NOT_COUNTED", source_status="PUBLIC_FULLTEXT", url=url, reason=reason)
        elif reason := by_title(REVIEW, paper["title"]):
            if row["fulltext"]["status"] != "FULLTEXT":
                raise ValueError(paper["title"])
            decision.update(status="FULLTEXT_REVIEWED_NOT_COUNTED", reason=reason)
        else:
            if row["fulltext"]["status"] == "FULLTEXT":
                raise ValueError(f"Full text needs a review record: {paper['title']}")
            decision.update(status="PENDING_FULLTEXT", reason="已记录 S2 关键词片段，公开全文未获核证。")
        decisions.append(decision)

    confirmed = [r for r in decisions if r["status"] == "VERIFIED_METHOD_USE"]
    write_jsonl(out / "existence-decisions.jsonl", decisions)
    write_jsonl(out / "existence-evidence.jsonl", confirmed)
    write_json(out / "existence-verification.json",
               {"reviews": len(decisions), "status": dict(Counter(r["status"] for r in decisions)),
                "fulltexts": dict(Counter(r["source_status"] for r in decisions)),
                "proton_retrieved_and_verified": any(r["label"].startswith("PROTON") for r in confirmed)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/W-10"))
    adjudicate(parser.parse_args().output)
