"""Evidence packaging and validation for the model's final person-level decision."""
import hashlib
import re
from functools import lru_cache
from pathlib import Path

import fitz

from .llm.anchored import as_object
from .llm.evaluate import read_json
from .llm.survey_citation import is_confirmed_positive
from .field_roster import load_verified_authors, signature
from .representatives_w06 import doi_value

PROMPT = Path(__file__).parent / "llm/profile_verification.prompt.txt"
AFFILIATION = Path(__file__).parent / "llm/affiliation_review.prompt.txt"
POLICY = "local-profile-v10-scoped-search"
LEVELS = {"S": "国际最高荣誉", "A": "院士或学会 Fellow", "B": "领域荣誉或学术任职",
          "C": "高影响力指标线索", "U": "待核"}
LEVEL_PRIORITY = {level: rank for rank, level in enumerate(reversed(LEVELS))}


def material_level(label):
    if label in {"NOBEL_LAUREATE", "TURING_AWARD"}:
        return "S"
    if label.endswith(("_FELLOW", "_ACADEMICIAN")) or label in {"NAS_MEMBER", "NAE_MEMBER", "AMACAD_MEMBER"}:
        return "A"
    return "C" if label == "RESEARCH_METRICS" else "B"


INSUFFICIENT_IDENTITY = re.compile(
    r"无法(?:独立)?(?:确认|核实)(?:其|作者|候选人|两者)?身份|"
    r"(?:缺少|缺乏)(?:独立)?身份(?:依据|证据|佐证)|无法排除同名|"
    r"身份(?:关联|匹配|证据|依据)?(?:仍然|仍)?不足(?!以)|"
    r"(?:身份(?:关联|匹配|证据|依据)?|材料|证据)(?:仍然|仍)?不足以(?:确认|核实)|"
    r"无法(?:独立)?确认(?:其|两者)?(?:是否)?为?同一人|不能确认(?:为)?同一人|"
    r"(?:应|仍|保持|保留)待核"
)
STATED_LEVEL = re.compile(r"(?:评为|判为|归为|应为|应给|应判为)\s*([SABCU])(?=\s*级|[^A-Za-z]|$)", re.I
)
INSUFFICIENT_METRICS = re.compile(
    r"(?:不(?:足以|能)|无法)(?:支持|认定|评为|达到)\s*[Cc]\s*级?|"
    r"(?:无法|不能|不足以)(?:据此)?(?:确认|认定|核实|证明)(?:该|这些)?"
    r"(?:学术|影响力|研究)?指标(?:确实)?(?:属于|归属于|对应)(?:该|这位|论文)?(?:作者|候选人|本人)|"
    r"(?:指标|影响力证据)(?:证据)?不足(?:以(?:支持|认定)高影响力|[。；，、]|$)"
)
INSUFFICIENT_HONOR = re.compile(
    r"(?:无|未见|没有)(?:任何|可核实的?|可认定的?)?(?:个人|学术)?(?:荣誉|头衔)|"
    r"(?:无法|不能)(?:证实|确认|核实|认定)(?:其|该)?(?:荣誉|头衔)|"
    r"(?:荣誉|头衔)(?:证据|依据|材料)?不足"
)


def decode_affiliations(raw, item):
    rows = as_object(raw, {"decisions"})["decisions"]
    if not isinstance(rows, list) or len(rows) != len(item["entries"]):
        raise ValueError("SCHEMA_FIELDS")
    for index, row in enumerate(rows):
        if (not isinstance(row, dict) or set(row) != {"index", "accepted", "reason"}
                or type(row["index"]) is not int or row["index"] != index
                or type(row["accepted"]) is not bool or not isinstance(row["reason"], str)
                or not row["reason"].strip()):
            raise ValueError("SCHEMA_FIELDS")
    return rows


def decode_profile(raw, item):
    result = as_object(raw, {"level", "papers", "claims", "reason"})
    level, papers, claims = result["level"], result["papers"], result["claims"]
    if (not isinstance(level, str) or level not in LEVELS or not isinstance(papers, list)
            or any(type(i) is not int or not 0 <= i < len(item["papers"]) for i in papers)
            or len(set(papers)) != len(papers) or not isinstance(claims, list)
            or bool(claims) != (level != "U") or bool(papers) != bool(claims)
            or not isinstance(result["reason"], str)
            or not result["reason"].strip()):
        raise ValueError("SCHEMA_FIELDS")
    for claim in claims:
        if not isinstance(claim, dict) or set(claim) != {"source", "label", "quote"}:
            raise ValueError("SCHEMA_FIELDS")
        i, label, quote = claim["source"], claim["label"], claim["quote"]
        if (type(i) is not int or not 0 <= i < len(item["sources"]) or not isinstance(label, str)
                or not label.strip() or len(label) > 100 or not isinstance(quote, str) or not quote.strip()):
            raise ValueError("SCHEMA_FIELDS")
        src = item["sources"][i]
        if label != src["label"] or quote != src["quote"]:
            raise ValueError("QUOTE_NOT_EXACT_SUBSTRING")
        if level == "C" and src["label"] != "RESEARCH_METRICS":
            raise ValueError("SCHEMA_FIELDS")
    if level in {"S", "A", "B"}:
        # A model may cite supporting metrics. Never render them as formal distinctions.
        result["claims"] = [c for c in claims if c["label"] != "RESEARCH_METRICS"]
        if level in {"S", "A"} and all(c["label"] == "PAPER_AWARD" for c in result["claims"]):
            raise ValueError("SCHEMA_FIELDS")
        if not result["claims"]:
            raise ValueError("SCHEMA_FIELDS")
    if level != "U":
        # A merged author profile can contain bylines beyond the reviewed papers.
        for claim in result["claims"]:
            scope = item["sources"][claim["source"]].get("verified_paper_ids")
            if scope is not None and any(item["papers"][i].get("paper_id") not in scope for i in papers):
                return {"level": "U", "papers": [], "claims": [], "reason": "人工荣誉材料未覆盖所选论文署名，保留待核。"}
        reason = result["reason"]
        strongest = max((material_level(c["label"]) for c in result["claims"]), key=LEVEL_PRIORITY.__getitem__)
        insufficient = (INSUFFICIENT_IDENTITY.search(reason)
                        or (level == "C" and INSUFFICIENT_METRICS.search(reason))
                        or (level != "C" and INSUFFICIENT_HONOR.search(reason)))
        stated_levels = {grade.upper() for grade in STATED_LEVEL.findall(reason)}
        if insufficient:
            explanation = "判定理由表明证据不足"
        elif stated_levels - {level}:
            explanation = "判定理由所述等级与结果字段不一致"
        elif strongest != level:
            explanation = f"引用证据最高支持 {strongest} 级"
        else:
            return result
        return {"level": "U", "papers": [], "claims": [],
                "reason": f"{explanation}，暂不能确认模型给出的 {level} 级。原判定理由：{reason}"}
    return result


class Papers:
    def __init__(self, work, linked):
        self.work = work
        self.pdfs, self.evidence, self.structured = {}, {}, {}
        self.verified_authors = load_verified_authors()
        path = work / "selection.json"
        self.titles = {r["key"]: r.get("anchor", {}).get("title") for r in
                       (read_json(path)["representatives"] if path.is_file() else [])}
        for folder in (work, work / "discovery"):
            path = folder / "acquisition.json"
            for row in read_json(path) if path.is_file() else []:
                pair = (row.get("anchor_key"), row["work"]["id"].split("/")[-1])
                meta = row["fulltext"]
                if meta["status"] == "FULLTEXT" and meta.get("format") in ("XML", "HTML"):
                    self.structured[pair] = (folder / meta["path"], meta["sha256"], meta["format"])
                elif meta["status"] == "FULLTEXT":
                    self.pdfs[pair] = (folder / meta["path"], meta["sha256"])
        for r in linked:
            if is_confirmed_positive(r):
                self.evidence.setdefault((r["anchor_key"], r["work_id"]), []).append(r)

    def select(self, candidate):
        papers = {}
        for p in candidate["papers"]:
            pair = p["anchor"], p["paper_id"]
            if pair not in papers or p["source"] == "OpenAlex":
                papers[pair] = p
        return [p for pair, p in papers.items() if pair in self.evidence]

    @staticmethod
    @lru_cache(maxsize=128)
    def front(path, digest, stamp):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("AUTHOR_PDF_HASH_MISMATCH")
        with fitz.open(path) as pdf:
            pages = []
            for n in range(min(len(pdf), 2)):
                raw = pdf[n].get_text()
                head = re.split(r"\babstract\b|摘要", " ".join(raw.split()), 1, flags=re.I)[0][:1450]
                # Some proceedings put the numbered affiliations after the abstract.
                if n == 0:
                    for block in pdf[n].get_text("blocks"):
                        text = " ".join(block[4].split())
                        if (text not in head and len(text) < 850 and
                                re.search(r"University|Institute|Laboratory|大学|研究所", text)
                                and re.search(r"Correspondence|@|\dDepartment", text, re.I)):
                            head += "\n" + text
                pages.append((n + 1, head))
            return pages

    @staticmethod
    @lru_cache(maxsize=128)
    def structured_front(path, digest, kind, stamp):
        from .structured import byline
        body = path.read_bytes()
        if hashlib.sha256(body).hexdigest() != digest:
            raise ValueError("AUTHOR_TEXT_HASH_MISMATCH")
        return byline(body, kind)

    def describe(self, paper):
        pid = paper["paper_id"]
        data = {k: paper.get(k) for k in ("paper_id", "name", "raw_name", "title", "openalex_id", "orcid", "s2_author_id",
                                        "institutions", "raw_affiliation", "position", "identity_conflict")}
        if data["raw_name"] and signature(data["raw_name"]) != signature(data["name"]):
            # A merged index profile can have a different name than the actual PDF byline.
            data["index_display_name"] = data.pop("name")
            data["name"] = data["raw_name"]
            data["identity_scope"] = "核验论文原始署名。索引显示名可能串人，不能据此将该档案的荣誉、指标或 ORCID 转给论文作者。"
        verified = self.verified_authors.get((doi_value(paper.get("doi")), paper["position"]))
        if (verified and not data["identity_conflict"] and "index_display_name" not in data
                and signature(data["name"]) == signature(verified["name"])
                and all(not data[key] or data[key] == verified[key] for key in ("openalex_id", "orcid"))):
            data["verified_author_identity"] = verified
        rows = self.evidence.get((paper["anchor"], pid), [])
        if rows and "index_display_name" in data:
            data["cited_work"] = self.titles.get(paper["anchor"])
        data["citations"] = [r["evidence"]["quote"][:320] for r in rows]
        path = self.work.parent / paper["snapshot"]
        if not path.is_file():
            path = self.work / paper["snapshot"]
        text = " · ".join(filter(None, [paper.get("raw_name") or paper["name"], *paper["institutions"],
                                         paper.get("orcid"), paper.get("openalex_id"), paper.get("s2_author_id")]))
        snapshot = {"reference": path.relative_to(self.work.parent).as_posix(), "text": text,
                    "author_position": paper["position"]}
        # The same paper can require different versions for different target references.
        pair = (paper["anchor"], pid)
        if pair not in self.pdfs and pair not in self.structured:
            pair = (None, pid)  # Legacy manifests did not always include an anchor.
        if pair in self.pdfs:
            file, digest = self.pdfs[pair]
            pages = self.front(file, digest, file.stat().st_mtime_ns)
            data["front"] = [s for _, s in pages if s]
            if data["front"]:
                text = "\n".join(data["front"])
                snapshot.update(reference=file.relative_to(self.work.parent).as_posix(), text=text, sha256=digest,
                                page=1, authorship_reference=snapshot["reference"])
        elif pair in self.structured:
            file, digest, kind = self.structured[pair]
            front = self.structured_front(file, digest, kind, file.stat().st_mtime_ns)
            if front:
                data["front"] = [front]
                snapshot["byline_reference"] = file.relative_to(self.work.parent).as_posix()
                snapshot["byline_sha256"] = digest
        return data, {"url": paper["url"], "snapshot": snapshot, "quote": text, "captured_on": None}


def review(candidate, selected, refs, papers, sources, decision, today):
    honors = []
    for claim in decision["claims"]:
        src = sources[claim["source"]]
        quote, label = claim["quote"], claim["label"]
        binding = {"quote": quote, "labels": [label], "subject": src.get("name", candidate["names"][0]),
                   "binding": "MODEL_REVIEWED", "heading": src.get("heading")}
        snapshot = {"text": quote, **{k: src[k] for k in ("page", "sha256", "reference", "paper_url", "award_url", "award", "affiliation", "orcid") if src.get(k)}}
        honors.append({"label": label, "award_year": src.get("year"), "subject_binding": binding,
                       "source": {"url": src["url"], "captured_on": src.get("captured_on", today),
                                  "quote": quote, "snapshot": snapshot}})
    primary = sources[decision["claims"][0]["source"]]
    who = primary.get("name") or candidate["names"][0]
    key = next((sources[c["source"]].get("basis") for c in decision["claims"]
                if "@" in sources[c["source"]].get("basis", "")), None)
    # Only stable identifiers may merge distinct index records, never a shared surname or laboratory.
    person = "email:" + key.lower() if key and "@" in key else candidate["id"]
    evidence, citations = [], []
    for i in decision["papers"]:
        p = selected[i]
        pair = p["anchor"], p["paper_id"]
        evidence.append({"anchor": pair[0], "paper_id": pair[1], "source": refs[i],
                         "reason": decision["reason"], "official_identity": primary.get("identity_source", honors[0]["source"])})
        for r in papers.evidence.get(pair, []):
            objects = r.get("joint_objects", [])
            citations.append({"anchor": pair[0], "paper_id": pair[1], "linked_evidence_id": r["id"],
                              "decision": "CONFIRMED", "reason": decision["reason"],
                              "joint_mention": bool(objects), "joint_objects": objects,
                              "evaluation_attribution": "CITING_PAPER"})
    return {"candidate_id": candidate["id"], "cohort": "AUTO", "reviewed_on": today,
            "evidence_policy": POLICY, "level": decision["level"], "honors": honors, "citations": citations,
            "identity": {"person_id": person, "byline": who, "status": "CONFIRMED", "reason": decision["reason"],
                         "matched_on": {"model_evidence": decision["reason"]}, "evidence": evidence},
            "followups": []}
