"""Build a local supplement from saved award archives and optional OpenAlex author snapshots."""
import argparse
import csv
import hashlib
import io
import json
import re
from datetime import date
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from bs4 import BeautifulSoup

from .field_roster import ASSET_DIR, signature

DOMAIN = re.compile(r"natural language|computational linguistics|speech|spoken language|machine translation|"
                    r"information retrieval|language (processing|model)|question answering|knowledge (graph|base)|"
                    r"artificial intelligence|machine learning|deep learning|neural networks?|data mining|"
                    r"database|multimodal|audio (processing|signal)|computer and information sciences|"
                    r"information, computing, and communication|computer science", re.I)
DIRECTORIES = {"ieee-fellows": "IEEE_FELLOW", "acm-fellow": "ACM_FELLOW",
               "acm-distinguished-member": "ACM_DISTINGUISHED_MEMBER",
               "nas-members": "NAS_MEMBER", "aaas-fellows": "AAAS_FELLOW", "amacad-members": "AMACAD_MEMBER"}


def catalog(archive):
    for venue in ("acl", "emnlp", "naacl", "aaai"):
        data = archive.read(f"awesome-ai-best-papers-master/data/papers/{venue}.csv")
        yield from csv.DictReader(io.StringIO(data.decode("utf-8-sig")))


def award(venue, year, title, prize, url, name, **metadata):
    return dict(name=name, label="PAPER_AWARD", year=int(year), field=venue,
                heading=f"{venue} {year} · {prize}", quote=title, url=url,
                award=prize, **metadata)


def anthology(path, catalog_by_url):
    collection = ElementTree.parse(path).getroot()
    year, venue = collection.attrib["id"].split(".")
    for volume in collection.findall("volume"):
        for paper in volume.findall("paper"):
            key = f'{year}.{venue}-{volume.attrib["id"]}.{paper.attrib["id"]}'
            url = f"https://aclanthology.org/{key}/"
            item = catalog_by_url.get(url)
            tag = paper.find("award")
            if tag is None and not item:
                continue
            title = "".join(paper.find("title").itertext()).strip()
            if item and signature(item["title"]) != signature(title):
                item = None
            if tag is None and not item:
                continue
            prize = tag.attrib["name"] if tag is not None else item["award"]
            if re.search(r"highlight|nomina|finalist", prize, re.I):
                continue
            for author in paper.findall("author"):
                name = " ".join(filter(None, (author.findtext("first"), author.findtext("last"))))
                if name:
                    yield award(venue.upper(), year, title, prize, url if tag is not None else item["source_url"],
                                name, paper_url=url, acl_id=author.get("id"), orcid=author.get("orcid"),
                                affiliation=author.findtext("affiliation"), award_url=item["source_url"] if item else None)


def aaai(path, catalog_rows):
    titles = {signature(x["title"]): x for x in catalog_rows if x["venue"] == "AAAI"}
    for p in BeautifulSoup(path.read_bytes(), "html.parser").select("p"):
        bold = p.find("strong")
        if not bold:
            continue
        title = bold.get_text(" ", strip=True)
        item = titles.get(signature(title))
        if not item or not item["source_url"].startswith("https://aaai.org/"):
            continue
        bold.decompose()
        for name in re.split(r",|\band\b", p.get_text(" ", strip=True)):
            name = name.strip()
            if 2 <= len(name.split()) <= 7 and not re.search(r"[\d()@]", name):
                yield award("AAAI", item["year"], title, item["award"], item["source_url"],
                            name, paper_url=item["paper_url"])


def honors(archive, domain_names):
    revision = archive.comment.decode()
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("请使用 GitHub 源码 ZIP 快照")
    for key, label in DIRECTORIES.items():
        url = f"https://github.com/xiaohk/academic-awards/blob/{revision}/data/{key}.json"
        for r in json.loads(archive.read(f"academic-awards-main/data/{key}.json")):
            name = re.sub(r"^(?:(?:Dr|Prof|Professor|Mr|Mrs|Ms|Sir)\.?\s+)+", "", r["name"], flags=re.I).strip()
            field = (r.get("citation") or r.get("specialty") or r.get("primary") or "").strip()
            if key.startswith("acm-"):
                if not signature(name) or signature(name) not in domain_names:
                    continue
                field = "领域名册同名线索，未绑定身份"
            elif not DOMAIN.search(field):
                continue
            yield dict(name=name, label=label, field=field, url=url, year=int(r["year"]),
                       quote=(r.get("citation") or r["name"]).strip(), heading=f"{label} · {r['year']} · academic-awards",
                       affiliation=r.get("affiliation"), secondary_directory=True)


def profiles(directory, known):
    for path in sorted(directory.glob("authors-*.json")):
        for record in json.loads(path.read_bytes())["results"]:
            aid = record["id"].split("/")[-1]
            if aid in known or not re.fullmatch(r"A[1-9]\d+", aid) or aid == "A9999999999":
                continue
            name = record["display_name"]
            h = (record.get("summary_stats") or {}).get("h_index")
            cited = record.get("cited_by_count")
            if not name or h is None or cited is None:
                continue
            known.add(aid)
            yield dict(id=aid, name=name, aliases=record.get("display_name_alternatives") or [],
                       field="领域论文作者指标", label="RESEARCH_METRICS", url="https://openalex.org/" + aid,
                       orcid=(record.get("orcid") or "").split("/")[-1],
                       institutions=[i["display_name"] for i in record.get("last_known_institutions") or []],
                       h_index=h, citations=cited, quote=f"{name} · h_index={h} · cited_by_count={cited}")


def build(folder, roster, captured, index=None):
    paths = [folder / "academic-awards.zip", folder / "best.zip", folder / "aaai.html",
             *sorted(folder.glob("*.xml"))]
    if len(paths) == 3:
        raise ValueError("缺少 ACL Anthology XML")
    with ZipFile(paths[0]) as historical, ZipFile(paths[1]) as best:
        items = list(catalog(best))
        by_url = {r["paper_url"]: r for r in items}
        rows = [r for p in paths[3:] for r in anthology(p, by_url)]
        rows.extend(aaai(paths[2], items))
        existing = json.loads((roster / "field-honors.json").read_bytes())["entries"]
        leads = json.loads((roster / "field-leads.json").read_bytes())["entries"]
        names = {signature(r["name"]) for r in rows + existing + leads}
        seen = {(signature(r["name"]), r["label"]) for r in existing}
        rows.extend(r for r in honors(historical, names) if (signature(r["name"]), r["label"]) not in seen)
        versions = {"xiaohk/academic-awards": historical.comment.decode(),
                    "shunk031/awesome-ai-best-papers": best.comment.decode()}
    if index:
        paths.extend(sorted(index.glob("authors-*.json")))
        rows.extend(profiles(index, {r["id"] for r in leads}))
    for row in rows:
        row["captured_on"] = captured
    return {"captured_on": captured, "revisions": versions,
            "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            "entries": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--roster", type=Path, default=Path("data/prominence"))
    parser.add_argument("--captured", type=date.fromisoformat, required=True)
    parser.add_argument("--author-index", type=Path)
    args = parser.parse_args()
    target = args.folder / "field-supplement.json"
    if target.resolve().is_relative_to(ASSET_DIR.resolve()) or target.resolve().parent == args.roster.resolve():
        parser.error("请选择项目名册目录以外的快照目录。")
    doc = build(args.folder, args.roster, args.captured.isoformat(), args.author_index)
    target.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")), encoding="utf8")
    print(target, len(doc["entries"]))
