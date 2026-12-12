"""Refresh reusable, dated society directories from public membership lists."""
import argparse
import hashlib
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString
from .fetch import FetchClient
from .llm.evaluate import write_json

DIRECTORIES = {
    "AAAI_FELLOW": "https://aaai.org/about-aaai/aaai-awards/the-aaai-fellows-program/elected-aaai-fellows/",
    "AIMBE_FELLOW": "https://aimbe.org/college-of-fellows/directory/",
}


def rows(label, raw):
    soup = BeautifulSoup(raw, "html.parser")
    if label == "AIMBE_FELLOW":
        for tr in soup.select("tr"):
            cells = [" ".join(td.stripped_strings) for td in tr.select("td")]
            if len(cells) < 3 or not re.fullmatch(r"\d{4}", cells[0]):
                continue
            name = cells[1].split(",")[0].strip()
            if name and cells[2]:
                yield {"year": int(cells[0]), "name": name, "affiliation": cells[2], "quote": " ".join(cells[:3])}
    elif label == "AAAI_FELLOW":
        year = None
        for tag in soup.select("h2, p em"):
            if tag.name == "h2":
                m = re.fullmatch(r"Elected in (\d{4})", tag.get_text(strip=True))
                year = int(m[1]) if m else None
                continue
            before = tag.previous_sibling
            if year and isinstance(before, NavigableString):
                name = str(before).strip().rstrip(",").strip()
                affiliation = " ".join(tag.stripped_strings)
                if 1 < len(name.split()) <= 8 and affiliation and not re.search(r"[;:!?]", name):
                    yield {"year": year, "name": name, "affiliation": affiliation,
                           "quote": " ".join((str(before) + " " + affiliation).split())}


def refresh(client, directory):
    directory.mkdir(exist_ok=True, parents=True)
    today = datetime.now(timezone(timedelta(hours=8))).date().isoformat()
    for label, url in DIRECTORIES.items():
        result = client.get(url)
        entries = list(rows(label, result.body))
        if result.url != url or result.status != 200 or len(entries) < 100:
            raise ValueError(f"无法核实官方名册来源或内容 {label}")
        dates = [e["year"] for e in entries]
        name = label.split("_")[0]
        path = directory / f"{name.lower()}-fellows-{today.replace('-', '')}.json"
        document = {"source_url": url, "captured_on": today, "source_sha256": hashlib.sha256(result.body).hexdigest(),
                    "coverage": f"{name} Fellow 公开名录中可解析的署名与单位，{min(dates)}–{max(dates)}",
                    "entries": entries}
        write_json(path, document)
        print(path, len(entries), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    refresh(FetchClient(args.output / "http-cache", args.output / "fetch-ledger.jsonl"), args.output)


if __name__ == "__main__":
    main()
