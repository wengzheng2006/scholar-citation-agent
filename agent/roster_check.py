"""离线检查学者名册和团队、机构配置，不修改资产，不调用模型。"""
import argparse
import sys
from pathlib import Path

from .field_roster import FIELD_FILES, IDENTITIES, load_verified_authors, roster_digest
from .prominence import recognized_affiliations
from .prominence_candidates import load_rules
from .prominence_w10 import SURVEY_RULES


def main():
    for stream in (sys.stdout, sys.stderr):
        if not stream.isatty() and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rules", type=Path, default=SURVEY_RULES)
    args = parser.parse_args()
    try:
        config, _, snapshots, _ = load_rules(args.rules)
        units = config.get("affiliation_roster", [])
        recognized_affiliations([], units)
        identities = load_verified_authors()
        digest = roster_digest(args.rules)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.error(str(exc))
    counts = {s["label"]: s["entry_count"] for s in snapshots if "entry_count" in s}
    for key in FIELD_FILES:
        if key in config:
            print(f"{config[key]}  {counts.get(key, 0)} 条")
    print(f"{IDENTITIES.name}  {len(identities)} 条")
    print(f"在线荣誉补查上限 {config.get('online_honor_lookup_limit', 0)} 人")
    print(f"团队及机构 {len(units)} 条，名册与配置 SHA-256 {digest}")


if __name__ == "__main__":
    main()
