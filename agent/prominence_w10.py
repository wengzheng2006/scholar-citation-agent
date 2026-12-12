"""Replay the historical Kai Yu candidate pool and source-backed reviews."""

import argparse
from pathlib import Path

from .prominence import build as build_prominence
from .prominence_candidates import legacy_observations


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RULES = ROOT / "prominence.example.json"
SURVEY_RULES = ROOT / "data/prominence/survey-rules.json"
W10_REVIEWS = ROOT / "data/prominence/w10-review.jsonl"


def build(runs, output=None, rules=DEFAULT_RULES, *, work=None):
    output = output if output is not None else runs / "W-10/prominence-replay"
    return build_prominence(output, legacy_observations(runs), work or runs / "W-09", rules,
                            previous_reviews=W10_REVIEWS, existence=runs / "W-10/existence-evidence.jsonl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_RULES)
    args = parser.parse_args()
    stats = build(args.runs, args.output, args.config)
    print(f"{stats['review_records']} reviews applied to {stats['candidate_count']} candidates")
