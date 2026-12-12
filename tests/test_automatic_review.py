import json
import tempfile
import unittest
from pathlib import Path

from agent.field_roster import load_fields
from agent.profile_review import decode_affiliations, decode_profile
from agent.prominence_candidates import generate, openalex_observations, ORDER


class HonorReviewTest(unittest.TestCase):
    def setUp(self):
        self.item = {"papers": [{}, {}], "sources": [
            {"label": "ACM_FELLOW", "quote": "Jordan Lee, Example University"},
            {"label": "RESEARCH_METRICS", "quote": "h=60"},
            {"label": "PAPER_AWARD", "quote": "Paper title"}]}
        self.result = dict(level="A", papers=[1], reason="署名及历史机构匹配",
                           claims=[dict(source=0, label="ACM_FELLOW", quote="Jordan Lee, Example University")])

    def decode(self, **changes):
        return decode_profile(json.dumps({**self.result, **changes}), self.item)

    def test_model_rejection_or_unsupported_papers_do_not_publish(self):
        self.assertEqual(self.decode(level="U", claims=[], papers=[])["level"], "U")
        for papers in ([2], [-1], [True], [], [0, 0]):
            with self.assertRaises(ValueError):
                self.decode(papers=papers)
        with self.assertRaises(ValueError):
            self.decode(level="U")

    def test_quote_and_label_must_belong_to_selected_source(self):
        for change in (dict(label="IEEE_FELLOW"), dict(quote="Taylor Lee"), dict(source=1)):
            with self.assertRaises(ValueError):
                self.decode(claims=[{**self.result["claims"][0], **change}])

    def test_mixed_metrics_are_never_published_as_honors(self):
        claims = self.result["claims"] + [dict(source=1, label="RESEARCH_METRICS", quote="h=60")]
        self.assertEqual(self.decode(claims=claims)["claims"], self.result["claims"])

    def test_paper_award_cannot_become_a_fellowship(self):
        claim = dict(source=2, label="PAPER_AWARD", quote="Paper title")
        self.assertEqual(self.decode(level="B", claims=[claim])["level"], "B")
        for level in ("S", "A"):
            with self.assertRaises(ValueError):
                self.decode(level=level, claims=[claim])

    def test_name_reversal_and_conflicting_profiles_reach_model_together(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            common = dict(name="Jordan Lee", url="https://example.edu/awards", field="Speech",
                          label="ACM_FELLOW", quote="Jordan Lee")
            entries = [dict(common, affiliation=i) for i in ("North", "South")]
            (path / "names.json").write_text(json.dumps(dict(entries=entries, captured_on="2026-12-11")))
            rules = dict(field_honors="names.json", seed="example", review_budget=1,
                         audit_slots=0, priority_order=ORDER)
            index = {}
            load_fields(path / "config.json", rules, index, [])
            work = {"id": "W2", "display_name": "Title", "authorships": [
                {"author": {"id": "A2", "display_name": "J. Lee"}, "raw_author_name": "Lee, Jordan"}]}
            person, = generate(openalex_observations("W1", work, "index"), rules, index, {}, {})
            self.assertEqual(person["automatic"]["roster_matches"], entries)

    def test_unit_review_requires_one_explicit_decision_per_record(self):
        item = {"entries": [{}, {}]}
        good = [{"index": 0, "accepted": True, "reason": "原始署名对应"},
                {"index": 1, "accepted": False, "reason": "只有上级机构署名"}]
        self.assertEqual(decode_affiliations(json.dumps({"decisions": good}), item), good)
        for invalid in (good[:1], good[::-1], [good[0], good[0]]):
            with self.assertRaises(ValueError):
                decode_affiliations(json.dumps({"decisions": invalid}), item)
