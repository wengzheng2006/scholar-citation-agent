import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent.report.synthesis import (check_sentence, evidence_card, publishable, synthesize,
                                    validate_draft, validate_lead, visible_articles)


class ReportWritingTest(unittest.TestCase):
    def setUp(self):
        self.row = {"id": "D-W1-W2-01", "anchor_key": "W1", "cited_work": "Example Method",
                    "citing_work": "Study", "nature": ["RESOURCE_REUSE", "BASELINE"],
                    "verification_status": "FULLTEXT", "attribution": "ATTRIBUTED", "supports_positive": True,
                    "details": {"review_status": "MODEL_CLASSIFIED",
                                "uses": [{"label": "RESOURCE_REUSE", "quote": "we reuse its test questions"}]},
                    "quote": "Earlier work [9].", "display_location": "p.4", "in_text_marker": "[9]",
                    "reference": ["[9] Example Method."]}
        self.cards = {"E01": evidence_card(self.row)}
        self.claim = {"ref": "E01", "kind": "RESOURCE_REUSE", "support": "reuse its test questions",
                      "text": "后续研究复用了测试题。"}

    def test_grounding_and_scope(self):
        self.assertEqual(check_sentence(self.claim, self.cards), self.claim)
        for change in [{"ref": "E02"}, {"kind": "ADOPT"}, {"support": "we used new tests"},
                       {"text": "复用试题，准确率提升了15%。"}, {"text": "该工作复用测试题并采用原方法。"},
                       {"text": "{署名}复用测试题。"}, {"text": "IEEE Fellow 肯定了这份数据。"},
                       {"text": "复用其他方法的数据集 OtherMethod。"}]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_sentence({**self.claim, **change}, self.cards)

    def test_lead_must_match_evidence_types_and_cannot_invent_statistics(self):
        item = {"E01": {"kind": "RESOURCE_REUSE"}, "E02": {"kind": "ADOPT"}}
        lead = {"text": "后续工作复用了测试题，也沿用了评测设置。", "refs": ["E01", "E02"]}
        self.assertEqual(validate_lead(json.dumps(lead), item), lead)
        for change in ({"refs": ["E01", "E03"]}, {"refs": ["E01"]},
                       {"text": "后续工作复用了测试题，并扩展了评测设置。"},
                       {"text": "后续工作复用了测试题，沿用评测设置并提升了50%。"}):
            with self.assertRaises(ValueError):
                validate_lead(json.dumps({**lead, **change}), item)

    def test_honors_and_joint_praise_belong_to_specific_record(self):
        item = {"limit": 2, "evidence": {"E02": {**self.cards["E01"], "honored": True,
                "supports": {"PRAISE": ["Alpha and Beta perform well"]}, "joint": ["Alpha", "Beta"],
                "byline": "某位已核作者署名的论文"}}}
        claim = {"ref": "E02", "support": "Alpha and Beta perform well", "kind": "PRAISE",
                 "text": "{署名}肯定了 Alpha 和 Beta 的表现。"}
        result = validate_draft(json.dumps({"sentences": [claim]}), item)
        self.assertTrue(result[0]["text"].startswith("某位已核作者署名的论文"))
        for text in ("{署名}肯定了 Alpha 的表现。", "有论文肯定了 Alpha 和 Beta 的表现。"):
            with self.assertRaises(ValueError):
                validate_draft(json.dumps({"sentences": [{**claim, "text": text}]}), item)
        with self.assertRaises(ValueError):
            validate_draft(json.dumps({"sentences": [claim, claim]}), item)

    def test_reject_bad_sentence_without_losing_verified_one_or_hiding_an_entire_work(self):
        item = {"limit": 2, "evidence": dict(self.cards)}
        draft = json.dumps({"sentences": [self.claim, {**self.claim, "ref": "E02", "support": "invented"}]})
        rejected = []
        self.assertEqual(validate_draft(draft, item, rejected=rejected), [self.claim])
        self.assertEqual(len(rejected), 1)
        item["evidence"]["E02"] = {**self.cards["E01"], "work": "W2"}
        with self.assertRaisesRegex(ValueError, "遗漏代表作"):
            validate_draft(draft, item, rejected=[])

    def test_unchecked_papers_and_passages_removed_before_writing(self):
        bad = [{**self.row, "id": "unknown", **patch} for patch in (
            {"verification_status": "NO_FULLTEXT"}, {"attribution": "AMBIGUOUS"},
            {"details": {"review_status": "PENDING"}}, {"nature": []}, {"reference": []})]
        self.assertTrue(all(not publishable(r) for r in bad))
        works = [{"sampled": 3, "articles": [
            {"status": "NO_FULLTEXT", "all_records": bad[:1], "positives": []},
            {"status": "PURPOSE_UNKNOWN", "all_records": [self.row, bad[1]], "positives": []},
            {"status": "POSITIVE", "all_records": [self.row, *bad], "positives": [self.row]}]}]
        self.assertEqual(visible_articles(works), {self.row["id"]})
        self.assertEqual(works[0]["sampled"], 3)
        article, = works[0]["articles"]
        self.assertEqual(article["all_records"], [self.row])

    def test_only_confirmed_positive_papers_and_passages_are_published(self):
        non_positive = {**self.row, "id": "background", "supports_positive": False,
                        "nature": ["BACKGROUND"], "details": {"review_status": "MODEL_CLASSIFIED"}}
        rejected_positive = {**self.row, "id": "rejected", "supports_positive": False}
        wrong_label = {**non_positive, "supports_positive": True}
        for row in (non_positive, rejected_positive, wrong_label):
            self.assertFalse(publishable(row))
            self.assertIsNone(evidence_card(row))
        work = {"statuses": {"CHECKED_NON_POSITIVE": 2}, "articles": [
            {"status": "CHECKED_NON_POSITIVE", "all_records": [non_positive], "positives": []},
            {"status": "CHECKED_NON_POSITIVE", "all_records": [rejected_positive], "positives": []},
            {"status": "POSITIVE", "all_records": [self.row, non_positive], "positives": [self.row]},
        ]}
        self.assertEqual(visible_articles([work]), {self.row["id"]})
        article, = work["articles"]
        self.assertEqual(article["all_records"], [self.row])
        self.assertEqual(work["statuses"], {"CHECKED_NON_POSITIVE": 2})

    def test_synthesis_has_no_background_fallback(self):
        non_positive = {**self.row, "supports_positive": False, "nature": ["BACKGROUND"]}
        with tempfile.TemporaryDirectory() as output, patch("agent.report.synthesis.CitationClassifier") as model:
            result = synthesize(Path(output), [{"key": "W1"}], [non_positive], budget=None)
            model.return_value.classify.assert_not_called()
        self.assertEqual(result["analyses"], {"W1": []})
        self.assertEqual(result["overview"], [])
