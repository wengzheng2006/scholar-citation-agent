import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from agent import auto_review, contextual_review
from agent.llm.evaluate_anchored import input_fields
from agent.parse.grobid import locate_with_tei, recover
from agent.report.w09_evidence import selected_evidence


ANCHOR = {"title": "LGESQL: Line Graph Enhanced Text-to-SQL Model", "aliases": ["LGESQL"],
          "arxiv": "", "doi": ""}
REFERENCE = "[5] Cao et al. 2021. LGESQL: Line Graph Enhanced Text-to-SQL Model."


def example(citation, action):
    marker = "[5]"
    start = citation.index(marker)
    paragraphs = [{"paragraph_number": i, "pdf_page": 3, "text": text}
                  for i, text in enumerate((citation, action), 1)]
    location = {"paragraph_number": 1, "char_start": 0, "char_end": len(citation),
                "marker_char_start": start, "marker_char_end": start + len(marker)}
    item = input_fields("Citing paper", "", ANCHOR, marker, [REFERENCE], citation, location, [])
    row = {"id": "reference-1", "citation_input": item, "in_text_marker": marker,
           "automatic": {"nature": ["BACKGROUND"]},
           "source": {"path": "pdfs/source.pdf", "sha256": "fixture", "version_read": "fixture"}}
    snap = {"paragraphs": paragraphs}
    ref = {"matched_entries": [REFERENCE]}
    return row, snap, ref


class ContextualReviewTest(unittest.TestCase):
    def test_two_reviews_verify_split_sentence_and_publish_both_positions(self):
        row, snap, ref = example("We follow Cao et al. [5],",
                                  "using a line-graph encoder for schema representation.")
        prior = auto_review.pending(row, "未通过固定句式。", source_verified=True)
        result = {"nature": "ADOPT", "passage_id": "P2:0", "component": "line-graph encoder", "reason": "沿用编码器。"}
        classifier = Mock()
        classifier.classify.return_value = result
        verdict = auto_review.review_context(row, row["citation_input"], ref, snap, classifier, prior)
        self.assertEqual(verdict["nature"], ["ADOPT"])
        self.assertEqual(classifier.classify.call_count, 2)
        self.assertNotEqual(*(call.args[0]["review_task"] for call in classifier.classify.call_args_list))
        proof = selected_evidence(row, reviewed=True, frozen_review=False, independent=verdict, parsed=snap)
        self.assertEqual(proof["location"]["paragraph_number"], 2)
        self.assertEqual(proof["citation_sentence"]["position"]["paragraph_number"], 1)

    def test_disagreement_leaves_method_pending(self):
        row, snap, ref = example("We follow Cao et al. [5],",
                                  "using a line-graph encoder for schema representation.")
        prior = auto_review.pending(row, "待核", source_verified=True)
        classifier = Mock()
        classifier.classify.side_effect = [
            {"nature": "ADOPT", "passage_id": "P2:0", "component": "line-graph encoder", "reason": "采用。"},
            {"nature": "NONE", "passage_id": None, "component": "", "reason": "用途不足。"},
        ]
        self.assertEqual(auto_review.review_context(row, row["citation_input"], ref, snap, classifier, prior)["status"], "PENDING")

    def test_reject_resource_negation_wrong_source_and_unresolved_link(self):
        cases = (
            ("We refer to LGESQL [5].", "We use LGESQL from its released checkpoint.", "LGESQL", "CONTEXT_ACTION_UNQUALIFIED"),
            ("We refer to LGESQL [5].", "We did not use the LGESQL encoder.", "LGESQL encoder", "CONTEXT_ACTION_UNQUALIFIED"),
            ("We refer to LGESQL [5].", "We employ the ModelX encoder.", "ModelX encoder", "CONTEXT_LINK_UNVERIFIED"),
        )
        for citation, action, component, reason in cases:
            with self.subTest(reason=reason, action=action):
                row, snap, ref = example(citation, action)
                item = row["citation_input"]
                data = contextual_review.payload_for(item, ref, snap["paragraphs"], *auto_review.citation_sentence(item))
                with self.assertRaisesRegex(ValueError, reason):
                    contextual_review.validate_verdict({"nature": "ADOPT", "passage_id": "P2:0", "component": component,
                                                        "reason": "假设模型接受候选。"}, data)
        row, snap, ref = example("We compare the reproduced E2 TTS model from [5].", "We use the E2 TTS encoder.")
        item = row["citation_input"]
        self.assertIsNone(contextual_review.payload_for(item, ref, snap["paragraphs"], *auto_review.citation_sentence(item)))


class GrobidFallbackTest(unittest.TestCase):
    XML = b'''<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body><p>We adopt LGESQL
    <ref type="bibr" target="#b4">[5]</ref> as our base model.</p></body><back><listBibl>
    <biblStruct xml:id="b4"><note type="raw_reference">Cao et al. 2021. LGESQL: Line Graph Enhanced Text-to-SQL Model.</note>
    </biblStruct></listBibl></back></text></TEI>'''

    def test_recovers_reference_with_quote_and_offsets_from_native_pdf(self):
        text = "We adopt LGESQL [5] as our base model."
        native = {"paragraphs": [{"text": text, "pdf_page": 7, "paragraph_number": 1}]}
        fixed = locate_with_tei(self.XML, {**ANCHOR, "arxiv": [], "dois": []}, native)
        self.assertEqual(fixed["bibliography"]["tei_target_mentions"], 1)
        hit, = fixed["hits"]
        loc = hit["location"]
        self.assertEqual(text[loc["marker_char_start"]:loc["marker_char_end"]], "[5]")
        self.assertEqual(fixed["paragraphs"][0]["pdf_page"], 7)

    def test_different_archive_pdf_does_not_supply_reference_mapping(self):
        client = Mock()
        client.get.return_value = Mock(status=200, body=b"different archive PDF")
        frozen = {"sha256": hashlib.sha256(b"locally reviewed PDF").hexdigest()}
        with tempfile.TemporaryDirectory() as directory:
            result = recover(client, "fixture-key", "W1", frozen, Path(directory), ANCHOR, {})
        self.assertEqual(result["status"], "PDF_VERSION_MISMATCH")
        client.get.assert_called_once()
