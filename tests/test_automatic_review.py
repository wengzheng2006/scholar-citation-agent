import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from agent import auto_prominence, auto_review
from agent.batch_w07 import write_jsonl
from agent.call_budget import BudgetExceeded
from agent.llm.context import CitationClassifier
from agent.llm.evaluate import read_jsonl, write_json
from agent.llm.evaluate_anchored import input_fields
from run import review


class AutomaticReviewTest(unittest.TestCase):
    def test_model_audit_keeps_content_and_the_exact_decoder_error(self):
        text = "We adopt a different method, following F5-TTS [8]."
        start = text.index("[8]")
        item = input_fields("Paper", "", {"title": "F5-TTS"}, "[8]", [], text,
                            {"paragraph_number": 1, "char_start": 0, "char_end": len(text),
                             "marker_char_start": start, "marker_char_end": start + 3}, [])
        raw = json.dumps({"attribution": "ATTRIBUTED", "nature": ["ADOPT"], "quote": text, "cue": "adopt",
                          "joint_objects": [], "reason": "Unsupported adoption."})
        response = Mock(status_code=200)
        response.json.return_value = {"id": "response-1", "model": "test",
                                      "choices": [{"finish_reason": "stop", "message": {"content": raw}}]}
        with tempfile.TemporaryDirectory() as tmp, patch("agent.llm.context.get_api_key", return_value="test"):
            work = Path(tmp)
            client = CitationClassifier(work / "api-ledger.jsonl", post=Mock(return_value=response),
                                        decoder=auto_review.decode, terminal_errors=("METHOD_ACTION_NOT_BOUND",))
            client.raw_responses = work / "auto-review-raw.jsonl"
            with self.assertRaisesRegex(RuntimeError, "^METHOD_ACTION_NOT_BOUND$"):
                client.classify(item, run_id="case:independent")
            event, = read_jsonl(client.ledger)
            saved, = read_jsonl(client.raw_responses)
            self.assertEqual(event["http_status"], 200)
            self.assertEqual(event["outcome"], "METHOD_ACTION_NOT_BOUND")
            self.assertEqual(event["validation_error"], "METHOD_ACTION_NOT_BOUND")
            self.assertEqual(saved["validation_error"], event["validation_error"])
            self.assertEqual(saved["content"], raw)
            self.assertEqual(saved["response_id"], event["response_id"])

    def test_negated_adoption_rejects_shortened_and_complete_evidence(self):
        passage = ("Due to our exclusive reliance on execution-based evaluation, we did not employ baselines "
                   "such as RatSQL (Wang et al., 2019) and LGESQL (Cao et al., 2021), which generate only "
                   "SQL skeletons without generating values.")
        marker = "(Cao et al., 2021)"
        start = passage.index(marker)
        hit = {"paragraph_number": 1, "char_start": 0, "char_end": len(passage),
               "marker_char_start": start, "marker_char_end": start + len(marker)}
        item = input_fields("ChatGPT zero-shot Text-to-SQL", "", {"title": "LGESQL", "aliases": ["LGESQL"]},
                            marker, [], passage, hit, [])
        verdict = {"attribution": "ATTRIBUTED", "nature": ["ADOPT"], "quote": passage, "cue": "employ baselines",
                   "joint_objects": [], "reason": "模型错误地判定采用。"}
        with self.assertRaisesRegex(ValueError, "POSITIVE_SCOPE_INCOMPLETE"):
            auto_review.decode(json.dumps({**verdict, "quote": passage[passage.index("employ"):]}), item)
        with self.assertRaisesRegex(ValueError, "POSITIVE_SCOPE_QUALIFIED"):
            auto_review.decode(json.dumps(verdict), item)

    def test_affirmative_method_use_requires_the_citing_actor_and_target_object(self):
        for passage, code in (
            ("We adopt LGESQL (Cao et al., 2021) to parse the queries.", None),
            ("We adopt another method that cites LGESQL (Cao et al., 2021).", "METHOD_ACTION_NOT_BOUND"),
            ("They adopt LGESQL (Cao et al., 2021) to parse the queries.", "METHOD_ACTION_NOT_BOUND"),
            ("We adopt LGESQL (Cao et al., 2021) as the baseline.", "METHOD_ACTION_NOT_BOUND"),
        ):
            with self.subTest(passage=passage):
                marker = "(Cao et al., 2021)"
                start = passage.index(marker)
                hit = {"paragraph_number": 1, "char_start": 0, "char_end": len(passage),
                       "marker_char_start": start, "marker_char_end": start + len(marker)}
                item = input_fields("Citing paper", "", {"title": "LGESQL"}, marker, [], passage, hit, [])
                verdict = {"attribution": "ATTRIBUTED", "nature": ["ADOPT"], "quote": passage, "cue": "adopt",
                           "joint_objects": [], "reason": "方法用法。"}
                if code:
                    with self.assertRaisesRegex(ValueError, code):
                        auto_review.decode(json.dumps(verdict), item)
                else:
                    self.assertEqual(auto_review.decode(json.dumps(verdict), item), verdict)

    def test_lgesql_background_lead_becomes_paper_level_joint_praise(self):
        passage = ("On the classic Spider dataset (Yu et al., 2018), many classic works such as "
                   "RatSQL (Wang et al., 2019) and LGESQL (Cao et al., 2021) have achieved excellent results.")
        marker = "(Cao et al., 2021)"
        reference = ("Ruisheng Cao, Lu Chen, Zhi Chen, Yanbin Zhao, Su Zhu, and Kai Yu. 2021. LGESQL: "
                     "Line Graph Enhanced Text-to-SQL Model with Mixed Local and Non-Local Relations. arXiv:2106.01093.")
        title = "LGESQL: Line Graph Enhanced Text-to-SQL Model with Mixed Local and Non-Local Relations"
        hit = {"paragraph_number": 1, "char_start": 0, "char_end": len(passage),
               "marker_char_start": passage.index(marker), "marker_char_end": passage.index(marker) + len(marker)}
        item = input_fields("ChatGPT zero-shot Text-to-SQL", "", {"title": title, "aliases": ["LGESQL"],
                            "arxiv": "2106.01093"}, marker, [reference], passage, hit, [])
        verdict = {"attribution": "ATTRIBUTED", "nature": ["PRAISE"], "quote": passage,
                   "cue": "have achieved excellent results", "joint_objects": ["RatSQL", "LGESQL"],
                   "reason": "原句评价两项工作在 Spider 上取得优秀结果。"}
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "parsed").mkdir()
            pdf = work / "original.pdf"
            pdf.write_bytes(b"frozen PDF fixture; the normalized extraction is stored separately")
            source = {"status": "FULLTEXT", "path": pdf.name, "sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
                      "version_read": "frozen"}
            row = {"id": "W4361019453-02", "work_id": "W4361019453", "anchor_key": "W3175488485",
                   "in_text_marker": marker, "ref_entries": [reference], "location": hit, "quote": passage,
                   "source": source, "citation_input": item, "automatic": {"attribution": "ATTRIBUTED",
                   "nature": ["BACKGROUND"], "reason": "初判为背景。", "trace": []}}
            write_jsonl(work / "raw-decisions.jsonl", [row])
            write_json(work / "selection.json", {"sample_size": 1})
            write_json(work / "acquisition.json", [{"anchor_key": row["anchor_key"], "age_bin": "0-2",
                       "work": {"id": row["work_id"], "display_name": item["citing_title"],
                                "publication_date": "2023-03-23"}, "fulltext": source}])
            write_json(work / "parsed/W4361019453.json", {"paragraphs": [
                        {"paragraph_number": 1, "pdf_page": 5, "text": passage},
                        {"paragraph_number": 2, "pdf_page": 5, "text": "Other context."}],
                        "targets": [{"text": reference}]})
            self.assertTrue(auto_review.is_lead(row))

            classifier = Mock()
            classifier.classify.side_effect = lambda payload, **kw: auto_review.decode(json.dumps(verdict), payload)
            with patch.object(auto_review, "CitationClassifier", return_value=classifier):
                review(work, work, work, live=True, configured=True)
                evidence, = read_jsonl(work / "evidence-table.jsonl")
                audit, = read_jsonl(work / "auto-review.jsonl")
                self.assertIn("expanded_context", classifier.classify.call_args.args[0])
                self.assertNotIn("automatic", classifier.classify.call_args_list[0].args[0])
                self.assertEqual((evidence["review_status"], evidence["nature"]), ("AUTO_VERIFIED", ["PRAISE"]))
                self.assertTrue(evidence["positive_for_report"])
                self.assertEqual(evidence["evaluation_attribution"], "CITING_PAPER")
                self.assertEqual(evidence["joint_objects"], ["RatSQL", "LGESQL"])
                self.assertEqual(evidence["evaluation_binding"]["predicate"], "have achieved excellent results")
                self.assertEqual(audit["matched_references"], [reference])
                self.assertFalse((work / "manual-decisions.json").exists())

                classifier.classify.side_effect = [verdict, BudgetExceeded("stop")]
                review(work, work, work, live=True, configured=True)
                evidence, = read_jsonl(work / "evidence-table.jsonl")
                self.assertEqual((evidence["review_status"], evidence["nature"]), ("PENDING", []))
                self.assertFalse(evidence["positive_for_report"])
                self.assertEqual(evidence["evidence"]["quote"], passage)

                misattributed = ("We compare LGESQL (Cao et al., 2021) against ModelX, "
                                 "which delivers excellent results.")
                start = misattributed.index(marker)
                other_hit = {**hit, "char_end": len(misattributed), "marker_char_start": start,
                             "marker_char_end": start + len(marker)}
                other_item = input_fields(item["citing_title"], "", item["anchor"], marker, [reference],
                                          misattributed, other_hit, [])
                wrong = {**verdict, "quote": misattributed, "cue": "excellent results", "joint_objects": []}
                write_jsonl(work / "raw-decisions.jsonl", [{**row, "location": other_hit, "quote": misattributed,
                                                           "citation_input": other_item}])
                write_json(work / "parsed/W4361019453.json", {"paragraphs": [
                    {"paragraph_number": 1, "pdf_page": 5, "text": misattributed}],
                    "targets": [{"text": reference}]})
                classifier.classify.reset_mock(side_effect=True)
                classifier.classify.return_value = wrong
                review(work, work, work, live=True, configured=True)
                evidence, = read_jsonl(work / "evidence-table.jsonl")
                classifier.classify.assert_called_once()
                self.assertEqual((evidence["review_status"], evidence["nature"]), ("PENDING", []))
                self.assertFalse(evidence["positive_for_report"])
                self.assertEqual(evidence["evidence"]["quote"], misattributed)

        with self.assertRaisesRegex(ValueError, "EVIDENCE_OUTSIDE_TARGET"):
            auto_review.decode(json.dumps({**verdict, "quote": "have achieved excellent results."}), item)

    def test_praise_cue_must_belong_to_the_cited_subject(self):
        for passage, objects, cue, error in (
            ("LGESQL (Cao et al., 2021) achieved excellent results.", [], "excellent results", None),
            ("ModelX and LGESQL (Cao et al., 2021) yielded excellent results.",
             [], "excellent results", "INVALID_ATTRIBUTION"),
            ("We compare LGESQL (Cao et al., 2021) against ModelX, which delivers excellent results.",
             ["LGESQL", "ModelX"], "excellent results", "PRAISE_OBJECT_NOT_BOUND"),
            ("LGESQL (Cao et al., 2021) outperforms ModelX, which yields excellent results.",
             [], "excellent results", "PRAISE_OBJECT_NOT_BOUND"),
        ):
            with self.subTest(passage=passage, objects=objects):
                marker = "(Cao et al., 2021)"
                start = passage.index(marker)
                hit = {"paragraph_number": 1, "char_start": 0, "char_end": len(passage),
                       "marker_char_start": start, "marker_char_end": start + len(marker)}
                item = input_fields("Citing paper", "", {"title": "LGESQL"}, marker, [], passage, hit, [])
                result = {"attribution": "ATTRIBUTED", "nature": ["PRAISE"], "quote": passage, "cue": cue,
                          "joint_objects": objects, "reason": "尝试核对评价对象。"}
                if error:
                    with self.assertRaisesRegex(ValueError, error):
                        auto_review.decode(json.dumps(result), item)
                else:
                    self.assertEqual(auto_review.decode(json.dumps(result), item), result)

    def test_official_honor_needs_identity_overlap_and_verbatim_support(self):
        page = (b"<title>Jordan Lee</title><h1>Jordan Lee</h1><address>Example University</address>"
                b"<p>Jordan Lee is a Fellow of the ACM. Taylor Baker is a Fellow of the IEEE.</p>")
        self.assertIsNone(auto_prominence.official_material(page, ["Jordan Lee"], ["Different University"],
                                                            [], "", profile=True))
        official, matches, assertions = auto_prominence.official_material(page, ["Jordan Lee"], ["Example University"],
                                                                           [], "", profile=True)
        self.assertEqual(matches["affiliation"], "Example University")
        item = {"official": official, "honor_assertions": assertions, "allowed_honors": ["ACM_FELLOW", "IEEE_FELLOW"]}
        verified = {"same_person": True, "honors": [{"label": "ACM_FELLOW", "quote": "Jordan Lee is a Fellow of the ACM.",
                    "award_year": None}], "identity_quote": "Jordan Lee", "reason": "机构和姓名相符。"}
        self.assertEqual(auto_prominence.decode(json.dumps(verified), item), verified)
        unsupported = {**verified, "honors": [{**verified["honors"][0], "label": "IEEE_FELLOW"}]}
        with self.assertRaisesRegex(ValueError, "HONOR_SUBJECT_NOT_BOUND"):
            auto_prominence.decode(json.dumps(unsupported), item)
        another_author = {**verified, "honors": [{"label": "IEEE_FELLOW",
                          "quote": "Taylor Baker is a Fellow of the IEEE.", "award_year": None}]}
        self.assertIn(another_author["honors"][0]["quote"], " ".join(official))
        with self.assertRaisesRegex(ValueError, "HONOR_SUBJECT_NOT_BOUND"):
            auto_prominence.decode(json.dumps(another_author), item)

    def test_profile_surname_needs_an_unambiguous_biography(self):
        header = b"<article><h1>Philip S. Yu</h1><address>Example University</address><section><h2>About</h2>"
        honor = b"<p>Dr. Yu is a Fellow of the ACM and the IEEE.</p></section></article>"
        for intro, expected in (
            (b"<p>Philip S. Yu works on data mining at Example University.</p>", ["ACM_FELLOW", "IEEE_FELLOW"]),
            (b"<p>Philip S. Yu works with Taylor Yu at Example University.</p>", []),
        ):
            with self.subTest(intro=intro):
                _, _, claims = auto_prominence.official_material(header + intro + honor, ["Philip S. Yu"],
                                                                  ["Example University"], [], "", profile=True)
                self.assertEqual([label for claim in claims for label in claim["labels"]], expected)
