import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from agent.batch_w07 import write_jsonl
from agent.llm.anchored import window
from agent.llm.evaluate import read_json, read_jsonl, write_json
from agent.llm.evaluate_anchored import input_fields
from agent.llm.survey_citation import CLASSIFIED, POLICY, SurveyCitationClassifier, decode
from agent.report.survey_evidence import citing_evidence
from agent.report.w09_evidence import review_and_publish


REFERENCE = "[19] Authors. The Example Method."


def citation(text):
    start = text.index("[19]")
    loc = {"paragraph_number": 1, "char_start": 0, "char_end": len(text),
           "marker_char_start": start, "marker_char_end": start + 4}
    return input_fields("Follow-up", "", {"title": "The Example Method", "aliases": []},
                        "[19]", [REFERENCE], text, loc, [])


def response(item, *labels, action="NONE"):
    return {"attribution": "ATTRIBUTED", "reference": REFERENCE,
            "uses": [{"label": label, "window_id": "T", "quote": item["quote"]} for label in labels],
            "joint_objects": [], "reason": "依据所给原文。", "next_action": action}


class ModelCitationTest(unittest.TestCase):
    def test_cocitation_requires_the_target_even_for_an_exact_entry(self):
        item = citation("We follow the example method [19].")
        item["anchor"].update(title="An Example Method for Research Environments",
                              doi="10.1234/example", arxiv="2106.01093; 2106.01094")
        target = "[19] Lee. arXiv:2106.01094."
        other = "[51] Wang. Another method. 2020."
        item["ref_entries"] = [target, other]
        result = response(item, "ADOPT")
        for invalid in (other, "[51] Wang.", "2020"):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "REFERENCE_NOT_IN_SOURCE"):
                decode(json.dumps({**result, "reference": invalid}), item)
        for ref in (target, "[19] Lee. doi:10.1234/example."):
            item["ref_entries"] = [ref, other]
            self.assertEqual(decode(json.dumps({**result, "reference": ref}), item)["reference"], ref)

    def test_merged_reference_accepts_only_a_verbatim_target_entry(self):
        item = citation("The Example Method [19] appears in the bibliography.")
        target = "Lee (2024). The Example Method for Research Environments."
        other = "Park (2025). A Different Method for Peer Review."
        item["anchor"]["title"] = "The Example Method for Research Environments"
        item["ref_entries"] = [f"{other} {target}"]
        result = response(item, "BACKGROUND")
        result["reference"] = target
        self.assertEqual(decode(json.dumps(result), item)["reference"], target)
        for invalid in (other, target.replace("Lee", "Li")):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "REFERENCE_NOT_IN_SOURCE"):
                decode(json.dumps({**result, "reference": invalid}), item)

    def test_model_labels_include_resource_reuse_in_positive_counts(self):
        texts = [
            ("The Example Method [19] applies an encoder to reduce redundancy.", ["BACKGROUND"]),
            ("We run the released checkpoint of the Example Method [19] as a baseline.", ["RESOURCE_REUSE", "BASELINE"]),
        ]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "W-09"
            work.mkdir()
            decisions, acquisitions = [], []
            for n, (text, labels) in enumerate(texts, 1):
                item = citation(text)
                work_id = f"W{n}"
                info = {"status": "FULLTEXT", "path": f"pdfs/{work_id}.pdf", "sha256": "frozen", "version_read": "v1"}
                decisions.append({
                    "id": f"{work_id}-01", "work_id": work_id, "anchor_key": "anchor", "quote": text,
                    "in_text_marker": "[19]", "ref_entries": [REFERENCE], "citation_input": item, "source": info,
                    "automatic": {**decode(json.dumps(response(item, *labels)), item), "trace": [],
                                  "classification_policy": POLICY},
                })
                acquisitions.append({"work": {"id": f"https://openalex.org/{work_id}", "display_name": f"Paper {n}",
                                              "publication_date": "2025-01-01"},
                                     "anchor_key": "anchor", "age_bin": "0-1", "fulltext": info})

            write_jsonl(work / "raw-decisions.jsonl", decisions)
            write_json(work / "acquisition.json", acquisitions)
            write_json(work / "manual-decisions.json", {"W1-01": ["ATTRIBUTED", ["ADOPT"], "旧版修正"]})
            review_and_publish(root, work, frozen_review=False, expected_papers=2, model_only=True)
            papers = {r["work_id"]: r for r in read_jsonl(work / "paper-coverage-table.jsonl")}
            evidence = citing_evidence(work, {"anchor": "The Example Method"}, papers, root / "prominence")
            self.assertEqual([(r["nature"], r["supports_positive"]) for r in evidence],
                             [(["BACKGROUND"], False), (["RESOURCE_REUSE", "BASELINE"], True)])
            self.assertEqual(evidence[1]["details"]["review_status"], CLASSIFIED)
            self.assertEqual(len(evidence[1]["details"]["uses"]), 2)
            self.assertEqual(read_json(work / "coverage.json")["classification"]["positive"], 1)
            self.assertFalse((work / "auto-review.jsonl").exists())

    def test_context_expansion_is_requested_by_the_model(self):
        text = "We used the two resources described by the Example Method [19]."
        item = citation(text)
        supplement = "Our evaluation uses the official data from that work."
        paragraphs = [{"paragraph_number": 1, "text": text}, {"paragraph_number": 2, "text": supplement}]
        with TemporaryDirectory() as tmp:
            classifier = SurveyCitationClassifier(Path(tmp))
            classifier.model = Mock()
            classifier.model.classify.side_effect = [
                decode(json.dumps(response(item, action="EXPAND_CONTEXT")), item),
                {"attribution": "ATTRIBUTED", "nature": ["RESOURCE_REUSE"], "next_action": "NONE"},
            ]
            classified = classifier.classify(item, paragraphs, run_id="case")
            self.assertEqual(classified["nature"], ["RESOURCE_REUSE"])
            self.assertEqual(classified["trace"][1]["windows"][0]["text"], supplement)
            self.assertEqual(classifier.model.classify.call_count, 2)

    def test_invented_support_is_rejected(self):
        item = citation("The Example Method [19] appears in the bibliography.")
        result = response(item, "RESOURCE_REUSE")
        result["uses"][0]["quote"] = "We used the released checkpoint."
        with self.assertRaisesRegex(ValueError, "QUOTE_NOT_EXACT_SUBSTRING"):
            decode(json.dumps(result), item)

    def test_same_paragraph_support_can_extend_past_the_citation_window(self):
        item = citation("The baseline is the Example Method [19].")
        support = "We evaluate the released checkpoint."
        text = f"{item['context']} {support}"
        item["windows"] = [window("C", text, 0, len(text), 1, kind="引文所在段落")]
        result = response(item, "RESOURCE_REUSE")
        result["uses"][0]["quote"] = support
        evidence, = decode(json.dumps(result), item)["uses"]
        self.assertEqual(evidence["window_id"], "C")
        self.assertEqual(text[evidence["char_start"]:evidence["char_end"]], support)
