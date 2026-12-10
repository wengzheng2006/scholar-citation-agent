import csv
import tempfile
import unittest
from pathlib import Path
from shutil import copy2
from unittest.mock import Mock, patch

from agent import auto_review
from agent.batch_w07 import write_jsonl
from agent.batch_w09 import locate_citations, model_inputs
from agent.llm.evaluate import read_json, read_jsonl, write_json
from agent.llm.evaluate_anchored import input_fields
from agent.report.survey import build
from run import review


ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "runs-e2e-lgesql-20261209191832/W-09"
F5_FROZEN = ROOT / "runs-e2e-f5tts-20261210050334/W-09"
ALIGNDIT = "W4415536718-05"
PROTON = "W4283733706"
SUN = "W4295990229"
POOLING = "W4296415390"


class MethodBindingTest(unittest.TestCase):
    def test_trailing_f5_tts_citation_only_binds_explicit_sway_setting(self):
        for text, marker, expected in (
            ("We use sway sampling with a coefficient of -1, following F5-TTS [8].", "[8]", True),
            ("We use a midpoint ODE solver with sway sampling, following F5-TTS [8].", "[8]", True),
            ("We use the Euler ODE solver, following F5-TTS [8].", "[8]", False),
            ("We do not use sway sampling, following F5-TTS [8].", "[8]", False),
            ("We use sway sampling as a baseline, following F5-TTS [8].", "[8]", False),
            ("We use sway sampling, following ModelX [8].", "[8]", False),
            ("We use sway sampling, following F5-TTS [8, 9].", "[8, 9]", False),
            ("We use sway sampling [8], following F5-TTS [9].", "[8]", False),
        ):
            with self.subTest(text=text):
                start = text.index(marker)
                item = input_fields("Paper", "", {"title": "F5-TTS"}, marker, [], text,
                                    {"paragraph_number": 1, "char_start": 0, "char_end": len(text),
                                     "marker_char_start": start, "marker_char_end": start + len(marker)}, [])
                direct, adjacent = auto_review.method_candidates(item)
                self.assertIsNone(adjacent)
                self.assertEqual(bool(direct), expected)
                if direct:
                    self.assertEqual(direct[3]["objects"], ["Sway Sampling 设置"])

    def test_only_the_method_governed_by_the_citing_paper_action_is_accepted(self):
        for text, positive in (
            ("We adopt RAT-SQL [51] and LGESQL [5] as our base models.", True),
            ("We adopt RAT-SQL [5] and LGESQL [51] as our base models.", False),
            ("We did not adopt RAT-SQL [51] and LGESQL [5] as our base models.", False),
            ("If feasible, we adopt LGESQL [5] as our base model.", False),
            ("Other researchers adopt LGESQL [5] as their base model.", False),
            ("We adopt LGESQL [5] as a baseline.", False),
            ("We use LGESQL [5] data for training.", False),
            ("We compare against LGESQL [5]. We adopt ModelX as our base model.", False),
            ("We compare against LGESQL [5]. The new benchmark is public. We adopt LGESQL as our base model.", False),
            ("We compare against LGESQL [5]. We adopt LGESQL as our base model.", True),
        ):
            with self.subTest(text=text):
                marker = text.index("[5]")
                item = input_fields("Paper", "", {"title": "LGESQL"}, "[5]", [], text,
                                    {"paragraph_number": 1, "char_start": 0, "char_end": len(text),
                                     "marker_char_start": marker, "marker_char_end": marker + 3}, [])
                self.assertEqual(any(auto_review.method_candidates(item)), positive)

    @unittest.skipUnless(all((FROZEN / f"pdfs/{pid}.pdf").is_file() for pid in (PROTON, SUN, POOLING)),
                         "Frozen PDFs from the LGESQL survey are required")
    def test_frozen_pdfs_through_locate_review_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            work = output / "W-09"
            (work / "pdfs").mkdir(parents=True)
            ids = {PROTON, SUN, POOLING}
            acquisition = [row for row in read_json(FROZEN / "acquisition.json")
                           if row["work"]["id"].rsplit("/", 1)[-1] in ids]
            selection = read_json(FROZEN / "selection.json")
            write_json(work / "selection.json", {**selection, "sample_size": len(acquisition)})
            write_json(work / "acquisition.json", acquisition)
            for row in acquisition:
                path = row["fulltext"]["path"]
                copy2(FROZEN / path, work / path)
            locate_citations(ROOT / "runs", work, acquisition, partial=True)
            old = {row["id"]: row["automatic"] for row in read_jsonl(FROZEN / "raw-decisions.jsonl")}
            decisions = [{**row, "automatic": old.get(row["id"], {"attribution": "ATTRIBUTED",
                          "nature": ["BACKGROUND"], "reason": "冻结材料回归。", "trace": []})}
                         for row, _, _ in model_inputs(ROOT / "runs", work)]
            write_jsonl(work / "raw-decisions.jsonl", decisions)

            def classifier(*_, prompt_path, **__):
                def decide(payload, *, run_id):
                    if prompt_path == auto_review.SELECTION_PROMPT:
                        return {"candidate_id": payload["candidate"]["id"], "reason": "原文支持该候选的具体用途。"}
                    original = old[run_id.partition(":")[0]]
                    nature = original["nature"] if not auto_review.POSITIVE.intersection(original["nature"]) else []
                    return {"attribution": original["attribution"], "nature": nature, "quote": payload["quote"],
                            "cue": "", "joint_objects": [], "reason": "复用冻结的第一句用途。"}
                return Mock(classify=decide)

            with patch.object(auto_review, "CitationClassifier", side_effect=classifier):
                review(ROOT / "runs", output, work, live=True, configured=True)
            build(work, output / "W-11")
            appendix = {r["id"]: r for r in read_jsonl(output / "W-11/evidence-appendix.jsonl")}
            pro, sun, pool = (appendix[eid] for eid in (f"{PROTON}-02", f"{SUN}-06-method", f"{POOLING}-01"))
            self.assertEqual(pro["nature"], ["ADOPT"])
            self.assertEqual([item["marker"] for item in pro["details"]["method_binding"]["numbered_references"]],
                             ["[51]", "[5]"])
            self.assertIn("LGESQL [5] as our base models", pro["quote"])
            self.assertEqual(appendix[f"{SUN}-06"]["nature"], ["BASELINE"])
            self.assertEqual(appendix[f"{SUN}-06"]["details"]["comparison_lead"]["quote"],
                             "We compare SUN with several strong baseline")
            self.assertEqual(sun["nature"], ["ADOPT"])
            self.assertIn("we adopt LGESQL and PICARD", sun["quote"])
            citation = sun["details"]["citation_sentence"]
            self.assertIn("LGESQL (Cao et al., 2021)", citation["quote"])
            self.assertLess(citation["position"]["marker_char_end"], sun["location"]["char_start"])
            self.assertEqual(pool["nature"], ["INSPIRATION"])
            self.assertIn("PDF 第 11 页", pool["display_location"])
            self.assertIn("B Multi-granularity type aware pooling", pool["display_location"])
            self.assertIn("is inspired by LGESQL", pool["quote"])
            self.assertFalse(pool["supports_positive"])
            self.assertEqual({r["id"] for r in appendix.values() if r.get("supports_positive")},
                             {f"{PROTON}-02", f"{SUN}-06-method"})
            coverage = read_json(output / "W-11/coverage.json")
            self.assertEqual(coverage["distinct_positive_papers"], 2)
            self.assertEqual(coverage["semantic_line"]["final_location_of_acquired"]["numerator"], 3)
            with (output / "W-11/evidence-appendix.csv").open(encoding="utf-8-sig", newline="") as stream:
                self.assertEqual(set(appendix), {r["id"] for r in csv.DictReader(stream)})

    @unittest.skipUnless((F5_FROZEN / "acquisition.json").is_file(),
                         "The original four F5-TTS survey PDFs are required")
    def test_f5_tts_four_pdfs_publish_only_the_sway_sampling_setting(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            work = output / "W-09"
            (work / "pdfs").mkdir(parents=True)
            acquisition = read_json(F5_FROZEN / "acquisition.json")
            self.assertEqual(len(acquisition), 4)
            for row in acquisition:
                path = row["fulltext"]["path"]
                copy2(F5_FROZEN / path, work / path)
            copy2(F5_FROZEN / "selection.json", work / "selection.json")
            write_json(work / "acquisition.json", acquisition)
            locate_citations(ROOT / "runs", work, acquisition, partial=True)
            originals = {r["id"]: r["automatic"] for r in read_jsonl(F5_FROZEN / "raw-decisions.jsonl")}
            decisions = [{**row, "automatic": originals[row["id"]]}
                         for row, _, _ in model_inputs(ROOT / "runs", work)]
            write_jsonl(work / "raw-decisions.jsonl", decisions)
            frozen_reviews = {r["id"]: r["trace"] for r in read_jsonl(F5_FROZEN / "auto-review.jsonl")}

            def classifier(*_, prompt_path, **__):
                def decide(payload, *, run_id):
                    if prompt_path == auto_review.SELECTION_PROMPT:
                        candidate = payload["candidate"]
                        self.assertEqual(candidate["id"], ALIGNDIT)
                        self.assertEqual(candidate["binding"]["objects"], ["Sway Sampling 设置"])
                        # A reason that overstates the scope must stay out of the published report.
                        return {"candidate_id": ALIGNDIT, "reason": "采用全部架构与求解器。"}
                    id_, stage = run_id.split(":")
                    action = "EXPAND_CONTEXT" if stage == "expanded" else "INDEPENDENT_VERDICT"
                    return next(step["decision"] for step in frozen_reviews[id_] if step["action"] == action)
                return Mock(classify=decide)

            with patch.object(auto_review, "CitationClassifier", side_effect=classifier):
                review(ROOT / "runs", output, work, live=True, configured=True)
            report = output / "W-11"
            build(work, report)
            appendix = read_jsonl(report / "evidence-appendix.jsonl")
            positive, = [row for row in appendix if row.get("supports_positive")]
            self.assertEqual(positive["id"], ALIGNDIT)
            self.assertEqual(positive["nature"], ["ADOPT"])
            self.assertIn("PDF 第 6 页", positive["display_location"])
            self.assertIn("following F5-TTS [8]", positive["quote"])
            self.assertEqual(positive["reason"], "引用论文沿用了 F5-TTS 的 Sway Sampling 设置。")
            binding = positive["details"]["method_binding"]
            self.assertEqual(binding["objects"], ["Sway Sampling 设置"])
            self.assertIn("coefficient of -1", binding["component_quote"])
            self.assertEqual([r["marker"] for r in binding["numbered_references"]], ["[8]"])
            report_text = (report / "report.html").read_text(encoding="utf-8")
            self.assertIn("沿用 Sway Sampling 设置", report_text)
            self.assertNotIn("采用全部架构与求解器", report_text)
            coverage = read_json(report / "coverage.json")
            self.assertEqual(coverage["semantic_line"]["final_location_of_acquired"]["numerator"], 4)
            self.assertEqual(coverage["distinct_positive_sample_papers"], 1)
