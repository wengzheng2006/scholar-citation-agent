import copy
import json
import tempfile
import unittest
from pathlib import Path

from agent.llm.evaluate import read_jsonl
from agent.prominence import CANDIDATES_FILE, COVERAGE_FILE, EVIDENCE_FILE, REVIEW_FILE, build_survey, replay
from agent.prominence_w10 import ROOT, build


class HistoricalProminenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.output = Path(cls.tmp.name) / "first"
        cls.coverage = build(ROOT / "runs", cls.output)
        cls.candidates = read_jsonl(cls.output / CANDIDATES_FILE)
        cls.reviews = read_jsonl(cls.output / REVIEW_FILE)
        cls.cases = read_jsonl(cls.output / EVIDENCE_FILE)

    def test_identity_and_citation_are_reviewed_separately(self):
        self.assertEqual(self.coverage["by_review_cohort"], {"W10_ISCA_PENDING": 11, "W10_VERIFIED_BASELINE": 9})
        previous = [r for r in self.reviews if r["cohort"] == "W10_ISCA_PENDING"]
        self.assertTrue(all(r["identity"]["reason"] and r["identity"]["evidence"] for r in previous))
        self.assertEqual(sum(r["identity"]["status"] == "CONFIRMED" for r in previous), 5)
        self.assertEqual(self.coverage["roster_matches_reviewed"], self.coverage["roster_name_matches"])
        clash = next(row for row in self.candidates if row["id"] == "s2:2342469898")
        self.assertEqual(clash["final"]["status"], "UNKNOWN")
        self.assertEqual(clash["final"]["reviews"][0]["identity_status"], "CONFLICT")
        conflict_review = next(r for r in previous if r["candidate_id"] == clash["id"])
        self.assertIn("Liran Deng", conflict_review["identity"]["evidence"][0]["source"]["quote"])

        positives = [r for r in self.cases if r["positive_published"]]
        self.assertEqual([r["id"] for r in positives], ["E006"])
        case = positives[0]
        self.assertEqual(case["evaluation_attribution"], "CITING_PAPER")
        self.assertFalse(case["personal_evaluation"])
        self.assertTrue(case["joint_mention"])
        self.assertEqual(case["joint_objects"], ["RAT-SQL", "LGESQL"])
        self.assertEqual(set(case["authors"][0]["honors"]), {"ACM_FELLOW", "IEEE_FELLOW"})
        baseline = next(r for r in self.cases if r["authors"][0]["id"] == "A5087215613")
        self.assertEqual(baseline["nature"], ["BASELINE"])
        self.assertTrue(baseline["authors"][0]["honors"])
        self.assertFalse(baseline["positive_published"])

    def test_replay_is_byte_identical(self):
        second = Path(self.tmp.name) / "second"
        build(ROOT / "runs", second)
        for name in (CANDIDATES_FILE, REVIEW_FILE, COVERAGE_FILE, EVIDENCE_FILE):
            self.assertEqual((self.output / name).read_bytes(), (second / name).read_bytes(), name)

    def test_positive_requires_a_reference_and_paper_attribution(self):
        philip = next(r for r in self.reviews if r["candidate_id"] == "A5036357902")
        for malformed in ("reference", "evaluation_attribution"):
            with self.subTest(malformed=malformed):
                edited = copy.deepcopy(philip)
                cite = edited["citations"][0]
                if malformed == "reference":
                    cite["proof"].pop(malformed)
                else:
                    cite[malformed] = "PERSONAL"
                candidate = next(r for r in self.candidates if philip["candidate_id"] in r["aliases"])
                with self.assertRaises(ValueError):
                    replay([copy.deepcopy(candidate)], [edited], [])


class NewSurveyProminenceTest(unittest.TestCase):
    def test_scope_and_openalex_orcid_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            work, output = project / "sample", project / "prominence"
            (work / "index").mkdir(parents=True)
            orcid = "https://orcid.org/0000-0002-1825-0097"
            author = {"display_name": "Test Author", "orcid": orcid}
            works = [{"id": f"https://openalex.org/{wid}", "display_name": wid, "type": "article",
                      "publication_date": date, "authorships": [{"author": {**author, "id": aid}, "raw_author_name": "T. Author"},
                                                              {"author": {"display_name": "Same Name"}}]}
                     for wid, date, aid in (("W100", "2025-01-01", "https://openalex.org/A100"),
                                            ("W101", "2025-05-01", "https://openalex.org/A101"),
                                            ("W102", "2026-01-01", "https://openalex.org/A102"))]
            snapshot = "W500-page-1.json"
            (work / "index" / snapshot).write_text(json.dumps({"results": works}))
            selection = {"scope": {"citing_to": "2025-12-31"}, "representatives": [
                {"key": "W500", "publication_date": "2024-01-01", "citation_snapshots": [snapshot]}]}
            (work / "selection.json").write_text(json.dumps(selection))
            (work / "raw-decisions.jsonl").write_text(json.dumps({"id": "W101-01", "anchor_key": "W500",
                "work_id": "W101", "automatic": {"nature": ["ADOPT"]}}) + "\n")
            rules = project / "rules.json"
            rules.write_text(json.dumps({"review_budget": 2, "audit_slots": 1, "rosters": [], "seed": "test"}))
            result = build_survey(output, work, rules)
            candidates = read_jsonl(output / CANDIDATES_FILE)
            self.assertEqual({row["id"] for row in candidates if row["id"].endswith(":2")}, {"W101:2", "W100:2"})
            self.assertEqual(candidates[0]["id"], "A100")
            self.assertEqual(candidates[0]["aliases"], ["A100", "A101"])
            self.assertEqual(candidates[0]["automatic"]["citation_leads"], ["W101-01"])
            self.assertEqual({p["paper_id"] for p in candidates[0]["papers"]}, {"W100", "W101"})
            self.assertEqual(result["pending_in_queue"], 2)
            self.assertEqual(result["positive_evidence"], 0)
            self.assertEqual(result["review_records"], 0)
