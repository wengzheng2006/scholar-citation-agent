import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent.auto_prominence import schedule, verify
from agent.llm.evaluate import read_jsonl
from agent.llm.survey_citation import CLASSIFIED, POLICY
from agent.positive_discovery import discovery_evidence
from agent.report.survey_evidence import citing_evidence
from agent.prominence import CANDIDATES_FILE, COVERAGE_FILE, EVIDENCE_FILE, REVIEW_FILE, build_survey, recognized_affiliations, replay
from agent.prominence_w10 import ROOT, build


class HistoricalProminenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = ROOT / "runs"
        if not (cls.runs / "W-07b/stratified-selection.json").is_file():
            raise unittest.SkipTest("Historical replay requires the local frozen inputs in runs/")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.output = Path(cls.tmp.name) / "first"
        cls.coverage = build(cls.runs, cls.output)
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
        build(self.runs, second)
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
    def test_team_requires_team_affiliation_and_institution_requires_its_own_id(self):
        paper = {"anchor": "W200", "paper_id": "W100", "source": "OpenAlex", "name": "Example Researcher",
                 "position": 1, "snapshot": "W-09/index/works.json", "raw_affiliation": ["Speech Lab, Example University"],
                 "institutions": ["Example University"], "institution_ids": ["I12"]}
        source = {"url": "https://example.org/distinctions", "quote": "Official distinctions",
                  "snapshot": {"text": "Official distinctions"}, "captured_on": "2026-12-10"}
        common = {"field": "Speech processing", "source": source}
        roster = [{**common, "name": "Speech Lab", "label": "TOP_TEAM", "institution_id": "I12"},
                  {**common, "name": "Other Lab", "label": "TOP_TEAM", "institution_id": "I12"},
                  {**common, "name": "Example University", "label": "TOP_INSTITUTION", "institution_id": "I12"},
                  {**common, "name": "Nearby University", "label": "TOP_INSTITUTION", "institution_id": "I13"}]
        records = recognized_affiliations([{"papers": [paper, {**paper, "name": "Coauthor"}]}], roster)
        self.assertEqual([(r["label"], r["name"]) for r in records],
                         [("TOP_TEAM", "Speech Lab"), ("TOP_INSTITUTION", "Example University")])
        self.assertEqual(records[0]["authorship"]["name"], "Example Researcher")

    def test_positive_review_precedes_namesakes(self):
        def candidate(key, positive):
            return {"id": key, "queue": {"status": "PENDING", "reason": "WITHIN_BUDGET"},
                    "automatic": {"citation_leads": ["D"] if positive else [],
                                  "roster_matches": [{"label": "IEEE_FELLOW"}]}}
        cases = [candidate("other", False), candidate("lead", True)]
        self.assertEqual(schedule(cases, {"automatic_review_budget": 1}), [("positive", cases[1])])
        lower = candidate("lower", True)
        lower["automatic"].update(citation_leads=["D1", "D2"], roster_matches=[{"label": "PAPER_AWARD"}])
        self.assertEqual(schedule([lower, *cases], {"automatic_review_budget": 2}),
                         [("positive", cases[1]), ("positive", lower)])

    @patch("agent.llm.context.CitationClassifier.classify")
    def test_local_roster_requires_model_and_excludes_teacher_without_fetching(self, classify):
        def decide(item, run_id):
            self.assertEqual(item["sources"][0]["label"], "IEEE_FELLOW")
            if item["candidate_id"] == "A102":
                return dict(level="A", papers=[0], reason="匹配机构",
                            claims=[dict(source=0, label="IEEE_FELLOW", quote=item["sources"][0]["quote"])])
            return dict(level="U", papers=[], claims=[], reason="同名但证据不足")
        classify.side_effect = decide
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            work, output = project / "W-09", project / "prominence"
            (work / "index").mkdir(parents=True)
            p = work / "index" / "W500-page-1.json"
            people = (("A100", "Test Teacher", "Example University", "0000-0002-1825-0097"),
                      ("A101", "Test Teacher", "Other University", "0000-0002-1825-0097"),
                      ("A102", "Fellow Author", "Example University", ""), ("A103", "Fellow Author", "Other University", ""))
            authors = [{"author": {"id": f"https://openalex.org/{aid}", "display_name": name, "orcid": orcid},
                        "institutions": [{"display_name": institution}]} for aid, name, institution, orcid in people]
            p.write_text(json.dumps({"results": [{"id": "https://openalex.org/W100", "display_name": "Citing Paper",
                                                  "type": "article", "publication_date": "2025-01-01", "authorships": authors}]}))
            (work / "index" / "openalex-author.json").write_text(json.dumps({"id": "https://openalex.org/A100",
                                                                          "orcid": "https://orcid.org/0000-0002-1825-0097"}))
            (work / "selection.json").write_text(json.dumps({"teacher": {"openalex_id": "A100"},
                "scope": {"citing_to": "2025-12-31"}, "representatives": [
                    {"key": "W500", "publication_date": "2024-01-01", "citation_snapshots": [p.name]}]}))
            (project / "roster.json").write_text(json.dumps([{"name": "Fellow Author", "year": 2024,
                "affiliation": "Example University", "quote": "Fellow Author · Example University"}]))
            rules = project / "rules.json"
            rules.write_text(json.dumps({"review_budget": 4, "audit_slots": 0, "seed": "example",
                "rosters": [{"format": "json", "label": "IEEE_FELLOW", "url": "https://www.ieee.org/fellows",
                             "version": "example", "captured_on": "2025-12-31", "path": "roster.json"}]}))
            with patch("agent.fetch.FetchClient.get", side_effect=AssertionError("unexpected network")):
                result = build_survey(output, work, rules, auto_verify=lambda c, l, s: verify(output, work, c, l, s, None))
            self.assertEqual(read_jsonl(output / CANDIDATES_FILE), [])
            classify.assert_not_called()
            self.assertEqual(result["verified_people"], 0)
            self.assertEqual(result["positive_evidence"], 0)

            # A directed citation must join only the verified namesake and stay outside the sample.
            text = "We adopt the Example Method [19]."
            start = text.index("[19]")
            loc = {"paragraph_number": 1, "char_start": 0, "char_end": len(text),
                   "marker_char_start": start, "marker_char_end": start + 4}
            pdf = work / "discovery/pdfs/W100.pdf"
            pdf.parent.mkdir(parents=True)
            pdf.write_bytes(b"frozen")
            evidence = discovery_evidence({
                "id": "W100-01", "anchor_key": "W500", "work_id": "W100", "title": "Citing Paper",
                "publication_date": "2025-01-01", "quote": text, "in_text_marker": "[19]", "pdf_page": 3,
                "citation_input": {"context": text}, "source": {"status": "FULLTEXT", "path": "../pdfs/W100.pdf",
                    "version_read": "v1", "sha256": hashlib.sha256(pdf.read_bytes()).hexdigest()},
                "automatic": {"classification_policy": POLICY, "attribution": "ATTRIBUTED", "nature": ["ADOPT"],
                    "reference": "[19] The Example Method.", "evidence_quote": text, "position": loc,
                    "uses": [{**loc, "label": "ADOPT", "quote": text, "pdf_page": 3}], "reason": "Explicit use."}})
            (work / "evidence-table.jsonl").write_text("")
            (work / "discovery/evidence-table.jsonl").write_text(json.dumps(evidence) + "\n")
            with patch("agent.fetch.FetchClient.get", side_effect=AssertionError("unexpected network")):
                result = build_survey(output, work, rules, auto_verify=lambda c, l, s: verify(output, work, c, l, s, None))
            self.assertEqual({r["id"] for r in read_jsonl(output / CANDIDATES_FILE)}, {"A102", "A103"})
            attempts = {r["candidate_id"]: r for r in read_jsonl(output / "prominence-attempts.jsonl")}
            self.assertEqual(attempts["A102"]["status"], "VERIFIED")
            self.assertEqual(attempts["A103"]["outcome"], "UNRESOLVED")
            self.assertEqual(classify.call_count, 2)
            self.assertEqual(result["discovery"], {"evidence_count": 1, "linked_evidence": 1, "candidates": 2,
                "queued": 2, "attempted": 2, "verified_people_with_positive_evidence": 1})
            row, = citing_evidence(work, {"W500": "The Example Method"}, {}, output)
            self.assertEqual(row["id"], "D-W500-W100-01")
            self.assertEqual(row["line"], "DIRECTED_DISCOVERY")
            self.assertEqual(row["details"]["review_status"], CLASSIFIED)
            self.assertFalse(row["in_sample"])
            self.assertTrue(row["supports_positive"])
            self.assertEqual(row["local_pdf"], "../W-09/discovery/pdfs/W100.pdf#page=3")
            self.assertEqual([a["id"] for a in row["prominence"] if a["positive_supported"]], ["A102"])
            case, = read_jsonl(output / EVIDENCE_FILE)
            with (output / EVIDENCE_FILE).open("a") as asset:
                asset.write(json.dumps({**case, "id": "PR-unlinked"}) + "\n")
            row, = citing_evidence(work, {"W500": "The Example Method"}, {}, output)
            self.assertEqual(row["id"], evidence["id"])
            pdf.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "PDF 校验失败"):
                citing_evidence(work, {"W500": "The Example Method"}, {}, output)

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
                                            ("W102", "2026-01-01", "https://openalex.org/A102"),
                                            ("W103", "2025-08-01", "https://openalex.org/A103"))]
            snapshot = "W500-page-1.json"
            (work / "index" / snapshot).write_text(json.dumps({"results": works}))
            selection = {"scope": {"citing_to": "2025-12-31"}, "representatives": [
                {"key": "W500", "publication_date": "2024-01-01", "citation_snapshots": [snapshot]}]}
            (work / "selection.json").write_text(json.dumps(selection))
            (work / "raw-decisions.jsonl").write_text(json.dumps({"id": "W103-01", "anchor_key": "W500",
                "work_id": "W103", "automatic": {"nature": ["ADOPT"]}}) + "\n")
            final = {"anchor_key": "W500", "attribution": "ATTRIBUTED", "verifiability": "FULLTEXT",
                     "review_status": CLASSIFIED,
                     "evidence": {"quote": "We adopt the method [1].", "marker": "[1]",
                                  "ref_entries": ["[1] Method"], "location": {"paragraph_number": 1}}}
            (work / "evidence-table.jsonl").write_text("".join(
                json.dumps({**final, "id": wid + "-01", "work_id": wid, "positive_for_report": positive,
                            "nature": ["ADOPT" if positive else "BACKGROUND"]}) + "\n"
                for wid, positive in (("W100", True), ("W101", True), ("W102", True), ("W103", False))))
            rules = project / "rules.json"
            rules.write_text(json.dumps({"review_budget": 2, "audit_slots": 1, "rosters": [], "seed": "test"}))
            result = build_survey(output, work, rules)
            candidates = read_jsonl(output / CANDIDATES_FILE)
            self.assertEqual({row["id"] for row in candidates if row["id"].endswith(":2")}, {"W101:2", "W100:2"})
            self.assertEqual(candidates[0]["id"], "A100")
            self.assertEqual(candidates[0]["aliases"], ["A100", "A101"])
            self.assertEqual(candidates[0]["automatic"]["citation_leads"], ["W100-01", "W101-01"])
            self.assertEqual({p["paper_id"] for p in candidates[0]["papers"]}, {"W100", "W101"})
            self.assertEqual(result["pending_in_queue"], 2)
            self.assertEqual(result["positive_evidence"], 0)
            self.assertEqual(result["review_records"], 0)
