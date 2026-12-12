import unittest

from agent.report.survey import select_positive_papers
from agent.report.survey_evidence import complete_positive, group_publications, per_work


class SurveyReportTest(unittest.TestCase):
    def test_positive_quota_prefers_verified_grade_then_discovery_rank(self):
        def article(pid, grade=None):
            row = {"paper_id": pid, "independent_work_id": pid, "id": "D-" + pid,
                   "prominence": [{"level": grade, "positive_supported": True}] if grade else []}
            return {"title": pid, "positives": [row], "all_records": [row]}

        rep = {"key": "W10", "discovery": {"target_positive_papers": 2},
               "articles": [article("W1", "B"), article("W2", "A"), article("W3", "B"), article("W4")]}
        ranked = [{"anchor_key": "W10", "work": {"id": pid}, "discovery_rank": rank}
                  for rank, pid in enumerate(("W4", "W3", "W2", "W1"), 1)]
        selections = select_positive_papers([rep], ranked, [{"level": "C", "paper_pairs": [["W10", "W4"]]}])
        self.assertEqual([(p["paper_id"], p["level"]) for p in selections["W10"]["selected"]], [("W2", "A"), ("W3", "B")])
        self.assertEqual([a["title"] for a in rep["articles"]], ["W2", "W3"])
        self.assertEqual(selections["W10"]["shortfall"], 0)

    def test_outside_positive_cannot_change_sample_outcome(self):
        common = {"independent_work_id": "W1", "citing_work": "Follow-up", "quote": "Example",
                  "verification_status": "FULLTEXT", "attribution": "ATTRIBUTED"}
        sample = {**common, "paper_id": "W1", "in_sample": True, "supports_positive": False,
                  "nature": ["BACKGROUND"], "details": {"review_status": "MODEL_CLASSIFIED", "positive_for_report": False}}
        extra = {**common, "paper_id": "W2", "in_sample": False, "supports_positive": True, "nature": ["ADOPT"]}
        article, = per_work([sample, extra], {"W1": {"final_fulltext": True, "context_located": True}})
        self.assertEqual(article["status"], "CHECKED_NON_POSITIVE")
        self.assertEqual(article["positives"], [extra])

    def test_one_publication_remains_one_support_across_versions_and_evidence_lines(self):
        title = "A Follow-up Study on the Method"
        quote = "We adopt the original method."
        abstract_url = "https://arxiv.org/abs/2301.00001"
        common = {"citing_work": title, "nature": ["ADOPT"], "supports_positive": True, "quote": quote}
        rows = [{**common, "paper_id": "W1", "in_sample": True, "source_url": abstract_url},
                {**common, "paper_id": "W2", "in_sample": False, "source_url": abstract_url + "v2",
                 "prominence": [{"positive_supported": True}]}]
        group_publications(rows, {}, {})
        articles = per_work(rows, {})
        self.assertEqual(len(articles), 1)
        self.assertTrue(articles[0]["in_sample"])
        self.assertEqual(articles[0]["positives"], [rows[1]])
        self.assertEqual(len(articles[0]["all_records"]), 2)

    def test_reviewed_background_is_distinct_from_missing_text(self):
        def row(pid, tags, state):
            return {"independent_work_id": pid, "paper_id": pid, "citing_work": pid, "supports_positive": False,
                    "in_sample": True, "nature": tags, "verification_status": state,
                    "attribution": "ATTRIBUTED", "details": {"review_status": "REVIEWED"}}

        rows = [row("W1", ["BACKGROUND"], "FULLTEXT"), row("W2", [], "NO_FULLTEXT")]
        papers = {"W1": {"final_fulltext": True, "context_located": True},
                  "W2": {"final_fulltext": False, "context_located": False}}
        self.assertEqual([item["status"] for item in per_work(rows, papers)], ["CHECKED_NON_POSITIVE", "NO_FULLTEXT"])
        self.assertTrue(complete_positive({**rows[0], "nature": ["RESOURCE_REUSE"], "quote": "We use the data.",
                                            "in_text_marker": "[4]", "reference": "Reference", "display_location": "§3"}))
        self.assertFalse(complete_positive({**rows[0], "nature": ["ADOPT"], "quote": "We use the method.",
                                            "in_text_marker": "[4]", "reference": None, "display_location": "§3"}))
