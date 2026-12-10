import unittest

from agent.report.survey_evidence import complete_positive, group_publications, per_work


class SurveyReportTest(unittest.TestCase):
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
        self.assertFalse(complete_positive({**rows[0], "nature": ["RESOURCE_REUSE"], "quote": "We use the data.",
                                            "in_text_marker": "[4]", "reference": "Reference", "display_location": "§3"}))
        self.assertFalse(complete_positive({**rows[0], "nature": ["ADOPT"], "quote": "We use the method.",
                                            "in_text_marker": "[4]", "reference": None, "display_location": "§3"}))
