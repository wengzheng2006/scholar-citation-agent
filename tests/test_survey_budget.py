import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from agent.batch_sources import ranked_candidates, retrieve
from agent.batch_w09 import resume_rows
from agent.call_budget import BudgetExceeded, CallBudget
from agent.fetch import FetchClient, FetchError
from agent.llm.context import CitationClassifier
from agent.prominence_candidates import survey_observations
from agent.survey import REPRESENTATIVE_SELECTION_POLICY, OpenAlex, representatives, select_survey
from agent.survey_sources import normalize_s2, s2_citing_pool, source_settings


class BudgetTest(unittest.TestCase):
    def test_http_retry_counts_and_cache_works_at_the_limit(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root = Path(tmp)
            path, url = root / "budget.json", "https://example.org/paper"
            budget = CallBudget(path, {"max_http_requests_by_host": {"example.org": 1}})
            http = FetchClient(root / "cache", root / "fetch.jsonl", budget=budget, min_interval=0, backoff=0)
            response = Mock(status=200, headers={})
            response.read.return_value = b"paper"
            response.__enter__ = Mock(return_value=response)
            response.__exit__ = Mock()
            opener = Mock()
            opener.open.side_effect = [HTTPError(url, 503, "retry", {}, io.BytesIO()), response]
            http._opener = opener
            with self.assertRaises(BudgetExceeded):
                http.get(url)
            self.assertEqual(opener.open.call_count, 1)
            self.assertEqual(budget.usage["http_requests"], 1)

            resumed = CallBudget(path, {"max_http_requests_by_host": {"example.org": 2}})
            http = FetchClient(root / "cache", root / "fetch.jsonl", budget=resumed, min_interval=0, backoff=0)
            http._opener = opener
            self.assertEqual(http.get(url).body, b"paper")
            self.assertTrue(http.get(url).from_cache)
            self.assertEqual(resumed.usage["http_requests"], 2)
            self.assertEqual(opener.open.call_count, 2)

    def test_model_retries_and_cached_subcalls_do_not_exceed_limits(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp, patch("agent.llm.context.get_api_key", return_value="test"):
            root = Path(tmp)
            path = root / "budget.json"
            budget = CallBudget(path, {"max_model_calls": 1})

            def reply(text):
                response = Mock(status_code=200)
                response.json.return_value = {"usage": {"prompt_tokens": 12, "completion_tokens": 4},
                                              "choices": [{"message": {"content": text}}]}
                return response

            post = Mock(side_effect=[reply("incomplete"), reply('{"ok": true}')])

            def classifier(quota):
                return CitationClassifier(root / "api.jsonl", budget=quota, cache=root / "cache", post=post,
                                          input_validator=lambda _: None, decoder=lambda raw, _: json.loads(raw))

            with patch("agent.llm.context.time.sleep"), self.assertRaises(BudgetExceeded):
                classifier(budget).classify({"id": 1}, run_id="e1")
            self.assertEqual(post.call_count, 1)
            self.assertEqual(budget.usage["model_reported_tokens"], 16)
            resumed = CallBudget(path, {"max_model_calls": 2, "max_model_tokens": 25})
            self.assertEqual(classifier(resumed).classify({"id": 1}, run_id="e1"), {"ok": True})
            self.assertEqual(resumed.usage["model_reported_tokens"], 32)
            self.assertEqual(classifier(resumed).classify({"id": 1}, run_id="e1"), {"ok": True})
            token_first = CallBudget(path, {"max_model_calls": 3, "max_model_tokens": 25})
            with self.assertRaisesRegex(BudgetExceeded, "max_model_tokens"):
                classifier(token_first).classify({"id": 2}, run_id="e2")
            self.assertEqual(post.call_count, 2)

    def test_model_cache_replays_the_raw_schema_with_a_transforming_decoder(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp, patch("agent.llm.context.get_api_key", return_value="test"):
            root = Path(tmp)
            budget = CallBudget(root / "budget.json", {"max_model_calls": 1})
            response = Mock(status_code=200)
            response.json.return_value = {"choices": [{"message": {"content": '{"subject_class":"ANCHOR_WORK"}'}}]}
            post = Mock(return_value=response)

            def decode(raw, _):
                return {"scope": json.loads(raw)["subject_class"]}

            classifier = CitationClassifier(root / "api.jsonl", cache=root / "cache", budget=budget,
                                            post=post, input_validator=lambda _: None, decoder=decode)
            self.assertEqual(classifier.classify({"id": 1}, run_id="original"), {"scope": "ANCHOR_WORK"})
            self.assertEqual(classifier.classify({"id": 1}, run_id="replay"), {"scope": "ANCHOR_WORK"})
            self.assertEqual(post.call_count, 1)

    def test_checkpoint_reuses_finished_work_after_pause(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            path = Path(tmp) / "results.jsonl"
            budget = CallBudget(Path(tmp) / "budget.json", {"max_http_requests": 1})
            jobs = [1, 2, 3]
            executed = []

            def execute(job):
                budget.before_http("example.org")
                executed.append(job)
                return {"id": job}

            def run():
                return list(resume_rows(path, jobs, int, lambda row: row["id"], execute))

            with self.assertRaises(BudgetExceeded):
                run()
            budget = CallBudget(Path(tmp) / "budget.json", {"max_http_requests": 3})
            self.assertEqual(run(), [{"id": job} for job in jobs])
            self.assertEqual(executed, jobs)


class RepresentativeSelectionTest(unittest.TestCase):
    teacher = {"openalex_id": "A5043098653"}

    def select(self, entries, count):
        rows = []
        for key, title, citations, position, corresponding in entries:
            authorship = {"author": {"id": "https://openalex.org/A5043098653", "display_name": "Kai Yu"},
                          "author_position": position}
            if corresponding is not None:
                authorship["is_corresponding"] = corresponding
            rows.append({"id": f"https://openalex.org/{key}", "display_name": title, "publication_date": "2024-01-01",
                         "type": "article", "cited_by_count": citations, "authorships": [authorship]})
        index = Mock()
        index.works.return_value = rows
        return representatives(index, self.teacher, {"representative_years": [2020, 2026],
                                                     "representative_count": count})

    def test_kai_yu_snapshot_examples_rank_by_citations_within_leadership_tier(self):
        rows = self.select([
            ("W4409485028", "Developing ChemDFM", 204, "middle", True),
            ("W4405381704", "ChemDFM-X", 44, "middle", True),
            ("W4317897811", "OPAL", 23, "middle", True),
            ("W4393161039", "SciEval", 215, "last", False),
            ("W7131776479", "Is LLM a Reliable Reviewer?", 259, "last", None),
            ("W3175488485", "LGESQL", 282, "last", False),
        ], 3)
        self.assertEqual([row["display_name"] for row in rows], ["LGESQL", "Is LLM a Reliable Reviewer?", "SciEval"])
        self.assertEqual([row["teacher_role"] for row in rows], [1, 1, 1])

    def test_first_last_and_corresponding_share_one_tier_above_other_authorship(self):
        rows = self.select([
            ("W1", "Middle author", 999, "middle", False),
            ("W2", "Corresponding author", 10, "middle", True),
            ("W3", "Last author", 20, "last", False),
            ("W4", "First author", 30, "first", None),
        ], 4)
        self.assertEqual([row["teacher_role"] for row in rows], [2, 1, 3, 0])


class SourceSettingsTest(unittest.TestCase):
    def test_openalex_partial_citations_reach_selection_and_prominence(self):
        anchor_id = "https://openalex.org/W100"
        teacher_id = "https://openalex.org/A100"
        authors = [{"author": {"id": teacher_id, "display_name": "Test Teacher"}, "is_corresponding": True}]
        anchor = {"id": anchor_id, "display_name": "An Anchor", "authorships": authors,
                  "publication_date": "2021-01-01", "type": "article", "cited_by_count": 30}
        citations = [{"id": f"https://openalex.org/W{wid}", "display_name": f"Citation {wid}",
                      "publication_date": f"2022-01-0{day}", "type": "article", "authorships": authors}
                     for day, wid in enumerate((201, 202), 1)]
        config = {"teacher": {"name": "Test Teacher", "openalex_id": "A100"},
                  "scope": {"representative_years": [2021, 2021], "representative_count": 1,
                            "citations_per_work": 3, "citing_to": "2022-12-31"}}
        responses = {
            "openalex-author": {"id": teacher_id, "display_name": "Test Teacher"},
            "teacher-works-cursor-1": {"results": [anchor], "meta": {"count": 1}},
            "W100-cursor-1": {"results": citations, "meta": {"count": 30, "next_cursor": None}},
        }

        def get(index, route, filename, **params):
            value = responses[filename]
            index.directory.mkdir(exist_ok=True)
            (index.directory / f"{filename}.json").write_text(json.dumps(value), encoding="utf-8")
            return value

        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"OPENALEX_API_KEY": "test"}), \
                patch.object(OpenAlex, "get", get):
            work = Path(tmp)
            select_survey(config, work)
            coverage = json.loads((work / "source-coverage.json").read_bytes())["W100"]["providers"]["openalex"]
            self.assertEqual((coverage["status"], coverage["retrieved"], coverage["reported_total"]), ("PARTIAL", 2, 30))
            self.assertIn("游标", coverage["reason"])
            selection = json.loads((work / "selection.json").read_bytes())
            self.assertEqual(selection["sample_size"], 2)
            self.assertEqual(selection["representative_selection_policy"], REPRESENTATIVE_SELECTION_POLICY)
            self.assertEqual(selection["representatives"][0]["citation_snapshots"], ["W100-cursor-1.json"])
            self.assertEqual({row["paper_id"] for row in survey_observations(work)}, {"W201", "W202"})

    def test_openalex_page_failure_preserves_previous_pages_and_budget_pause(self):
        first = {"results": [{"id": "W201"}], "meta": {"count": 2, "next_cursor": "next"}}
        complete = {"results": [{"id": "W202"}], "meta": {"count": 2}}
        error = FetchError("https://api.openalex.org/works", "http_error", 503)
        with patch.dict("os.environ", {"OPENALEX_API_KEY": "test"}):
            index = OpenAlex(None, Path("unused"))
        with patch.object(index, "get", side_effect=[first, error]):
            rows, coverage = index.collect_works("citations", "cites:W100")
        self.assertEqual(rows, first["results"])
        self.assertEqual((coverage["status"], coverage["http"]), ("PARTIAL", 503))
        self.assertEqual(coverage["snapshots"], ["citations-cursor-1.json"])

        with patch.object(index, "get", side_effect=[first, BudgetExceeded("test budget")]):
            with self.assertRaises(BudgetExceeded):
                index.collect_works("citations", "cites:W100")
        with patch.object(index, "get", side_effect=[first, complete]):
            rows, coverage = index.collect_works("citations", "cites:W100")
        self.assertEqual((coverage["status"], coverage["retrieved"], coverage["reported_total"]), ("COMPLETE", 2, 2))
        self.assertEqual(rows, first["results"] + complete["results"])

    def test_s2_pagination_scope_and_openalex_deduplication(self):
        key = "W101"
        anchor = {"title": "An Anchor", "alternative_titles": [], "dois": ["10.1234/anchor"], "arxiv": []}
        article = {"paperId": "a" * 40, "title": "Citation Article", "externalIds": {"DOI": "10.1234/cites"}}
        no_date = {"paperId": "b" * 40, "title": "Other Article", "publicationDate": None}
        same_day = {"paperId": "c" * 40, "title": "Same Day", "publicationDate": "2020-01-01"}
        replies = [{"title": "An Anchor", "paperId": "d" * 40, "externalIds": {"DOI": "10.1234/anchor"}},
                   {"data": [{"citingPaper": article, "contexts": ["we adopt"]}], "next": 100},
                   {"data": [{"citingPaper": no_date}, {"citingPaper": same_day}]}]
        with tempfile.TemporaryDirectory() as tmp, patch("agent.survey.snapshot", side_effect=replies) as fetch:
            edges, coverage = s2_citing_pool(None, Path(tmp), key, anchor)
            self.assertEqual(coverage["status"], "COMPLETE")
            self.assertIn("offset=100", fetch.call_args.args[2])
        oa = {"id": "https://openalex.org/W201", "display_name": article["title"],
              "publication_date": "2021-01-01", "type": "article", "doi": "https://doi.org/10.1234/cites",
              "index_sources": ["openalex"]}
        rows, scoped, missing = normalize_s2(edges, [oa], "2020-01-01", "2022-01-01", "2020-01-01")
        self.assertEqual([row["citing"]["paperId"] for row in scoped], [article["paperId"]])
        self.assertEqual(missing, 1)
        ranked, _ = ranked_candidates([*rows, oa], "2020-01-01", set())
        self.assertEqual(len(ranked), 1)
        self.assertEqual(ranked[0]["id"], oa["id"])
        self.assertEqual(ranked[0]["index_sources"], ["openalex", "semantic_scholar"])

    def test_s2_budget_resume_fetches_only_the_unsaved_page(self):
        anchor = {"title": "Anchor", "alternative_titles": [], "dois": ["10.1234/anchor"], "arxiv": []}
        first = {"paperId": "a" * 40, "title": "First citing article"}
        second = {"paperId": "b" * 40, "title": "Second citing article"}
        replies = [{"title": "Anchor", "paperId": "c" * 40, "externalIds": {"DOI": "10.1234/anchor"}},
                   {"data": [{"citingPaper": first, "contexts": ["first fragment"]}], "next": 100},
                   BudgetExceeded("page budget")]
        client = Mock()
        client.get.side_effect = [Mock(body=json.dumps(reply).encode()) if isinstance(reply, dict) else reply
                                  for reply in replies]
        with tempfile.TemporaryDirectory() as tmp, patch("agent.survey_sources.s2_headers", return_value=None):
            with self.assertRaisesRegex(BudgetExceeded, "page budget"):
                s2_citing_pool(client, Path(tmp), "W101", anchor)
            resumed = Mock()
            resumed.get.return_value = Mock(body=json.dumps(
                {"data": [{"citingPaper": second, "contexts": ["second fragment"]}]}).encode())
            edges, coverage = s2_citing_pool(resumed, Path(tmp), "W101", anchor)
        resumed.get.assert_called_once()
        self.assertIn("offset=100", resumed.get.call_args.args[0])
        self.assertEqual(coverage["status"], "COMPLETE")
        self.assertEqual([edge["contexts"] for edge in edges], [["first fragment"], ["second fragment"]])

    def test_fulltext_route_allowlist_and_order(self):
        work = {"id": "https://openalex.org/W300", "display_name": "Citation Article", "doi": "10.18653/example",
                "locations": [{"pdf_url": "https://arxiv.org/pdf/2401.00001"}]}
        client = Mock()
        client.get.return_value = Mock(status=202, body=b"", url="https://example.org")
        result = retrieve(client, {"work": work}, None, source_order=["arXiv", "ACL"])
        self.assertEqual([r["source"] for r in result["attempts"]], ["arXiv", "ACL"])
        result = retrieve(client, {"work": work}, None, source_order=[])
        self.assertEqual(result["reason"], "NO_PUBLIC_ROUTE")
        self.assertEqual(client.get.call_count, 2)
        with self.assertRaises(ValueError):
            source_settings({"citation_indexes": ["other"]})
