import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agent.call_budget import BudgetExceeded
from agent.llm.anchored import window
from agent.llm.fragment_screen import decode, requests_for
from agent.llm.survey_citation import SurveyCitationClassifier
from agent.positive_discovery import (add_named_support, discover, fragment_inputs, keyword_hits, rank_papers,
                                      rank_paragraphs, scan_batches, screened_candidates, screening_rank)


class PositiveDiscoveryTest(unittest.TestCase):
    def test_only_fragment_positive_candidates_enter_the_download_queue(self):
        verdicts = {
            ("W10", "W1"): {"verdict": "NEEDS_MORE_CONTEXT"},
            ("W10", "W2"): {"verdict": "BACKGROUND_ONLY"},
            ("W10", "W3"): {"verdict": "FRAGMENT_POSITIVE", "evidence": {"quote": "We use the methodology."}},
            ("W10", "W4"): {"verdict": "NON_POSITIVE_IN_FRAGMENTS"},
            ("W10", "W5"): {"verdict": "NO_CONTEXT"},
        }
        ranking = [{"anchor_key": "W10", "work": {"id": pid}, "screening_level": "B", "discovery_rank": i}
                   for i, (_, pid) in enumerate(verdicts, 1)]
        accepted, = screened_candidates(ranking, verdicts)
        self.assertEqual(accepted["work"]["id"], "W3")
        self.assertEqual(accepted["fragment_quote"], "We use the methodology.")

    def test_screened_quote_prioritizes_a_matching_pdf_passage(self):
        def job(pid, text, number):
            return ({"id": pid}, {"quote": text, "context": text,
                                  "target": {"paragraph_number": number, "marker_char_start": 1}}, [])

        jobs = [job("keyword-rich", "We adopt and extend the model on the official benchmark.", 1),
                job("pdf-match", "The earlier setting [7] held for the evalua-\ntions.", 2)]
        selected, = rank_paragraphs(jobs, 1, fragment_quote="The earlier setting [15] held for the evaluations.")
        self.assertEqual(selected[1], "pdf-match")
        unmatched, = rank_paragraphs(jobs, 1, fragment_quote="This quote does not appear in the PDF.")
        self.assertEqual(unmatched[1], "keyword-rich")

    def test_context_and_screening_budget_pauses_preserve_published_results(self):
        representative = {"key": "W10", "anchor": {"title": "Anchor", "dois": [], "arxiv": []},
                          "publication_date": "2024-01-01"}
        selection = {"teacher": {}, "selected": [], "representatives": [representative]}
        budget = Mock()
        budget.intervals.side_effect = lambda defaults: defaults
        with TemporaryDirectory(dir=Path.cwd()) as tmp:
            root = Path(tmp)
            work = root / "W-09"
            output = work / "discovery"
            output.mkdir(parents=True)
            (work / "selection.json").write_text(json.dumps(selection), encoding="utf-8")
            args = SimpleNamespace(survey_run=root, output=output, per_work=3, paragraphs=2,
                                   contexts=[], live_contexts=True, expect=[])
            published = ("evidence-table.jsonl", "positive-evidence.jsonl", "coverage.json",
                         "acquisition.json", "fragment-screening.jsonl", "screened-queue.json")
            for name in published:
                (output / name).write_bytes(b"previously published result\n")
            with patch("agent.positive_discovery.s2_citing_pool", side_effect=BudgetExceeded("http budget")) as fetch:
                with self.assertRaisesRegex(BudgetExceeded, "http budget"):
                    discover(args, budget=budget)
                self.assertFalse(fetch.call_args.kwargs.get("partial", False))
            self.assertFalse((output / "ranking-state.json").exists())

            paper = {"paper_id": "W20", "title": "Citing work", "fragments": {"F1": "Evidence"}}
            verdicts = {("W10", "W20"): {"verdict": "BUDGET_LIMIT", "reason": "model budget"}}
            with (patch("agent.positive_discovery.s2_citing_pool", return_value=([], {})),
                  patch("agent.positive_discovery.paper_pool", return_value=[]),
                  patch("agent.positive_discovery.fragment_inputs", return_value={"W10": ({}, [paper])}),
                  patch("agent.positive_discovery.screen", return_value=(verdicts, True)),
                  patch("agent.positive_discovery.scan_batches") as scan):
                with self.assertRaisesRegex(BudgetExceeded, "model budget"):
                    discover(args, budget=budget)
                scan.assert_not_called()
            for name in published:
                self.assertEqual((output / name).read_bytes(), b"previously published result\n")
            self.assertTrue((output / "fragment-screening-progress.jsonl").is_file())

    def test_fragments_stay_together_and_do_not_cross_targets(self):
        rep = {"key": "W10", "anchor": {"dois": [], "arxiv": []}, "publication_date": "2024-01-01"}
        row = {"work": {"id": "W2", "display_name": "Citing work", "identity_keys": ["10.1/test"]}}
        source = {"paperId": "s2id", "title": "Different version", "externalIds": {"DOI": "10.1/test"}}
        inputs = fragment_inputs({"W10": [row]}, {"W10": rep}, [
            {"anchor": "W10", "citing": source, "contexts": ["Background", "Explicit use", "Background"]},
            {"anchor": "W11", "citing": source, "contexts": ["Different target"]}])
        target, papers = inputs["W10"]
        request, = requests_for(target, papers)
        self.assertEqual(request["papers"][0]["fragments"], {"F1": "Background", "F2": "Explicit use"})

    def test_fragment_gate_requires_complete_checks_and_bound_verbatim_evidence(self):
        item = {"papers": [{"paper_id": "W1", "fragments": {"F1": "Prior work", "F2": "We use the method."}},
                           {"paper_id": "W2", "fragments": {"F1": "Related work only."}}]}
        evidence = {"fragment_id": "F2", "label": "ADOPT", "quote": "We use the method.", "binding": "目标方法"}
        admitted = {"paper_id": "W1", "fragment_statuses": {"F1": "BACKGROUND", "F2": "POSITIVE"},
                    "reason": "明确采用", "evidence": evidence}
        deferred = {"paper_id": "W2", "fragment_statuses": {"F1": "BACKGROUND"}, "reason": "背景", "evidence": None}
        decisions = decode(json.dumps({"papers": [admitted, deferred]}), item)
        self.assertEqual([d["verdict"] for d in decisions.values()], ["FRAGMENT_POSITIVE", "BACKGROUND_ONLY"])
        admitted["fragment_statuses"]["F2"] = "ADOPT"
        recovered = decode(json.dumps({"papers": [admitted, deferred]}), item)
        self.assertEqual(recovered["W1"]["fragment_statuses"]["F2"], "POSITIVE")
        invalid = [{"fragment_statuses": {"F2": "POSITIVE"}},
                   {"evidence": {**evidence, "quote": "Related work only."}},
                   {"evidence": {**evidence, "fragment_id": "F1"}}]
        for fields in invalid:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                decode(json.dumps({"papers": [{**admitted, **fields}, deferred]}), item)

    def test_batches_reduce_to_one_when_one_confirmed_paper_is_missing(self):
        ranking = [{"id": f"W{i}", "screening_level": "B"} for i in range(1, 9)]
        called = []

        def inspect(key, batch, previous):
            called.append(len(batch))
            return {"decisions": [
                {"work_id": row["id"], "automatic": {"attribution": "ATTRIBUTED", "uses": [{"label": "ADOPT"}]}}
                for row in batch if row["id"] != "W5"], "paused": False}

        with TemporaryDirectory(dir=Path.cwd()) as tmp:
            _, cursors, stops = scan_batches({"W10": ranking}, {"W10": 5}, 8, Path(tmp), inspect)
        self.assertEqual(called, [3, 2, 1])
        self.assertEqual(cursors["W10"], 6)
        self.assertEqual(stops["W10"], "QUOTA_REACHED")

    def test_batches_count_papers_and_stop_each_anchor_at_its_own_quota(self):
        def inspect(key, batch, previous):
            ids = [row["id"] for row in batch]
            scanned.append((key, ids))
            return {"decisions": [
                {"work_id": wid, "automatic": {"attribution": "ATTRIBUTED", "uses": [{"label": "ADOPT"}]}}
                for wid in ids if wid in {"W2", "W4"} for _ in range(2)], "paused": False}

        scanned = []
        ranking = {"W10": [{"id": f"W{i}", "screening_level": level}
                           for i, level in enumerate(("S", "A", "A", "B", "C"), 1)],
                   "W20": [{"id": "W6", "screening_level": "U"}]}
        with TemporaryDirectory(dir=Path.cwd()) as tmp:
            history, cursors, stops = scan_batches(ranking, {"W10": 2, "W20": 1}, 8, Path(tmp), inspect)
        self.assertEqual(scanned, [("W10", ["W1"]), ("W20", ["W6"]), ("W10", ["W2", "W3"]), ("W10", ["W4"])])
        self.assertEqual(stops, {"W10": "QUOTA_REACHED", "W20": "CANDIDATES_EXHAUSTED"})
        self.assertEqual(cursors, {"W10": 4, "W20": 1})
        self.assertEqual(len(history["W10"]), 3)

    def test_lower_level_sample_does_not_preempt_current_level(self):
        ranked = {"W10": [{"id": "W1", "screening_level": "A"},
                          {"id": "W2", "screening_level": "U", "positive_sample": True}]}
        positive = {"work_id": "W1", "automatic": {"attribution": "ATTRIBUTED", "uses": [{"label": "ADOPT"}]}}
        inspect = Mock(return_value={"decisions": [positive], "paused": False})
        with TemporaryDirectory(dir=Path.cwd()) as tmp:
            _, cursors, stops = scan_batches(ranked, {"W10": 1}, 8, Path(tmp), inspect)
        inspect.assert_called_once_with("W10", ranked["W10"][:1], {})
        self.assertEqual((cursors["W10"], stops["W10"]), (1, "QUOTA_REACHED"))

    def test_already_confirmed_sample_counts_when_its_tier_is_reached(self):
        ranking = {"W10": [{"id": "W1", "screening_level": "A"},
                           {"id": "W2", "screening_level": "B", "positive_sample": True},
                           {"id": "W3", "screening_level": "C"}, {"id": "W4", "screening_level": "U"}]}
        inspect = Mock(side_effect=[{"decisions": [], "paused": False},
                                    {"decisions": [], "eligible_sample_ids": ["W2"], "paused": False}])
        with TemporaryDirectory(dir=Path.cwd()) as tmp:
            _, cursors, stops = scan_batches(ranking, {"W10": 1}, 6, Path(tmp), inspect)
        self.assertEqual([rows[0]["screening_level"] for _, rows, _ in (c.args for c in inspect.call_args_list)], ["A", "B"])
        self.assertEqual((cursors["W10"], stops["W10"]), (2, "QUOTA_REACHED"))

    def test_candidate_tier_uses_roster_id_s2_byline_and_excludes_teacher(self):
        def row(pid, aid="", name=""):
            authors = [{"author": {"id": aid, "display_name": name}}] if aid else []
            return {"anchor_key": "W10", "work": {"id": pid, "display_name": pid, "authorships": authors},
                    "score": 1, "rank_in_pool": 1}

        roster = {"id:A1": [{"label": "IEEE_FELLOW"}], "id:A2": [{"label": "TURING_AWARD"}],
                  "field:lee pat": [{"label": "PAPER_AWARD"}]}
        edges = [{"anchor": "W10", "citing": {"paperId": "paper3", "title": "Third",
                                             "authors": [{"name": "Pat Lee", "authorId": "123"}]}}]
        ranked = screening_rank([row("W2", "A2", "Teacher"), row("paper3"), row("W1", "A1", "Different Alias")],
                                edges, {"field_honors": "sample.json"}, roster, {}, {"A2"})
        self.assertEqual([(x["work"]["id"], x["screening_level"]) for x in ranked],
                         [("W1", "A"), ("paper3", "B"), ("W2", "U")])

    def test_budget_pause_keeps_partial_results_and_resumes_at_unfinished_batch(self):
        first = {"work_id": "W1", "automatic": {"attribution": "ATTRIBUTED", "uses": [{"label": "ADOPT"}]}}
        partial = {"paused": True, "decisions": [first]}
        ranking = {"W10": [{"id": f"W{i}", "screening_level": level}
                           for i, level in enumerate(("A", "B", "U"), 1)]}
        targets = {"W10": 2}
        with TemporaryDirectory(dir=Path.cwd()) as tmp:
            folder = Path(tmp)
            history, cursors, stops = scan_batches(ranking, targets, 1, folder, Mock(return_value=partial))
            self.assertEqual(history["W10"][0]["decisions"], [first])
            self.assertEqual(cursors["W10"], 0)
            self.assertEqual(stops["W10"], "BUDGET_LIMIT")
            finish = Mock(side_effect=[{"paused": False, "decisions": [first]},
                                       {"paused": False, "decisions": [{**first, "work_id": "W2"}]}])
            _, cursors, stops = scan_batches(ranking, targets, 1, folder, finish)
            finish.assert_any_call("W10", ranking["W10"][:1], partial)
            self.assertEqual(finish.call_count, 2)
            self.assertEqual((cursors["W10"], stops["W10"]), (2, "QUOTA_REACHED"))
            skip = Mock(side_effect=AssertionError("completed batches must be reused"))
            scan_batches(ranking, targets, 1, folder, skip)
            skip.assert_not_called()

    def test_no_keyword_and_distinct_markers_fill_remaining_slots(self):
        texts = ["Following the setup from Zhou et al. (2024), we prompt the LLM to predict scores.",
                 "SciEval (Sun et al., 2024) uses the 10,704 multiple-choice items of its locally released test set.",
                 "We adopt LGESQL [5] as the base model."]
        jobs = []
        for i, text in enumerate(texts):
            item = {"quote": text, "context": text, "target": {"paragraph_number": i + 1, "marker_char_start": 1}}
            jobs.append(({"id": str(i)}, item, []))
        jobs.append(({"id": "3"}, {**jobs[2][1], "target": {"paragraph_number": 3, "marker_char_start": 30}}, []))
        self.assertEqual([r[1] for r in rank_paragraphs(jobs, 4)], ["2", "0", "1", "3"])
        neutral = {"quote": "Prior work [1].", "context": "Prior work [1].", "target": {"paragraph_number": 9}}
        jobs.insert(0, ({"id": "00"}, neutral, []))
        self.assertEqual([r[1] for r in rank_paragraphs(jobs, 3)], ["2", "0", "1"])
        self.assertIn("00", [r[1] for r in rank_paragraphs(jobs, 4)])

    def test_context_signals_promote_older_citing_work_and_preserve_sample_exclusion(self):
        representative = {"key": "W1", "publication_date": "2020-01-01",
                          "anchor": {"title": "A benchmark for scientific reasoning"}}
        lead = {"id": "W2", "publication_date": "2022-03-01", "display_name": "General evaluation",
                "identity_keys": ["W2", "target-doi"], "oa_hint": False}
        newer = {"id": "W3", "publication_date": "2025-03-01", "display_name": "A benchmark for scientific reasoning",
                 "identity_keys": ["W3"], "oa_hint": True}
        sampled = {**newer, "id": "W4", "identity_keys": ["W4", "sample-doi"]}
        leads = {"target-doi": {("adoption", "design")}, "W4": {("adoption", "extension", "praise")}}
        ranked = rank_papers([sampled, newer, lead], representative, leads, {"sample-doi"})
        self.assertEqual([row["work"]["id"] for row in ranked], ["W2", "W3"])
        self.assertEqual(ranked[0]["index_keyword_signals"], ["adoption", "design"])

    def test_keyword_search_reads_the_entire_anchored_paragraph(self):
        text = "The source is described in [12]. In our evaluation we used the official dataset."
        self.assertIn("resource", keyword_hits(text))
        target = {"paragraph_number": 7}
        base = {"id": "W2-01"}
        item = {"context": text, "quote": "The source is described in [12].", "target": target}
        same_paragraph = {"context": text, "quote": "In our evaluation we used the official dataset.", "target": target}
        jobs = [(base, item, []), ({"id": "W2-02"}, same_paragraph, []),
                ({"id": "W2-source"}, None, [])]
        proposal, = rank_paragraphs(jobs, 3)
        self.assertEqual(proposal[3][0]["id"], "W2-02")
        self.assertIn("adoption", proposal[2])

    def test_keyword_support_recovers_a_named_continuation_after_a_float(self):
        item = {"anchor": {"aliases": ["LGESQL"]}, "target": {"paragraph_number": 2}, "windows": []}
        pages = [
            {"paragraph_number": 1, "text": "We replace the encoder in AnotherSQL."},
            {"paragraph_number": 2, "text": "We choose LGESQL [5]."},
            {"paragraph_number": 3, "text": "Table 1. Hyperparameters."},
            {"paragraph_number": 4, "text": "We replace the original encoder in LGESQL with our method."},
        ]
        support, = add_named_support(item, pages)["windows"]
        self.assertEqual(support["text"], pages[-1]["text"])
        self.assertEqual(support["paragraph_number"], 4)
        pages.append({"paragraph_number": 5, "text": "LGESQL provides our initial representation."})
        self.assertEqual([w["paragraph_number"] for w in add_named_support(item, pages)["windows"]], [4, 5])

    def test_model_receives_full_untruncated_paragraph_when_requested(self):
        text = ("Context before the cited statement. " * 60) + "The method [12] was applied." + (" Further details." * 120)
        start = text.index("The method")
        target = window("T", text, start, start + len("The method [12] was applied."), 1, kind="target")
        with TemporaryDirectory() as temp:
            classifier = SurveyCitationClassifier(Path(temp))
            classifier.model = Mock()
            classifier.model.classify.return_value = {"next_action": "NONE"}
            classifier.classify({"target": target, "context": text, "windows": []}, [],
                                run_id="full", full_paragraph=True)
            self.assertEqual(classifier.model.classify.call_args.args[0]["windows"][0]["text"], text)
            classifier.classify({"target": target, "context": text, "windows": []}, [], run_id="sample")
            self.assertLess(len(classifier.model.classify.call_args.args[0]["windows"][0]["text"]), len(text))


if __name__ == "__main__":
    unittest.main()
