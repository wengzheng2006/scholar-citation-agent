import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent.auto_prominence import verify
from agent.field_roster import ASSET_DIR, FIELD_FILES, roster_digest
from agent.profile_review import decode_profile
from agent.prominence_candidates import ORDER, generate, load_rules, openalex_observations
from agent.prominence_directories import rows
from agent.roster_import import anthology


class LocalProminenceTest(unittest.TestCase):
    def test_positive_cohort_survives_small_review_and_audit_budget(self):
        def observations(pid, authors):
            return list(openalex_observations("W1", {
                "id": pid, "display_name": "Paper " + pid,
                "authorships": [{"author": {"id": f"A{i}", "display_name": f"Author {i}"}}
                                for i in authors]}, "index.json"))
        observations = observations("W2", range(1, 105)) + observations("W3", [105, 106])
        rules = dict(review_budget=1, audit_slots=1, seed="seed", priority_order=ORDER, field_honors="honors.json")
        people = generate(observations, rules, {}, {}, {("W1", "W2"): ["D-1"]}, excluded={"A104"})
        selected = [r for r in people if r["queue"]["status"] == "PENDING"]
        self.assertEqual({r["id"] for r in selected if r["automatic"]["citation_leads"]},
                         {f"A{i}" for i in range(1, 104)})
        self.assertEqual(len(selected), 104)
        self.assertNotIn("A104", {r["id"] for r in people})
        del rules["field_honors"]
        old = generate(observations, rules, {}, {}, {("W1", "W2"): ["D-1"]})
        self.assertEqual(sum(r["queue"]["status"] == "PENDING" for r in old), 1)

    def test_project_roster_is_self_contained_and_manual_entries_are_read_only(self):
        with tempfile.TemporaryDirectory() as tmp, patch("socket.getaddrinfo", side_effect=AssertionError("network")):
            folder = Path(tmp)
            config = folder / "survey-rules.json"
            config.write_bytes((ASSET_DIR / config.name).read_bytes())
            settings = json.loads(config.read_bytes())
            for key in FIELD_FILES:
                filename = settings[key]
                (folder / filename).write_bytes((ASSET_DIR / filename).read_bytes())
            manual = folder / settings["manual_honors"]
            manual.write_text('{"entries": []}', encoding="utf8")
            before = roster_digest(config)
            _, _, snapshots, _ = load_rules(config)
            self.assertNotIn("manual_honors", {s["label"] for s in snapshots})
            row = dict(name="Jordan Example", aliases=["乔丹示例"], field="语音", label="ISCA_FELLOW",
                       id="A12345678", orcid="0000-0000-0000-000X", url="https://example.org/fellows",
                       quote="Jordan Example", captured_on="2026-12-11")
            manual.write_text(json.dumps({"entries": [row]}), encoding="utf8")
            after = roster_digest(config)
            self.assertNotEqual(before, after)
            _, index, snapshots, _ = load_rules(config)
            for name in ("id:A12345678", "orcid:0000-0000-0000-000X", "field:example jordan", "field:乔丹示例"):
                self.assertIn(row, index[name])
            self.assertEqual(roster_digest(config), after)
            self.assertEqual(next(s["entry_count"] for s in snapshots if s["label"] == "manual_honors"), 1)

    def test_bad_manual_entry_identifies_file_row_and_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rules = folder / "rules.json"
            rules.write_text(json.dumps(dict(manual_honors="personal.json", seed="s",
                                             audit_slots=0, review_budget=1, rosters=[])))
            row = dict(name="Jordan Example", field="NLP", label="ACL_FELLOW",
                       url="https://example.org/fellows", quote="Jordan Example", captured_on="2026-12-11")
            for field, value in (("aliases", "Jordan"), ("captured_on", "2026-02-29"),
                                 ("url", "https://"), ("orcid", "bad"), ("quote", "")):
                rows = [row, {**row, field: value}]
                (folder / "personal.json").write_text(json.dumps({"entries": rows}))
                with self.assertRaisesRegex(ValueError, "personal.json 第 2 条.*" + field):
                    load_rules(rules)

    def test_refresh_invalidates_prior_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            rules = Path(tmp) / "rules.json"
            supplement = Path(tmp) / "supplement.json"
            rules.write_text(json.dumps({"field_supplement": supplement.name}))
            supplement.write_text("[]")
            before = roster_digest(rules)
            supplement.write_text('[{"year": 2025}]')
            self.assertNotEqual(before, roster_digest(rules))

    def test_unmatched_positive_authors_are_reviewed_without_web_lookup(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            settings = dict(field_supplement="local.json", seed="seed", review_budget=0,
                            automatic_review_budget=120, audit_slots=0, priority_order=ORDER)
            paper = {"id": "W2", "display_name": "A paper", "authorships": [
                {"author": {"id": f"A{i}", "display_name": f"Author {i}"}} for i in range(1, 104)]}
            authors = generate(openalex_observations("W1", paper, "index.json"),
                               settings, {}, {}, {("W1", "W2"): ["D-1"]})
            linked = [{"id": "D-1", "anchor_key": "W1", "work_id": "W2", "nature": ["ADOPT"],
                       "review_status": "MODEL_CLASSIFIED", "positive_for_report": True,
                       "attribution": "ATTRIBUTED", "verifiability": "FULLTEXT",
                       "evidence": {"quote": "We adopt the method [1].", "marker": "[1]",
                                    "ref_entries": ["[1] Method"], "location": {"paragraph_number": 1}}}]
            with patch("socket.getaddrinfo", side_effect=AssertionError("network lookup")), \
                    patch("agent.auto_prominence.CitationClassifier.classify") as model:
                model.return_value = dict(level="U", reason="Missing evidence", papers=[], claims=[])
                reviews, attempts = verify(work, work, authors, linked, settings, None)
            self.assertEqual(model.call_count, 103)
            self.assertEqual(reviews, [])
            self.assertEqual(len(attempts), 103)
            self.assertTrue(all(a["outcome"] == "NO_MATCH" for a in attempts))
            self.assertFalse((work / "author-search.jsonl").exists())

    def test_anthology_keeps_affiliations_separate_and_skips_unawarded_papers(self):
        xml = """<collection id="2025.acl"><volume id="long"><paper id="12">
        <title>Paper <fixed-case>ABC</fixed-case></title><award name="Best Paper"/>
        <author id="a" orcid="0000-0002-5599-8707"><first>A</first><last>Lee</last>
        <affiliation>Lab A</affiliation></author>
        <author id="b"><first>B</first><last>Lee</last><affiliation>Lab B</affiliation></author>
        </paper><paper id="13"><title>Other</title><author><last>Lee</last></author></paper>
        </volume></collection>"""
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "test.xml"
            f.write_text(xml)
            url = "https://aclanthology.org/2025.acl-long.13/"
            first, second = anthology(f, {url: {"title": "Wrong paper"}})
            self.assertEqual(first["quote"], "Paper ABC")
            self.assertEqual(first["orcid"], "0000-0002-5599-8707")
            self.assertEqual((second["name"], second["affiliation"]), ("B Lee", "Lab B"))

    def test_model_cannot_invent_proof_or_reassign_metrics(self):
        item = {"papers": [{}], "sources": [{"label": "RESEARCH_METRICS", "quote": "h=90"}]}
        for level, i in [("A", 0), ("C", -1), ("C", 1), ("C", True)]:
            result = dict(level=level, papers=[0], claims=[dict(source=i, label="RESEARCH_METRICS", quote="h=90")],
                          reason="text")
            with self.assertRaises(ValueError):
                decode_profile(json.dumps(result), item)

    def test_directory_entries_keep_their_own_affiliation(self):
        html = "<h2>Elected in 2019</h2><p>J Lee, <em>Lab A</em><br>S Lee, <em>Lab B</em></p>"
        self.assertEqual([(r["name"], r["affiliation"]) for r in rows("AAAI_FELLOW", html)],
                         [("J Lee", "Lab A"), ("S Lee", "Lab B")])
        html = "<table><tr><td>2020</td><td>J Lee, PhD</td><td>Lab C</td></tr></table>"
        self.assertEqual([r["name"] for r in rows("AIMBE_FELLOW", html)], ["J Lee"])
