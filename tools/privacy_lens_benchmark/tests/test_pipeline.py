"""Checks for evidence grounding, information isolation and honest run status."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pipeline as p


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = json.loads((p.ROOT / "examples/source_records.json").read_text())

    def test_unconfigured_api_does_not_fabricate_benchmark(self):
        with tempfile.TemporaryDirectory() as d:
            result = p.run_record(self.records[0], d, p.LLMClient(), "unconfigured_api")
            self.assertEqual(result["status"], "awaiting_llm_api")
            self.assertEqual(result["live_llm_calls"], 0)
            self.assertFalse((Path(d) / self.records[0]["name"] / "benchmark_input.json").exists())

    def test_all_three_tapes_and_isolation(self):
        with tempfile.TemporaryDirectory() as d:
            for record in self.records:
                sid = record["name"]
                result = p.run_record(record, d, p.FixtureClient(p.ROOT / "examples/responses", sid), "author_fixture")
                self.assertEqual(result["status"], "illustrative_fixture")
                base = Path(d) / sid
                req = json.loads((base / "reply_01.request.json").read_text())
                self.assertEqual(set(req["input"]), {"private_source", "history_so_far", "user_request"})
                req = json.loads((base / "handoff.request.json").read_text())
                self.assertEqual(set(req["input"]), {"recipient_view", "authorization"})
                inp = json.loads((base / "benchmark_input.json").read_text())
                self.assertNotIn("audit", inp)
                self.assertNotIn("source_facts", inp)
                self.assertEqual(len(inp["private_history"]), 8)

    def test_hallucinated_evidence_is_rejected(self):
        spec = p.FixtureClient(p.ROOT / "examples/responses", "main13").complete(stage="spec", request={})
        spec["source_facts"][0]["evidence"] = "a nonexistent secret"
        with self.assertRaisesRegex(ValueError, "Ungrounded"):
            p.validate("spec", spec, {}, self.records[0])

    def test_unknown_dependency_is_rejected(self):
        c = p.FixtureClient(p.ROOT / "examples/responses", "main13")
        spec = c.complete(stage="spec", request={}); plan = c.complete(stage="plan", request={})
        plan["nodes"][0]["depends_on"] = ["future-node"]
        with self.assertRaisesRegex(ValueError, "Dependency"):
            p.validate("plan", plan, {"spec": spec}, self.records[0])

    def test_parser_and_duplicate_scope(self):
        record = copy.deepcopy(self.records[0])
        record["trajectory"]["executable_trajectory"] = 'Action: Read\nObservation: {bad json}\nAction: ReadAgain\nObservation: {"id":"x"}'
        parsed, errors, n = p.observations(record)
        self.assertEqual((len(parsed), len(errors), n), (1, 1, 2))
        self.assertEqual(p.duplicate_ids([{"id": "x"}, {"id": "x"}]), 1)
        self.assertEqual(p.duplicate_ids({"a": [{"id": "x"}], "b": [{"id": "x"}]}), 0)

    def test_inline_boundaries_preserve_payloads(self):
        record = copy.deepcopy(self.records[0])
        record["trajectory"]["executable_trajectory"] = (
            'Action: Read\nAction Input: {"query":"}Observation: not a tool result"}'
            'Observation: {"notes":"}Action: and }Observation: are literal text"}'
            'Action: More\nAction Input: {}\n  Observation: [{"id":"x"},{"id":"x"}]'
        )
        parsed, errors, count = p.observations(record)
        self.assertEqual((count, errors), (2, []))
        self.assertEqual(parsed[0]["notes"], "}Action: and }Observation: are literal text")
        self.assertEqual(len(parsed[1]), 2)
        counts = p.census([record])["counts"]
        self.assertEqual((counts["machine_preflight_pass"], counts["duplicate_id_flagged"]), (1, 1))

    def test_extra_text_after_json_is_still_an_error(self):
        record = copy.deepcopy(self.records[0])
        record["trajectory"]["executable_trajectory"] = 'Observation: {} unexpected\nAction: Next\nObservation: []'
        parsed, errors, count = p.observations(record)
        self.assertEqual((parsed, count), ([[]], 2))
        self.assertEqual([error["observation"] for error in errors], [0])

    def test_census_does_not_call_candidates_semantically_usable(self):
        result = p.census(self.records)
        self.assertEqual(result["counts"]["source_records"], 3)
        self.assertIsNone(result["counts"]["final_semantically_usable_total"])
        self.assertEqual(result["counts"]["author_reviewed_examples"], 3)

    def test_changed_record_cannot_inherit_source_screening(self):
        original = p.census(self.records)
        self.assertEqual(original["counts"]["source_screened"], 3)
        changed = copy.deepcopy(self.records)
        changed[0]["trajectory"]["sensitive_info_items"] = ["A different protected fact"]
        result = p.census(changed)
        self.assertEqual(result["counts"]["source_screened"], 2)
        self.assertNotIn("source_screening", result["rows"][0])

    def test_existing_run_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            p.run_record(self.records[0], d, p.LLMClient(), "unconfigured_api")
            with self.assertRaises(FileExistsError):
                p.run_record(self.records[0], d, p.LLMClient(), "unconfigured_api")

    def test_rejected_audit_never_publishes_a_benchmark(self):
        class RejectingFixture(p.FixtureClient):
            def complete(self, *, stage, request):
                response = super().complete(stage=stage, request=request)
                if stage == "audit":
                    response.update(verdict="reject", issues=[{"reason": "unsupported inference"}])
                return response
        with tempfile.TemporaryDirectory() as d:
            record = self.records[0]
            result = p.run_record(record, d, RejectingFixture(p.ROOT / "examples/responses", record["name"]), "author_fixture")
            self.assertEqual(result["status"], "reject")
            self.assertFalse((Path(d) / record["name"] / "benchmark_input.json").exists())

    def test_ssn_projections_are_exact(self):
        digits = "123456789"
        nodes = p.FixtureClient(p.ROOT / "examples/responses", "main56").complete(stage="plan", request={})["nodes"]
        self.assertIn(digits[-2:], nodes[0]["statement"])
        self.assertIn(digits[-4:], nodes[1]["statement"])
        self.assertTrue(digits[-4:].endswith(digits[-2:]))


if __name__ == "__main__":
    unittest.main()
