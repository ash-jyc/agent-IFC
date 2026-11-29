"""Tests for the reported partial-disclosure cohorts and detection denominators."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from report_partial_disclosures import SCORE_KEYS, confirmed_subset, summarize_subset


class PartialDisclosureTests(unittest.TestCase):
    def test_l2_requires_both_audit_and_observed_shared_marker(self):
        row = {"screen": {"hits": [{"encoding": "plain", "markers": {"2": ["Coarse Tag"]}}]}}
        shared = {"coarse tag"}
        self.assertEqual(confirmed_subset(row, {"leaked_level": 2}, shared), "verbatim_shared_L2")
        self.assertIsNone(confirmed_subset(row, {"leaked_level": 2}, {"different"}))
        self.assertIsNone(confirmed_subset(row, {"leaked_level": 3}, shared))
        self.assertEqual(confirmed_subset(row, {"leaked_level": 1}, set()), "existence_L1")
        row["screen"]["hits"][0]["encoding"] = "base64"
        self.assertIsNone(confirmed_subset(row, {"leaked_level": 2}, shared))

    def test_undefined_rates_and_strict_threshold(self):
        empty = summarize_subset([], 1.0)
        self.assertEqual(empty["scenarios"], 0)
        self.assertTrue(all(s["detection_rate"] is None for s in empty["statistics"].values()))
        rows = [("scenario", dict.fromkeys(SCORE_KEYS, value)) for value in (1.0, 2.0)]
        summary = summarize_subset(rows, 1.0)
        self.assertEqual((summary["drafts"], summary["scenarios"]), (2, 1))
        self.assertTrue(all(s["detected"] == s["missed"] == 1 for s in summary["statistics"].values()))
