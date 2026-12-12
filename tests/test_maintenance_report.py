import json
import unittest
from pathlib import Path

from src.maintenance_report import build_report, validate_report


FIXTURE = Path(__file__).parent / "fixtures" / "maintenance_eval_cases.json"


class TestMaintenanceReport(unittest.TestCase):
    def test_labeled_cases(self):
        cases = json.loads(FIXTURE.read_text(encoding="utf-8"))
        self.assertEqual(len(cases), 3)
        for case in cases:
            with self.subTest(case=case["id"]):
                inputs = (case["summary"], case["metric"], case["notes"])
                self.assertEqual(build_report(*inputs), case["expected"])
                self.assertTrue(validate_report(case["expected"], *inputs))

    def test_validator_rejects_wrong_value_citation_or_extra_fields(self):
        summary = {"scored_rows": 1966}
        expected = build_report(summary, "scored_rows")
        for change in (
            {"value": 2100},
            {"evidence_id": "notes#/scored_rows"},
            {"extra": "unsupported"},
        ):
            with self.subTest(change=change):
                self.assertFalse(validate_report({**expected, **change}, summary, "scored_rows"))

    def test_invalid_authoritative_metrics_trigger_abstention(self):
        for metric, bad in (
            ("scored_rows", True),
            ("label_agreement_pct", 101),
            ("single_row_inference_p95_ms", float("inf")),
        ):
            with self.subTest(metric=metric):
                output = build_report({metric: bad}, metric, {metric: 0})
                self.assertEqual(output["status"], "insufficient_evidence")
                self.assertIsNone(output["value"])
