import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.onnx_replay import compare_predictions, load_holdout


class FakeSession:
    def get_inputs(self):
        return [
            SimpleNamespace(
                name="features", type="tensor(float)", shape=[None, 2]
            )
        ]

    def get_outputs(self):
        return [SimpleNamespace(name="label")]

    def run(self, outputs, feed):
        values = feed["features"]
        if not np.isfinite(values).all():
            raise AssertionError("Invalid features reached inference.")
        return [np.where(values[:, 0] < 0, -1, 1)]


class TestONNXReplay(unittest.TestCase):
    def test_holdout_is_chronological_and_uses_model_feature_order(self):
        frame = pd.DataFrame({
            "timestamp": list(range(200))[::-1],
            "a": [1] * 200,
            "b": list(range(200))[::-1],
        })

        with patch("src.onnx_replay.pd.read_parquet", return_value=frame):
            timestamps, values = load_holdout(
                Path("fixture.parquet"), ["b", "a"]
            )

        self.assertEqual(timestamps.tolist(), list(range(189, 200)))
        self.assertEqual(values.dtype, np.float32)
        np.testing.assert_array_equal(values[0], [189, 1])

    def test_batch_and_replay_agree_and_invalid_row_abstains(self):
        values = np.array([[3, 5], [np.nan, 5], [-2, 5]], dtype=np.float32)
        report = compare_predictions(
            FakeSession(), pd.Series([0, 1, 2]), values
        )

        self.assertEqual(
            report["status"].tolist(), ["NORMAL", "ABSTAIN", "FLAGGED"]
        )
        self.assertTrue(pd.isna(report.loc[1, "replay_label"]))
        self.assertEqual(report["replay_label"].dropna().tolist(), [1, -1])
        pd.testing.assert_series_equal(
            report["batch_label"], report["replay_label"], check_names=False
        )

    def test_model_feature_width_mismatch_fails(self):
        values = np.ones((2, 3), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "Model expects 2 features"):
            compare_predictions(FakeSession(), pd.Series([0, 1]), values)
