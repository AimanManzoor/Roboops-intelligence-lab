import unittest

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from sklearn.ensemble import IsolationForest
from skl2onnx import to_onnx

from src.onnx_replay import compare_predictions


class TestONNXRuntimeIntegration(unittest.TestCase):
    def test_exported_model_matches_sklearn_and_abstains(self):
        rng = np.random.default_rng(42)
        training = rng.normal(size=(256, 2)).astype(np.float32)

        model = IsolationForest(
            n_estimators=100,
            contamination=0.01,
            random_state=42,
            n_jobs=1,
        ).fit(training)

        exported = to_onnx(
            model, training[:1], target_opset={"": 18, "ai.onnx.ml": 3}
        )
        onnx.checker.check_model(exported)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            exported.SerializeToString(),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

        observations = np.array(
            [[0.0, 0.1], [np.nan, 0.0], [8.0, 8.0]], dtype=np.float32
        )
        report = compare_predictions(
            session, pd.Series([0, 1, 2]), observations
        )

        expected = model.predict(observations[[0, 2]])
        self.assertEqual(set(expected), {-1, 1})
        np.testing.assert_array_equal(
            report.loc[[0, 2], "batch_label"].to_numpy(dtype=int), expected
        )
        np.testing.assert_array_equal(
            report.loc[[0, 2], "replay_label"].to_numpy(dtype=int), expected
        )
        self.assertEqual(report.loc[1, "status"], "ABSTAIN")
        self.assertTrue(
            report.loc[1, ["batch_label", "replay_label"]].isna().all()
        )
