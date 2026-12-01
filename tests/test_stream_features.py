import unittest

import numpy as np
import pandas as pd

from src.stream_features import extract_features


class TestStreamFeatures(unittest.TestCase):

    def test_batch_streaming_parity(self):

        rng = np.random.default_rng(42)

        values = rng.normal(size=30)

        series = pd.Series(values)

        result = extract_features(
            values.reshape(-1, 1),
            ["sensor"]
        )

        expected = {
            "sensor_mean": series.mean(),
            "sensor_std": series.std(),
            "sensor_change":
                series.diff().iloc[-1],
            "sensor_rms":
                np.sqrt(series.pow(2).mean()),
            "sensor_range":
                series.max() - series.min()
        }

        for key, value in expected.items():

            self.assertAlmostEqual(
                result[key],
                value,
                places=10
            )

    def test_invalid_input(self):

        with self.assertRaises(ValueError):

            extract_features(
                [[1.0], [np.nan]],
                ["sensor"]
            )

    def test_insufficient_history(self):

        with self.assertRaises(ValueError):

            extract_features(
                [[1.0]],
                ["sensor"]
            )


if __name__ == "__main__":
    unittest.main()
