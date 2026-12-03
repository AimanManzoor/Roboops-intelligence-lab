import unittest

import numpy as np

from src.stream_features import extract_features


class TestFaultTolerance(unittest.TestCase):

    def test_missing_measurements(self):

        history = [[1.0], [np.nan]]

        with self.assertRaises(ValueError):
            extract_features(history, ["sensor"])


    def test_infinite_measurements(self):

        history = [[1.0], [np.inf]]

        with self.assertRaises(ValueError):
            extract_features(history, ["sensor"])


    def test_schema_mismatch(self):

        history = [[1.0, 2.0], [3.0, 4.0]]

        with self.assertRaises(ValueError):
            extract_features(history, ["sensor"])


    def test_insufficient_history(self):

        with self.assertRaises(ValueError):
            extract_features([[1.0]], ["sensor"])


    def test_constant_sensor(self):

        history = np.full((30, 1), 5.0)

        result = extract_features(
            history, ["sensor"]
        )

        self.assertEqual(result["sensor_mean"], 5.0)
        self.assertEqual(result["sensor_std"], 0.0)
        self.assertEqual(result["sensor_range"], 0.0)
        self.assertEqual(result["sensor_change"], 0.0)


    def test_multiple_sensor_channels(self):

        history = np.array([
            [1.0, 10.0],
            [2.0, 20.0],
            [3.0, 30.0]
        ])

        result = extract_features(
            history, ["sensor_a", "sensor_b"]
        )

        self.assertAlmostEqual(
            result["sensor_a_mean"], 2.0
        )

        self.assertAlmostEqual(
            result["sensor_b_mean"], 20.0
        )

        self.assertTrue(
            np.isfinite(list(result.values())).all()
        )


if __name__ == "__main__":
    unittest.main()
