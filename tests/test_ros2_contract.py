import unittest

from ros2.telemetry_contract import validate_message


class TestTelemetryContract(unittest.TestCase):

    def setUp(self):

        self.message = {
            "message_id": 1,
            "source": "synthetic_sensor",
            "temperature_c": 24.5,
            "humidity_pct": 45.0
        }

    def test_valid_message(self):

        self.assertTrue(
            validate_message(self.message)
        )

    def test_missing_field(self):

        del self.message["humidity_pct"]

        self.assertFalse(
            validate_message(self.message)
        )

    def test_invalid_numeric_type(self):

        self.message["temperature_c"] = "unknown"

        self.assertFalse(
            validate_message(self.message)
        )

    def test_non_finite_value(self):

        self.message["temperature_c"] = float("nan")

        self.assertFalse(
            validate_message(self.message)
        )

    def test_invalid_humidity(self):

        self.message["humidity_pct"] = 150

        self.assertFalse(
            validate_message(self.message)
        )

    def test_invalid_message_id(self):

        self.message["message_id"] = -1

        self.assertFalse(
            validate_message(self.message)
        )

    def test_invalid_source(self):

        self.message["source"] = "unknown"

        self.assertFalse(
            validate_message(self.message)
        )


if __name__ == "__main__":
    unittest.main()
