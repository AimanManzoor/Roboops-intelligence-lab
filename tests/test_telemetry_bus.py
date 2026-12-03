import subprocess
import sys
import unittest

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestTelemetryBus(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "src/telemetry_bus.py")
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30
        )

        cls.metrics = {}

        for line in cls.result.stdout.splitlines():

            key, separator, value = line.partition(":")

            if separator and value.strip().isdigit():

                cls.metrics[key.strip()] = int(
                    value.strip()
                )

    def test_successful_execution(self):

        self.assertEqual(
            self.result.returncode,
            0,
            self.result.stderr
        )

    def test_messages_received(self):

        self.assertEqual(
            self.metrics["received"], 200
        )

    def test_message_accounting(self):

        accounted_for = (
            self.metrics["processed"]
            + self.metrics["warmup"]
            + self.metrics["abstained"]
        )

        self.assertEqual(
            accounted_for,
            self.metrics["received"]
        )

    def test_missing_data_handling(self):

        self.assertEqual(
            self.metrics["abstained"], 1
        )

    def test_buffer_recovery(self):

        self.assertEqual(
            self.metrics["warmup"], 58
        )

        self.assertEqual(
            self.metrics["processed"], 141
        )


if __name__ == "__main__":
    unittest.main()
