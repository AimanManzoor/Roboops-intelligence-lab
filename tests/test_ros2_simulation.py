import subprocess
import unittest

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestROS2Simulation(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.result = subprocess.run(
            [
                "docker", "run", "--rm",
                "-e", "ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST",
                "-v", f"{ROOT / 'ros2'}:/workspace:ro",
                "ros:jazzy-ros-base",
                "python3",
                "/workspace/telemetry_simulator.py"
            ],
            capture_output=True,
            text=True,
            timeout=90
        )

    def test_successful_execution(self):

        self.assertEqual(
            self.result.returncode,
            0,
            self.result.stderr
        )

    def test_messages_published(self):

        self.assertIn(
            "Published: 20",
            self.result.stdout
        )

    def test_messages_received(self):

        self.assertIn(
            "Received: 20",
            self.result.stdout
        )

    def test_message_integrity(self):

        self.assertIn(
            "Message integrity: True",
            self.result.stdout
        )


if __name__ == "__main__":
    unittest.main()
