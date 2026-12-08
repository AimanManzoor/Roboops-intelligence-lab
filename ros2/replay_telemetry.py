"""Validate an offline recording made by the synthetic telemetry demo."""

import argparse
import json
from pathlib import Path

import rosbag2_py
from rclpy.serialization import deserialize_message
from std_msgs.msg import String

from telemetry_contract import validate_message


TOPIC = "/roboops/synthetic_sensor"
MESSAGE_TYPE = "std_msgs/msg/String"
EXPECTED_OUTCOMES = [(message_id, message_id != 10) for message_id in range(20)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path, help="Rosbag2 recording directory")
    args = parser.parse_args()

    if not (args.bag / "metadata.yaml").is_file():
        parser.error(f"Recording metadata not found in {args.bag}")

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(args.bag), storage_id=""),
        rosbag2_py.ConverterOptions("", ""),
    )

    topics = {item.name: item.type for item in reader.get_all_topics_and_types()}
    if topics.get(TOPIC) != MESSAGE_TYPE:
        raise SystemExit(f"Expected {TOPIC} with message type {MESSAGE_TYPE}")

    reader.set_filter(rosbag2_py.StorageFilter(topics=[TOPIC]))
    outcomes = []
    while reader.has_next():
        _, payload, _ = reader.read_next()
        message = deserialize_message(payload, String)
        try:
            data = json.loads(message.data)
        except ValueError:
            outcomes.append((None, False))
            continue

        message_id = data.get("message_id") if isinstance(data, dict) else None
        if type(message_id) is not int:
            message_id = None
        outcomes.append((message_id, validate_message(data)))

    accepted = sum(valid for _, valid in outcomes)
    print(f"Recorded messages: {len(outcomes)}")
    print(f"Accepted: {accepted}")
    print(f"Rejected: {len(outcomes) - accepted}")

    if outcomes != EXPECTED_OUTCOMES:
        raise SystemExit("Replay validation failed: message order or validation outcomes differ.")

    print("Replay validation passed.")


if __name__ == "__main__":
    main()
