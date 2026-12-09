import json
import os
import time

import rclpy

from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from std_msgs.msg import String
from telemetry_contract import validate_message

TOTAL_MESSAGES = 20


class SensorPublisher(Node):

    def __init__(self):

        super().__init__("sensor_publisher")

        self.publisher = self.create_publisher(
            String,
            "/roboops/synthetic_sensor",
            10
        )

        self.count = 0
        self.required_subscribers = 2 if os.environ.get("ROBOOPS_RECORD_BAG") == "1" else 1

        self.timer = self.create_timer(
            0.5,
            self.publish_message
        )

    def publish_message(self):

        if self.count >= TOTAL_MESSAGES:
            return

        if self.publisher.get_subscription_count() < self.required_subscribers:
            return

        data = {
            "message_id": self.count,
            "source": "synthetic_sensor",
            "temperature_c": 24 + self.count * 0.1,
            "humidity_pct": 45.0
        }

        # Deliberately incomplete test message
        if self.count == 10:
            del data["humidity_pct"]

        message = String()
        message.data = json.dumps(data)

        self.publisher.publish(message)

        self.count += 1


class MonitoringSubscriber(Node):

    def __init__(self):

        super().__init__("monitoring_subscriber")

        self.accepted = 0
        self.rejected = 0
        self.received = 0

        self.subscription = self.create_subscription(
            String,
            "/roboops/synthetic_sensor",
            self.receive_message,
            10
        )

    def receive_message(self, message):

        self.received += 1

        try:

            data = json.loads(message.data)

            if not validate_message(data):
                raise ValueError("Invalid telemetry")

            self.accepted += 1

            self.get_logger().info(
                f"Accepted message {data['message_id']}"
            )

        except (ValueError, TypeError):

            self.rejected += 1

            self.get_logger().warning(
                "Rejected invalid message"
            )


def main():

    rclpy.init()

    publisher = SensorPublisher()
    subscriber = MonitoringSubscriber()

    executor = SingleThreadedExecutor()

    executor.add_node(publisher)
    executor.add_node(subscriber)

    deadline = time.monotonic() + 30
    passed = False

    try:

        while (
            subscriber.received < TOTAL_MESSAGES
            and time.monotonic() < deadline
            and rclpy.ok()
        ):

            executor.spin_once(timeout_sec=0.5)

        print("\n--- STRUCTURED TELEMETRY REPORT ---")

        print("Published:", publisher.count)
        print("Received:", subscriber.received)
        print("Accepted:", subscriber.accepted)
        print("Rejected:", subscriber.rejected)

        passed = (
            publisher.count == 20
            and subscriber.received == 20
            and subscriber.accepted == 19
            and subscriber.rejected == 1
        )

        print("Validation passed:", passed)

    finally:

        executor.shutdown()
        publisher.destroy_node()
        subscriber.destroy_node()
        rclpy.shutdown()

    if not passed:
        raise SystemExit("Validation failed.")


if __name__ == "__main__":
    main()
