import time

import rclpy

from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from std_msgs.msg import Int32


TOTAL_MESSAGES = 20


class TelemetryPublisher(Node):

    def __init__(self):

        super().__init__("telemetry_publisher")

        self.publisher = self.create_publisher(
            Int32,
            "/roboops/simulated_telemetry",
            10
        )

        self.count = 0

        self.timer = self.create_timer(
            0.5,
            self.publish_message
        )

    def publish_message(self):

        if self.count >= TOTAL_MESSAGES:
            return

        if self.publisher.get_subscription_count() == 0:
            return

        message = Int32()
        message.data = self.count

        self.publisher.publish(message)

        self.get_logger().info(
            f"Published message: {message.data}"
        )

        self.count += 1


class MonitoringSubscriber(Node):

    def __init__(self):

        super().__init__("monitoring_subscriber")

        self.received = []

        self.subscription = self.create_subscription(
            Int32,
            "/roboops/simulated_telemetry",
            self.receive_message,
            10
        )

    def receive_message(self, message):

        self.received.append(message.data)

        self.get_logger().info(
            f"Received message: {message.data}"
        )


def main():

    rclpy.init()

    publisher = TelemetryPublisher()
    subscriber = MonitoringSubscriber()

    executor = SingleThreadedExecutor()

    executor.add_node(publisher)
    executor.add_node(subscriber)

    deadline = time.monotonic() + 30

    try:

        while (
            len(subscriber.received) < TOTAL_MESSAGES
            and time.monotonic() < deadline
            and rclpy.ok()
        ):

            executor.spin_once(timeout_sec=0.5)

        expected = list(range(TOTAL_MESSAGES))

        passed = subscriber.received == expected

        print("\n--- ROS 2 SIMULATION REPORT ---")

        print("Published:", publisher.count)
        print("Received:", len(subscriber.received))
        print("Message integrity:", passed)

    finally:

        executor.shutdown()

        publisher.destroy_node()
        subscriber.destroy_node()

        rclpy.shutdown()

    if not passed:
        raise SystemExit("Simulation validation failed.")


if __name__ == "__main__":
    main()
