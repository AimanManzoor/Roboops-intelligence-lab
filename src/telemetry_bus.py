import asyncio
from collections import deque, Counter

import numpy as np

from stream_features import extract_features

WINDOW = 30
QUEUE_SIZE = 64
TOTAL_MESSAGES = 200


async def publisher(queue):

    rng = np.random.default_rng(42)

    for i in range(TOTAL_MESSAGES):

        message = {
            "id": i,
            "values": [
                float(rng.normal()),
                float(rng.normal())
            ]
        }

        # Simulate a missing measurement
        if i == 100:
            message["values"][0] = np.nan

        await queue.put(message)

    # Signal completion
    await queue.put(None)


async def subscriber(queue):

    buffer = deque(maxlen=WINDOW)

    counts = Counter()

    while True:

        message = await queue.get()

        if message is None:
            queue.task_done()
            break

        try:

            counts["received"] += 1

            values = np.asarray(
                message["values"], dtype=float
            )

            if not np.isfinite(values).all():

                buffer.clear()
                counts["abstained"] += 1

                continue

            buffer.append(values)

            if len(buffer) < WINDOW:

                counts["warmup"] += 1

                continue

            features = extract_features(
                buffer,
                ["sensor_a", "sensor_b"]
            )

            counts["processed"] += 1

        finally:

            queue.task_done()

    return counts


async def main():

    queue = asyncio.Queue(maxsize=QUEUE_SIZE)

    _, results = await asyncio.gather(
        publisher(queue),
        subscriber(queue)
    )

    print("\n--- TELEMETRY BUS SIMULATION ---")

    for key, value in results.items():
        print(f"{key}: {value}")

    print("Queue capacity:", QUEUE_SIZE)

    print("Simulation completed successfully.")


if __name__ == "__main__":
    asyncio.run(main())
