import asyncio
from time import perf_counter
from pathlib import Path

import numpy as np
import pandas as pd

from telemetry_bus import publisher, subscriber


class MonitoredQueue(asyncio.Queue):

    def __init__(self, maxsize):

        super().__init__(maxsize=maxsize)

        self.peak_size = 0
        self.wait_times = []

    async def put(self, item):

        start = perf_counter()

        await super().put(item)

        elapsed = perf_counter() - start

        if item is not None:

            self.wait_times.append(elapsed * 1000)

            self.peak_size = max(
                self.peak_size,
                self.qsize()
            )


async def run_benchmark(capacity):

    queue = MonitoredQueue(maxsize=capacity)

    start = perf_counter()

    _, counts = await asyncio.gather(
        publisher(queue),
        subscriber(queue)
    )

    elapsed = perf_counter() - start

    return {
        "queue_capacity": capacity,
        "messages_received": counts["received"],
        "processed": counts["processed"],
        "abstained": counts["abstained"],
        "elapsed_seconds": elapsed,
        "messages_per_second":
            counts["received"] / elapsed,
        "peak_queue_size": queue.peak_size,
        "peak_utilization_pct":
            queue.peak_size / capacity * 100,
        "p95_publisher_wait_ms":
            np.percentile(queue.wait_times, 95)
    }


async def main():

    results = []

    for capacity in [16, 32, 64, 128]:

        for trial in range(5):

            result = await run_benchmark(capacity)

            result["trial"] = trial + 1

            results.append(result)

    df = pd.DataFrame(results)

    output = Path("data/processed")
    output.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        output / "communication_benchmark.csv",
        index=False
    )

    summary = df.groupby("queue_capacity").median(
        numeric_only=True
    )

    print("\n--- COMMUNICATION BENCHMARK ---")

    print(summary.round(4).to_string())

    print("\nBenchmark completed successfully.")


if __name__ == "__main__":
    asyncio.run(main())
