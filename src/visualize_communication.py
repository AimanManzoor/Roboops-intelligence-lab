from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(
    "data/processed/communication_benchmark.csv"
)

# Validate experiment results
assert len(df) == 20, "Incomplete experiments"

assert df["messages_received"].eq(200).all(), \
    "Unexpected message count"

assert df["processed"].eq(141).all(), \
    "Unexpected processed count"

assert df["abstained"].eq(1).all(), \
    "Unexpected abstention count"

assert (
    df["peak_queue_size"] <= df["queue_capacity"]
).all(), "Queue capacity exceeded"

assert np.isfinite(
    df["messages_per_second"]
).all(), "Invalid throughput"

summary = df.groupby("queue_capacity").median(
    numeric_only=True
).reset_index()

output = Path("docs/communication")
output.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(1, 3, figsize=(17, 5))

metrics = [
    (
        "messages_per_second",
        "Message Throughput",
        "Messages / second"
    ),
    (
        "p95_publisher_wait_ms",
        "P95 Publisher Wait",
        "Milliseconds"
    ),
    (
        "peak_utilization_pct",
        "Peak Queue Utilization",
        "Percentage"
    )
]

colors = ["#2563EB", "#0D9488", "#7C3AED"]

for ax, (column, title, ylabel), color in zip(
    axes, metrics, colors
):

    ax.bar(
        summary["queue_capacity"].astype(str),
        summary[column],
        color=color
    )

    ax.set_title(title)
    ax.set_xlabel("Queue Capacity")
    ax.set_ylabel(ylabel)

fig.suptitle(
    "RoboOps | Communication Performance Benchmark",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    output / "communication_performance.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("\n--- BENCHMARK VALIDATION PASSED ---")

print(summary.round(4).to_string(index=False))

print("Visualization generated successfully.")
