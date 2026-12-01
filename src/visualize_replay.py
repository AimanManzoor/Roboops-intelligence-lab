from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(
    "data/processed/telemetry_replay.csv"
)

output = Path("docs/replay")
output.mkdir(parents=True, exist_ok=True)

scored = df[df["status"].isin(["NORMAL", "FLAGGED"])]

latency = scored["latency_ms"].dropna()

if latency.empty:
    raise RuntimeError("No scored observations available.")

p50 = latency.quantile(0.50)
p95 = latency.quantile(0.95)
p99 = latency.quantile(0.99)

statuses = df["status"].value_counts().reindex(
    ["NORMAL", "FLAGGED", "ABSTAIN"],
    fill_value=0
)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Model output distribution
axes[0].bar(
    statuses.index,
    statuses.values,
    color=["#0D9488", "#F59E0B", "#64748B"]
)

axes[0].set_title("Model Output Distribution")
axes[0].set_ylabel("Observations")

# Processing latency distribution
axes[1].hist(
    latency,
    bins=30,
    color="#2563EB"
)

axes[1].set_title("Processing Latency")
axes[1].set_xlabel("Milliseconds")

# Latency percentiles
bars = axes[2].bar(
    ["P50", "P95", "P99"],
    [p50, p95, p99],
    color="#7C3AED"
)

axes[2].bar_label(bars, fmt="%.2f")
axes[2].set_title("Latency Percentiles")
axes[2].set_ylabel("Milliseconds")

fig.suptitle(
    "RoboOps | Streaming Inference Observability",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    output / "streaming_performance.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("\n--- STREAMING PERFORMANCE ---")
print("Scored observations:", len(scored))
print("P50 latency:", round(p50, 3))
print("P95 latency:", round(p95, 3))
print("P99 latency:", round(p99, 3))
print("Visualization generated.")
