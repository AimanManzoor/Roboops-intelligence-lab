import json
import math
import subprocess
import sys

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# Generate fresh benchmark results
subprocess.run(
    [sys.executable, "src/onnx_benchmark.py"],
    check=True
)

df = pd.read_csv(
    "data/processed/onnx_benchmark.csv"
)

row = df.iloc[0]

# Research quality criteria
MIN_AGREEMENT = 100.0

checks = {
    "prediction_parity":
        bool(row["prediction_agreement_pct"] >= MIN_AGREEMENT),

    "valid_sklearn_latency":
        math.isfinite(row["sklearn_latency_ms"])
        and row["sklearn_latency_ms"] > 0,

    "valid_onnx_latency":
        math.isfinite(row["onnx_latency_ms"])
        and row["onnx_latency_ms"] > 0,

    "valid_model_size":
        math.isfinite(row["onnx_model_size_kb"])
        and row["onnx_model_size_kb"] > 0,

    "model_exists":
        Path("models/isolation_forest.onnx").is_file(),

    "feature_schema_exists":
        Path("models/feature_schema.json").is_file(),

    "evaluation_records_available":
        bool(row["records"] > 0)
}

# Normalize NumPy/pandas boolean scalars before JSON serialization.
checks = {key: bool(value) for key, value in checks.items()}

passed = all(checks.values())

report = {
    "status": "PASS" if passed else "FAIL",
    "checks": checks,
    "minimum_agreement_pct": MIN_AGREEMENT,
    "prediction_agreement_pct":
        float(row["prediction_agreement_pct"]),
    "speedup": float(row["speedup"])
}

with open(
    "data/processed/onnx_quality_report.json", "w",
    encoding="utf-8"
) as file:

    json.dump(report, file, indent=2)

print("\n--- MODEL QUALITY GATE ---")

for check, result in checks.items():
    print(check, ":", "PASS" if result else "FAIL")

print("\nOverall status:", report["status"])

# Visualization
output = Path("docs/onnx")
output.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.bar(
    ["Scikit-learn", "ONNX Runtime"],
    [
        row["sklearn_latency_ms"],
        row["onnx_latency_ms"]
    ],
    color=["#2563EB", "#0D9488"]
)

ax.bar_label(bars, fmt="%.4f")

ax.set_ylabel("Batch latency per record (ms)")
ax.set_title("RoboOps | Portable Inference Benchmark")

plt.tight_layout()

plt.savefig(
    output / "onnx_performance.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

if not passed:
    raise SystemExit("Quality gate failed.")
