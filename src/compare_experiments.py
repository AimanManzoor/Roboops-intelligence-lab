import json
from pathlib import Path

import pandas as pd

INPUT = Path("data/processed/experiments.jsonl")
OUTPUT = Path("data/processed/experiment_comparison.csv")

rows = []

with INPUT.open() as file:
    for line in file:
        experiment = json.loads(line)

        for result in experiment["results"]:
            rows.append({
                "experiment_id": experiment["experiment_id"],
                "timestamp": experiment["timestamp"],
                "dataset_hash": experiment["dataset_hash"],
                "git_commit": experiment["git_commit"],
                **result
            })

df = pd.DataFrame(rows)

if df.empty:
    raise RuntimeError("No experiments available.")

# Compare configurations within the latest experiment
latest = df.sort_values("timestamp").iloc[-1]

comparison = df[
    df["experiment_id"] == latest["experiment_id"]
].copy()

# Identify Pareto-optimal configurations
def is_dominated(row):

    better_or_equal = (
        (comparison["stability"] >= row["stability"])
        & (comparison["latency_ms"] <= row["latency_ms"])
        & (comparison["model_size_kb"] <= row["model_size_kb"])
    )

    strictly_better = (
        (comparison["stability"] > row["stability"])
        | (comparison["latency_ms"] < row["latency_ms"])
        | (comparison["model_size_kb"] < row["model_size_kb"])
    )

    return (better_or_equal & strictly_better).any()


comparison["pareto_optimal"] = [
    not is_dominated(row)
    for _, row in comparison.iterrows()
]

comparison.to_csv(OUTPUT, index=False)

columns = [
    "trees",
    "stability",
    "latency_ms",
    "model_size_kb",
    "pareto_optimal"
]

print("\n--- MODEL COMPARISON ---")
print(comparison[columns].round(4).to_string(index=False))

print("\n--- EFFICIENT MODEL CANDIDATES ---")
print(
    comparison.loc[
        comparison["pareto_optimal"], columns
    ].round(4).to_string(index=False)
)
