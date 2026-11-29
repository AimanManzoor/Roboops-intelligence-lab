from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(
    "data/processed/independent_evaluation.csv"
)

df = df.sort_values("flagged_percentage")

output = Path("docs/evaluation")
output.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(18, 9))

axes[0].barh(
    df["file"],
    df["flagged_percentage"],
    color="#2563EB"
)

axes[0].set_title("Flagged Observation Rates")
axes[0].set_xlabel("Flagged Observations (%)")

axes[1].barh(
    df["file"],
    df["mean_decision_score"],
    color="#0D9488"
)

axes[1].axvline(
    0,
    color="#DC2626",
    linestyle="--"
)

axes[1].set_title("Average Model Decision Score")
axes[1].set_xlabel("Isolation Forest Decision Score")
axes[1].tick_params(labelleft=False)

fig.suptitle(
    "RoboOps | Independent Model Evaluation",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    output / "independent_evaluation.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

total = df["observations"].sum()
flagged = df["flagged_observations"].sum()

print("\n--- EVALUATION SUMMARY ---")
print("Files evaluated:", len(df))
print("Total observations:", total)
print("Flagged observations:", flagged)
print("Overall flag rate:", round(flagged / total * 100, 2))
print("Visualization generated:", output)
