from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest

df = pd.read_parquet(
    "data/processed/training_features.parquet"
).sort_values("timestamp")

X = df.select_dtypes(include="number")

split = int(len(X) * 0.8)

train = X.iloc[:split]
validation = X.iloc[split + 29:]

model = IsolationForest(
    n_estimators=100,
    contamination=0.01,
    random_state=42,
    n_jobs=2
)

model.fit(train)

flags = model.predict(validation) == -1

# Robust historical baseline
median = train.median()

mad = (train - median).abs().median()

scale = (1.4826 * mad).replace(0, np.nan)

deviation = (
    (validation - median).abs() / scale
)

if not flags.any():
    raise RuntimeError("No flagged observations available.")

report = pd.DataFrame({
    "feature": X.columns,
    "flagged_median_deviation":
        deviation.loc[flags].median().values,
    "unflagged_median_deviation":
        deviation.loc[~flags].median().values
})

report["deviation_difference"] = (
    report["flagged_median_deviation"]
    - report["unflagged_median_deviation"]
)

report = report.dropna().sort_values(
    "deviation_difference",
    ascending=False
)

report.to_csv(
    "data/processed/diagnostic_summary.csv",
    index=False
)

print("\n--- EXPLAINABLE DIAGNOSTICS ---")
print("Flagged observations:", flags.sum())
print(report.head(15).round(3).to_string(index=False))

# Generate visualization
output = Path("docs/diagnostics")
output.mkdir(parents=True, exist_ok=True)

top = report.head(15).sort_values(
    "deviation_difference"
)

fig, ax = plt.subplots(figsize=(12, 8))

ax.barh(
    top["feature"],
    top["deviation_difference"],
    color="#2563EB"
)

ax.set_title(
    "RoboOps | Diagnostic Feature Deviations",
    fontweight="bold"
)

ax.set_xlabel(
    "Difference in Median Standardized Deviation"
)

plt.tight_layout()

plt.savefig(
    output / "diagnostic_features.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("Diagnostic visualization generated.")
