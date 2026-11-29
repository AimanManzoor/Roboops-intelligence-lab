import json
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import VarianceThreshold

TRAIN = Path("data/processed/training_features.parquet")
TEST = Path("data/raw/robot.data/02-testdata")
OUTPUT = Path("data/processed/independent_evaluation.csv")

WINDOW = 30
SAMPLE_LIMIT = 10000

train = pd.read_parquet(TRAIN)

columns = train.select_dtypes(include="number").columns

selector = VarianceThreshold()

X_train = selector.fit_transform(train[columns])

model = IsolationForest(
    n_estimators=100,
    contamination=0.01,
    random_state=42,
    n_jobs=2
)

model.fit(X_train)

results = []

for file in sorted(TEST.glob("*.txt")):

    rows = []

    with file.open() as f:

        for line in islice(f, SAMPLE_LIMIT):

            try:

                record = json.loads(line)

                joints = record["RobotJointData"]["RightArm"]

                if sorted(j["axis"] for j in joints) != list(range(1, 8)):
                    continue

                row = {
                    "timestamp": pd.to_datetime(record["timestamp"])
                }

                for joint in joints:
                    axis = joint["axis"]

                    row[f"axis_{axis}_speed"] = float(joint["speed"])
                    row[f"axis_{axis}_torque"] = float(joint["torq"])
                    row[f"axis_{axis}_angle"] = float(joint["angle"])

                rows.append(row)

            except (ValueError, KeyError, TypeError):
                continue

    if not rows:
        continue

    df = pd.DataFrame(rows).sort_values("timestamp")

    features = {}

    for col in df.select_dtypes(include="number").columns:

        s = df[col]

        features[f"{col}_mean"] = s.rolling(WINDOW).mean()
        features[f"{col}_std"] = s.rolling(WINDOW).std()
        features[f"{col}_change"] = s.diff()
        features[f"{col}_rms"] = np.sqrt(
            s.pow(2).rolling(WINDOW).mean()
        )
        features[f"{col}_range"] = (
            s.rolling(WINDOW).max()
            - s.rolling(WINDOW).min()
        )

    df = pd.concat(
        [df, pd.DataFrame(features, index=df.index)],
        axis=1
    )

    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    if df.empty:
        continue

    X_test = selector.transform(df[columns])

    predictions = model.predict(X_test)
    scores = model.decision_function(X_test)

    flagged = int((predictions == -1).sum())

    results.append({
        "file": file.name,
        "observations": len(df),
        "flagged_observations": flagged,
        "flagged_percentage": flagged / len(df) * 100,
        "mean_decision_score": scores.mean()
    })

report = pd.DataFrame(results)

if report.empty:
    raise RuntimeError("No evaluation results generated.")

report.to_csv(OUTPUT, index=False)

print("\n--- INDEPENDENT MODEL EVALUATION ---")
print(report.round(4).to_string(index=False))

print("\nFiles evaluated:", len(report))
print("Total observations:", report["observations"].sum())
print("Report saved:", OUTPUT)
