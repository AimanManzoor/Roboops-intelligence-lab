from collections import deque
from time import perf_counter

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import VarianceThreshold

WINDOW = 30

raw = pd.read_parquet(
    "data/processed/training_sample.parquet"
).sort_values("timestamp")

features = pd.read_parquet(
    "data/processed/training_features.parquet"
).sort_values("timestamp")

sensor_columns = raw.select_dtypes(
    include="number"
).columns.tolist()

model_columns = features.select_dtypes(
    include="number"
).columns.tolist()

# Chronological training split
split = int(len(features) * 0.8)

training = features.iloc[:split]

selector = VarianceThreshold()

X_train = selector.fit_transform(
    training[model_columns]
)

model = IsolationForest(
    n_estimators=100,
    contamination=0.01,
    random_state=42,
    n_jobs=2
)

model.fit(X_train)

# Replay only observations after the training period
stream = raw[
    raw["timestamp"] > training["timestamp"].max()
]

buffer = deque(maxlen=WINDOW)
results = []

for _, observation in stream.iterrows():

    start = perf_counter()

    values = observation[sensor_columns].to_numpy(
        dtype=float
    )

    # Validate incoming telemetry
    if not np.isfinite(values).all():

        buffer.clear()

        results.append({
            "timestamp": observation["timestamp"],
            "status": "ABSTAIN",
            "latency_ms":
                (perf_counter() - start) * 1000
        })

        continue

    buffer.append(values)

    # Wait until sufficient history exists
    if len(buffer) < WINDOW:
        continue

    history = np.asarray(buffer)

    row = dict(zip(sensor_columns, values))

    # Generate temporal features
    for i, col in enumerate(sensor_columns):

        signal = history[:, i]

        row[f"{col}_mean"] = signal.mean()
        row[f"{col}_std"] = signal.std(ddof=1)

        row[f"{col}_change"] = (
            signal[-1] - signal[-2]
        )

        row[f"{col}_rms"] = np.sqrt(
            np.mean(signal ** 2)
        )

        row[f"{col}_range"] = (
            signal.max() - signal.min()
        )

    X = pd.DataFrame(
        [row],
        columns=model_columns
    )

    X = selector.transform(X)

    score = float(model.decision_function(X)[0])

    status = "FLAGGED" if score < 0 else "NORMAL"

    latency = (perf_counter() - start) * 1000

    results.append({
        "timestamp": observation["timestamp"],
        "status": status,
        "decision_score": score,
        "latency_ms": latency
    })

report = pd.DataFrame(results)

if report.empty:
    raise RuntimeError("No replay results generated.")

report.to_csv(
    "data/processed/telemetry_replay.csv",
    index=False
)

print("\n--- TELEMETRY REPLAY REPORT ---")
print("Processed observations:", len(report))
print(report["status"].value_counts())

print(
    "Average processing latency (ms):",
    round(report["latency_ms"].mean(), 3)
)

print(
    "P95 latency (ms):",
    round(report["latency_ms"].quantile(0.95), 3)
)

print("Replay completed successfully.")
