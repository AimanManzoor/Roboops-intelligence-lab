from time import perf_counter

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import VarianceThreshold

features = pd.read_parquet(
    "data/processed/training_features.parquet"
).sort_values("timestamp")

replay = pd.read_csv(
    "data/processed/telemetry_replay.csv",
    parse_dates=["timestamp"]
)

columns = features.select_dtypes(
    include="number"
).columns

split = int(len(features) * 0.8)

train = features.iloc[:split]
validation = features.iloc[split:]

# Reproduce the replay model
selector = VarianceThreshold()

X_train = selector.fit_transform(
    train[columns]
)

model = IsolationForest(
    n_estimators=100,
    contamination=0.01,
    random_state=42,
    n_jobs=2
)

model.fit(X_train)

# Compare only successfully scored observations
replay = replay[
    replay["status"].isin(["NORMAL", "FLAGGED"])
]

matched = validation.merge(
    replay,
    on="timestamp",
    validate="one_to_one"
)

if matched.empty:
    raise RuntimeError("No matching observations.")

# Measure batch preprocessing and inference
start = perf_counter()

X_batch = selector.transform(
    matched[columns]
)

batch_scores = model.decision_function(X_batch)

batch_time = perf_counter() - start

batch_flags = batch_scores < 0
stream_flags = matched["status"].eq("FLAGGED").to_numpy()

agreement = np.mean(batch_flags == stream_flags) * 100

score_difference = np.abs(
    batch_scores - matched["decision_score"].to_numpy()
)

stream_latency = matched["latency_ms"].mean()

report = pd.DataFrame([{
    "observations": len(matched),
    "prediction_agreement_pct": agreement,
    "mean_score_difference": score_difference.mean(),
    "batch_ms_per_record":
        batch_time / len(matched) * 1000,
    "streaming_ms_per_record": stream_latency,
    "batch_records_per_second":
        len(matched) / batch_time,
    "streaming_records_per_second":
        1000 / stream_latency
}])

report.to_csv(
    "data/processed/inference_benchmark.csv",
    index=False
)

print("\n--- INFERENCE BENCHMARK ---")
print(report.round(6).T.to_string(header=False))
