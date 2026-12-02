from pathlib import Path
from time import perf_counter

import json
import numpy as np
import pandas as pd
import onnx
import onnxruntime as ort

from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import VarianceThreshold
from skl2onnx import to_onnx

df = pd.read_parquet(
    "data/processed/training_features.parquet"
).sort_values("timestamp")

X = df.select_dtypes(include="number")

split = int(len(X) * 0.8)

selector = VarianceThreshold()

X_train = selector.fit_transform(
    X.iloc[:split]
).astype(np.float32)

X_test = selector.transform(
    X.iloc[split + 29:]
).astype(np.float32)

model = IsolationForest(
    n_estimators=100,
    contamination=0.01,
    random_state=42,
    n_jobs=1
)

model.fit(X_train)

# Convert to ONNX
onnx_model = to_onnx(
    model,
    X_train[:1],
    target_opset={
        "": 18,
        "ai.onnx.ml": 3
    }
)

onnx.checker.check_model(onnx_model)

output = Path("models")
output.mkdir(exist_ok=True)

model_path = output / "isolation_forest.onnx"

model_path.write_bytes(
    onnx_model.SerializeToString()
)

selected_features = X.columns[
    selector.get_support()
].tolist()

(output / "feature_schema.json").write_text(
    json.dumps(selected_features, indent=2)
)

# Initialize ONNX Runtime
options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1

session = ort.InferenceSession(
    str(model_path),
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name
label_name = session.get_outputs()[0].name

def sklearn_predict():
    return model.predict(X_test)

def onnx_predict():
    return session.run(
        [label_name],
        {input_name: X_test}
    )[0].reshape(-1)

# Warm-up
sklearn_predict()
onnx_predict()

def benchmark(predict, repeats=5):

    timings = []

    for _ in range(repeats):

        start = perf_counter()
        predictions = predict()
        timings.append(perf_counter() - start)

    return predictions, np.median(timings)

sk_predictions, sk_time = benchmark(
    sklearn_predict
)

onnx_predictions, onnx_time = benchmark(
    onnx_predict
)

agreement = np.mean(
    sk_predictions == onnx_predictions
) * 100

report = pd.DataFrame([{
    "records": len(X_test),
    "prediction_agreement_pct": agreement,
    "sklearn_latency_ms":
        sk_time / len(X_test) * 1000,
    "onnx_latency_ms":
        onnx_time / len(X_test) * 1000,
    "onnx_model_size_kb":
        model_path.stat().st_size / 1024,
    "speedup": sk_time / onnx_time
}])

report.to_csv(
    "data/processed/onnx_benchmark.csv",
    index=False
)

print("\n--- ONNX BENCHMARK ---")
print(report.round(5).T.to_string(header=False))

print("\nModel saved:", model_path)
