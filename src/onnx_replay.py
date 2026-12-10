"""Compare offline per-record and batch ONNX predictions on held-out telemetry."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd


FEATURES = Path("data/processed/training_features.parquet")
REPORT = Path("data/processed/onnx_replay.csv")
WINDOW_GAP = 29


def load_holdout(path, schema):
    if not isinstance(schema, list) or not schema or any(
        not isinstance(name, str) or not name for name in schema
    ):
        raise ValueError("Feature schema must be a nonempty list of column names.")
    if len(set(schema)) != len(schema) or "timestamp" in schema:
        raise ValueError("Feature schema contains duplicate or reserved names.")

    frame = pd.read_parquet(path)
    missing = set([*schema, "timestamp"]) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    if frame["timestamp"].isna().any():
        raise ValueError("Recorded features contain missing timestamps.")
    frame = frame.sort_values("timestamp")
    split = int(len(frame) * 0.8)
    holdout = frame.iloc[split + WINDOW_GAP:].reset_index(drop=True)
    if holdout.empty:
        raise ValueError("No rows remain after the training split and window gap.")

    selected = holdout[schema].apply(pd.to_numeric, errors="coerce")
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.ascontiguousarray(selected.to_numpy(dtype=np.float32, na_value=np.nan))
    return holdout["timestamp"], values


def compare_predictions(session, timestamps, values):
    inputs = session.get_inputs()
    if len(inputs) != 1:
        raise ValueError("Expected exactly one ONNX input.")
    model_input = inputs[0]
    if model_input.type != "tensor(float)" or len(model_input.shape) != 2:
        raise ValueError("Expected a two-dimensional float32 ONNX input.")
    width = model_input.shape[1]
    if isinstance(width, int) and width != values.shape[1]:
        raise ValueError(f"Model expects {width} features, schema has {values.shape[1]}.")
    label_name = session.get_outputs()[0].name

    valid_rows = np.flatnonzero(np.isfinite(values).all(axis=1))
    if not len(valid_rows):
        raise ValueError("No held-out rows have all required finite features.")

    def predict(batch):
        output = session.run([label_name], {model_input.name: batch})[0].reshape(-1)
        if len(output) != len(batch) or not np.isin(output, [-1, 1]).all():
            raise ValueError("Expected one Isolation Forest label (-1 or 1) per row.")
        return output

    batch_labels = predict(values[valid_rows])
    predict(values[valid_rows[0]:valid_rows[0] + 1])  # Warm up single-row inference.

    report = pd.DataFrame({"timestamp": timestamps, "status": "ABSTAIN"})
    report["batch_label"] = pd.array([pd.NA] * len(values), dtype="Int64")
    report["replay_label"] = pd.array([pd.NA] * len(values), dtype="Int64")
    report["inference_ms"] = np.nan

    replay_labels = []
    latencies = []
    for index in valid_rows:
        started = perf_counter()
        label = predict(values[index:index + 1])[0]
        latencies.append((perf_counter() - started) * 1000)
        replay_labels.append(label)

    report.loc[valid_rows, "batch_label"] = batch_labels
    report.loc[valid_rows, "replay_label"] = replay_labels
    report.loc[valid_rows, "inference_ms"] = latencies
    report.loc[valid_rows, "status"] = np.where(np.array(replay_labels) == -1, "FLAGGED", "NORMAL")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("models"),
                        help="Directory with isolation_forest.onnx and feature_schema.json.")
    args = parser.parse_args()

    import onnxruntime as ort

    try:
        schema = json.loads((args.model_dir / "feature_schema.json").read_text(encoding="utf-8"))
        timestamps, values = load_holdout(FEATURES, schema)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(args.model_dir / "isolation_forest.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        report = compare_predictions(session, timestamps, values)
    except (ValueError, OSError) as error:
        parser.exit(1, f"ONNX replay failed: {error}\n")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(REPORT, index=False)

    scored = report.loc[report["replay_label"].notna()]
    disagreements = int(scored["batch_label"].ne(scored["replay_label"]).sum())
    summary = {
        "total_rows": len(report),
        "scored_rows": len(scored),
        "abstained_rows": len(report) - len(scored),
        "flagged_rows": int(scored["status"].eq("FLAGGED").sum()),
        "scoring_coverage_pct": 100 * len(scored) / len(report),
        "label_disagreements": disagreements,
        "label_agreement_pct": 100 * (len(scored) - disagreements) / len(scored),
        "single_row_inference_p50_ms": float(scored["inference_ms"].median()),
        "single_row_inference_p95_ms": float(scored["inference_ms"].quantile(0.95)),
        "onnxruntime_version": ort.__version__,
    }
    summary_path = REPORT.with_name(f"{REPORT.stem}_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(f"Scored rows: {summary['scored_rows']}")
    print(f"Abstained rows: {summary['abstained_rows']}")
    print(f"Scoring coverage: {summary['scoring_coverage_pct']:.2f}%")
    print(f"Batch/replay label agreement: {summary['label_agreement_pct']:.2f}%")
    print(f"Single-row P95 inference: {summary['single_row_inference_p95_ms']:.3f} ms")
    print(f"Report: {REPORT}")
    print(f"Summary: {summary_path}")
    if disagreements:
        raise SystemExit(f"Parity check failed for {disagreements} scored rows.")


if __name__ == "__main__":
    main()
