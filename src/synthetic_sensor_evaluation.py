"""Compare anomaly alerts on recorded telemetry and controlled synthetic variants."""

import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import VarianceThreshold

if __package__:
    from .stream_features import extract_features
else:
    from stream_features import extract_features


WINDOW = 30
SEGMENT = 256
ONSET = 128
HORIZON = 30
SIGNALS = [
    f"axis_{axis}_{field}"
    for axis in range(1, 8)
    for field in ("speed", "torque", "angle")
]
SIGNAL = "axis_1_torque"
SCENARIOS = ("spike", "drift", "stuck")


def read_segment(path):
    """Use the first contiguous valid segment in the first 4,096 lines."""
    rows = []
    last_timestamp = None
    with path.open(encoding="utf-8") as stream:
        for line in islice(stream, 4096):
            try:
                record = json.loads(line)
                timestamp = pd.Timestamp(record["timestamp"])
                joints = sorted(record["RobotJointData"]["RightArm"], key=lambda j: j["axis"])
                if [joint["axis"] for joint in joints] != list(range(1, 8)):
                    raise ValueError("Expected seven axes")
                values = [
                    float(joint[key])
                    for joint in joints
                    for key in ("speed", "torq", "angle")
                ]
                if pd.isna(timestamp) or not np.isfinite(values).all():
                    raise ValueError("Invalid timestamp or sensor value")
                if last_timestamp is not None and timestamp <= last_timestamp:
                    raise ValueError("Timestamps are not increasing")
            except (ValueError, KeyError, TypeError, OverflowError):
                rows.clear()
                last_timestamp = None
                continue
            rows.append(values)
            last_timestamp = timestamp
            if len(rows) == SEGMENT:
                return np.asarray(rows, dtype=float)
    return None


def variant(samples, scenario, scale):
    modified = samples.copy()
    column = SIGNALS.index(SIGNAL)
    stop = ONSET + HORIZON
    if scenario == "spike":
        modified[ONSET, column] += 8 * scale
    elif scenario == "drift":
        modified[ONSET:stop, column] += np.linspace(scale / HORIZON, scale, HORIZON)
    elif scenario == "stuck":
        modified[ONSET:stop, column] = samples[ONSET - 1, column]
    else:
        raise ValueError(f"Unknown scenario: {scenario}")
    return modified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/processed/training_features.parquet"))
    parser.add_argument("--test-dir", type=Path, default=Path("data/raw/robot.data/02-testdata"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/synthetic_sensor_evaluation.csv"))
    args = parser.parse_args()

    train = pd.read_parquet(args.train).sort_values("timestamp")
    train = train.iloc[:int(len(train) * 0.8)].select_dtypes(include="number")
    if train.empty or SIGNAL not in train or not np.isfinite(train.to_numpy()).all():
        parser.error("Training features must contain finite numeric values and " + SIGNAL)
    center = float(train[SIGNAL].median())
    scale = float(train[SIGNAL].quantile(0.75) - train[SIGNAL].quantile(0.25))
    if scale <= 0:
        parser.error(f"Training IQR is zero for {SIGNAL}")

    selector = VarianceThreshold()
    training_values = selector.fit_transform(train).astype(np.float32)
    model = IsolationForest(n_estimators=100, contamination=0.01, random_state=42, n_jobs=1)
    model.fit(training_values)
    training_flags = model.predict(training_values) == -1
    cutoff = float((train[SIGNAL] - center).abs().quantile(1 - training_flags.mean()))

    def score(samples):
        features = pd.DataFrame([
            extract_features(samples[index - WINDOW + 1:index + 1], SIGNALS)
            for index in range(WINDOW - 1, len(samples))
        ])
        model_values = selector.transform(features[train.columns]).astype(np.float32)
        return {
            "isolation_forest": model.predict(model_values) == -1,
            "torque_threshold": (features[SIGNAL] - center).abs().to_numpy() > cutoff,
        }

    rows = []
    start = ONSET - (WINDOW - 1)
    stop = start + HORIZON
    for path in sorted(args.test_dir.glob("*.txt")):
        samples = read_segment(path)
        if samples is None:
            print(f"Skipped {path.name}: no {SEGMENT}-row valid segment")
            continue
        original = score(samples)
        for scenario in SCENARIOS:
            scored = score(variant(samples, scenario, scale))
            for detector, flags in scored.items():
                alerts = flags[start:stop]
                original_flags = original[detector]
                original_window = original_flags[start:stop]
                alert_positions = np.flatnonzero(alerts)
                rows.append({
                    "recording": path.name,
                    "scenario": scenario,
                    "detector": detector,
                    "detected": bool(alerts.any()),
                    "additional_alert": bool((alerts & ~original_window).any()),
                    "delay_samples": int(alert_positions[0]) if len(alert_positions) else None,
                    "unmodified_window_flagged": bool(original_window.any()),
                    "unmodified_flag_pct": 100 * float(original_flags.mean()),
                })

    if not rows:
        parser.error(f"No eligible telemetry recordings found in {args.test_dir}")
    report = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.output, index=False)
    summary = report.groupby(["scenario", "detector"]).agg(
        recordings=("recording", "size"),
        detected=("detected", "sum"),
        additional_alerts=("additional_alert", "sum"),
        unmodified_windows_flagged=("unmodified_window_flagged", "sum"),
        median_delay_samples=("delay_samples", "median"),
        mean_unmodified_flag_pct=("unmodified_flag_pct", "mean"),
    )
    print(summary.round(3).to_string())
    print(f"Report saved: {args.output}")


if __name__ == "__main__":
    main()
