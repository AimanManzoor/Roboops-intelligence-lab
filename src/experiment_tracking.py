import hashlib
import json
import platform
import subprocess
import sys
import uuid

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import sklearn

DATA = Path("data/processed/training_features.parquet")
BENCHMARK = Path("data/processed/model_stability.csv")
OUTPUT = Path("data/processed/experiments.jsonl")


def fingerprint(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)

    return digest.hexdigest()


subprocess.run(
    [sys.executable, "src/model_stability.py"],
    check=True
)

report = pd.read_csv(BENCHMARK)

commit = subprocess.check_output(
    ["git", "rev-parse", "HEAD"],
    text=True
).strip()

experiment = {
    "experiment_id": str(uuid.uuid4()),
    "timestamp": datetime.now(timezone.utc).isoformat(),
    "model": "IsolationForest",
    "git_commit": commit,
    "dataset_hash": fingerprint(DATA),
    "model_script_hash": fingerprint(
        Path("src/model_stability.py")
    ),
    "python_version": platform.python_version(),
    "sklearn_version": sklearn.__version__,
    "platform": platform.machine(),
    "parameters": {
        "trees": [25, 50, 100, 200],
        "seeds": [42, 100, 202],
        "contamination": 0.01
    },
    "results": report.to_dict(orient="records")
}

with OUTPUT.open("a", encoding="utf-8") as file:
    file.write(json.dumps(experiment, allow_nan=False) + "\n")

print("\n--- EXPERIMENT REGISTERED ---")
print("Experiment ID:", experiment["experiment_id"])
print("Git commit:", commit)
print("Configurations evaluated:", len(report))
print("Experiment history:", OUTPUT)
