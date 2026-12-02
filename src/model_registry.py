import hashlib
import json
import shutil
import subprocess
import sys

from datetime import datetime, timezone
from pathlib import Path

MODEL = Path("models/isolation_forest.onnx")
SCHEMA = Path("models/feature_schema.json")
QUALITY = Path("data/processed/onnx_quality_report.json")
REGISTRY = Path("models/registry")


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Run fresh validation before registering
subprocess.run(
    [sys.executable, "src/onnx_quality_gate.py"],
    check=True
)

quality = json.loads(QUALITY.read_text())

if quality["status"] != "PASS":
    raise RuntimeError("Model failed quality validation.")

model_hash = fingerprint(MODEL)
schema_hash = fingerprint(SCHEMA)

version = hashlib.sha256(
    (model_hash + schema_hash).encode()
).hexdigest()[:16]

destination = REGISTRY / version

if destination.exists():
    print("Model version already registered:", version)
    sys.exit(0)

destination.mkdir(parents=True)

shutil.copy2(MODEL, destination / MODEL.name)
shutil.copy2(SCHEMA, destination / SCHEMA.name)
shutil.copy2(QUALITY, destination / QUALITY.name)

metadata = {
    "model_version": version,
    "model_type": "IsolationForest",
    "format": "ONNX",
    "registered_at":
        datetime.now(timezone.utc).isoformat(),
    "model_hash": model_hash,
    "schema_hash": schema_hash,
    "git_commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True
    ).strip(),
    "dataset_hash": fingerprint(
        Path("data/processed/training_features.parquet")
    ),
    "feature_count": len(
        json.loads(SCHEMA.read_text())
    ),
    "quality_status": quality["status"],
    "lifecycle_status": "research_candidate"
}

(destination / "metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\n--- MODEL REGISTERED ---")
print("Version:", version)
print("Quality status:", quality["status"])
print("Registry location:", destination)
