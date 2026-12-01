import json
import math

from pathlib import Path
from itertools import islice
from collections import Counter

import pandas as pd

DATA = Path("data/raw/robot.data/02-testdata")
FIELDS = ["power", "voltage", "current"]

counts = {field: Counter() for field in FIELDS}

for file in sorted(DATA.glob("*.txt")):

    with file.open() as f:

        for line in islice(f, 10000):

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            if not isinstance(record, dict):
                continue

            energy = record.get("Energy")

            if not isinstance(energy, dict):
                energy = {}

            for field in FIELDS:

                value = energy.get(field)
                counts[field]["total"] += 1

                if value is None:
                    counts[field]["missing"] += 1
                    continue

                try:
                    if isinstance(value, bool):
                        raise ValueError("Boolean reading")

                    value = float(value)

                    if not math.isfinite(value):
                        raise ValueError("Non-finite reading")

                    counts[field]["valid"] += 1

                except (ValueError, TypeError, OverflowError):
                    counts[field]["invalid"] += 1

results = []

for field, metrics in counts.items():

    total = metrics["total"]

    results.append({
        "measurement": field,
        "total": total,
        "valid": metrics["valid"],
        "missing": metrics["missing"],
        "invalid": metrics["invalid"],
        "valid_percentage":
            metrics["valid"] / total * 100 if total else 0
    })

report = pd.DataFrame(results)

report.to_csv(
    "data/processed/energy_validation.csv",
    index=False
)

print("\n--- ENERGY QUALITY REPORT ---")
print(report.round(2).to_string(index=False))
