from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(
    "data/processed/test_data_profile.csv"
)

total = df["valid"].sum()

if total == 0:
    raise RuntimeError("No valid telemetry records.")

metrics = {
    "Power": "power_available",
    "Voltage": "voltage_available",
    "Current": "current_available"
}

results = []

for name, column in metrics.items():

    available = int(df[column].sum())

    results.append({
        "measurement": name,
        "available_records": available,
        "valid_records": int(total),
        "coverage_pct": available / total * 100
    })

report = pd.DataFrame(results)

report.to_csv(
    "data/processed/energy_coverage.csv",
    index=False
)

print("\n--- ENERGY DATA COVERAGE ---")
print(report.round(2).to_string(index=False))

output = Path("docs/energy")
output.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(10, 5))

bars = ax.bar(
    report["measurement"],
    report["coverage_pct"],
    color=["#2563EB", "#0D9488", "#7C3AED"]
)

ax.bar_label(bars, fmt="%.2f%%")

ax.set_ylim(0, 110)
ax.set_ylabel("Data Availability (%)")
ax.set_title("RoboOps | Electrical Telemetry Coverage")

plt.tight_layout()

plt.savefig(
    output / "energy_coverage.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("Energy coverage visualization generated.")
