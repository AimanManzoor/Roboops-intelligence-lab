from pathlib import Path

import pandas as pd

evaluation = pd.read_csv(
    "data/processed/independent_evaluation.csv"
)

benchmark = pd.read_csv(
    "data/processed/model_stability.csv"
)

total = int(evaluation["observations"].sum())
flagged = int(evaluation["flagged_observations"].sum())
rate = flagged / total * 100

table = evaluation.round(3).to_html(
    index=False,
    classes="data-table",
    escape=True
)

benchmark_table = benchmark.round(4).to_html(
    index=False,
    classes="data-table",
    escape=True
)

html = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport"
      content="width=device-width, initial-scale=1">

<title>RoboOps Intelligence Lab</title>

<style>

body {
    background: #0f172a;
    color: #f1f5f9;
    font-family: Arial, sans-serif;
    margin: 0;
    padding: 30px;
}

h1 {color: #38bdf8;}

.subtitle {color: #94a3b8;}

.cards {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 20px;
    margin: 30px 0;
}

.card, section {
    background: #1e293b;
    padding: 24px;
    border-radius: 12px;
    margin-bottom: 20px;
}

.metric {
    font-size: 32px;
    color: #38bdf8;
    font-weight: bold;
}

img {
    width: 100%;
    border-radius: 8px;
}

.data-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
}

td, th {
    padding: 12px;
    border-bottom: 1px solid #475569;
    text-align: left;
}

input {
    padding: 12px;
    margin-bottom: 15px;
    border-radius: 6px;
    width: 90%;
}

.table-container {
    overflow-x: auto;
}

</style>
</head>

<body>

<h1>RoboOps Intelligence Lab</h1>

<p class="subtitle">
Industrial AI | Model Observability | Operational Intelligence
</p>

<div class="cards">

<div class="card">
    <div class="metric">TOTAL_RECORDS</div>
    Evaluated Observations
</div>

<div class="card">
    <div class="metric">FLAGGED_RECORDS</div>
    Flagged Observations
</div>

<div class="card">
    <div class="metric">FLAG_RATE%</div>
    Overall Flag Rate
</div>

<div class="card">
    <div class="metric">TOTAL_FILES</div>
    Evaluated Recordings
</div>

</div>

<section>
<h2>Model Reliability and Cost</h2>
<img src="benchmarks/model_benchmark.png"
     alt="Model benchmark">
<div class="table-container">
BENCHMARK_TABLE
</div>
</section>

<section>
<h2>Data Drift Monitoring</h2>
<img src="drift/data_drift_heatmap.png"
     alt="Data drift heatmap">
</section>

<section>
<h2>Independent Evaluation</h2>
<img src="evaluation/independent_evaluation.png"
     alt="Independent evaluation results">

<input type="text"
       id="search"
       placeholder="Filter telemetry recordings...">

<div id="evaluation-table" class="table-container">
EVALUATION_TABLE
</div>
</section>

<section>
<h2>Explainable Diagnostics</h2>
<img src="diagnostics/diagnostic_features.png"
     alt="Statistical diagnostic summary">
</section>

<section>
<h2>Industrial Energy Intelligence</h2>

<p>
Electrical telemetry coverage for power, voltage and current
measurements. Coverage measures availability, not measurement
validity or energy consumption.
</p>

<img id="energy-chart"
     src="energy/energy_coverage.png"
     alt="Electrical telemetry coverage"
     onerror="this.hidden = true; document.getElementById('energy-pending').hidden = false;">

<p id="energy-pending" hidden>
Energy coverage visualization pending generation.
</p>
</section>

<p>
Research prototype for engineer-led review.
Flagged observations are not confirmed mechanical failures.
</p>

<script>
document.getElementById("search").addEventListener(
    "input", function() {

        const query = this.value.toLowerCase();

        document.querySelectorAll(
            "#evaluation-table tbody tr"
        ).forEach(row => {
            row.style.display =
                row.textContent.toLowerCase().includes(query)
                ? "" : "none";
        });
    }
);
</script>

</body>
</html>
"""

html = (
    html.replace("TOTAL_RECORDS", f"{total:,}")
    .replace("FLAGGED_RECORDS", f"{flagged:,}")
    .replace("FLAG_RATE", f"{rate:.2f}")
    .replace("TOTAL_FILES", str(len(evaluation)))
    .replace("BENCHMARK_TABLE", benchmark_table)
    .replace("EVALUATION_TABLE", table)
)

output = Path("docs/index.html")
output.parent.mkdir(exist_ok=True)
output.write_text(html, encoding="utf-8")

print("Dashboard generated:", output)
