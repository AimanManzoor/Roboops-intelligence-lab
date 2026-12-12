"""Answer a maintenance metric question from a local ONNX replay summary."""

import argparse
import json
import math
from pathlib import Path


SUMMARY = Path("data/processed/onnx_replay_summary.json")
SOURCE = "onnx_replay_summary"
METRICS = {
    "scored_rows": "rows",
    "abstained_rows": "rows",
    "scoring_coverage_pct": "percent",
    "label_agreement_pct": "percent",
    "single_row_inference_p95_ms": "ms",
}


def valid_value(value, unit):
    if unit == "rows":
        return type(value) is int and value >= 0
    return (
        type(value) in (int, float)
        and value >= 0
        and (type(value) is int or math.isfinite(value))
        and (unit != "percent" or value <= 100)
    )


def build_report(summary, metric, notes=None):
    """Use only the summary for values and citations. Notes can signal a discrepancy."""
    if metric not in METRICS:
        raise ValueError(f"Unsupported metric: {metric}")
    if not isinstance(summary, dict) or (notes is not None and not isinstance(notes, dict)):
        raise ValueError("Summary and notes must be JSON objects.")

    unit = METRICS[metric]
    value = summary.get(metric)
    if not valid_value(value, unit):
        return {
            "status": "insufficient_evidence",
            "metric": metric,
            "value": None,
            "unit": unit,
            "evidence_id": None,
            "note_conflict": None,
        }

    claim = (notes or {}).get(metric)
    return {
        "status": "answered",
        "metric": metric,
        "value": value,
        "unit": unit,
        "evidence_id": f"{SOURCE}#/{metric}",
        "note_conflict": claim != value if valid_value(claim, unit) else None,
    }


def validate_report(candidate, summary, metric, notes=None):
    """Verify structured output against the source and reject unexpected fields."""
    expected = build_report(summary, metric, notes)
    return (
        isinstance(candidate, dict)
        and candidate.keys() == expected.keys()
        and all(type(candidate[key]) is type(value) and candidate[key] == value
                for key, value in expected.items())
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric", choices=METRICS, default="scored_rows")
    parser.add_argument("--summary", type=Path, default=SUMMARY)
    parser.add_argument("--notes", type=Path, help="Optional JSON object of unverified metric claims")
    args = parser.parse_args()

    try:
        summary = json.loads(args.summary.read_text(encoding="utf-8"))
        notes = json.loads(args.notes.read_text(encoding="utf-8")) if args.notes else None
        report = build_report(summary, args.metric, notes)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
