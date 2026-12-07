#!/usr/bin/env bash

set -euo pipefail

BAG="/bags/synthetic_$(date -u +%Y%m%dT%H%M%S)_$$"

echo "Starting telemetry recording..."

ros2 bag record \
    -o "$BAG" \
    /roboops/synthetic_sensor &

RECORDER_PID=$!

cleanup() {
    kill -INT "$RECORDER_PID" 2>/dev/null || true
    wait "$RECORDER_PID" 2>/dev/null || true
}

trap cleanup EXIT

# Allow recorder initialization
sleep 3

# Run existing synthetic telemetry simulation
python3 /workspace/structured_telemetry.py

# Stop recording and finalize bag metadata
cleanup
trap - EXIT

echo ""
echo "--- RECORDING INFORMATION ---"

ros2 bag info "$BAG"

echo ""
echo "Recording saved: $BAG"
