#!/usr/bin/env bash

set -euo pipefail

exec python3 - "$(dirname "$0")" <<'PYTHON'
import os
import signal
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

script_dir = Path(sys.argv[1])
timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
bag = Path("/bags") / f"synthetic_{timestamp}_{os.getpid()}"

print(f"Starting telemetry recording: {bag}", flush=True)
recorder = subprocess.Popen(
    ["ros2", "bag", "record", "-o", str(bag), "--topics", "/roboops/synthetic_sensor"],
    stdin=subprocess.DEVNULL,
    start_new_session=True,
)
try:
    subprocess.run(
        [sys.executable, str(script_dir / "structured_telemetry.py")],
        env={**os.environ, "ROBOOPS_RECORD_BAG": "1"},
        check=True,
        timeout=40,
    )
finally:
    print("Stopping recorder and finalizing bag metadata.", flush=True)
    if recorder.poll() is None:
        recorder.send_signal(signal.SIGINT)
    try:
        recorder_status = recorder.wait(timeout=10)
    except subprocess.TimeoutExpired:
        recorder.kill()
        recorder.wait(timeout=5)
        raise SystemExit("Recorder did not shut down within 10 seconds.")

if recorder_status not in (0, -signal.SIGINT, 128 + signal.SIGINT):
    raise SystemExit(f"Recorder exited with status {recorder_status}.")
if not (bag / "metadata.yaml").is_file():
    raise SystemExit(f"Recorder did not finalize {bag / 'metadata.yaml'}.")

subprocess.run(["ros2", "bag", "info", str(bag)], check=True, timeout=10)
print(f"Recording saved: {bag}", flush=True)
PYTHON
