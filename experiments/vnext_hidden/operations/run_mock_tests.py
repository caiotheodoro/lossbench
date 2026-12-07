"""Run the D030 mock-only harness tests and write a timestamped provenance log.

The log is evidence about when tests ran.  If weights already exist at start it
must not be represented as pre-download/pre-inference evidence.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WEIGHTS = ROOT / "experiments/vnext_hidden/weights/microsoft_Phi-4-mini-instruct-Q4_K_M.gguf"
TESTS = [
    "tests/test_vnext_hidden_pilot.py",
    "tests/test_vnext_hidden_state.py",
    "tests/test_local_llm_cache.py",
]


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()
    weights_present = WEIGHTS.exists()
    started_wall = time.perf_counter()
    started_cpu = time.process_time()
    started_times = os.times()
    started_at = utc_now()
    argv = [sys.executable, "-m", "pytest", "-q", *TESTS]
    proc = subprocess.run(argv, cwd=ROOT, text=True, capture_output=True, check=False)
    finished_at = utc_now()
    wall = time.perf_counter() - started_wall
    cpu = time.process_time() - started_cpu
    end_times = os.times()
    child_cpu = (end_times.children_user + end_times.children_system) - (
        started_times.children_user + started_times.children_system
    )
    record = {
        "schema_version": "vnext-hidden-mock-test-log-v1",
        "argv": argv,
        "cwd": str(ROOT),
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "wall_seconds": wall,
        "process_cpu_seconds": cpu,
        "child_cpu_seconds": child_cpu,
        "returncode": proc.returncode,
        "weights_present_at_start": weights_present,
        "executed_before_weights_download": not weights_present,
        "model_inference_calls": 0,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = args.output_prefix.with_suffix(".json")
    log_path = args.output_prefix.with_suffix(".log")
    json_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    log_path.write_text(proc.stdout + proc.stderr)
    print(
        json.dumps(
            {"returncode": proc.returncode, "executed_before_weights_download": not weights_present}
        )
    )
    raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
