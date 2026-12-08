"""Run HSR-micro mock-only harness tests and write timestamped evidence outside the repo."""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lossbench.vnext.hsr_micro_conformance import evaluate_conformance  # noqa: E402
from lossbench.vnext.hsr_micro import utc_now  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    wall0 = time.perf_counter()
    cpu0 = time.process_time()
    child0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    command = [sys.executable, "-m", "pytest", "-q", "tests/test_vnext_hidden_hsr_micro.py"]
    proc = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=False)
    child1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    child_cpu = (child1.ru_utime - child0.ru_utime) + (child1.ru_stime - child0.ru_stime)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    report = {
        "schema_version": "hsr-micro-preinference-harness-v1",
        "created_at": utc_now(),
        "mock_only": True,
        "model_inference": 0,
        "command": command,
        "exit_code": proc.returncode,
        "wall_seconds": time.perf_counter() - wall0,
        "cpu_seconds": (time.process_time() - cpu0) + child_cpu,
        "stdout_sha256_in_log": True,
        "log_path": str(args.log),
        "conformance_pass": evaluate_conformance()["pass"],
        "corrective_regression_tests": {
            "pass": proc.returncode == 0,
            "cases": [
                "overlap conformance rows without text keys use the real preflight audit helper",
                "overlap vectors are independently recomputed rather than marker-trusted",
                "suite integrity hash/overlap/unique/answer-key facts are explicit gates",
                "fallback and complete mock file shapes exactly match the artifact expectation matrix",
                "resource-cap arithmetic and enforcement constants are pinned",
                "D030/D034 quarantine inventory covers both measurement binding surfaces",
                "lenient relabelling semantics are pinned before outcomes",
                "exact weight provenance/license-boundary records are validation gates",
            ],
        },
        "mutation_gates": {
            "test": "tests/test_vnext_hidden_hsr_micro.py::test_validator_mutation_gates_fail_closed",
            "pass": proc.returncode == 0,
            "cases": [
                "flipped eval completion byte",
                "flipped server-call row",
                "broken hash chain",
                "duplicated cache/completion key",
                "missing eval row",
                "missing repeat row",
                "unexpected extra file",
                "altered summary count",
                "altered comparator count",
                "repeat row in eval session",
                "stale serving fingerprint",
                "malformed strict JSON incorrectly scored correct",
                "completion missing confidence incorrectly schema-validated",
                "altered artifact manifest hash",
                "artifact manifest missing required coverage",
                "synthetic repeat-slot/order forgery",
                "wrong health rows",
                "false endpoints/calibration/severity/repeat audit/summary fields",
                "wrong cap accounting",
                "missing cache-binding evidence",
                "corrupted quarantine inventory",
                "incorrect artifact expectation matrix",
                "incomplete terminal-row artifact",
                "wholesale valid replacement chain with stale anchor",
                "postrun filename present in terminal pre-inference fallback evidence",
                "corrupt suite-integrity gate evidence",
                "incorrect overlap-conformance audit evidence",
                "narrowed D030/D034 quarantine inventory",
                "corrupt pinned-weight provenance evidence",
            ],
            "limitation": "replacement of both artifact and all anchors is explicitly outside detection claims",
        },
        "pass": proc.returncode == 0 and evaluate_conformance()["pass"],
    }
    import hashlib

    report["log_sha256"] = hashlib.sha256(args.log.read_bytes()).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"pass": report["pass"], "exit_code": proc.returncode}, sort_keys=True))
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
