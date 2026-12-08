"""Create the separate, cross-linked HSR-micro validation evidence bundle."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lossbench.vnext.hsr_micro import (  # noqa: E402
    ABSOLUTE_WALL_CAP_SECONDS,
    AGGREGATE_CPU_CAP_SECONDS,
    FINAL_SEALING_WALL_CPU_CAP_SECONDS,
    atomic_write_json,
    sha256_file,
    utc_now,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--validation-report", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument(
        "--cost-out",
        type=Path,
        help="write validation-bundle sealing cost outside the validation bundle",
    )
    args = parser.parse_args()
    wall0 = time.perf_counter()
    cpu0 = time.process_time()
    final_operations = args.evidence / "operations_effort.json"
    preinference_operations = args.evidence / "operations_effort_preinference.json"
    final_super = args.evidence / "artifact_supermanifest.json"
    preinference_super = args.evidence / "artifact_supermanifest_preinference.json"
    complete_shape = final_operations.exists() and final_super.exists()
    try:
        pre_status = json.loads((args.evidence / "run_status_preinference.json").read_text())
    except (OSError, json.JSONDecodeError):
        pre_status = {}
    fallback_shape = (
        not final_operations.exists()
        and not final_super.exists()
        and preinference_operations.exists()
        and preinference_super.exists()
        and pre_status.get("outcome_label") in {"INSTRUMENT_INVALID", "INFEASIBLE_ENVIRONMENT"}
        and pre_status.get("generation_authorized") is False
    )
    if not (complete_shape or fallback_shape):
        raise SystemExit("validation sealing refuses a mixed/interrupted artifact lifecycle shape")
    operations_path = final_operations if complete_shape else preinference_operations
    evidence_super = final_super if complete_shape else preinference_super
    try:
        operations = json.loads(operations_path.read_text())
        measurement_t0 = float(operations["measurement_t0_unix"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError, FileNotFoundError) as exc:
        raise SystemExit(
            f"validation sealing refuses missing measurement accounting: {exc}"
        ) from exc
    if time.time() - measurement_t0 >= ABSOLUTE_WALL_CAP_SECONDS:
        raise SystemExit("absolute measurement wall hard stop reached before validation sealing")
    try:
        prior_report = json.loads(args.validation_report.read_text())
        validation_cpu = float(
            prior_report.get("cost", {}).get("validation_cpu_seconds") or 0.0
        )
    except (json.JSONDecodeError, FileNotFoundError):
        validation_cpu = AGGREGATE_CPU_CAP_SECONDS
    prior_cpu = float(operations.get("download", {}).get("cpu_seconds") or 0.0) + float(
        operations.get("preflight_cpu_seconds") or 0.0
    )
    prior_cpu += float(operations.get("generation", {}).get("cpu_seconds") or 0.0)
    prior_cpu += float(operations.get("scoring", {}).get("cpu_seconds") or 0.0)
    prior_cpu += validation_cpu
    if prior_cpu >= AGGREGATE_CPU_CAP_SECONDS:
        raise SystemExit("aggregate measurement CPU cap reached before validation sealing")
    if args.bundle.resolve() == args.evidence.resolve() or str(args.bundle.resolve()).startswith(
        str(args.evidence.resolve()) + "/"
    ):
        raise SystemExit("validation bundle must be outside the evidence directory")
    args.bundle.mkdir(parents=True, exist_ok=True)
    report_copy = args.bundle / "validation_report.json"
    shutil.copyfile(args.validation_report, report_copy)
    report = json.loads(report_copy.read_text())
    evidence_hash = sha256_file(evidence_super)
    manifest = {
        "schema_version": "hsr-micro-validation-manifest-v1",
        "created_at": utc_now(),
        "validation_report": {
            "path": "validation_report.json",
            "sha256": sha256_file(report_copy),
            "bytes": report_copy.stat().st_size,
        },
        "evidence_supermanifest": {
            "path": str(evidence_super),
            "sha256": evidence_hash,
        },
        "bidirectional_crosslink_pass": report.get("evidence_supermanifest_sha256")
        == evidence_hash,
        "terminal_lifecycle_shape": "complete_final" if complete_shape else "terminal_preinference_fallback",
        "evidentiary_status": "first-class validation evidence in a separately sealed bundle",
    }
    atomic_write_json(args.bundle / "validation_manifest.json", manifest)
    seal_wall = time.perf_counter() - wall0
    seal_cpu = time.process_time() - cpu0
    seal_cost = {
        "schema_version": "hsr-micro-validation-seal-cost-v1",
        "wall_seconds": seal_wall,
        "cpu_seconds": seal_cpu,
        "ended_at_unix": time.time(),
        "wall_cpu_cap_pass": seal_wall <= FINAL_SEALING_WALL_CPU_CAP_SECONDS
            and seal_cpu <= FINAL_SEALING_WALL_CPU_CAP_SECONDS,
        "note": "written after validation-bundle sealing; the sealed bundle is never mutated to include it",
    }
    if args.cost_out is not None:
        cost_path = args.cost_out.resolve()
        if str(cost_path).startswith(str(args.bundle.resolve()) + "/"):
            raise SystemExit("validation sealing cost output must be outside the validation bundle")
        atomic_write_json(cost_path, seal_cost)
    print(json.dumps({"pass": manifest["bidirectional_crosslink_pass"]}, sort_keys=True))
    if not manifest["bidirectional_crosslink_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
