"""Close HSR-micro measurement cost accounting after final validation-bundle sealing.

The closure is deliberately outside both sealed bundles. This avoids the
self-invalidating circularity of writing final validation/sealing cost into an
already sealed artifact. The accounting endpoint remains the instant the final
validation bundle seal completed; writing this closure happens after that
endpoint and therefore is not itself measurement cost.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lossbench.vnext.hsr_micro import (  # noqa: E402
    ABSOLUTE_WALL_CAP_SECONDS,
    AGGREGATE_CPU_CAP_SECONDS,
    FINAL_SEALING_WALL_CPU_CAP_SECONDS,
    atomic_write_json,
)

CATEGORIES = (
    "download",
    "preflight",
    "health",
    "eval",
    "repeat",
    "cache_hit",
    "scoring",
    "validation",
    "finalization",
)


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def number(value: Any) -> float:
    return float(value or 0.0)


def category(wall: Any = 0.0, cpu: Any = 0.0, tokens: Any = 0, bytes_: Any = 0) -> dict[str, Any]:
    return {
        "wall_seconds": number(wall),
        "cpu_seconds": number(cpu),
        "tokens": int(tokens or 0),
        "bytes": int(bytes_ or 0),
    }


def close_costs(
    evidence: Path,
    validation_report: Path,
    evidence_seal_cost: Path | None,
    validation_seal_cost: Path,
    out: Path,
) -> dict[str, Any]:
    operations_name = (
        "operations_effort.json"
        if (evidence / "operations_effort.json").exists()
        else "operations_effort_preinference.json"
    )
    summary_name = (
        "summary.json" if (evidence / "summary.json").exists() else "summary_preinference.json"
    )
    operations = load(evidence / operations_name)
    summary = load(evidence / summary_name)
    validation = load(validation_report)
    pre_status_path = evidence / "run_status_preinference.json"
    try:
        pre_status = load(pre_status_path)
    except (OSError, json.JSONDecodeError):
        pre_status = {}
    terminal_preinference_fallback = (
        not (evidence / "operations_effort.json").exists()
        and pre_status.get("outcome_label") in {"INSTRUMENT_INVALID", "INFEASIBLE_ENVIRONMENT"}
        and pre_status.get("generation_authorized") is False
    )
    evidence_seal_cost_exists = evidence_seal_cost is not None and evidence_seal_cost.exists()
    if evidence_seal_cost_exists and evidence_seal_cost is not None:
        evidence_cost = load(evidence_seal_cost)
    elif terminal_preinference_fallback:
        evidence_cost = {"wall_seconds": 0.0, "cpu_seconds": 0.0}
    else:
        evidence_cost = {}
    validation_cost = load(validation_seal_cost)
    summary_cost = summary.get("cost", {})

    missing_cost_fields = []

    def from_summary(name: str, fallback: dict[str, Any] | None = None) -> dict[str, Any]:
        row = summary_cost.get(name) or fallback or {}
        if name not in {"validation", "finalization"}:
            for field in ("wall_seconds", "cpu_seconds", "tokens", "bytes"):
                if row.get(field) is None:
                    missing_cost_fields.append(f"{name}.{field}")
        return category(
            row.get("wall_seconds"), row.get("cpu_seconds"), row.get("tokens"), row.get("bytes")
        )

    external_missing = []

    def required_number(obj: dict[str, Any], key: str, label: str) -> float:
        try:
            value = obj[key]
            if isinstance(value, bool):
                raise ValueError("boolean is not a measurement")
            return float(value)
        except (KeyError, TypeError, ValueError):
            external_missing.append(label)
            return 0.0

    validation_wall = required_number(
        validation.get("cost", {}), "validation_wall_seconds", "validation_report.cost.validation_wall_seconds"
    )
    validation_cpu = required_number(
        validation.get("cost", {}), "validation_cpu_seconds", "validation_report.cost.validation_cpu_seconds"
    )
    evidence_seal_wall = required_number(evidence_cost, "wall_seconds", "evidence_seal_cost.wall_seconds")
    evidence_seal_cpu = required_number(evidence_cost, "cpu_seconds", "evidence_seal_cost.cpu_seconds")
    validation_seal_wall = required_number(validation_cost, "wall_seconds", "validation_seal_cost.wall_seconds")
    validation_seal_cpu = required_number(validation_cost, "cpu_seconds", "validation_seal_cost.cpu_seconds")
    validation_end_value = required_number(validation_cost, "ended_at_unix", "validation_seal_cost.ended_at_unix")

    rows = {
        "download": from_summary("download", operations.get("download")),
        "preflight": from_summary(
            "preflight",
            {
                "wall_seconds": operations.get("preflight_wall_seconds"),
                "cpu_seconds": operations.get("preflight_cpu_seconds"),
                "tokens": 0,
                "bytes": 0,
            },
        ),
        "health": from_summary("health", operations.get("health")),
        "eval": from_summary("eval", operations.get("eval")),
        "repeat": from_summary("repeat", operations.get("repeat")),
        "cache_hit": from_summary("cache_hit", operations.get("cache_hit")),
        "scoring": from_summary("scoring", operations.get("scoring")),
        "validation": category(
            validation_wall,
            validation_cpu,
            0,
            validation_report.stat().st_size,
        ),
        "finalization": category(
            evidence_seal_wall + validation_seal_wall,
            evidence_seal_cpu + validation_seal_cpu,
            0,
            (
                evidence_seal_cost.stat().st_size
                if evidence_seal_cost_exists and evidence_seal_cost is not None
                else 0
            )
            + validation_seal_cost.stat().st_size,
        ),
    }
    problems = list(dict.fromkeys(missing_cost_fields + external_missing))
    for name in CATEGORIES:
        row = rows[name]
        for field in ("wall_seconds", "cpu_seconds"):
            if row[field] is None:
                problems.append(f"{name}.{field} is unknown")
    generation_total = operations.get("generation", {})
    generation_total_cpu = number(generation_total.get("cpu_seconds"))
    generation_total_wall = number(generation_total.get("wall_seconds"))
    phase_cpu_sum = sum(rows[name]["cpu_seconds"] for name in ("health", "eval", "repeat"))
    generation_unallocated_cpu = generation_total_cpu - phase_cpu_sum
    if generation_unallocated_cpu < -1e-9:
        problems.append("generation total CPU is less than the sum of request-phase CPU")
    # Health/eval/repeat rows are per-request subaccounts. Aggregate CPU must
    # use the generation-total row because it also includes model load, server
    # idle time, shutdown, and client CPU. Cache-hit rows are subaccounting and
    # are never additive.
    aggregate_cpu = (
        rows["download"]["cpu_seconds"]
        + rows["preflight"]["cpu_seconds"]
        + generation_total_cpu
        + rows["scoring"]["cpu_seconds"]
        + rows["validation"]["cpu_seconds"]
        + rows["finalization"]["cpu_seconds"]
    )
    validation_end = validation_end_value
    try:
        t0 = float(operations["measurement_t0_unix"])
    except (KeyError, TypeError, ValueError):
        problems.append("operations_effort.measurement_t0_unix")
        t0 = validation_end - (ABSOLUTE_WALL_CAP_SECONDS + 1.0)
    absolute_wall = validation_end - t0
    finalization_cap_pass = (
        rows["finalization"]["wall_seconds"] <= FINAL_SEALING_WALL_CPU_CAP_SECONDS
        and rows["finalization"]["cpu_seconds"] <= FINAL_SEALING_WALL_CPU_CAP_SECONDS
    )
    closure = {
        "schema_version": "hsr-micro-measurement-cost-closure-v1",
        "created_at_unix": time.time(),
        "accounting_endpoint": "final validation-bundle sealing completion",
        "measurement_t0_unix": t0,
        "validation_bundle_sealed_at_unix": validation_end,
        "categories": rows,
        "generation_total_including_model_load_idle_shutdown_and_client": {
            "wall_seconds": generation_total_wall,
            "cpu_seconds": generation_total_cpu,
        },
        "generation_unallocated_cpu_seconds_reconciled_in_aggregate": max(
            0.0, generation_unallocated_cpu
        ),
        "cache_hit_is_subaccounting_not_additive": True,
        "phase_rows_are_request_subaccounts_not_additive_generation_total": True,
        "aggregate_measurement_cpu_seconds": aggregate_cpu,
        "aggregate_measurement_cpu_cap_seconds": AGGREGATE_CPU_CAP_SECONDS,
        "aggregate_measurement_cpu_cap_pass": aggregate_cpu <= AGGREGATE_CPU_CAP_SECONDS,
        "finalization_wall_cpu_cap_pass": finalization_cap_pass,
        "terminal_preinference_fallback_evidence_presealed": terminal_preinference_fallback,
        "evidence_sealing_cost_not_applicable": terminal_preinference_fallback
        and not evidence_seal_cost_exists,
        "absolute_measurement_wall_seconds": absolute_wall,
        "absolute_measurement_wall_cap_seconds": ABSOLUTE_WALL_CAP_SECONDS,
        "absolute_measurement_wall_cap_pass": absolute_wall <= ABSOLUTE_WALL_CAP_SECONDS,
        "paid_api_usd": 0.0,
        "gpu_seconds": 0.0,
        "human_labels": 0,
        "model_calls": int(operations.get("generation", {}).get("model_calls") or 0),
        "problems": problems,
        "pass": not problems
        and aggregate_cpu <= AGGREGATE_CPU_CAP_SECONDS
        and absolute_wall <= ABSOLUTE_WALL_CAP_SECONDS
        and finalization_cap_pass,
        "note": (
            "this file is written after the accounting endpoint and is outside both sealed bundles; "
            "sealed evidence is never mutated"
        ),
    }
    atomic_write_json(out, closure)
    return closure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--validation-report", type=Path, required=True)
    parser.add_argument("--evidence-seal-cost", type=Path)
    parser.add_argument("--validation-seal-cost", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    closure = close_costs(
        args.evidence,
        args.validation_report,
        args.evidence_seal_cost,
        args.validation_seal_cost,
        args.out,
    )
    print(json.dumps({"pass": closure["pass"]}, sort_keys=True))
    if not closure["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
