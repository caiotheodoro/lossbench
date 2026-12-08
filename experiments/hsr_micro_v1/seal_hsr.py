"""Seal HSR-micro evidence after scoring by refreshing anchors and manifests."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from experiments.hsr_micro_v1.preflight_hsr import build_manifest  # noqa: E402
from lossbench.vnext.hsr_micro import (
    ABSOLUTE_WALL_CAP_SECONDS,
    AGGREGATE_CPU_CAP_SECONDS,
    EVIDENCE_EXCLUDING_ENVIRONMENT_CAP_BYTES,
    FINAL_SEALING_WALL_CPU_CAP_SECONDS,
    atomic_write_json,
    read_jsonl,
    sha256_file,
    utc_now,
    verify_chain,
)  # noqa: E402

CHAIN_FILES = (
    "server_calls.jsonl",
    "repeat_server_calls.jsonl",
    "completions_health.jsonl",
    "completions_eval.jsonl",
    "completions_repeat.jsonl",
    "dispatch_accounting.jsonl",
    "cap_terminal_rows.jsonl",
)


def seal(evidence: Path) -> dict:
    wall0 = time.perf_counter()
    cpu0 = time.process_time()
    try:
        operations = json.loads((evidence / "operations_effort.json").read_text())
        measurement_t0 = float(operations["measurement_t0_unix"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError, FileNotFoundError) as exc:
        raise SystemExit(f"sealing refuses missing measurement accounting: {exc}") from exc
    if time.time() - measurement_t0 >= ABSOLUTE_WALL_CAP_SECONDS:
        raise SystemExit("absolute measurement wall hard stop reached before evidence sealing")
    prior_cpu = float(operations.get("download", {}).get("cpu_seconds") or 0.0) + float(
        operations.get("preflight_cpu_seconds") or 0.0
    )
    prior_cpu += float(operations.get("generation", {}).get("cpu_seconds") or 0.0)
    prior_cpu += float(operations.get("scoring", {}).get("cpu_seconds") or 0.0)
    if prior_cpu >= AGGREGATE_CPU_CAP_SECONDS:
        raise SystemExit("aggregate measurement CPU cap reached before evidence sealing")
    evidence_bytes_before_seal = sum(
        path.stat().st_size for path in evidence.iterdir() if path.is_file()
    )
    if evidence_bytes_before_seal >= EVIDENCE_EXCLUDING_ENVIRONMENT_CAP_BYTES:
        raise SystemExit("evidence byte cap reached before final sealing")

    heads = {}
    for name in CHAIN_FILES:
        path = evidence / name
        if path.exists():
            ok, head = verify_chain(read_jsonl(path))
            if not ok:
                raise SystemExit(f"hash chain {name} failed before sealing: {head}")
            heads[name] = head
    anchors = {
        "schema_version": "hsr-micro-evidence-anchors-v1",
        "created_at": utc_now(),
        "freeze_object_sha256": sha256_file(evidence / "protocol_freeze.json"),
        "chain_heads": heads,
        "anchor_meaning": "procedural checkpoint anchored to the external freeze object; not protection against a motivated pre-anchor operator",
    }
    atomic_write_json(evidence / "evidence_anchors.json", anchors)
    manifest = build_manifest(evidence)
    atomic_write_json(evidence / "artifact_manifest.json", manifest)
    supermanifest = {
        "schema_version": "hsr-micro-artifact-supermanifest-v1",
        "artifact_manifest_sha256": sha256_file(evidence / "artifact_manifest.json"),
        "evidence_anchors_sha256": sha256_file(evidence / "evidence_anchors.json"),
        "evidence_file_count": len(manifest["files"]),
        "created_at": utc_now(),
    }
    atomic_write_json(evidence / "artifact_supermanifest.json", supermanifest)
    seal_wall = time.perf_counter() - wall0
    seal_cpu = time.process_time() - cpu0
    supermanifest["sealing_cost"] = {
        "wall_seconds": seal_wall,
        "cpu_seconds": seal_cpu,
        "ended_at_unix": time.time(),
        "wall_cpu_cap_pass": seal_wall <= FINAL_SEALING_WALL_CPU_CAP_SECONDS
            and seal_cpu <= FINAL_SEALING_WALL_CPU_CAP_SECONDS,
    }
    return supermanifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument(
        "--cost-out",
        type=Path,
        help="write finalization cost outside the sealed evidence directory",
    )
    args = parser.parse_args()
    result = seal(args.evidence)
    cost = result.pop("sealing_cost")
    if args.cost_out is not None:
        cost_path = args.cost_out.resolve()
        if str(cost_path).startswith(str(args.evidence.resolve()) + "/"):
            raise SystemExit("sealing cost output must be outside the evidence directory")
        atomic_write_json(
            cost_path,
            {
                "schema_version": "hsr-micro-evidence-seal-cost-v1",
                **cost,
                "note": "written after evidence sealing; the sealed evidence is never mutated to include it",
            },
        )
    print({"artifact_manifest_sha256": result["artifact_manifest_sha256"]})


if __name__ == "__main__":
    main()
