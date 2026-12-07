"""Write corrective provenance/accounting artifacts for the D030 incomplete pilot.

This script is replay-only.  It never opens, rewrites or reorders raw completion,
server-call or cache bytes, never scores completions, and never changes the
terminal outcome label.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.vnext_hidden.incomplete_forensics import build_incomplete_cost_block  # noqa: E402
from lossbench.vnext.pilot import STOP_BUDGETS, read_jsonl  # noqa: E402

RAW_EVIDENCE_NAMES = {
    "completions_eval.jsonl",
    "completions_health.jsonl",
    "completions_repeat.jsonl",
    "server_calls.jsonl",
    "repeat_server_calls.jsonl",
    "phi.cache.jsonl",
    "eval_server.stdout",
    "eval_server.stderr",
}


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def raw_line_sha256(path: Path, index: int) -> str | None:
    if not path.exists():
        return None
    lines = path.read_bytes().splitlines()
    if index >= len(lines):
        return None
    return hashlib.sha256(lines[index]).hexdigest()


def correct_artifact(out: Path) -> dict[str, Any]:
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text())
    if summary.get("outcome_label") != "INCOMPLETE_NO_MODEL_EVIDENCE":
        raise SystemExit("corrective artifact writer only accepts INCOMPLETE_NO_MODEL_EVIDENCE")
    if summary.get("accuracy_scored") is not False:
        raise SystemExit("corrective artifact writer refuses scored/inconsistent summaries")

    original_cost = summary.get("cost", {})
    cost = build_incomplete_cost_block(
        out,
        recording_wall_seconds=float(original_cost.get("recording_wall_seconds") or 0.0),
        recording_cpu_seconds=float(original_cost.get("recording_cpu_seconds") or 0.0),
    )
    cost["cost_block_correction"] = {
        "status": "post-outcome corrective reconstruction from raw operational artifacts",
        "raw_evidence_bytes_altered": False,
        "accuracy_scored": False,
        "validation_cost_semantics": (
            "validation subtotal is copied from the validation.json present when this "
            "corrective block was written; later corrective revalidation cost is separate"
        ),
    }
    summary["cost"] = cost
    summary["outcome_label"] = "INCOMPLETE_NO_MODEL_EVIDENCE"
    summary["accuracy_scored"] = False
    write_json_atomic(summary_path, summary)

    health_rows = read_jsonl(out / "completions_health.jsonl")
    eval_rows = read_jsonl(out / "completions_eval.jsonl")
    server_rows = read_jsonl(out / "server_calls.jsonl")
    mirrored_count = len(health_rows) + len(eval_rows)
    terminal_index = mirrored_count
    terminal = server_rows[terminal_index] if len(server_rows) > terminal_index else None
    cap_detail: dict[str, Any] = {
        "schema_version": "vnext-hidden-cap-crossing-row-v1",
        "terminal_unmirrored_rows": 0,
        "raw_evidence_bytes_altered": False,
        "accuracy_scored": False,
    }
    if terminal is not None:
        total_cpu = sum(float(row.get("cpu_s") or 0.0) for row in server_rows)
        terminal_cpu = float(terminal.get("cpu_s") or 0.0)
        cap_detail.update(
            {
                "terminal_unmirrored_rows": 1,
                "suite_position": len(eval_rows),
                "key": terminal.get("key"),
                "server_row_index_zero_based": terminal_index,
                "server_row_sha256": raw_line_sha256(out / "server_calls.jsonl", terminal_index),
                "cache_row_sha256": raw_line_sha256(out / "phi.cache.jsonl", terminal_index),
                "wall_seconds": terminal.get("wall_s"),
                "cpu_seconds": terminal_cpu,
                "prompt_tokens": terminal.get("usage", {}).get("prompt_tokens"),
                "completion_tokens": terminal.get("usage", {}).get("completion_tokens"),
                "server_cpu_before_terminal": total_cpu - terminal_cpu,
                "server_cpu_after_terminal": total_cpu,
                "cpu_cap_seconds": STOP_BUDGETS["max_generation_cpu_seconds"],
                "cpu_seconds_over_cap": max(
                    0.0, total_cpu - float(STOP_BUDGETS["max_generation_cpu_seconds"])
                ),
                "evidence_handling": (
                    "preserved in raw server/cache rows, deliberately absent from "
                    "completions_eval.jsonl because the post-response CPU-cap check fired "
                    "before append, and never accuracy-scored"
                ),
                "completion_text_included": False,
            }
        )
    write_json_atomic(out / "cap_crossing_row.json", cap_detail)

    preflight = (
        json.loads((out / "preflight.json").read_text())
        if (out / "preflight.json").exists()
        else {}
    )
    resources = preflight.get("resources_before_model_load", {})
    download = (
        json.loads((out / "download_phi.json").read_text())
        if (out / "download_phi.json").exists()
        else {}
    )
    write_json_atomic(
        out / "predownload_disk_provenance.json",
        {
            "schema_version": "vnext-hidden-predownload-disk-provenance-v1",
            "direct_measurement_available": False,
            "unrecoverable_post_hoc": True,
            "reason": (
                "the D030 download implementation did not measure free disk before "
                "download; a post-hoc correction cannot recreate the past shared-VM "
                "filesystem state and no numeric pre-download value is fabricated"
            ),
            "postdownload_preflight_free_bytes": resources.get("disk_free_bytes"),
            "weights_bytes": download.get("bytes_written_or_read"),
            "weights_plus_postdownload_free_bytes": (
                resources.get("disk_free_bytes") + download.get("bytes_written_or_read")
                if resources.get("disk_free_bytes") is not None
                and download.get("bytes_written_or_read") is not None
                else None
            ),
            "inference_limitation": (
                "the sum above is contextual post-download evidence only, not a direct "
                "pre-download measurement, because other shared-VM filesystem changes "
                "cannot be excluded"
            ),
            "corrected_for_successor": (
                "fetch_phi.py now writes a direct pre-download disk artifact"
            ),
        },
    )
    write_json_atomic(
        out / "preinference_mock_test_provenance.json",
        {
            "schema_version": "vnext-hidden-preinference-test-provenance-v1",
            "direct_log_available": False,
            "executed_before_weights_download": False,
            "unrecoverable_post_hoc": True,
            "reason": (
                "no committed timestamped mock-test execution log exists from before "
                "the 2026-12-07T11:05:05Z weights-download artifact; a post-hoc test "
                "run cannot be relabelled as pre-inference evidence"
            ),
            "harness_freeze_commit": "c4e0d9f22ac1d171fac76c803283ee282d47b682",
            "corrected_for_successor": (
                "operations/run_mock_tests.py writes a timestamped log and records "
                "whether weights were present at test start"
            ),
        },
    )
    return {
        "outcome_label": summary["outcome_label"],
        "accuracy_scored": summary["accuracy_scored"],
        "raw_evidence_names_preserved": sorted(RAW_EVIDENCE_NAMES),
        "cap_crossing_row": cap_detail,
        "written_at_utc": datetime.now(UTC).isoformat(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        type=Path,
        nargs="?",
        default=ROOT / "experiments/vnext_hidden/results/model_pilot_v0_phi4mini",
    )
    args = parser.parse_args()
    result = correct_artifact(args.directory)
    write_json_atomic(args.directory / "corrective_provenance.json", result)
    print(json.dumps({"outcome_label": result["outcome_label"], "accuracy_scored": False}))


if __name__ == "__main__":
    main()
