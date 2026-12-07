"""Shared replay-only forensic checks for incomplete D030 pilot artifacts.

These checks inspect ordering, cache binding, provenance and accounting only.  They
never parse completions as task outcomes and never make model calls.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from lossbench.vnext.pilot import (
    EVAL_SUITE_SHA256,
    HEALTH_PROMPTS,
    MODEL_ID,
    MODEL_SHA256,
    REPEAT_POSITIONS,
    STOP_BUDGETS,
    cache_key,
    read_jsonl,
    serving_fingerprint,
    sha256_file,
)

INCOMPLETE_LABELS = {
    "INCOMPLETE_NO_MODEL_EVIDENCE",
    "INFEASIBLE_CONTEXT",
    "INSTRUMENT_INVALID",
}
PROTOCOL_EXACT_CHECKS = {
    "generation_cpu_cap_exact",
    "generation_request_cap_exact",
    "generation_wall_cap_exact",
}
COST_CATEGORIES = (
    "health",
    "eval",
    "repeat",
    "cache_hit",
    "download",
    "scoring",
    "validation",
)


def _json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.exists() else None


def _rows(path: Path) -> list[dict[str, Any]]:
    return read_jsonl(path) if path.exists() else []


def _raw_line_sha256(path: Path, index: int) -> str | None:
    if not path.exists():
        return None
    lines = path.read_bytes().splitlines()
    if index >= len(lines):
        return None
    return hashlib.sha256(lines[index]).hexdigest()


def _completion_totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "calls": len(rows),
        "wall_seconds": sum(float(row.get("wall_seconds") or 0.0) for row in rows),
        "cpu_seconds": sum(float(row.get("cpu_seconds") or 0.0) for row in rows),
        "prompt_tokens": sum(
            int(row.get("token_usage", {}).get("prompt_tokens") or 0) for row in rows
        ),
        "completion_tokens": sum(
            int(row.get("token_usage", {}).get("completion_tokens") or 0) for row in rows
        ),
        "cache_hits": sum(row.get("cache") == "hit" for row in rows),
    }


def _server_totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "calls": len(rows),
        "wall_seconds": sum(float(row.get("wall_s") or 0.0) for row in rows),
        "cpu_seconds": sum(float(row.get("cpu_s") or 0.0) for row in rows),
        "prompt_tokens": sum(int(row.get("usage", {}).get("prompt_tokens") or 0) for row in rows),
        "completion_tokens": sum(
            int(row.get("usage", {}).get("completion_tokens") or 0) for row in rows
        ),
        "cache_hits": sum(row.get("cache") == "hit" for row in rows),
    }


def _zero_category(status: str) -> dict[str, Any]:
    return {
        "status": status,
        "calls": 0,
        "wall_seconds": 0.0,
        "cpu_seconds": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cache_hits": 0,
        "bytes": 0,
        "bytes_status": "no bytes attributable to this category",
    }


def build_incomplete_cost_block(
    out: Path, *, recording_wall_seconds: float, recording_cpu_seconds: float
) -> dict[str, Any]:
    """Reconstruct the D030 incomplete-summary cost categories from raw artifacts."""

    health_rows = _rows(out / "completions_health.jsonl")
    eval_rows = _rows(out / "completions_eval.jsonl")
    repeat_rows = _rows(out / "completions_repeat.jsonl")
    server_rows = _rows(out / "server_calls.jsonl")
    repeat_server_rows = _rows(out / "repeat_server_calls.jsonl")
    health = _completion_totals(health_rows)
    eval_completion = _completion_totals(eval_rows)

    mirrored_count = len(health_rows) + len(eval_rows)
    terminal_rows = server_rows[mirrored_count:] if len(server_rows) > mirrored_count else []
    terminal = _server_totals(terminal_rows)
    eval_server = {
        key: eval_completion[key] + terminal[key]
        for key in ("calls", "wall_seconds", "cpu_seconds", "prompt_tokens", "completion_tokens")
    }
    eval_server["cache_hits"] = eval_completion["cache_hits"] + terminal["cache_hits"]

    repeat = _completion_totals(repeat_rows)
    repeat_server = _server_totals(repeat_server_rows)
    cache_hit_rows = [row for row in server_rows + repeat_server_rows if row.get("cache") == "hit"]
    cache_hit = _server_totals(cache_hit_rows)

    download_json = _json(out / "download_phi.json") or {}
    validation_json = _json(out / "validation.json") or {}
    validation_cost = validation_json.get("cost", {}) if isinstance(validation_json, dict) else {}
    scoring_present = (out / "task_outcomes.jsonl").exists() or (
        out / "control_vectors.json"
    ).exists()

    def generation_category(values: dict[str, Any], status: str) -> dict[str, Any]:
        return {
            "status": status,
            **values,
            "bytes": None,
            "bytes_status": "not instrumented; local loopback HTTP byte totals were not recorded",
        }

    return {
        "cost_block_schema_version": "vnext-hidden-incomplete-cost-v1.1",
        "recording_wall_seconds": recording_wall_seconds,
        "recording_cpu_seconds": recording_cpu_seconds,
        "model_inference_calls": len(server_rows) + len(repeat_server_rows),
        "gpu_seconds": 0.0,
        "paid_api_usd": 0.0,
        "human_labels": 0,
        "health": generation_category(health, "measured_from_completion_rows"),
        "eval": {
            **generation_category(eval_server, "measured_from_server_completion_rows"),
            "mirrored_completion_rows": len(eval_rows),
            "terminal_unmirrored_server_rows": len(terminal_rows),
            "terminal_unmirrored_suite_positions": [len(eval_rows)] if terminal_rows else [],
        },
        "repeat": generation_category(
            repeat if repeat_rows else repeat_server,
            "measured_from_completion_rows" if repeat_rows else "not_started_or_no_completion_rows",
        ),
        "cache_hit": generation_category(cache_hit, "measured_from_server_rows"),
        "download": {
            "status": download_json.get("status", "artifact_absent"),
            "calls": 0,
            "wall_seconds": float(download_json.get("wall_seconds") or 0.0),
            "cpu_seconds": float(download_json.get("cpu_seconds") or 0.0),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cache_hits": 0,
            "bytes": download_json.get("bytes_written_or_read"),
            "bytes_status": "exact weights bytes written or read" if download_json else "unknown",
        },
        "scoring": {
            "status": "not_run_incomplete_no_accuracy" if not scoring_present else "ran",
            "calls": 0,
            "wall_seconds": 0.0 if not scoring_present else None,
            "cpu_seconds": 0.0 if not scoring_present else None,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cache_hits": 0,
            "bytes": 0 if not scoring_present else None,
            "bytes_status": "no scoring artifact bytes written"
            if not scoring_present
            else "not itemized",
        },
        "validation": {
            "status": "measured_in_validation_json" if validation_cost else "not_yet_run",
            "calls": 0,
            "wall_seconds": validation_cost.get("validation_wall_seconds"),
            "cpu_seconds": validation_cost.get("validation_cpu_seconds"),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cache_hits": 0,
            "bytes": None,
            "bytes_status": "validation artifact byte cost is not itemized",
        },
    }


def audit_incomplete_artifact(out: Path, repo_root: Path) -> dict[str, Any]:
    """Return the portable forensic audit for one incomplete artifact directory."""

    checks: dict[str, dict[str, Any]] = {}

    def check(name: str, passed: bool, detail: Any = None) -> None:
        checks[name] = {"pass": bool(passed), "detail": detail}

    summary = _json(out / "summary.json")
    status = _json(out / "run_status.json")
    manifest = _json(out / "run_manifest.json")
    health_rows = _rows(out / "completions_health.jsonl")
    eval_rows = _rows(out / "completions_eval.jsonl")
    repeat_rows = _rows(out / "completions_repeat.jsonl")
    server_rows = _rows(out / "server_calls.jsonl")
    repeat_server_rows = _rows(out / "repeat_server_calls.jsonl")
    cache_rows = _rows(out / "phi.cache.jsonl")
    tasks = _rows(out / "pilot_tasks.jsonl")
    preflight = _json(out / "preflight.json") or {}
    eval_launch = _json(out / "eval_server_launch.json") or {}

    check(
        "registered_incomplete_summary",
        bool(summary)
        and summary.get("outcome_label") in INCOMPLETE_LABELS
        and summary.get("accuracy_scored") is False,
        summary.get("outcome_label") if summary else None,
    )
    check(
        "run_status_no_resume",
        bool(status)
        and status.get("outcome_label") in INCOMPLETE_LABELS
        and status.get("no_resume") is True,
        status,
    )
    check(
        "accuracy_artifacts_absent",
        not (out / "task_outcomes.jsonl").exists()
        and not (out / "control_vectors.json").exists()
        and not (out / "repeat_audit.json").exists(),
        None,
    )

    eval_positions = [row.get("suite_position") for row in eval_rows]
    repeat_positions = [row.get("suite_position") for row in repeat_rows]
    health_indices = [row.get("health_index") for row in health_rows]
    generation_counts_exact = (
        0 <= len(eval_rows) <= 600
        and eval_positions == list(range(len(eval_rows)))
        and 0 <= len(repeat_rows) <= 60
        and repeat_positions == REPEAT_POSITIONS[: len(repeat_rows)]
        and not (len(eval_rows) == 600 and len(repeat_rows) == 60)
        and (len(repeat_rows) == 0 or len(eval_rows) == 600)
        and len(health_rows) <= 3
        and health_indices == list(range(len(health_rows)))
    )
    check(
        "incomplete_generation_counts_and_order",
        generation_counts_exact,
        {
            "health_rows": len(health_rows),
            "eval_rows": len(eval_rows),
            "repeat_rows": len(repeat_rows),
            "eval_positions_contiguous": eval_positions == list(range(len(eval_rows))),
            "repeat_positions_registered_prefix": repeat_positions
            == REPEAT_POSITIONS[: len(repeat_rows)],
        },
    )

    generation_rows_present = bool(health_rows or eval_rows or repeat_rows or server_rows)
    check(
        "incomplete_raw_artifacts_present_when_generation_exists",
        not generation_rows_present
        or ((out / "server_calls.jsonl").exists() and (out / "phi.cache.jsonl").exists()),
        {
            "server_calls_exists": (out / "server_calls.jsonl").exists(),
            "cache_exists": (out / "phi.cache.jsonl").exists(),
        },
    )

    expected_health = [cache_key(MODEL_SHA256, prompt) for prompt in HEALTH_PROMPTS]
    expected_eval_all = (
        [cache_key(MODEL_SHA256, row["prompt"]) for row in tasks] if len(tasks) == 600 else []
    )
    expected_eval = expected_eval_all[: len(eval_rows)]
    row_key_bound = all(
        row.get("cache_key") == row.get("expected_cache_key")
        for row in health_rows + eval_rows + repeat_rows
    )
    if generation_rows_present:
        env = preflight.get("environment_fingerprint", {})
        env_required = [
            "python",
            "platform",
            "cpu",
            "llama_cpp_version",
            "llama_shared_libraries",
            "pip_freeze",
        ]
        check(
            "preflight_environment_fingerprint_complete",
            all(key in env and env[key] not in (None, "", {}) for key in env_required)
            and env.get("llama_cpp_version") == "0.3.38",
            {key: key in env for key in env_required},
        )
        check(
            "preflight_weights_and_no_inference_exact",
            preflight.get("weights", {}).get("sha256") == MODEL_SHA256
            and preflight.get("weights", {}).get("bytes") == 2_491_874_688
            and preflight.get("no_inference") is True
            and preflight.get("cost", {}).get("generated_tokens") == 0
            and preflight.get("cost", {}).get("model_inference_calls") == 0,
            {
                "weights_sha256": preflight.get("weights", {}).get("sha256"),
                "generated_tokens": preflight.get("cost", {}).get("generated_tokens"),
            },
        )
        check(
            "preflight_context_and_resources_exact",
            preflight.get("outcome_label") == "PREFLIGHT_PASS"
            and preflight.get("context", {}).get("tasks") == 600
            and preflight.get("context", {}).get("failing_tasks") == 0
            and preflight.get("resources_before_model_load", {}).get("disk_gate_pass") is True
            and preflight.get("resources_before_model_load", {}).get("memory_gate_pass") is True,
            {
                "context_failing_tasks": preflight.get("context", {}).get("failing_tasks"),
                "disk_gate_pass": preflight.get("resources_before_model_load", {}).get(
                    "disk_gate_pass"
                ),
                "memory_gate_pass": preflight.get("resources_before_model_load", {}).get(
                    "memory_gate_pass"
                ),
            },
        )
        check(
            "eval_launch_manifest_exact",
            eval_launch.get("cache_enabled") is True
            and eval_launch.get("cache_initially_empty") is True
            and eval_launch.get("n_ctx") == 2048
            and eval_launch.get("threads") == 4
            and eval_launch.get("cache_bound_to_serving_config") is True,
            {
                "cache_enabled": eval_launch.get("cache_enabled"),
                "cache_initially_empty": eval_launch.get("cache_initially_empty"),
                "n_ctx": eval_launch.get("n_ctx"),
                "threads": eval_launch.get("threads"),
            },
        )
    else:
        check("preflight_environment_fingerprint_complete", True, "no generation evidence present")
        check("preflight_weights_and_no_inference_exact", True, "no generation evidence present")
        check("preflight_context_and_resources_exact", True, "no generation evidence present")
        check("eval_launch_manifest_exact", True, "no generation evidence present")

    check(
        "cache_key_binding",
        row_key_bound
        and [row.get("cache_key") for row in health_rows] == expected_health[: len(health_rows)]
        and [row.get("cache_key") for row in eval_rows] == expected_eval,
        {"tasks": len(tasks), "eval_rows": len(eval_rows)},
    )

    mirrored_keys = [row.get("cache_key") for row in health_rows] + [
        row.get("cache_key") for row in eval_rows
    ]
    planned_keys = expected_health + expected_eval_all
    server_keys = [row.get("key") for row in server_rows]
    cache_keys = [row.get("key") for row in cache_rows]
    mirrored_count = len(mirrored_keys)
    server_prefix_exact = server_keys[:mirrored_count] == mirrored_keys
    extra_keys = server_keys[mirrored_count:]
    next_planned_key = planned_keys[mirrored_count] if mirrored_count < len(planned_keys) else None
    terminal_exact = len(extra_keys) == 0 or (
        len(extra_keys) == 1 and next_planned_key is not None and extra_keys[0] == next_planned_key
    )
    check(
        "server_log_order_terminal_aware",
        server_prefix_exact and terminal_exact,
        {
            "mirrored_completion_rows": mirrored_count,
            "server_rows": len(server_rows),
            "terminal_unmirrored_rows": len(extra_keys),
            "terminal_keys": extra_keys,
            "expected_terminal_key": next_planned_key if extra_keys else None,
        },
    )
    check(
        "cache_rows_match_server_order_terminal_aware",
        cache_keys == server_keys
        and len(cache_rows) == len(server_rows)
        and len(set(cache_keys)) == len(cache_keys),
        {"cache_rows": len(cache_rows), "server_rows": len(server_rows)},
    )

    terminal_detail: dict[str, Any] = {"terminal_unmirrored_rows": 0}
    if extra_keys:
        terminal_index = mirrored_count
        terminal_row = server_rows[terminal_index] if terminal_index < len(server_rows) else {}
        terminal_cpu = float(terminal_row.get("cpu_s") or 0.0)
        total_cpu = sum(float(row.get("cpu_s") or 0.0) for row in server_rows)
        terminal_detail = {
            "terminal_unmirrored_rows": len(extra_keys),
            "suite_position": len(eval_rows) if len(health_rows) == 3 else None,
            "key": extra_keys[0],
            "server_row_sha256": _raw_line_sha256(out / "server_calls.jsonl", terminal_index),
            "cache_row_sha256": _raw_line_sha256(out / "phi.cache.jsonl", terminal_index),
            "wall_seconds": terminal_row.get("wall_s"),
            "cpu_seconds": terminal_cpu,
            "prompt_tokens": terminal_row.get("usage", {}).get("prompt_tokens"),
            "completion_tokens": terminal_row.get("usage", {}).get("completion_tokens"),
            "server_cpu_before_terminal": total_cpu - terminal_cpu,
            "server_cpu_after_terminal": total_cpu,
            "cpu_cap_seconds": STOP_BUDGETS["max_generation_cpu_seconds"],
            "cpu_seconds_over_cap": max(
                0.0, total_cpu - float(STOP_BUDGETS["max_generation_cpu_seconds"])
            ),
            "evidence_handling": (
                "preserved in raw server/cache rows, deliberately absent from "
                "completions_eval.jsonl, never accuracy-scored"
            ),
        }
    check(
        "terminal_unmirrored_row_exactly_classified",
        len(extra_keys) == 0 or terminal_detail.get("key") == next_planned_key,
        terminal_detail,
    )

    cache_by_key = {row["key"]: row for row in cache_rows}
    text_matches = []
    for row in health_rows + eval_rows:
        cached = cache_by_key.get(row.get("cache_key"), {}).get("response", {})
        cached_text = cached.get("choices", [{}])[0].get("message", {}).get("content")
        text_matches.append(cached_text == row.get("text"))
    check(
        "first_completion_text_matches_cache",
        all(text_matches),
        {"compared_rows": len(text_matches), "mismatches": text_matches.count(False)},
    )
    check(
        "all_generations_first_cache_misses",
        all(row.get("cache") == "miss" for row in server_rows + repeat_server_rows)
        and all(row.get("cache") == "miss" for row in health_rows + eval_rows + repeat_rows),
        None,
    )
    server_sessions = {row.get("session") for row in server_rows}
    completion_sessions = {row.get("session") for row in health_rows + eval_rows}
    check(
        "single_eval_session",
        not generation_rows_present
        or (len(server_sessions) == 1 and server_sessions == completion_sessions),
        {
            "server": sorted(str(x) for x in server_sessions),
            "completion": sorted(str(x) for x in completion_sessions),
        },
    )
    check(
        "cache_environment_binding_exact",
        all(
            row.get("weights_sha256") == MODEL_SHA256
            and row.get("model") == MODEL_ID
            and row.get("serving_fingerprint") == serving_fingerprint()
            and row.get("session") in server_sessions
            for row in cache_rows
        ),
        {"cache_rows": len(cache_rows), "serving_fingerprint": serving_fingerprint()},
    )
    check(
        "server_generation_config_exact",
        not generation_rows_present
        or all(
            row.get("model") == MODEL_ID
            and row.get("temperature") == 0.0
            and row.get("max_tokens") == 96
            and row.get("threads") == 4
            for row in server_rows
        ),
        {"server_rows": len(server_rows)},
    )
    health_wall = sum(float(row.get("wall_seconds") or 0.0) for row in health_rows)
    check(
        "health_early_abort_threshold_exact",
        not health_rows or health_wall <= 180.0,
        {"health_wall_seconds": health_wall, "threshold_seconds": 180.0},
    )

    check(
        "timestamps_nondecreasing",
        all(
            float(rows[index].get(time_key, 0.0)) <= float(rows[index + 1].get(time_key, 0.0))
            for rows, time_key in ((server_rows, "at"), (cache_rows, "generated_at"))
            for index in range(max(0, len(rows) - 1))
        ),
        None,
    )

    check(
        "repeat_partial_order_and_session",
        len(repeat_rows) == 0
        or (
            repeat_positions == REPEAT_POSITIONS[: len(repeat_rows)]
            and len({row.get("session") for row in repeat_rows}) == 1
            and {row.get("session") for row in repeat_rows} != server_sessions
        ),
        {"repeat_rows": len(repeat_rows)},
    )
    check(
        "driver_cpu_matches_server_log",
        bool(status)
        and abs(
            float(status.get("server_cpu_seconds_observed", -1.0))
            - sum(float(row.get("cpu_s") or 0.0) for row in server_rows)
        )
        < 0.01,
        {
            "status": status.get("server_cpu_seconds_observed") if status else None,
            "server_sum": sum(float(row.get("cpu_s") or 0.0) for row in server_rows),
        },
    )
    check(
        "max_tokens_never_exceeded",
        all(
            int(row.get("token_usage", {}).get("completion_tokens") or 0) <= 96
            for row in health_rows + eval_rows + repeat_rows
        )
        and all(
            int(row.get("usage", {}).get("completion_tokens") or 0) <= 96
            for row in server_rows + repeat_server_rows
        ),
        None,
    )

    progress_path = out / "prefetch.stdout"
    progress_ok = True
    if generation_rows_present:
        progress_ok = progress_path.exists() and (out / "prefetch.stderr").exists()
        if progress_ok:
            allowed = {"completed_eval", "requests", "wall_seconds", "server_cpu_seconds"}
            progress_ok = (out / "prefetch.stderr").stat().st_size == 0 and all(
                set(json.loads(line)) <= allowed
                for line in progress_path.read_text().splitlines()
                if line.strip()
            )
    check("progress_output_blinded", progress_ok, None)

    protocol_path = repo_root / "docs" / "VNEXT-HIDDEN-PILOT.md"
    protocol_sha = sha256_file(protocol_path) if protocol_path.exists() else None
    check(
        "protocol_hash_matches",
        bool(manifest) and manifest.get("protocol", {}).get("sha256") == protocol_sha,
        {
            "manifest": manifest.get("protocol", {}).get("sha256") if manifest else None,
            "current": protocol_sha,
        },
    )
    code_provenance = manifest.get("code_provenance", {}) if manifest else {}
    freeze_revision = code_provenance.get("git_revision")
    freeze_hashes = code_provenance.get("file_sha256", {})
    freeze_matches = {}
    freeze_error = None
    if freeze_revision and isinstance(freeze_hashes, dict):
        for relative, expected in sorted(freeze_hashes.items()):
            proc = subprocess.run(
                ["git", "show", f"{freeze_revision}:{relative}"],
                cwd=repo_root,
                capture_output=True,
                check=False,
            )
            if proc.returncode != 0:
                freeze_matches[relative] = False
                freeze_error = proc.stderr.decode(errors="replace")[-200:]
            else:
                freeze_matches[relative] = hashlib.sha256(proc.stdout).hexdigest() == expected
    check(
        "measurement_code_freeze_provenance_exact",
        bool(freeze_revision)
        and bool(freeze_hashes)
        and all(freeze_matches.values())
        and freeze_error is None,
        {
            "git_revision": freeze_revision,
            "files": len(freeze_hashes),
            "mismatches": sorted(name for name, ok in freeze_matches.items() if not ok),
            "error": freeze_error,
        },
    )

    check(
        "suite_hash_registered",
        bool(manifest)
        and manifest.get("generator", {}).get("eval_suite_sha256") == EVAL_SUITE_SHA256,
        manifest.get("generator", {}).get("eval_suite_sha256") if manifest else None,
    )

    total_cpu = sum(float(row.get("cpu_s") or 0.0) for row in server_rows + repeat_server_rows)
    total_wall = sum(float(row.get("wall_s") or 0.0) for row in server_rows + repeat_server_rows)
    total_requests = len(server_rows) + len(repeat_server_rows)
    check(
        "generation_cpu_cap_exact",
        total_cpu <= float(STOP_BUDGETS["max_generation_cpu_seconds"]),
        {
            "cap_seconds": STOP_BUDGETS["max_generation_cpu_seconds"],
            "observed_cpu_seconds": total_cpu,
            "cpu_seconds_over_cap": max(
                0.0, total_cpu - float(STOP_BUDGETS["max_generation_cpu_seconds"])
            ),
        },
    )
    check(
        "generation_request_cap_exact",
        total_requests <= int(STOP_BUDGETS["max_requests"]),
        {"cap_requests": STOP_BUDGETS["max_requests"], "observed_requests": total_requests},
    )
    check(
        "generation_wall_cap_exact",
        total_wall <= float(STOP_BUDGETS["max_generation_wall_seconds"]),
        {
            "cap_seconds": STOP_BUDGETS["max_generation_wall_seconds"],
            "observed_wall_seconds": total_wall,
        },
    )

    cost = summary.get("cost", {}) if summary else {}
    cost_shape_ok = isinstance(cost, dict) and all(
        isinstance(cost.get(category), dict)
        and {"wall_seconds", "cpu_seconds", "prompt_tokens", "completion_tokens", "bytes"}
        <= set(cost[category])
        for category in COST_CATEGORIES
    )
    check(
        "summary_cost_block_categories_present",
        cost_shape_ok,
        {"missing": [category for category in COST_CATEGORIES if category not in cost]},
    )
    cost_reconciles = False
    if cost_shape_ok:
        health_totals = _completion_totals(health_rows)
        repeat_totals = _completion_totals(repeat_rows)
        cache_hit_totals = _server_totals(
            [row for row in server_rows + repeat_server_rows if row.get("cache") == "hit"]
        )
        download_json = _json(out / "download_phi.json") or {}
        exact_numeric_pairs = [
            (cost["health"].get("wall_seconds"), health_totals["wall_seconds"]),
            (cost["health"].get("cpu_seconds"), health_totals["cpu_seconds"]),
            (cost["repeat"].get("wall_seconds"), repeat_totals["wall_seconds"]),
            (cost["repeat"].get("cpu_seconds"), repeat_totals["cpu_seconds"]),
            (cost["cache_hit"].get("wall_seconds"), cache_hit_totals["wall_seconds"]),
            (cost["cache_hit"].get("cpu_seconds"), cache_hit_totals["cpu_seconds"]),
            (cost["download"].get("wall_seconds"), float(download_json.get("wall_seconds") or 0.0)),
            (cost["download"].get("cpu_seconds"), float(download_json.get("cpu_seconds") or 0.0)),
        ]
        numeric_exact = all(
            value is not None and abs(float(value) - float(expected)) < 1e-6
            for value, expected in exact_numeric_pairs
        )
        cost_reconciles = (
            cost.get("model_inference_calls") == total_requests
            and numeric_exact
            and int(cost["health"].get("calls", -1)) == len(health_rows)
            and int(cost["repeat"].get("calls", -1)) == len(repeat_rows)
            and int(cost["cache_hit"].get("cache_hits", -1)) == cache_hit_totals["cache_hits"]
            and cost["download"].get("bytes") == download_json.get("bytes_written_or_read")
            and cost["scoring"].get("status") == "not_run_incomplete_no_accuracy"
            and int(cost["eval"].get("mirrored_completion_rows", -1)) == len(eval_rows)
            and int(cost["eval"].get("terminal_unmirrored_server_rows", -1)) == len(extra_keys)
        )
    check(
        "summary_cost_block_reconciles_raw_logs",
        cost_reconciles,
        {
            "model_inference_calls": cost.get("model_inference_calls")
            if isinstance(cost, dict)
            else None,
            "server_requests": total_requests,
            "eval_completion_rows": len(eval_rows),
            "terminal_unmirrored_rows": len(extra_keys),
        },
    )

    download = _json(out / "download_phi.json") or {}
    disk_provenance = _json(out / "predownload_disk_provenance.json") or {}
    direct_disk = download.get("pre_download_disk_free_bytes") is not None or (
        disk_provenance.get("direct_measurement_available") is True
        and disk_provenance.get("pre_download_disk_free_bytes") is not None
    )
    disclosed_missing_disk = (
        disk_provenance.get("direct_measurement_available") is False
        and disk_provenance.get("unrecoverable_post_hoc") is True
    )
    check(
        "predownload_disk_provenance_disclosed",
        direct_disk or disclosed_missing_disk,
        {
            "direct_measurement_available": True if direct_disk else False,
            "corrective_provenance_present": bool(disk_provenance),
        },
    )

    test_provenance = _json(out / "preinference_mock_test_provenance.json") or {}
    direct_test_log = test_provenance.get("executed_before_weights_download") is True
    disclosed_missing_test_log = (
        test_provenance.get("direct_log_available") is False
        and test_provenance.get("unrecoverable_post_hoc") is True
    )
    check(
        "preinference_mock_test_provenance_disclosed",
        direct_test_log or disclosed_missing_test_log,
        {
            "direct_log_available": True if direct_test_log else False,
            "corrective_provenance_present": bool(test_provenance),
        },
    )

    artifact_integrity_pass = all(
        row["pass"] for name, row in checks.items() if name not in PROTOCOL_EXACT_CHECKS
    )
    protocol_exact_pass = all(
        row["pass"] for name, row in checks.items() if name in PROTOCOL_EXACT_CHECKS
    )
    protocol_deviations = [
        {
            "check": name,
            **(
                row.get("detail")
                if isinstance(row.get("detail"), dict)
                else {"detail": row.get("detail")}
            ),
        }
        for name, row in checks.items()
        if name in PROTOCOL_EXACT_CHECKS and not row["pass"]
    ]
    return {
        "schema_version": "vnext-hidden-incomplete-operational-audit-v2",
        "pass": artifact_integrity_pass and protocol_exact_pass,
        "artifact_integrity_pass": artifact_integrity_pass,
        "protocol_exact_pass": protocol_exact_pass,
        "protocol_deviations": protocol_deviations,
        "checks": checks,
        "counts": {
            "health_rows": len(health_rows),
            "eval_rows": len(eval_rows),
            "repeat_rows": len(repeat_rows),
            "server_rows": len(server_rows),
            "repeat_server_rows": len(repeat_server_rows),
            "cache_rows": len(cache_rows),
            "terminal_unmirrored_rows": len(extra_keys),
        },
        "terminal_unmirrored_rows": [terminal_detail] if extra_keys else [],
        "model_calls": 0,
    }
