"""Replay-only structural/scientific validation of a D030 pilot artifact."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

try:
    from .incomplete_forensics import audit_incomplete_artifact
except ImportError:  # direct script execution
    from incomplete_forensics import audit_incomplete_artifact

from lossbench.vnext.pilot import (  # noqa: E402
    EVAL_SUITE_SHA256,
    EVAL_TASKS,
    HEALTH_PROMPTS,
    MODEL_SHA256,
    REPEAT_POSITIONS,
    cache_key,
    read_jsonl,
    sha256_file,
)

COMPLETE_REQUIRED = [
    "run_manifest.json",
    "preflight.json",
    "completions_eval.jsonl",
    "completions_repeat.jsonl",
    "completions_health.jsonl",
    "server_calls.jsonl",
    "repeat_server_calls.jsonl",
    "eval_server_launch.json",
    "repeat_server_launch.json",
    "task_outcomes.jsonl",
    "control_vectors.json",
    "repeat_audit.json",
    "summary.json",
    "pilot_tasks.jsonl",
    "phi.cache.jsonl",
]


BASE_REQUIRED = ["run_manifest.json", "summary.json"]
INCOMPLETE_LABELS = {
    "INCOMPLETE_NO_MODEL_EVIDENCE",
    "INFEASIBLE_CONTEXT",
    "INSTRUMENT_INVALID",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--require-zero-model-calls", action="store_true", required=True)
    args = parser.parse_args()
    started_wall = time.perf_counter()
    started_cpu = time.process_time()
    out = args.directory
    checks: dict[str, dict[str, Any]] = {}

    def check(name: str, passed: bool, detail: Any = None) -> None:
        checks[name] = {"pass": bool(passed), "detail": detail}

    base_missing = [name for name in BASE_REQUIRED if not (out / name).exists()]
    if base_missing:
        checks["required_files"] = {"pass": False, "detail": {"missing": base_missing}}
        result = {
            "schema_version": "vnext-hidden-pilot-validation-v1",
            "pass": False,
            "checks": checks,
        }
        (out / "validation.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        raise SystemExit(1)

    manifest = json.loads((out / "run_manifest.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    incomplete_label = summary.get("outcome_label")
    if incomplete_label in INCOMPLETE_LABELS or summary.get("accuracy_scored") is False:
        eval_count = 0
        repeat_count = 0
        if (out / "completions_eval.jsonl").exists():
            eval_count = len(read_jsonl(out / "completions_eval.jsonl"))
        if (out / "completions_repeat.jsonl").exists():
            repeat_count = len(read_jsonl(out / "completions_repeat.jsonl"))
        check(
            "incomplete_label",
            incomplete_label in INCOMPLETE_LABELS and summary.get("accuracy_scored") is False,
            incomplete_label,
        )
        check(
            "incomplete_not_scored",
            not (out / "task_outcomes.jsonl").exists()
            and not (out / "control_vectors.json").exists()
            and 0 <= eval_count <= 600
            and 0 <= repeat_count <= 60
            and not (eval_count == 600 and repeat_count == 60)
            and (repeat_count == 0 or eval_count == 600),
            {"eval_rows": eval_count, "repeat_rows": repeat_count},
        )
        status_path = out / "run_status.json"
        status_ok = True
        if status_path.exists():
            status_ok = (
                json.loads(status_path.read_text()).get("outcome_label") in INCOMPLETE_LABELS
            )
        preflight_ok = True
        if (out / "preflight.json").exists():
            preflight_ok = json.loads((out / "preflight.json").read_text()).get(
                "outcome_label"
            ) in {incomplete_label, "PREFLIGHT_PASS"}
        check("incomplete_provenance_consistent", status_ok and preflight_ok, None)
        forensic = audit_incomplete_artifact(out, ROOT)
        for name, row in forensic["checks"].items():
            checks[f"forensic_{name}"] = row
        checks["forensic_artifact_integrity"] = {
            "pass": forensic["artifact_integrity_pass"],
            "detail": {
                "protocol_exact_pass": forensic["protocol_exact_pass"],
                "protocol_deviations": forensic["protocol_deviations"],
                "counts": forensic["counts"],
            },
        }
        result = {
            "schema_version": "vnext-hidden-pilot-validation-v1",
            "pass": all(row["pass"] for row in checks.values()),
            "checks": checks,
            "cost": {
                "validation_wall_seconds": time.perf_counter() - started_wall,
                "validation_cpu_seconds": time.process_time() - started_cpu,
                "model_calls": 0,
            },
        }
        (out / "validation.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"pass": result["pass"]}, sort_keys=True))
        if not result["pass"]:
            raise SystemExit(1)
        return

    missing = [name for name in COMPLETE_REQUIRED if not (out / name).exists()]
    check("required_files", not missing, {"missing": missing})
    if missing:
        result = {
            "schema_version": "vnext-hidden-pilot-validation-v1",
            "pass": False,
            "checks": checks,
        }
        (out / "validation.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        raise SystemExit(1)

    preflight = json.loads((out / "preflight.json").read_text())
    eval_rows = read_jsonl(out / "completions_eval.jsonl")
    repeat_rows = read_jsonl(out / "completions_repeat.jsonl")
    health_rows = read_jsonl(out / "completions_health.jsonl")
    server_rows = read_jsonl(out / "server_calls.jsonl")
    repeat_server_rows = read_jsonl(out / "repeat_server_calls.jsonl")
    outcomes = read_jsonl(out / "task_outcomes.jsonl")
    controls = json.loads((out / "control_vectors.json").read_text())
    repeat_audit = json.loads((out / "repeat_audit.json").read_text())
    eval_launch = json.loads((out / "eval_server_launch.json").read_text())
    repeat_launch = json.loads((out / "repeat_server_launch.json").read_text())
    cache_rows = read_jsonl(out / "phi.cache.jsonl")

    protocol_sha = sha256_file(ROOT / "docs" / "VNEXT-HIDDEN-PILOT.md")
    check(
        "protocol_hash",
        manifest.get("protocol", {}).get("sha256") == protocol_sha,
        {"manifest": manifest.get("protocol", {}).get("sha256"), "current": protocol_sha},
    )
    check(
        "suite_hash",
        manifest.get("generator", {}).get("eval_suite_sha256") == EVAL_SUITE_SHA256,
        manifest.get("generator", {}).get("eval_suite_sha256"),
    )
    check(
        "preflight_pass",
        preflight.get("outcome_label") == "PREFLIGHT_PASS",
        preflight.get("outcome_label"),
    )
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
        "environment_fingerprint_complete",
        all(key in env and env[key] not in (None, "", {}) for key in env_required)
        and env.get("llama_cpp_version") == "0.3.38",
        {key: key in env for key in env_required},
    )
    check(
        "context_precheck",
        preflight.get("context", {}).get("failing_tasks") == 0
        and preflight.get("context", {}).get("tasks") == EVAL_TASKS,
        preflight.get("context", {}).get("failing_tasks"),
    )

    check(
        "counts",
        len(eval_rows) == 600 and len(repeat_rows) == 60 and len(health_rows) == 3,
        {"eval": len(eval_rows), "repeat": len(repeat_rows), "health": len(health_rows)},
    )
    check(
        "generation_order",
        [row["suite_position"] for row in eval_rows] == list(range(600))
        and [row["suite_position"] for row in repeat_rows] == REPEAT_POSITIONS,
        None,
    )
    task_rows = read_jsonl(out / "pilot_tasks.jsonl")
    expected_health_keys = [cache_key(MODEL_SHA256, prompt) for prompt in HEALTH_PROMPTS]
    expected_eval_keys = [cache_key(MODEL_SHA256, row["prompt"]) for row in task_rows]
    row_key_bound = all(
        row.get("cache_key") == row.get("expected_cache_key")
        for row in eval_rows + repeat_rows + health_rows
    )
    check(
        "cache_key_binding",
        row_key_bound
        and len(task_rows) == 600
        and [row.get("cache_key") for row in eval_rows] == expected_eval_keys
        and [row.get("key") for row in server_rows[3:]] == expected_eval_keys,
        {"tasks": len(task_rows)},
    )
    check(
        "eval_cache_firsts",
        len(cache_rows) == 603
        and len({row["key"] for row in cache_rows}) == 603
        and all(row.get("serving_fingerprint") for row in cache_rows),
        {"cache_rows": len(cache_rows), "unique_keys": len({row["key"] for row in cache_rows})},
    )
    cache_by_key = {row["key"]: row for row in cache_rows}
    text_matches = []
    for row in eval_rows + health_rows:
        cached = cache_by_key.get(row["cache_key"], {}).get("response", {})
        cached_text = cached.get("choices", [{}])[0].get("message", {}).get("content")
        text_matches.append(cached_text == row.get("text"))
    check(
        "first_completions_match_cache",
        all(text_matches),
        {"mismatches": text_matches.count(False)},
    )

    eval_sessions = {row.get("session") for row in eval_rows + health_rows}
    repeat_sessions = {row.get("session") for row in repeat_rows}
    check(
        "distinct_generation_sessions",
        len(eval_sessions) == 1 and len(repeat_sessions) == 1 and eval_sessions != repeat_sessions,
        {"eval": sorted(eval_sessions), "repeat": sorted(repeat_sessions)},
    )
    check(
        "eval_launch_manifest",
        eval_launch.get("cache_enabled") is True
        and eval_launch.get("cache_initially_empty") is True
        and eval_launch.get("n_ctx") == 2048
        and eval_launch.get("threads") == 4
        and eval_launch.get("cache_bound_to_serving_config") is True,
        eval_launch,
    )
    check(
        "repeat_fresh_no_cache_interlock",
        repeat_launch.get("cache_enabled") is False
        and repeat_launch.get("cache_paths") == []
        and repeat_launch.get("session") in repeat_sessions
        and repeat_launch.get("pid") != eval_launch.get("pid")
        and repeat_launch.get("started_at", 0) > eval_launch.get("started_at", 0)
        and repeat_launch.get("started_at", 0) > max(float(row.get("at", 0)) for row in server_rows)
        and repeat_launch.get("cache_bound_to_serving_config") is True
        and all("--cache" not in str(part) for part in repeat_launch.get("argv", [])),
        {
            "repeat_cache_enabled": repeat_launch.get("cache_enabled"),
            "repeat_pid": repeat_launch.get("pid"),
            "eval_pid": eval_launch.get("pid"),
        },
    )
    check(
        "server_log_interlock",
        len(server_rows) == 603
        and len(repeat_server_rows) == 60
        and {row.get("session") for row in server_rows} == eval_sessions
        and {row.get("session") for row in repeat_server_rows} == repeat_sessions
        and all(row.get("cache") == "miss" for row in server_rows + repeat_server_rows),
        {"eval_rows": len(server_rows), "repeat_rows": len(repeat_server_rows)},
    )
    check(
        "health_key_order",
        [row.get("key") for row in server_rows[:3]] == expected_health_keys,
        None,
    )

    pass_counts = controls.get("pass_counts", {})
    check(
        "fixed_control_counts",
        pass_counts.get("explicit_lookup") == 172 and pass_counts.get("naive_latest") == 318,
        pass_counts,
    )
    check("outcome_rows", len(outcomes) == 600, len(outcomes))
    check(
        "repeat_audit_shape",
        repeat_audit.get("compared") == 60
        and repeat_audit.get("positions") == REPEAT_POSITIONS
        and len(repeat_audit.get("rows", [])) == 60,
        repeat_audit.get("compared"),
    )
    total_wall = sum(float(row.get("wall_s", 0)) for row in server_rows + repeat_server_rows)
    total_cpu = sum(float(row.get("cpu_s", 0)) for row in server_rows + repeat_server_rows)
    check(
        "stop_budgets_observed",
        len(server_rows) + len(repeat_server_rows) <= 663
        and total_wall <= 21600
        and total_cpu <= 41400,
        {
            "requests": len(server_rows) + len(repeat_server_rows),
            "wall": total_wall,
            "cpu": total_cpu,
        },
    )
    check(
        "summary_scientific_shape",
        summary.get("schema_version") == "vnext-hidden-pilot-summary-v1.0"
        and summary.get("primary_outcome_label")
        in {
            "BELOW_COMPARATOR_FIXED_ARTIFACT",
            "FIXED_SUITE_COMPARATOR_SEPARATION_STABLE",
            "FIXED_SUITE_COMPARATOR_SEPARATION_STABILITY_SENSITIVE",
            "EXPLICIT_LOOKUP_SEPARATION_ONLY",
            "SEPARATION_NOT_OBSERVED_FIXED_ARTIFACT",
        }
        and summary.get("cost", {}).get("paid_api_usd") == 0.0
        and summary.get("cost", {}).get("gpu_seconds") == 0.0
        and summary.get("cost", {}).get("human_labels") == 0,
        summary.get("primary_outcome_label"),
    )
    check(
        "blinding_zero_model_calls_in_validation",
        args.require_zero_model_calls is True,
        "this validator performs file parsing and arithmetic only",
    )

    result = {
        "schema_version": "vnext-hidden-pilot-validation-v1",
        "pass": all(row["pass"] for row in checks.values()),
        "checks": checks,
        "cost": {
            "validation_wall_seconds": time.perf_counter() - started_wall,
            "validation_cpu_seconds": time.process_time() - started_cpu,
            "model_calls": 0,
        },
    }
    (out / "validation.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"pass": result["pass"]}, sort_keys=True))
    if not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
