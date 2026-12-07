"""Fresh-server no-cache D030 repeat audit. Completions are never printed."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from experiments.vnext_hidden.prefetch_hidden import post_json, read_log_rows  # noqa: E402
from lossbench.vnext.pilot import (  # noqa: E402
    MAX_TOKENS,
    MODEL_ID,
    MODEL_SHA256,
    REPEAT_POSITIONS,
    STOP_BUDGETS,
    TEMPERATURE,
    cache_key,
    read_jsonl,
)


def wait_ready(proc: subprocess.Popen, stdout_path: Path, timeout: float = 600.0) -> str:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            stderr = stdout_path.with_suffix(".stderr").read_text(errors="replace")
            raise RuntimeError(f"repeat server exited before readiness: {stderr[-1000:]}")
        if stdout_path.exists():
            text = stdout_path.read_text(errors="replace")
            for line in text.splitlines():
                if line.startswith("ready ") and " session " in line:
                    return line.rsplit(" session ", 1)[1].split()[0]
        time.sleep(1)
    raise TimeoutError("repeat server did not become ready")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
        handle.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18751)
    parser.add_argument("--positions-from-seed", type=int, default=20261205)
    parser.add_argument("--sample-size", type=int, default=60)
    parser.add_argument("--fresh-server-no-cache", action="store_true", required=True)
    args = parser.parse_args()
    if args.positions_from_seed != 20261205 or args.sample_size != 60:
        raise SystemExit("registered repeat positions/sample size may not be changed")

    status_path = args.out_dir / "run_status.json"
    if not status_path.exists():
        raise SystemExit("eval generation status is absent; repeat cannot begin")
    status = json.loads(status_path.read_text())
    if status.get("outcome_label") != "EVAL_GENERATION_COMPLETE_BLINDED":
        raise SystemExit("eval generation is not complete and blinded")
    repeat_path = args.out_dir / "completions_repeat.jsonl"
    if repeat_path.exists() and repeat_path.stat().st_size:
        raise SystemExit("D030 forbids restarting/resuming a partial repeat audit")

    tasks = read_jsonl(args.manifest / "tasks.jsonl")
    rows_by_position = {row["suite_position"]: row for row in tasks}
    if sorted(rows_by_position) != list(range(600)):
        raise SystemExit("manifest positions are malformed")
    missing = [position for position in REPEAT_POSITIONS if position not in rows_by_position]
    if missing:
        raise SystemExit(f"repeat positions absent from manifest: {missing}")

    stdout_path = args.out_dir / "repeat_server.stdout"
    stderr_path = args.out_dir / "repeat_server.stderr"
    log_path = args.out_dir / "repeat_server_calls.jsonl"
    launch_path = args.out_dir / "repeat_server_launch.json"
    for path in (stdout_path, stderr_path, log_path, launch_path):
        if path.exists():
            path.unlink()
    command = [
        sys.executable,
        str(ROOT / "experiments" / "local_llm" / "serve.py"),
        "--port",
        str(args.port),
        "--threads",
        "4",
        "--n-ctx",
        "2048",
        "--log",
        str(log_path),
        "--launch-manifest",
        str(launch_path),
        "--bind-cache-to-serving-config",
        "--model",
        f"{MODEL_ID}={args.weights}@{MODEL_SHA256}",
    ]
    started = time.perf_counter()
    cpu_started = time.process_time()
    stdout_handle = stdout_path.open("w")
    stderr_handle = stderr_path.open("w")
    proc = subprocess.Popen(command, stdout=stdout_handle, stderr=stderr_handle)
    completed = 0
    try:
        session = wait_ready(proc, stdout_path)
        prior_requests = int(status["requests_completed"])
        prior_wall = float(status["wall_seconds"])
        prior_server_cpu = float(status["server_cpu_seconds_observed"])
        repeat_server_cpu = 0.0
        for position in REPEAT_POSITIONS:
            task_row = rows_by_position[position]
            before = len(read_log_rows(log_path))
            elapsed_total = prior_wall + (time.perf_counter() - started)
            remaining = STOP_BUDGETS["max_generation_wall_seconds"] - elapsed_total
            if remaining <= 0:
                raise TimeoutError("generation wall budget exhausted before repeat completion")
            body = {
                "model": MODEL_ID,
                "messages": [{"role": "user", "content": task_row["prompt"]}],
                "temperature": TEMPERATURE,
                "max_tokens": MAX_TOKENS,
            }
            response = post_json(
                f"http://127.0.0.1:{args.port}/v1", body, timeout=min(3600.0, remaining)
            )
            new_rows = read_log_rows(log_path)[before:]
            if len(new_rows) != 1:
                raise RuntimeError(f"expected one repeat server row, saw {len(new_rows)}")
            log_row = new_rows[0]
            repeat_server_cpu += float(log_row.get("cpu_s", 0.0))
            if log_row.get("session") != session:
                raise RuntimeError("repeat row session does not match fresh launch")
            if log_row.get("cache") not in {"miss", "off"}:
                raise RuntimeError("repeat call was answered from a cache")
            choice = response.get("choices", [{}])[0]
            usage = response.get("usage", {})
            row = {
                "arm": MODEL_ID,
                "suite_position": position,
                "task_id": task_row["task_id"],
                "prompt_sha256": task_row["prompt_sha256"],
                "input_state_sha256": task_row["input_state_sha256"],
                "cache_key": log_row.get("key"),
                "expected_cache_key": cache_key(MODEL_SHA256, task_row["prompt"]),
                "cache": log_row.get("cache"),
                "text": choice.get("message", {}).get("content"),
                "finish_reason": choice.get("finish_reason"),
                "provider_model": response.get("model"),
                "usage_reported": bool(usage),
                "token_usage": {
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                },
                "error": None,
                "session": session,
                "wall_seconds": log_row.get("wall_s"),
                "cpu_seconds": log_row.get("cpu_s"),
            }
            if row["cache_key"] != row["expected_cache_key"]:
                raise RuntimeError("repeat key does not match registered serving fingerprint")
            append_jsonl(repeat_path, row)
            completed += 1
            total_cpu = prior_server_cpu + repeat_server_cpu
            if prior_requests + completed > STOP_BUDGETS["max_requests"]:
                raise RuntimeError("generation request cap exhausted")
            if total_cpu > STOP_BUDGETS["max_generation_cpu_seconds"]:
                raise RuntimeError("generation CPU budget exhausted")
            if completed % 10 == 0:
                print(json.dumps({"completed_repeat": completed}, sort_keys=True), flush=True)
    except (
        TimeoutError,
        RuntimeError,
        urllib.error.URLError,
        json.JSONDecodeError,
        OSError,
    ) as exc:
        try:
            proc.terminate()
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        stdout_handle.close()
        stderr_handle.close()
        status_path.write_text(
            json.dumps(
                {
                    "outcome_label": "INCOMPLETE_NO_MODEL_EVIDENCE",
                    "reason": str(exc),
                    "repeat_completed": completed,
                    "no_resume": True,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        raise SystemExit(1) from exc
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        stdout_handle.close()
        stderr_handle.close()

    launch = json.loads(launch_path.read_text())
    if launch.get("cache_enabled") or launch.get("cache_paths"):
        raise SystemExit("repeat launch manifest unexpectedly contains a cache")
    status_path.write_text(
        json.dumps(
            {
                "outcome_label": "ALL_GENERATIONS_COMPLETE_BLINDED",
                "requests_completed": int(status["requests_completed"]) + completed,
                "eval_wall_seconds": status["wall_seconds"],
                "repeat_wall_seconds": time.perf_counter() - started,
                "repeat_client_cpu_seconds": time.process_time() - cpu_started,
                "repeat_session": session,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(json.dumps({"completed_repeat": completed}, sort_keys=True))


if __name__ == "__main__":
    main()
