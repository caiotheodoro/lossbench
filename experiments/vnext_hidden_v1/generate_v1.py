"""D034 generation driver. Refuses resume and fails closed on hard caps."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lossbench.vnext.pilot_v1 import (  # noqa: E402
    ADMISSION_CPU_RESERVE_SECONDS,
    ADMISSION_WALL_RESERVE_SECONDS,
    GENERATION_CPU_CAP_SECONDS,
    GENERATION_WALL_CAP_SECONDS,
    MAX_REQUESTS,
    MAX_TOKENS,
    MODEL_ID,
    REQUEST_TIMEOUT_SECONDS,
    TEMPERATURE,
    cache_key,
    append_chained_jsonl,
    atomic_write_json,
    incomplete_summary,
    read_jsonl,
)

CLOCK_TICKS = os.sysconf(os.sysconf_names.get("SC_CLK_TCK", "SC_CLK_TCK"))


def process_cpu_seconds(pid: int) -> float:
    try:
        parts = Path(f"/proc/{pid}/stat").read_text().split()
        return (int(parts[13]) + int(parts[14])) / CLOCK_TICKS
    except (FileNotFoundError, IndexError, ValueError):
        return 0.0


def post_json(base_url: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def launch_server(
    evidence: Path, phase: str, weights: Path, cache: bool, port: int
) -> tuple[subprocess.Popen, Any, Any]:
    stdout = (evidence / f"{phase}_server.stdout").open("w")
    stderr = (evidence / f"{phase}_server.stderr").open("w")
    command = [
        sys.executable,
        str(ROOT / "experiments" / "local_llm" / "serve.py"),
        "--port",
        str(port),
        "--threads",
        "4",
        "--n-ctx",
        "2048",
        "--log",
        str(evidence / ("server_calls.jsonl" if phase == "eval" else "repeat_server_calls.jsonl")),
        "--model",
        f"{MODEL_ID}={weights}@01999f17c39cc3074afae5e9c539bc82d45f2dd7faa3917c66cbef76fce8c0c2",
        "--launch-manifest",
        str(evidence / f"{phase}_server_launch.json"),
        "--hash-chain-log",
        "--bind-cache-to-serving-config",
    ]
    if cache:
        command += ["--cache", str(evidence / "phi_v1.cache.jsonl"), "--require-empty-cache"]
    process = subprocess.Popen(command, stdout=stdout, stderr=stderr)
    return process, stdout, stderr


def wait_ready(port: int, timeout: float = 900.0) -> None:
    """Wait for a TCP accept without sending any generation or HTTP request."""

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                return
        except (ConnectionRefusedError, OSError):
            time.sleep(0.25)
    raise TimeoutError("server did not open its loopback port before timeout")


def read_new_log_rows(path: Path, before: int) -> list[dict[str, Any]]:
    rows = read_jsonl(path) if path.exists() else []
    return rows[before:]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18744)
    args = parser.parse_args()
    evidence = args.evidence_dir
    status_path = evidence / "run_status.json"
    status = json.loads(status_path.read_text())
    if status.get("outcome_label") != "PREFLIGHT_PASS_GENERATION_AUTHORIZED":
        raise SystemExit("generation driver requires exact preflight authorization")
    for name in ("completions_health.jsonl", "completions_eval.jsonl", "completions_repeat.jsonl"):
        if (evidence / name).exists() and (evidence / name).stat().st_size:
            status.update(
                {
                    "outcome_label": "INCOMPLETE_NO_MODEL_EVIDENCE",
                    "reason": "refused post-interruption resume",
                }
            )
            atomic_write_json(status_path, status)
            raise SystemExit("D034 forbids resuming partial generation evidence")

    driver_stdout = (evidence / "driver.stdout").open("w")
    driver_stderr = (evidence / "driver.stderr").open("w")
    sys.stdout = driver_stdout  # type: ignore[assignment]
    sys.stderr = driver_stderr  # type: ignore[assignment]
    started_wall = time.perf_counter()
    client_cpu0 = time.process_time()
    request_count = 0
    generation_cpu_at_stop = 0.0
    server_cpu_offset = 0.0

    def usage(server: subprocess.Popen) -> dict[str, float]:
        server_cpu = server_cpu_offset + process_cpu_seconds(server.pid)
        client_cpu = time.process_time() - client_cpu0
        return {
            "server_process_cpu_seconds_including_model_load_and_idle": server_cpu,
            "client_process_cpu_seconds": client_cpu,
            "generation_cpu_seconds": server_cpu + client_cpu,
            "generation_wall_seconds": time.perf_counter() - started_wall,
        }

    def stop_incomplete(reason: str, server: subprocess.Popen | None = None) -> None:
        if server and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
        status.update(
            {
                "outcome_label": "INCOMPLETE_NO_MODEL_EVIDENCE",
                "reason": reason,
                "generation_started": True,
            }
        )
        atomic_write_json(status_path, status)
        atomic_write_json(
            evidence / "summary.json", incomplete_summary(reason, "INCOMPLETE_NO_MODEL_EVIDENCE")
        )
        raise SystemExit(1)

    eval_server = None
    repeat_server = None
    try:
        eval_server, out_h, err_h = launch_server(evidence, "eval", args.weights, True, args.port)
        base_url = f"http://127.0.0.1:{args.port}"
        wait_ready(args.port)

        def dispatch(row: dict[str, Any], phase: str) -> dict[str, Any]:
            nonlocal request_count, generation_cpu_at_stop
            server = eval_server if phase != "repeat" else repeat_server
            assert server is not None
            current = usage(server)
            snapshot = {
                "phase": phase,
                "row_id": row.get("row_id"),
                "request_index": request_count,
                **current,
                "cpu_cap_seconds": GENERATION_CPU_CAP_SECONDS,
                "wall_cap_seconds": GENERATION_WALL_CAP_SECONDS,
                "admission_cpu_reserve_seconds": ADMISSION_CPU_RESERVE_SECONDS,
                "admission_wall_reserve_seconds": ADMISSION_WALL_RESERVE_SECONDS,
            }
            if (
                current["generation_cpu_seconds"] + ADMISSION_CPU_RESERVE_SECONDS
                > GENERATION_CPU_CAP_SECONDS
                or current["generation_wall_seconds"] + ADMISSION_WALL_RESERVE_SECONDS
                > GENERATION_WALL_CAP_SECONDS
                or request_count >= MAX_REQUESTS
            ):
                snapshot["dispatch_refused"] = True
                append_chained_jsonl(evidence / "dispatch_accounting.jsonl", snapshot)
                raise RuntimeError("generation hard-cap admission control refused dispatch")
            snapshot["dispatch_refused"] = False
            append_chained_jsonl(evidence / "dispatch_accounting.jsonl", snapshot)
            log_path = evidence / (
                "repeat_server_calls.jsonl" if phase == "repeat" else "server_calls.jsonl"
            )
            before = len(read_jsonl(log_path)) if log_path.exists() else 0
            body = {
                "model": MODEL_ID,
                "messages": [{"role": "user", "content": row["prompt"]}],
                "temperature": TEMPERATURE,
                "max_tokens": MAX_TOKENS,
            }
            response = post_json(base_url, body, timeout=REQUEST_TIMEOUT_SECONDS)
            new_rows = read_new_log_rows(log_path, before)
            if len(new_rows) != 1:
                raise RuntimeError(f"expected one chained server row, saw {len(new_rows)}")
            payload = new_rows[0].get("payload", new_rows[0])
            request_count += 1
            after = usage(server)
            generation_cpu_at_stop = after["generation_cpu_seconds"]
            choice = response.get("choices", [{}])[0]
            usage_reported = response.get("usage", {})
            completion = {
                "phase": phase,
                "order_index": row.get("order_index"),
                "repeat_slot": row.get("repeat_slot"),
                "row_id": row.get("row_id"),
                "health_index": row.get("health_index"),
                "prompt_sha256": row.get("prompt_sha256"),
                "input_state_sha256": row.get("input_state_sha256"),
                "cache_key": payload.get("key"),
                "cache": payload.get("cache"),
                "text": choice.get("message", {}).get("content"),
                "finish_reason": choice.get("finish_reason"),
                "token_usage": {
                    "prompt_tokens": usage_reported.get("prompt_tokens", 0),
                    "completion_tokens": usage_reported.get("completion_tokens", 0),
                },
                "session": payload.get("session"),
                "request_wall_seconds": payload.get("wall_s"),
                "request_cpu_seconds": payload.get("cpu_s"),
                "loadavg_1m": payload.get("loadavg_1m"),
                "cap_terminal_row": after["generation_cpu_seconds"] > GENERATION_CPU_CAP_SECONDS
                or after["generation_wall_seconds"] > GENERATION_WALL_CAP_SECONDS,
            }
            expected_key = cache_key(
                "01999f17c39cc3074afae5e9c539bc82d45f2dd7faa3917c66cbef76fce8c0c2",
                row["prompt"],
            )
            if completion["cache_key"] != expected_key:
                raise RuntimeError(
                    "server cache key does not match the registered serving fingerprint"
                )
            if completion["cap_terminal_row"]:
                append_chained_jsonl(evidence / "cap_terminal_rows.jsonl", completion)
                raise RuntimeError(
                    "post-response accounting crossed a hard cap; terminal row not mirrored"
                )
            return completion

        # Fixed health prompts are generated here rather than read from model evidence.
        from lossbench.vnext.pilot_v1 import HEALTH_PROMPTS

        for index, prompt in enumerate(HEALTH_PROMPTS):
            row = {
                "row_id": f"health-{index}",
                "health_index": index,
                "prompt": prompt,
                "prompt_sha256": None,
                "input_state_sha256": None,
            }
            completion = dispatch(row, "health")
            append_chained_jsonl(evidence / "completions_health.jsonl", completion)
        for row in read_jsonl(evidence / "generation_input.jsonl"):
            completion = dispatch(row, "eval")
            append_chained_jsonl(evidence / "completions_eval.jsonl", completion)
            if completion["order_index"] % 25 == 0:
                print(
                    json.dumps(
                        {
                            "completed_eval": completion["order_index"] + 1,
                            "requests": request_count,
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
        eval_server.terminate()
        eval_server.wait(timeout=20)
        server_cpu_offset += process_cpu_seconds(eval_server.pid)
        out_h.close()
        err_h.close()

        repeat_server, out_h, err_h = launch_server(
            evidence, "repeat", args.weights, False, args.port
        )
        wait_ready(args.port)
        for row in read_jsonl(evidence / "repeat_input.jsonl"):
            completion = dispatch(row, "repeat")
            append_chained_jsonl(evidence / "completions_repeat.jsonl", completion)
        repeat_server.terminate()
        repeat_server.wait(timeout=20)
        out_h.close()
        err_h.close()
        if request_count != MAX_REQUESTS:
            raise RuntimeError(f"request count {request_count} != {MAX_REQUESTS}")
        status.update(
            {
                "outcome_label": "ALL_GENERATIONS_COMPLETE_BLINDED",
                "reason": "exactly 3 health, 600 eval, and 60 repeat generations exist; scoring not yet run",
                "generation_started": True,
                "generation_completed": True,
                "requests_completed": request_count,
                "generation_wall_seconds": time.perf_counter() - started_wall,
                "generation_cpu_seconds_including_model_load_idle_and_client": generation_cpu_at_stop,
                "scoring_started": False,
            }
        )
        atomic_write_json(status_path, status)
        print(
            json.dumps(
                {"outcome_label": status["outcome_label"], "requests": request_count},
                sort_keys=True,
            )
        )
    except Exception as exc:
        server = repeat_server if repeat_server is not None else eval_server
        stop_incomplete(f"{type(exc).__name__}: {exc}", server)


if __name__ == "__main__":
    main()
