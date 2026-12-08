"""HSR-micro generation driver. Refuses resume and fails closed on hard caps."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import signal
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

from lossbench.vnext.hsr_micro import (  # noqa: E402
    ABSOLUTE_WALL_CAP_SECONDS,
    ADMISSION_CPU_RESERVE_SECONDS,
    ADMISSION_WALL_RESERVE_SECONDS,
    AGGREGATE_CPU_CAP_SECONDS,
    GENERATION_CPU_CAP_SECONDS,
    GENERATION_WALL_CAP_SECONDS,
    MAX_REQUESTS,
    MAX_TOKENS,
    MEASUREMENT_TREE_RSS_TRIPWIRE_BYTES,
    MODEL_ID,
    MODEL_SHA256,
    N_CTX,
    REQUEST_TIMEOUT_SECONDS,
    RSS_POLL_INTERVAL_SECONDS,
    SERVER_ADDRESS_SPACE_RLIMIT_BYTES,
    SERVER_RSS_TRIPWIRE_BYTES,
    THREADS,
    TEMPERATURE,
    append_chained_jsonl,
    atomic_write_json,
    cache_key,
    incomplete_summary,
    read_jsonl,
)

CLOCK_TICKS = os.sysconf(os.sysconf_names.get("SC_CLK_TCK", "SC_CLK_TCK"))


def _proc_stat(pid: int) -> tuple[str, int, float] | None:
    """Return (state, parent pid, user+system CPU) without reaping the process."""

    try:
        text = Path(f"/proc/{pid}/stat").read_text()
        close = text.rindex(")")
        rest = text[close + 2 :].split()
        state = rest[0]
        ppid = int(rest[1])
        cpu = (int(rest[11]) + int(rest[12])) / CLOCK_TICKS
        return state, ppid, cpu
    except (FileNotFoundError, IndexError, ValueError):
        return None


def process_cpu_seconds(pid: int) -> float:
    stat = _proc_stat(pid)
    return stat[2] if stat is not None else 0.0


def process_tree_cpu_seconds(pid: int) -> float:
    """Cumulative CPU for a live or zombie server process and its descendants.

    The scan is explicitly parent-link based because the frozen accounting
    includes the serving process tree, not merely the root PID. A short-lived
    child that both exits and is reaped between samples cannot be observed by
    any `/proc` reader; the launch configuration spawns no intentional child
    workers, and this residual OS limitation is disclosed rather than hidden.
    """

    stats: dict[int, tuple[str, int, float]] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        child_pid = int(entry.name)
        stat = _proc_stat(child_pid)
        if stat is not None:
            stats[child_pid] = stat
    members = {pid}
    changed = True
    while changed:
        changed = False
        for child_pid, (_state, ppid, _cpu) in stats.items():
            if ppid in members and child_pid not in members:
                members.add(child_pid)
                changed = True
    return sum(stats[member][2] for member in members if member in stats)


def terminate_and_capture_final_cpu(server: subprocess.Popen, timeout: float = 20.0) -> float:
    """Terminate a server and capture final tree CPU before `wait()` reaps it.

    Reading `/proc/<pid>/stat` after `Popen.wait()` structurally returns zero
    because the process is already reaped. The zombie remains visible until
    `wait()`, so this function first terminates the process group, samples the
    process tree while shutdown occurs, waits for the root zombie state using
    only `/proc`, and only then calls `wait()`.
    """

    last_cpu = process_tree_cpu_seconds(server.pid)
    if server.poll() is None:
        try:
            os.killpg(server.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            try:
                server.terminate()
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            stat = _proc_stat(server.pid)
            tree_cpu = process_tree_cpu_seconds(server.pid)
            last_cpu = max(last_cpu, tree_cpu)
            if stat is None or stat[0] == "Z":
                break
            time.sleep(0.02)
        else:
            try:
                os.killpg(server.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                try:
                    server.kill()
                except ProcessLookupError:
                    pass
            kill_deadline = time.monotonic() + 2.0
            while time.monotonic() < kill_deadline:
                stat = _proc_stat(server.pid)
                last_cpu = max(last_cpu, process_tree_cpu_seconds(server.pid))
                if stat is None or stat[0] == "Z":
                    break
                time.sleep(0.02)
    try:
        server.wait(timeout=2)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait(timeout=2)
    return last_cpu


def post_json(base_url: str, body: dict[str, Any], timeout: float) -> tuple[dict[str, Any], bytes]:
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read()
        return json.loads(raw.decode("utf-8")), raw


def _apply_server_rlimits() -> None:
    """Child-side hard address-space cap required by the HSR protocol."""

    resource.setrlimit(
        resource.RLIMIT_AS,
        (SERVER_ADDRESS_SPACE_RLIMIT_BYTES, SERVER_ADDRESS_SPACE_RLIMIT_BYTES),
    )


def rss_bytes(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (FileNotFoundError, IndexError, ValueError):
        pass
    return 0


def process_tree_rss_bytes(pid: int) -> int:
    """Current RSS sum for a process and its live descendants.

    This is a polling measurement, not hard containment. Short-lived children
    that exit between samples are unobservable, the same residual `/proc`
    limitation disclosed for CPU accounting.
    """

    stats: dict[int, int] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        child_pid = int(entry.name)
        stat = _proc_stat(child_pid)
        if stat is not None:
            stats[child_pid] = stat[1]
    members = {pid}
    changed = True
    while changed:
        changed = False
        for child_pid, ppid in stats.items():
            if ppid in members and child_pid not in members:
                members.add(child_pid)
                changed = True
    return sum(rss_bytes(member) for member in members)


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
        str(THREADS),
        "--n-ctx",
        str(N_CTX),
        "--log",
        str(evidence / ("server_calls.jsonl" if phase == "eval" else "repeat_server_calls.jsonl")),
        "--model",
        f"{MODEL_ID}={weights}@6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
        "--launch-manifest",
        str(evidence / f"{phase}_server_launch.json"),
        "--hash-chain-log",
        "--bind-cache-to-serving-config",
    ]
    if cache:
        command += ["--cache", str(evidence / "qwen15_hsr_micro.cache.jsonl"), "--require-empty-cache"]
    process = subprocess.Popen(
        command,
        stdout=stdout,
        stderr=stderr,
        start_new_session=True,
        preexec_fn=_apply_server_rlimits,
    )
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


class RSSMonitor:
    """Independent one-second server and measurement-tree RSS tripwire polling."""

    def __init__(self, pid: int, measurement_root_pid: int) -> None:
        import threading

        self.pid = pid
        self.measurement_root_pid = measurement_root_pid
        self.tripped = False
        self.measurement_tree_tripped = False
        self.maximum_rss_bytes = 0
        self.maximum_measurement_tree_rss_bytes = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _poll(self) -> None:
        while not self._stop.is_set():
            current = rss_bytes(self.pid)
            tree_current = process_tree_rss_bytes(self.measurement_root_pid)
            self.maximum_rss_bytes = max(self.maximum_rss_bytes, current)
            self.maximum_measurement_tree_rss_bytes = max(
                self.maximum_measurement_tree_rss_bytes, tree_current
            )
            if current > SERVER_RSS_TRIPWIRE_BYTES:
                self.tripped = True
            if tree_current > MEASUREMENT_TREE_RSS_TRIPWIRE_BYTES:
                self.measurement_tree_tripped = True
            self._stop.wait(RSS_POLL_INTERVAL_SECONDS)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)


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
    pre_status_path = evidence / "run_status_preinference.json"
    status_path = evidence / "run_status.json"
    status = json.loads(pre_status_path.read_text())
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
            raise SystemExit("HSR-micro forbids resuming partial generation evidence")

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
        server_cpu = server_cpu_offset + process_tree_cpu_seconds(server.pid)
        client_cpu = time.process_time() - client_cpu0
        return {
            "server_process_cpu_seconds_including_model_load_and_idle": server_cpu,
            "client_process_cpu_seconds": client_cpu,
            "generation_cpu_seconds": server_cpu + client_cpu,
            "generation_wall_seconds": time.perf_counter() - started_wall,
        }

    def stop_incomplete(reason: str, server: subprocess.Popen | None = None) -> None:
        final_server_cpu = 0.0
        if server:
            final_server_cpu = terminate_and_capture_final_cpu(server, timeout=10)
        try:
            partial_generation_cpu = (
                server_cpu_offset + final_server_cpu + (time.process_time() - client_cpu0)
            )
            operations["generation"] = {
                "wall_seconds": time.perf_counter() - started_wall,
                "cpu_seconds": partial_generation_cpu,
                "model_calls": request_count,
                "tokens": "unknown for incomplete evidence; per-row usage remains in raw rows",
            }
            atomic_write_json(evidence / "operations_effort_working.json", operations)
            atomic_write_json(evidence / "operations_effort.json", operations)
        except (NameError, TypeError, OSError):
            # Missing/malformed pre-generation accounting is already the reason
            # for failure in the pre-server path; never fabricate replacement cost.
            pass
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

    try:
        seed_ops_path = evidence / "operations_effort_preinference.json"
        operations = json.loads(seed_ops_path.read_text())
        measurement_t0 = float(operations["measurement_t0_unix"])
        pre_measurement_cpu = float(operations.get("download", {}).get("cpu_seconds", 0.0)) + float(
            operations.get("preflight_cpu_seconds")
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        stop_incomplete(f"missing or malformed pre-generation measurement accounting: {exc}")

    def cap_snapshot(server: subprocess.Popen) -> dict[str, float]:
        current = usage(server)
        generation_cpu = current["generation_cpu_seconds"]
        return {
            **current,
            "aggregate_measurement_cpu_seconds_before_scoring": pre_measurement_cpu
            + generation_cpu,
            "absolute_measurement_wall_seconds": time.time() - measurement_t0,
        }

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
            current = cap_snapshot(server)
            snapshot = {
                "phase": phase,
                "row_id": row.get("row_id"),
                "request_index": request_count,
                **current,
                "cpu_cap_seconds": GENERATION_CPU_CAP_SECONDS,
                "wall_cap_seconds": GENERATION_WALL_CAP_SECONDS,
                "aggregate_cpu_cap_seconds": AGGREGATE_CPU_CAP_SECONDS,
                "absolute_wall_cap_seconds": ABSOLUTE_WALL_CAP_SECONDS,
                "admission_cpu_reserve_seconds": ADMISSION_CPU_RESERVE_SECONDS,
                "admission_wall_reserve_seconds": ADMISSION_WALL_RESERVE_SECONDS,
            }
            if (
                current["generation_cpu_seconds"] + ADMISSION_CPU_RESERVE_SECONDS
                > GENERATION_CPU_CAP_SECONDS
                or current["generation_wall_seconds"] + ADMISSION_WALL_RESERVE_SECONDS
                > GENERATION_WALL_CAP_SECONDS
                or current["aggregate_measurement_cpu_seconds_before_scoring"]
                + ADMISSION_CPU_RESERVE_SECONDS
                > AGGREGATE_CPU_CAP_SECONDS
                or current["absolute_measurement_wall_seconds"] + ADMISSION_WALL_RESERVE_SECONDS
                > ABSOLUTE_WALL_CAP_SECONDS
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
            monitor = RSSMonitor(server.pid, os.getpid())
            monitor.start()
            try:
                response, raw_response = post_json(base_url, body, timeout=REQUEST_TIMEOUT_SECONDS)
            finally:
                monitor.close()
            new_rows = read_new_log_rows(log_path, before)
            if len(new_rows) != 1:
                raise RuntimeError(f"expected one chained server row, saw {len(new_rows)}")
            payload = new_rows[0].get("payload", new_rows[0])
            request_count += 1
            after = cap_snapshot(server)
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
                "wire_response_sha256": hashlib.sha256(raw_response).hexdigest(),
                "wire_response_bytes": len(raw_response),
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
                or after["generation_wall_seconds"] > GENERATION_WALL_CAP_SECONDS
                or after["aggregate_measurement_cpu_seconds_before_scoring"]
                > AGGREGATE_CPU_CAP_SECONDS
                or after["absolute_measurement_wall_seconds"] > ABSOLUTE_WALL_CAP_SECONDS,
            }
            expected_key = cache_key(
                MODEL_SHA256,
                row["prompt"],
            )
            if completion["cache_key"] != expected_key:
                raise RuntimeError(
                    "server cache key does not match the registered serving fingerprint"
                )
            if monitor.tripped or monitor.measurement_tree_tripped:
                completion["rss_tripwire_terminal"] = True
                completion["measurement_tree_rss_tripwire_terminal"] = (
                    monitor.measurement_tree_tripped
                )
                completion["maximum_server_rss_bytes_observed"] = monitor.maximum_rss_bytes
                completion["maximum_measurement_tree_rss_bytes_observed"] = (
                    monitor.maximum_measurement_tree_rss_bytes
                )
                append_chained_jsonl(evidence / "cap_terminal_rows.jsonl", completion)
                raise RuntimeError("RSS tripwire crossed during generation")
            if completion["cap_terminal_row"]:
                append_chained_jsonl(evidence / "cap_terminal_rows.jsonl", completion)
                raise RuntimeError(
                    "post-response accounting crossed a hard cap; terminal row not mirrored"
                )
            return completion

        # Fixed health prompts are generated here rather than read from model evidence.
        from lossbench.vnext.hsr_micro import HEALTH_PROMPTS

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
        eval_final_cpu = terminate_and_capture_final_cpu(eval_server, timeout=20)
        server_cpu_offset += eval_final_cpu
        eval_launch_path = evidence / "eval_server_launch.json"
        eval_launch = json.loads(eval_launch_path.read_text())
        eval_launch.update(
            {
                "process_exited_at": time.time(),
                "process_exit_status": eval_server.returncode,
                "final_process_tree_cpu_seconds_captured_before_reap": eval_final_cpu,
            }
        )
        atomic_write_json(eval_launch_path, eval_launch)
        out_h.close()
        err_h.close()

        repeat_server, out_h, err_h = launch_server(
            evidence, "repeat", args.weights, False, args.port
        )
        wait_ready(args.port)
        for row in read_jsonl(evidence / "repeat_input.jsonl"):
            completion = dispatch(row, "repeat")
            append_chained_jsonl(evidence / "completions_repeat.jsonl", completion)
        repeat_final_cpu = terminate_and_capture_final_cpu(repeat_server, timeout=20)
        final_generation_cpu = (
            server_cpu_offset + repeat_final_cpu + (time.process_time() - client_cpu0)
        )
        repeat_launch_path = evidence / "repeat_server_launch.json"
        repeat_launch = json.loads(repeat_launch_path.read_text())
        repeat_launch.update(
            {
                "process_exited_at": time.time(),
                "process_exit_status": repeat_server.returncode,
                "final_process_tree_cpu_seconds_captured_before_reap": repeat_final_cpu,
            }
        )
        atomic_write_json(repeat_launch_path, repeat_launch)
        out_h.close()
        err_h.close()
        if request_count != MAX_REQUESTS:
            raise RuntimeError(f"request count {request_count} != {MAX_REQUESTS}")

        def completion_payloads(name: str) -> list[dict[str, Any]]:
            return [row.get("payload", row) for row in read_jsonl(evidence / name)]

        cost_rows = {
            "health": completion_payloads("completions_health.jsonl"),
            "eval": completion_payloads("completions_eval.jsonl"),
            "repeat": completion_payloads("completions_repeat.jsonl"),
        }
        for phase, phase_rows in cost_rows.items():
            operations[phase] = {
                "wall_seconds": sum(
                    float(row.get("request_wall_seconds") or 0.0) for row in phase_rows
                ),
                "cpu_seconds": sum(
                    float(row.get("request_cpu_seconds") or 0.0) for row in phase_rows
                ),
                "tokens": sum(
                    int(row.get("token_usage", {}).get("completion_tokens", 0))
                    for row in phase_rows
                ),
                "bytes": sum(int(row.get("wire_response_bytes") or 0) for row in phase_rows),
            }
        hit_rows = [
            row for row in cost_rows["health"] + cost_rows["eval"] if row.get("cache") == "hit"
        ]
        operations["cache_hit"] = {
            "wall_seconds": sum(float(row.get("request_wall_seconds") or 0.0) for row in hit_rows),
            "cpu_seconds": sum(float(row.get("request_cpu_seconds") or 0.0) for row in hit_rows),
            "tokens": 0,
            "bytes": sum(int(row.get("wire_response_bytes") or 0) for row in hit_rows),
        }
        generation_wall_final = time.perf_counter() - started_wall
        operations["generation"] = {
            "wall_seconds": generation_wall_final,
            "cpu_seconds": final_generation_cpu,
            "model_calls": request_count - len(hit_rows),
            "tokens": sum(
                int(row.get("token_usage", {}).get("completion_tokens", 0))
                for rows in cost_rows.values()
                for row in rows
            ),
        }
        atomic_write_json(evidence / "operations_effort_working.json", operations)
        status.update(
            {
                "outcome_label": "ALL_GENERATIONS_COMPLETE_BLINDED",
                "reason": "exactly 3 health, 180 eval, and 36 repeat generations exist; scoring not yet run",
                "generation_started": True,
                "generation_completed": True,
                "requests_completed": request_count,
                "generation_wall_seconds": generation_wall_final,
                "generation_cpu_seconds_including_model_load_idle_and_client": final_generation_cpu,
                "generation_cpu_at_final_response_before_server_shutdown": generation_cpu_at_stop,
                "aggregate_measurement_cpu_seconds_before_scoring": pre_measurement_cpu
                + final_generation_cpu,
                "absolute_measurement_wall_seconds_at_generation_completion": time.time()
                - measurement_t0,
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
