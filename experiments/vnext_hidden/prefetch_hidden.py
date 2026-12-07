"""Blinded D030 health/eval generation driver.

This script sends fixed prompts one at a time and stores raw completions without
printing or scoring them. It refuses to resume a partial output because D030
makes interruption permanently incomplete.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lossbench.vnext.pilot import (  # noqa: E402
    HEALTH_PROMPTS,
    MAX_TOKENS,
    MODEL_ID,
    MODEL_SHA256,
    STOP_BUDGETS,
    TEMPERATURE,
    cache_key,
    read_jsonl,
)


def post_json(base_url: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def read_log_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return rows


def completion_row(
    *,
    task_row: dict[str, Any] | None,
    position: int | None,
    prompt: str,
    response: dict[str, Any],
    log_row: dict[str, Any],
    health_index: int | None,
) -> dict[str, Any]:
    choice = response.get("choices", [{}])[0]
    usage = response.get("usage", {})
    row = {
        "arm": MODEL_ID,
        "suite_position": position,
        "task_id": task_row["task_id"] if task_row else None,
        "prompt_sha256": task_row["prompt_sha256"] if task_row else None,
        "input_state_sha256": task_row["input_state_sha256"] if task_row else None,
        "health_index": health_index,
        "cache_key": log_row.get("key"),
        "expected_cache_key": cache_key(MODEL_SHA256, prompt),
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
        "session": log_row.get("session"),
        "wall_seconds": log_row.get("wall_s"),
        "cpu_seconds": log_row.get("cpu_s"),
    }
    return row


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
        handle.flush()


def write_status(out_dir: Path, status: dict[str, Any]) -> None:
    (out_dir / "run_status.json").write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--server-log", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument(
        "--max-generation-wall-seconds",
        type=float,
        default=STOP_BUDGETS["max_generation_wall_seconds"],
    )
    parser.add_argument(
        "--max-generation-cpu-seconds",
        type=float,
        default=STOP_BUDGETS["max_generation_cpu_seconds"],
    )
    args = parser.parse_args()
    if args.model != MODEL_ID or args.max_tokens != MAX_TOKENS or args.temperature != TEMPERATURE:
        raise SystemExit("registered model/decoding settings may not be changed")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    eval_path = args.out_dir / "completions_eval.jsonl"
    health_path = args.out_dir / "completions_health.jsonl"
    if (eval_path.exists() and eval_path.stat().st_size) or (
        health_path.exists() and health_path.stat().st_size
    ):
        write_status(
            args.out_dir,
            {
                "outcome_label": "INCOMPLETE_NO_MODEL_EVIDENCE",
                "reason": "refused post-interruption resume because D030 forbids resumption",
            },
        )
        raise SystemExit("D030 forbids resuming or restarting over partial generation evidence")

    if args.server_log.exists() and args.server_log.stat().st_size:
        raise SystemExit("server log must begin empty so hard caps and interlocks are exact")
    tasks = read_jsonl(args.manifest / "tasks.jsonl")
    if len(tasks) != 600 or [row["suite_position"] for row in tasks] != list(range(600)):
        raise SystemExit("manifest is not exactly 600 rows in positions 0..599")

    started = time.perf_counter()
    client_cpu_started = time.process_time()
    request_count = 0
    server_cpu_total = 0.0

    def one(
        prompt: str, task_row: dict[str, Any] | None, position: int | None, health_index: int | None
    ) -> dict[str, Any]:
        nonlocal request_count, server_cpu_total
        elapsed = time.perf_counter() - started
        remaining = args.max_generation_wall_seconds - elapsed
        if remaining <= 0:
            raise TimeoutError("generation wall budget exhausted")
        before = len(read_log_rows(args.server_log))
        body = {
            "model": args.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
        }
        response = post_json(args.base_url, body, timeout=min(3600.0, remaining))
        rows = read_log_rows(args.server_log)
        new_rows = rows[before:]
        if len(new_rows) != 1:
            raise RuntimeError(f"expected exactly one new server log row, saw {len(new_rows)}")
        log_row = new_rows[0]
        request_count += 1
        server_cpu_total += float(log_row.get("cpu_s", 0.0))
        row = completion_row(
            task_row=task_row,
            position=position,
            prompt=prompt,
            response=response,
            log_row=log_row,
            health_index=health_index,
        )
        if row["cache_key"] != row["expected_cache_key"]:
            raise RuntimeError("server cache key does not match the registered serving fingerprint")
        if request_count > STOP_BUDGETS["max_requests"]:
            raise RuntimeError("generation request cap exhausted")
        if server_cpu_total > args.max_generation_cpu_seconds:
            raise RuntimeError("generation CPU budget exhausted")
        return row

    try:
        health_wall = 0.0
        for index, prompt in enumerate(HEALTH_PROMPTS):
            row = one(prompt, None, None, index)
            append_jsonl(health_path, row)
            health_wall += float(row["wall_seconds"] or 0.0)
        if health_wall > 180.0:
            raise RuntimeError("fixed health-call early-abort threshold exceeded")
        for position, task_row in enumerate(tasks):
            row = one(task_row["prompt"], task_row, position, None)
            append_jsonl(eval_path, row)
            if position % 25 == 0:
                print(
                    json.dumps(
                        {
                            "completed_eval": position + 1,
                            "requests": request_count,
                            "wall_seconds": round(time.perf_counter() - started, 3),
                            "server_cpu_seconds": round(server_cpu_total, 3),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
    except (
        TimeoutError,
        RuntimeError,
        urllib.error.URLError,
        json.JSONDecodeError,
        OSError,
    ) as exc:
        write_status(
            args.out_dir,
            {
                "outcome_label": "INCOMPLETE_NO_MODEL_EVIDENCE",
                "reason": str(exc),
                "requests_completed": request_count,
                "wall_seconds": time.perf_counter() - started,
                "client_cpu_seconds": time.process_time() - client_cpu_started,
                "server_cpu_seconds_observed": server_cpu_total,
                "no_resume": True,
            },
        )
        raise SystemExit(1) from exc

    write_status(
        args.out_dir,
        {
            "outcome_label": "EVAL_GENERATION_COMPLETE_BLINDED",
            "requests_completed": request_count,
            "health_calls": len(HEALTH_PROMPTS),
            "eval_calls": len(tasks),
            "wall_seconds": time.perf_counter() - started,
            "client_cpu_seconds": time.process_time() - client_cpu_started,
            "server_cpu_seconds_observed": server_cpu_total,
        },
    )
    print(json.dumps({"completed_eval": len(tasks), "requests": request_count}, sort_keys=True))


if __name__ == "__main__":
    main()
