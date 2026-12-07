"""D030 weights/environment/context preflight. It never generates a token."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lossbench.vnext.pilot import (  # noqa: E402
    MAX_TOKENS,
    MODEL_BYTES,
    MODEL_SHA256,
    N_CTX,
    SERVING_CONFIG,
    incomplete_summary,
    read_jsonl,
    sha256_file,
)


def _command_text(command: list[str]) -> str | None:
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT).splitlines()[0]
    except (FileNotFoundError, subprocess.CalledProcessError, IndexError):
        return None


def _cpu_info() -> dict[str, Any]:
    text = Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""
    first = text.split("\n\n", 1)[0]
    fields = {}
    for line in first.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            fields[key.strip()] = value.strip()
    return {
        "model_name": fields.get("model name", platform.processor()),
        "flags": fields.get("flags", "").split(),
        "logical_cpus": os.cpu_count(),
    }


def environment_fingerprint() -> dict[str, Any]:
    import llama_cpp

    lib_dir = Path(llama_cpp.__file__).resolve().parent / "lib"
    shared = {}
    if lib_dir.exists():
        for path in sorted(lib_dir.glob("*.so*")):
            if path.is_file() and not path.is_symlink():
                shared[path.name] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    try:
        freeze = subprocess.check_output(
            ["uv", "pip", "freeze", "--python", sys.executable],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        freeze = "uv-pip-freeze-unavailable"
    return {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": _cpu_info(),
        "llama_cpp_version": llama_cpp.__version__,
        "llama_cpp_file": llama_cpp.__file__,
        "llama_shared_libraries": shared,
        "gcc_version": _command_text(["gcc", "--version"]),
        "gxx_version": _command_text(["g++", "--version"]),
        "cmake_version": _command_text(["cmake", "--version"]),
        "pip_freeze": freeze,
    }


def tokenized_chat_counts(
    weights: Path, rows: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return exact prompt-token counts with zero model forward evaluation.

    The high-level chat handler tokenizes before calling ``create_completion``.
    Replacing that one instance method with a capturing sentinel lets the exact
    production chat-template path run while guaranteeing that no model forward
    pass or sampling occurs.
    """

    from llama_cpp import Llama

    class CaptureTokens(RuntimeError):
        def __init__(self, tokens: list[int]) -> None:
            super().__init__("captured before completion")
            self.tokens = tokens

    llm = Llama(
        model_path=str(weights),
        n_ctx=N_CTX,
        n_threads=4,
        n_threads_batch=4,
        verbose=False,
        seed=0,
    )
    original_create_completion = llm.create_completion

    def capture(prompt, **_kwargs):  # noqa: ANN001, ANN202 - exact instance hook
        if isinstance(prompt, str):
            tokens = llm.tokenize(prompt.encode("utf-8"), special=True)
        else:
            tokens = list(prompt)
        raise CaptureTokens(tokens)

    counts = []
    try:
        llm.create_completion = capture
        for row in rows:
            try:
                llm.create_chat_completion(
                    messages=[{"role": "user", "content": row["prompt"]}],
                    temperature=0.0,
                    max_tokens=1,
                )
            except CaptureTokens as captured:
                tokens = captured.tokens
            else:  # pragma: no cover - would mean the interception failed
                raise RuntimeError("completion interception failed; refusing preflight")
            counts.append(
                {
                    "suite_position": row["suite_position"],
                    "task_id": row["task_id"],
                    "prompt_sha256": row["prompt_sha256"],
                    "prompt_tokens": len(tokens),
                    "total_with_completion_budget": len(tokens) + MAX_TOKENS,
                    "fits_n_ctx": len(tokens) + MAX_TOKENS <= N_CTX,
                }
            )
    finally:
        llm.create_completion = original_create_completion

    import hashlib

    template = llm.metadata.get("tokenizer.chat_template", "")
    metadata = {
        "chat_format_selected_by_llama": llm.chat_format,
        "template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
        "eos_token_id": llm.token_eos(),
        "bos_token_id": llm.token_bos(),
        "method": (
            "exact create_chat_completion preprocessing; create_completion intercepted "
            "before any forward evaluation"
        ),
    }
    return counts, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--weights-sha256", default=MODEL_SHA256)
    parser.add_argument("--n-ctx", type=int, default=N_CTX)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--no-inference", action="store_true", required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.n_ctx != N_CTX or args.max_tokens != MAX_TOKENS:
        raise SystemExit("registered n_ctx/max_tokens may not be changed")

    started_wall = time.perf_counter()
    started_cpu = time.process_time()
    rows = read_jsonl(args.manifest / "tasks.jsonl")
    digest = sha256_file(args.weights)
    bytes_seen = args.weights.stat().st_size
    disk = shutil.disk_usage(Path.cwd())
    meminfo = Path("/proc/meminfo").read_text()
    available_kib = 0
    for line in meminfo.splitlines():
        if line.startswith("MemAvailable:"):
            available_kib = int(line.split()[1])
    result: dict[str, Any] = {
        "schema_version": "vnext-hidden-preflight-v1.0",
        "no_inference": True,
        "weights": {
            "path": str(args.weights),
            "sha256": digest,
            "bytes": bytes_seen,
            "sha256_matches": digest == args.weights_sha256,
            "bytes_match": bytes_seen == MODEL_BYTES,
        },
        "resources_before_model_load": {
            "disk_free_bytes": disk.free,
            "memory_available_bytes": available_kib * 1024,
            "disk_gate_pass": disk.free >= 2 * 1024**3,
            "memory_gate_pass": available_kib * 1024 >= 6 * 1024**3,
        },
        "serving_config": SERVING_CONFIG,
        "environment_fingerprint": environment_fingerprint(),
    }
    outcome = None
    if digest != args.weights_sha256 or bytes_seen != MODEL_BYTES:
        outcome = "INCOMPLETE_NO_MODEL_EVIDENCE"
        result["failure"] = "weights hash or byte count mismatch"
    elif not result["resources_before_model_load"]["disk_gate_pass"]:
        outcome = "INCOMPLETE_NO_MODEL_EVIDENCE"
        result["failure"] = "disk preflight gate failed"
    elif not result["resources_before_model_load"]["memory_gate_pass"]:
        outcome = "INCOMPLETE_NO_MODEL_EVIDENCE"
        result["failure"] = "memory preflight gate failed"
    else:
        counts, template = tokenized_chat_counts(args.weights, rows)
        failures = [row for row in counts if not row["fits_n_ctx"]]
        result["chat_template"] = template
        result["context"] = {
            "n_ctx": N_CTX,
            "completion_budget_tokens": MAX_TOKENS,
            "tasks": len(counts),
            "max_prompt_tokens": max(row["prompt_tokens"] for row in counts),
            "max_total_with_completion_budget": max(
                row["total_with_completion_budget"] for row in counts
            ),
            "failing_tasks": len(failures),
            "failing_task_ids": [row["task_id"] for row in failures],
            "rows": counts,
        }
        if failures:
            outcome = "INFEASIBLE_CONTEXT"
            result["failure"] = "registered context width exceeded"
    if outcome is not None:
        result["outcome_label"] = outcome
        result["summary"] = incomplete_summary(
            str(result.get("failure", outcome)),
            label=outcome,
        )
    else:
        result["outcome_label"] = "PREFLIGHT_PASS"
    result["cost"] = {
        "wall_seconds": time.perf_counter() - started_wall,
        "cpu_seconds": time.process_time() - started_cpu,
        "generated_tokens": 0,
        "model_inference_calls": 0,
    }
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    print(
        json.dumps(
            {"outcome_label": result["outcome_label"], "cost": result["cost"]}, sort_keys=True
        )
    )
    if outcome is not None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
