"""Export the blinded D030 generation manifest. No model inference is used."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lossbench.vnext.pilot import (  # noqa: E402
    EVAL_SUITE_SHA256,
    EVAL_TASKS,
    HEALTH_PROMPTS,
    MAX_TOKENS,
    MODEL_BYTES,
    MODEL_ID,
    MODEL_SHA256,
    N_CTX,
    REPEAT_POSITIONS,
    SERVING_CONFIG,
    STOP_BUDGETS,
    TEMPERATURE,
    THREADS,
    TRAIN_SUITE_SHA256,
    hidden_suites,
    serving_fingerprint,
    sha256_file,
    sha256_text,
    state_signature,
    suite_integrity,
    write_jsonl,
)

PROTOCOL = ROOT / "docs" / "VNEXT-HIDDEN-PILOT.md"


def git_provenance() -> dict[str, object]:
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        revision = "unknown"
        dirty = True
    return {"git_revision": revision, "dirty_at_run": dirty}


def pilot_file_hashes() -> dict[str, str]:
    paths = [
        ROOT / "docs" / "VNEXT-HIDDEN-PILOT.md",
        ROOT / "src" / "lossbench" / "vnext" / "pilot.py",
        ROOT / "experiments" / "local_llm" / "serve.py",
        ROOT / "experiments" / "vnext_hidden" / "export_pilot_manifest.py",
        ROOT / "experiments" / "vnext_hidden" / "fetch_phi.py",
        ROOT / "experiments" / "vnext_hidden" / "prefetch_hidden.py",
        ROOT / "experiments" / "vnext_hidden" / "preflight_pilot.py",
        ROOT / "experiments" / "vnext_hidden" / "record_incomplete.py",
        ROOT / "experiments" / "vnext_hidden" / "render_pilot_card.py",
        ROOT / "experiments" / "vnext_hidden" / "repeat_hidden.py",
        ROOT / "experiments" / "vnext_hidden" / "score_pilot.py",
        ROOT / "experiments" / "vnext_hidden" / "validate_pilot.py",
        ROOT / "experiments" / "vnext_hidden" / "phi_hf_metadata.json",
    ]
    return {str(path.relative_to(ROOT)): sha256_file(path) for path in paths}


def public_metadata_facts() -> dict[str, object]:
    path = ROOT / "experiments" / "vnext_hidden" / "phi_hf_metadata.json"
    doc = json.loads(path.read_text())
    model = doc["responses"]["model"]
    row = next(
        item
        for item in doc["responses"]["tree"]
        if item.get("path") == "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf"
    )
    facts = {
        "artifact": "experiments/vnext_hidden/phi_hf_metadata.json",
        "artifact_sha256": sha256_file(path),
        "private": model.get("private"),
        "gated": model.get("gated"),
        "disabled": model.get("disabled"),
        "sha": model.get("sha"),
        "lastModified": model.get("lastModified"),
        "file_size": row.get("size"),
        "file_lfs_sha256": row.get("lfs", {}).get("oid"),
    }
    expected = {
        "private": False,
        "gated": False,
        "disabled": False,
        "sha": "7ff82c2aaa4dde30121698a973765f39be5288c0",
        "file_size": MODEL_BYTES,
        "file_lfs_sha256": MODEL_SHA256,
    }
    for key, value in expected.items():
        if facts[key] != value:
            raise SystemExit(f"public metadata fact mismatch for {key}: {facts[key]!r}")
    return facts


def export(out: Path) -> dict[str, object]:
    train, _, eval_tasks = hidden_suites()
    integrity = suite_integrity(train, eval_tasks)
    if integrity["eval_suite_sha256"] != EVAL_SUITE_SHA256:
        raise SystemExit(f"eval suite hash mismatch: {integrity['eval_suite_sha256']}")
    if integrity["train_suite_sha256"] != TRAIN_SUITE_SHA256:
        raise SystemExit(f"train suite hash mismatch: {integrity['train_suite_sha256']}")
    if any(
        integrity[key] != 0
        for key in (
            "explicit_answer_key_tasks",
            "train_eval_state_signature_overlap",
            "train_eval_prompt_hash_overlap",
        )
    ):
        raise SystemExit(f"integrity gate failed: {integrity}")

    rows = []
    for position, task in enumerate(eval_tasks):
        rows.append(
            {
                "suite_position": position,
                "task_id": task.id,
                "prompt": task.prompt,
                "prompt_sha256": sha256_text(task.prompt),
                "input_state_sha256": state_signature(task.initial_state),
            }
        )
    if len(rows) != EVAL_TASKS:
        raise SystemExit(f"expected {EVAL_TASKS} rows, got {len(rows)}")

    manifest = {
        "schema_version": "vnext-hidden-pilot-manifest-v1.0",
        "protocol": {
            "decision": "D030",
            "path": "docs/VNEXT-HIDDEN-PILOT.md",
            "sha256": sha256_file(PROTOCOL),
            "registered_before_model_inference": True,
        },
        "code_provenance": {**git_provenance(), "file_sha256": pilot_file_hashes()},
        "public_model_metadata": public_metadata_facts(),
        "generator": {
            "version": "hidden_reconciliation_v0",
            "train_seed": 7101,
            "train_tasks": 400,
            "eval_seeds": [7001, 7002, 7003],
            "eval_tasks_per_seed": 200,
            "eval_tasks": EVAL_TASKS,
            "eval_suite_sha256": EVAL_SUITE_SHA256,
            "train_suite_sha256": TRAIN_SUITE_SHA256,
        },
        "integrity": integrity,
        "model": {
            "id": MODEL_ID,
            "repo": "bartowski/microsoft_Phi-4-mini-instruct-GGUF",
            "revision": "7ff82c2aaa4dde30121698a973765f39be5288c0",
            "file": "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf",
            "bytes": MODEL_BYTES,
            "sha256": MODEL_SHA256,
        },
        "serving": {
            **SERVING_CONFIG,
            "temperature": TEMPERATURE,
            "max_tokens": MAX_TOKENS,
            "threads": THREADS,
            "n_ctx": N_CTX,
            "max_steps": 1,
            "trials": 1,
            "serving_fingerprint": serving_fingerprint(),
        },
        "repeat_audit": {
            "sample_seed": 20261205,
            "sample_size": 60,
            "positions": REPEAT_POSITIONS,
        },
        "health_prompts": HEALTH_PROMPTS,
        "stop_budgets": STOP_BUDGETS,
    }
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "tasks.jsonl", rows)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--assert-suite-sha256", default=EVAL_SUITE_SHA256)
    args = parser.parse_args()
    manifest = export(args.out)
    actual = manifest["generator"]["eval_suite_sha256"]
    if actual != args.assert_suite_sha256:
        raise SystemExit(f"suite hash {actual} does not equal assertion {args.assert_suite_sha256}")
    print(f"exported 600 blinded rows to {args.out}; suite_sha256={actual}")


if __name__ == "__main__":
    main()
