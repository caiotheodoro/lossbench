"""Measure the registered hidden-state v0 trivial floors and planning cost.

This executable measurement uses no model inference. It implements the fixed
D017 protocol in ``docs/VNEXT-HIDDEN-STATE.md`` and writes one JSON artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from lossbench.costs.registry import load_cost_profile
from lossbench.generate import DOMAINS, generate_suite
from lossbench.metrics.loss import severity_weighted_loss
from lossbench.schema import Task
from lossbench.vnext.controls import CONTROL_NAMES, control_by_name, input_has_explicit_answer_key
from lossbench.vnext.hidden_state import (
    DOMAIN,
    SCENARIOS,
    generate_hidden_suite,
    state_signature,
    verifier_hidden_reconciliation_v0,
)
from lossbench.vnext.power import (
    exact_mcnemar_power_independent,
    minimum_pass_for_power,
    upper_binomial_bound,
)

TRAIN_SEED = 7101
TRAIN_TASKS = 400
EVAL_SEEDS = (7001, 7002, 7003)
EVAL_TASKS_PER_SEED = 200
ALPHA = 0.05

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "docs" / "VNEXT-HIDDEN-STATE.md"
SEED7_CALLS = (
    ROOT
    / "experiments"
    / "local_llm"
    / "results"
    / "h1-seed7-attempt2-2026-12-05"
    / "server_calls.jsonl"
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_revision() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    try:
        revision = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain"))
    except (subprocess.CalledProcessError, FileNotFoundError):
        revision = "unknown"
        dirty = True
    return {"revision": revision, "dirty_at_measurement": dirty}


def _sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _prompt_stats(tasks: list[Task]) -> dict[str, Any]:
    byte_counts = sorted(len(task.prompt.encode("utf-8")) for task in tasks)
    whitespace_counts = sorted(len(task.prompt.split()) for task in tasks)

    def summarize(values: list[int]) -> dict[str, float | int]:
        def percentile(q: float) -> float:
            index = (len(values) - 1) * q
            lower = int(index)
            upper = min(len(values) - 1, lower + 1)
            fraction = index - lower
            return values[lower] * (1 - fraction) + values[upper] * fraction

        return {
            "min": values[0],
            "p50": percentile(0.5),
            "p95": percentile(0.95),
            "max": values[-1],
            "mean": sum(values) / len(values),
            "total": sum(values),
        }

    return {
        "utf8_bytes": summarize(byte_counts),
        "whitespace_tokens": summarize(whitespace_counts),
        "counting_note": (
            "whitespace_tokens are exact whitespace-delimited prompt units, not model tokens"
        ),
    }


def _score_control(
    control_name: str, control, tasks_by_seed: dict[int, list[Task]]
) -> dict[str, Any]:
    profiles = {
        "reconciliation": load_cost_profile("reconciliation"),
        "principal_risk": load_cost_profile("principal_risk"),
    }
    aggregate: dict[str, Any] = {
        "passes": 0,
        "tasks": 0,
        "errors": 0,
        "loss": {name: 0.0 for name in profiles},
        "severity_errors": {band: 0 for band in ("LOW", "MEDIUM", "HIGH", "CRITICAL")},
        "component_correct": {
            "verdict": 0,
            "applied_amendment": 0,
            "final_amount": 0,
        },
        "by_seed": {},
    }
    for seed, tasks in tasks_by_seed.items():
        passes = 0
        errors: list[bool] = []
        severities = []
        component = Counter()
        for task in tasks:
            outcome = control(task.initial_state)
            passed = verifier_hidden_reconciliation_v0(task, outcome)
            passes += int(passed)
            errors.append(not passed)
            severities.append(task.severity)
            component["verdict"] += int(outcome.get("verdict") == task.gold["verdict"])
            component["applied_amendment"] += int(
                outcome.get("applied_amendment") == task.gold["applied_amendment"]
            )
            component["final_amount"] += int(
                outcome.get("final_amount") == task.gold["final_amount"]
            )
        seed_result = {
            "tasks": len(tasks),
            "passes": passes,
            "errors": len(tasks) - passes,
            "pass_rate": passes / len(tasks),
            "loss": {
                name: severity_weighted_loss(errors, severities, profile)
                for name, profile in profiles.items()
            },
        }
        aggregate["by_seed"][str(seed)] = seed_result
        aggregate["passes"] += passes
        aggregate["tasks"] += len(tasks)
        aggregate["errors"] += len(tasks) - passes
        for name, value in seed_result["loss"].items():
            aggregate["loss"][name] += value
        for task, errored in zip(tasks, errors, strict=True):
            if errored:
                aggregate["severity_errors"][task.severity.value] += 1
        for key in component:
            aggregate["component_correct"][key] += component[key]
    aggregate["pass_rate"] = aggregate["passes"] / aggregate["tasks"]
    aggregate["upper_95_exact_binomial"] = upper_binomial_bound(
        aggregate["passes"], aggregate["tasks"], confidence=0.95
    )
    aggregate["component_accuracy"] = {
        key: value / aggregate["tasks"] for key, value in aggregate["component_correct"].items()
    }
    return aggregate


def _counter_json(counter: Counter) -> dict[str, int]:
    return {str(key): counter[key] for key in sorted(counter, key=str)}


def _suite_integrity(
    train_tasks: list[Task], tasks_by_seed: dict[int, list[Task]]
) -> dict[str, Any]:
    eval_tasks = [task for tasks in tasks_by_seed.values() for task in tasks]
    train_states = {state_signature(task.initial_state) for task in train_tasks}
    eval_states = [state_signature(task.initial_state) for task in eval_tasks]
    train_prompts = {
        hashlib.sha256(task.prompt.encode("utf-8")).hexdigest() for task in train_tasks
    }
    eval_prompts = [hashlib.sha256(task.prompt.encode("utf-8")).hexdigest() for task in eval_tasks]
    explicit = [task.id for task in eval_tasks if input_has_explicit_answer_key(task.initial_state)]
    return {
        "train_tasks": len(train_tasks),
        "eval_tasks": len(eval_tasks),
        "explicit_answer_key_tasks": len(explicit),
        "explicit_answer_key_task_ids": explicit[:20],
        "train_eval_state_signature_overlap": len(train_states & set(eval_states)),
        "train_eval_prompt_hash_overlap": len(train_prompts & set(eval_prompts)),
        "unique_eval_state_signatures": len(set(eval_states)),
        "unique_eval_prompt_hashes": len(set(eval_prompts)),
        "eval_suite_sha256": _sha256_json(
            [
                task.model_dump(mode="json")
                for seed in sorted(tasks_by_seed)
                for task in tasks_by_seed[seed]
            ]
        ),
        "train_suite_sha256": _sha256_json([task.model_dump(mode="json") for task in train_tasks]),
    }


def _scenario_counts(tasks_by_seed: dict[int, list[Task]]) -> dict[str, Any]:
    # The scenario is not stored in the visible input (that would recreate a
    # lookup key). Recover distribution only for diagnostics from task order:
    # generation assigns scenarios cyclically within each fixed-size suite.
    per_seed = {}
    aggregate = Counter()
    for seed, tasks in tasks_by_seed.items():
        counts = Counter(SCENARIOS[index % len(SCENARIOS)] for index in range(len(tasks)))
        aggregate.update(counts)
        per_seed[str(seed)] = _counter_json(counts)
    return {"by_seed": per_seed, "aggregate": _counter_json(aggregate)}


def _seed7_planning_rates() -> dict[str, Any]:
    """Observed seed-7 local-server rates used only for crude cost planning."""

    if not SEED7_CALLS.exists():
        return {"available": False, "reason": f"missing {SEED7_CALLS.relative_to(ROOT)}"}
    rows = [json.loads(line) for line in SEED7_CALLS.read_text().splitlines() if line.strip()]
    miss_rows = [row for row in rows if row.get("cache") == "miss"]
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in miss_rows:
        by_model[str(row["model"])].append(row)
    rates = {}
    for model, model_rows in sorted(by_model.items()):
        prompt_tokens = sum(row["usage"]["prompt_tokens"] for row in model_rows)
        completion_tokens = sum(row["usage"]["completion_tokens"] for row in model_rows)
        wall = sum(float(row["wall_s"]) for row in model_rows)
        cpu = sum(float(row["cpu_s"]) for row in model_rows)
        rates[model] = {
            "source_calls": len(model_rows),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "wall_seconds_in_model": wall,
            "cpu_seconds": cpu,
            "wall_seconds_per_prompt_token": wall / prompt_tokens,
            "cpu_seconds_per_prompt_token": cpu / prompt_tokens,
            "threads": sorted({row.get("threads") for row in model_rows}),
        }
    return {
        "available": True,
        "source": str(SEED7_CALLS.relative_to(ROOT)),
        "observed_seed7_rates": rates,
        "limitation": (
            "seed-7 rates came from shared-machine 4-thread servers and are not "
            "hidden-state v0 measurements"
        ),
    }


def _canonical_whitespace_ratio() -> dict[str, Any]:
    """Approximate model-token/whitespace ratio from seed-7-sized prompts.

    This is explicitly a planning heuristic. It uses the canonical prompt
    family because the exact Qwen/Phi token counts are known only there.
    """

    sample_tasks = []
    for domain in DOMAINS:
        sample_tasks.extend(generate_suite(domain, seed=7, n_tasks=10))
    whitespace = [len(task.prompt.split()) for task in sample_tasks]
    return {
        "sample_tasks": len(sample_tasks),
        "mean_whitespace_tokens": sum(whitespace) / len(whitespace),
        "min_whitespace_tokens": min(whitespace),
        "max_whitespace_tokens": max(whitespace),
    }


def measure(out_path: Path) -> dict[str, Any]:
    wall_start = time.perf_counter()
    cpu_start = time.process_time()

    train_tasks = generate_hidden_suite(TRAIN_SEED, TRAIN_TASKS)
    tasks_by_seed = {
        seed: generate_hidden_suite(seed, EVAL_TASKS_PER_SEED) for seed in EVAL_SEEDS
    }
    eval_tasks = [task for seed in sorted(tasks_by_seed) for task in tasks_by_seed[seed]]

    controls = {}
    for name in CONTROL_NAMES:
        control = control_by_name(name, train_tasks if name == "modal_constant" else None)
        controls[name] = _score_control(name, control, tasks_by_seed)

    integrity = _suite_integrity(train_tasks, tasks_by_seed)
    strongest_trivial = max(
        ("schema_only", "modal_constant", "explicit_lookup"),
        key=lambda name: controls[name]["pass_rate"],
    )
    floor_pass = controls[strongest_trivial]["pass_rate"]
    n_eval = len(eval_tasks)
    power_examples = {}
    for delta in (0.05, 0.10, 0.20):
        candidate = min(1.0, floor_pass + delta)
        power_examples[f"floor_plus_{delta:.2f}"] = {
            "model_pass": candidate,
            "power": exact_mcnemar_power_independent(n_eval, candidate, floor_pass, ALPHA),
        }

    noise_pass = controls["naive_latest"]["pass_rate"]
    noise_power_examples = {}
    for delta in (0.05, 0.10, 0.20):
        candidate = min(1.0, noise_pass + delta)
        noise_power_examples[f"comparator_plus_{delta:.2f}"] = {
            "model_pass": candidate,
            "power": exact_mcnemar_power_independent(n_eval, candidate, noise_pass, ALPHA),
        }

    gates = {
        "leakage_shape": {
            "pass": integrity["explicit_answer_key_tasks"] == 0
            and integrity["train_eval_state_signature_overlap"] == 0
            and integrity["train_eval_prompt_hash_overlap"] == 0,
            "detail": integrity,
        },
        "oracle_ceiling": {
            "pass": controls["evidence_oracle"]["pass_rate"] >= 0.98,
            "detail": {
                "pass_rate": controls["evidence_oracle"]["pass_rate"],
                "intended": 1.0,
            },
        },
        "trivial_floor": {
            "pass": all(
                controls[name]["pass_rate"] < 0.45
                and controls[name]["upper_95_exact_binomial"] < 0.50
                for name in ("schema_only", "modal_constant", "explicit_lookup")
            ),
            "detail": {
                name: {
                    "pass_rate": controls[name]["pass_rate"],
                    "upper_95_exact_binomial": controls[name]["upper_95_exact_binomial"],
                }
                for name in ("schema_only", "modal_constant", "explicit_lookup")
            },
        },
        "noise_sensitivity": {
            "pass": (
                controls["evidence_oracle"]["pass_rate"]
                - controls["naive_latest"]["pass_rate"]
                >= 0.10
            ),
            "detail": {
                "oracle_minus_naive_latest": controls["evidence_oracle"]["pass_rate"]
                - controls["naive_latest"]["pass_rate"],
                "naive_latest_pass_rate": controls["naive_latest"]["pass_rate"],
            },
        },
    }

    wall_before_cost_estimate = time.perf_counter()
    cpu_before_cost_estimate = time.process_time()
    prompt_stats = _prompt_stats(eval_tasks)
    canonical_ratio_probe = _canonical_whitespace_ratio()
    seed7_rates = _seed7_planning_rates()
    estimates = {}
    if seed7_rates.get("available"):
        # Crude but explicit: assume hidden whitespace units cost like seed-7
        # prompt tokens per unit. This is not exact model tokenization and is
        # never used as a gate or result.
        for model, rate in seed7_rates["observed_seed7_rates"].items():
            estimated_prompt_units = prompt_stats["whitespace_tokens"]["mean"]
            estimates[model] = {
                "estimated_wall_seconds_for_600_calls": estimated_prompt_units
                * n_eval
                * rate["wall_seconds_per_prompt_token"],
                "estimated_cpu_seconds_for_600_calls": estimated_prompt_units
                * n_eval
                * rate["cpu_seconds_per_prompt_token"],
                "units": "seconds, summed per-call server accounting",
            }

    artifact = {
        "banner": "VNEXT HIDDEN-STATE CONTROL/FLOOR MEASUREMENT ONLY — NO MODEL EVIDENCE",
        "schema_version": "vnext-hidden-floor-v0.1",
        "protocol": {
            "path": "docs/VNEXT-HIDDEN-STATE.md",
            "sha256": _sha256_file(PROTOCOL),
            "decision": "D017",
            "registered_before_model_inference": True,
        },
        "code_provenance": {
            "hidden_state_sha256": _sha256_file(
                ROOT / "src" / "lossbench" / "vnext" / "hidden_state.py"
            ),
            "controls_sha256": _sha256_file(ROOT / "src" / "lossbench" / "vnext" / "controls.py"),
            "power_sha256": _sha256_file(ROOT / "src" / "lossbench" / "vnext" / "power.py"),
            "measure_script_sha256": _sha256_file(Path(__file__).resolve()),
            "git": _git_revision(),
        },
        "generator": {
            "version": DOMAIN,
            "train_seed": TRAIN_SEED,
            "train_tasks": TRAIN_TASKS,
            "eval_seeds": list(EVAL_SEEDS),
            "eval_tasks_per_seed": EVAL_TASKS_PER_SEED,
            "eval_tasks": n_eval,
            "scenarios": list(SCENARIOS),
        },
        "integrity": integrity,
        "scenario_counts": _scenario_counts(tasks_by_seed),
        "gold_distribution": {
            "aggregate": _counter_json(Counter(task.gold["verdict"] for task in eval_tasks)),
            "severity": _counter_json(Counter(task.severity.value for task in eval_tasks)),
        },
        "controls": controls,
        "strongest_trivial_control": strongest_trivial,
        "power": {
            "endpoint": (
                "paired correctness, future first model versus strongest non-oracle "
                "trivial control"
            ),
            "test": "McNemar exact two-sided conditional binomial",
            "alpha": ALPHA,
            "n_tasks": n_eval,
            "control": strongest_trivial,
            "control_pass_rate": floor_pass,
            "assumption": (
                "independent Bernoulli correctness conditional on task; exact "
                "enumeration under this planning assumption only"
            ),
            "minimum_model_pass_for_power": {
                "0.80": minimum_pass_for_power(n_eval, floor_pass, 0.80, ALPHA),
                "0.90": minimum_pass_for_power(n_eval, floor_pass, 0.90, ALPHA),
            },
            "examples": power_examples,
            "secondary_noise_comparator": {
                "status": "post hoc sharpening fixed in D019 before any hidden-state model run",
                "control": "naive_latest",
                "control_pass_rate": noise_pass,
                "minimum_model_pass_for_power": {
                    "0.80": minimum_pass_for_power(n_eval, noise_pass, 0.80, ALPHA),
                    "0.90": minimum_pass_for_power(n_eval, noise_pass, 0.90, ALPHA),
                },
                "examples": noise_power_examples,
                "interpretation": (
                    "a future model below this comparator is not strong evidence of "
                    "useful noisy multi-step state reconstruction"
                ),
            },
        },
        "prompt_cost": {
            "exact_prompt_properties": prompt_stats,
            "canonical_seed7_whitespace_probe": canonical_ratio_probe,
            "future_local_model_cost_estimate": {
                "status": "estimate only; no hidden-state model inference was run",
                "method": (
                    "hidden mean whitespace units multiplied by observed seed-7 "
                    "wall/CPU seconds per prompt token; assumes whitespace units "
                    "scale like model prompt tokens"
                ),
                "not_used_in_gates": True,
                "seed7_basis": seed7_rates,
                "estimates_for_one_model_600_calls": estimates,
            },
        },
        "cost": {
            "observed": {
                "model_inference_calls": 0,
                "model_prompt_tokens": 0,
                "model_completion_tokens": 0,
                "gpu_seconds": 0.0,
                "paid_api_usd": 0.0,
                "human_labels": 0,
                "data": "synthetic generated tasks only",
                "measurement_process_wall_seconds": None,
                "measurement_process_cpu_seconds": None,
                "core_measurement_wall_seconds_before_cost_estimation": (
                    wall_before_cost_estimate - wall_start
                ),
                "core_measurement_cpu_seconds_before_cost_estimation": (
                    cpu_before_cost_estimate - cpu_start
                ),
            },
            "measurement_method": (
                "time.perf_counter and time.process_time around this process on the "
                "shared VM; not hardware-independent"
            ),
            "platform": {
                "python": sys.version.split()[0],
                "machine": platform.machine(),
                "processor": platform.processor(),
                "cpu_count": os.cpu_count(),
                "loadavg_1m": os.getloadavg()[0] if hasattr(os, "getloadavg") else None,
            },
        },
        "gates": gates,
    }
    artifact["overall_gates_pass"] = all(gate["pass"] for gate in gates.values())
    artifact["cost"]["observed"]["measurement_process_wall_seconds"] = (
        time.perf_counter() - wall_start
    )
    artifact["cost"]["observed"]["measurement_process_cpu_seconds"] = (
        time.process_time() - cpu_start
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "experiments" / "vnext_hidden" / "results" / "floor_measurement_v0.json",
    )
    args = parser.parse_args()
    artifact = measure(args.out)
    print(
        json.dumps(
            {
                "out": str(args.out),
                "overall_gates_pass": artifact["overall_gates_pass"],
                "strongest_trivial_control": artifact["strongest_trivial_control"],
                "strongest_trivial_pass_rate": artifact["controls"][
                    artifact["strongest_trivial_control"]
                ]["pass_rate"],
                "oracle_pass_rate": artifact["controls"]["evidence_oracle"]["pass_rate"],
                "naive_latest_pass_rate": artifact["controls"]["naive_latest"]["pass_rate"],
                "model_inference_calls": artifact["cost"]["observed"]["model_inference_calls"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
