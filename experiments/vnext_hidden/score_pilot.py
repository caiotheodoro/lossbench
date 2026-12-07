"""Score the complete blinded D030 artifact once. No model calls are made."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lossbench.eval.harness import parse_outcome  # noqa: E402
from lossbench.vnext.pilot import (  # noqa: E402
    COMPARATORS,
    EVAL_TASKS,
    MODEL_BYTES,
    REPEAT_POSITIONS,
    amount_matches,
    answered_strict,
    apply_holm,
    bootstrap_difference,
    clopper_pearson,
    control_vectors,
    eval_seed_for_position,
    hidden_suites,
    outcome_label,
    paired_comparison,
    read_jsonl,
    scenario_for_position,
    sha256_file,
    sha256_json,
    strict_parse_completion,
    suite_integrity,
    verifier_hidden_reconciliation_v0,
    write_jsonl,
)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _strata(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[key])].append(row)
    return {
        name: {
            "tasks": len(group),
            "strict_correct": sum(row["model_correct"] for row in group),
            "strict_pass_rate": _mean([float(row["model_correct"]) for row in group]),
            "strict_parse_rate": _mean([float(row["strict_parse_ok"]) for row in group]),
            "lenient_pass_rate": _mean([float(row["lenient_correct"]) for row in group]),
        }
        for name, group in sorted(grouped.items())
    }


def score(manifest_dir: Path, out_dir: Path) -> dict[str, Any]:
    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    status = json.loads((out_dir / "run_status.json").read_text())
    if status.get("outcome_label") != "ALL_GENERATIONS_COMPLETE_BLINDED":
        raise SystemExit("scoring refuses incomplete or unblinded generation evidence")
    json.loads((manifest_dir / "manifest.json").read_text())  # require readable manifest
    manifest_tasks = read_jsonl(manifest_dir / "tasks.jsonl")
    eval_rows = read_jsonl(out_dir / "completions_eval.jsonl")
    repeat_rows = read_jsonl(out_dir / "completions_repeat.jsonl")
    health_rows = read_jsonl(out_dir / "completions_health.jsonl")
    if len(eval_rows) != EVAL_TASKS or len(repeat_rows) != 60 or len(health_rows) > 3:
        raise SystemExit("completion counts are not the registered 600/60/at-most-3")
    if [row["suite_position"] for row in eval_rows] != list(range(EVAL_TASKS)):
        raise SystemExit("eval rows are not exactly positions 0..599 in order")
    if [row["suite_position"] for row in repeat_rows] != REPEAT_POSITIONS:
        raise SystemExit("repeat rows are not exactly the registered ascending positions")
    for row, task_row in zip(eval_rows, manifest_tasks, strict=True):
        if (
            row["task_id"] != task_row["task_id"]
            or row["prompt_sha256"] != task_row["prompt_sha256"]
        ):
            raise SystemExit("eval completion does not match blinded manifest row")
        if row["cache_key"] != row["expected_cache_key"]:
            raise SystemExit("eval completion cache-key binding mismatch")

    train, _, tasks = hidden_suites()
    integrity = suite_integrity(train, tasks)
    vectors = control_vectors(train, tasks)
    if sum(vectors["explicit_lookup"]) != 172 or sum(vectors["naive_latest"]) != 318:
        raise SystemExit("fixed comparator counts do not match D030")

    outcome_rows: list[dict[str, Any]] = []
    model_correct: list[bool] = []
    lenient_correct: list[bool] = []
    strict_parse: list[bool] = []
    answered: list[bool] = []
    for position, (task, completion) in enumerate(zip(tasks, eval_rows, strict=True)):
        text = completion.get("text")
        parsed = strict_parse_completion(text) if isinstance(text, str) else None
        lenient = parse_outcome(text) if isinstance(text, str) else None
        correct = parsed is not None and verifier_hidden_reconciliation_v0(task, parsed)
        lenient_ok = lenient is not None and verifier_hidden_reconciliation_v0(task, lenient)
        expected = task.gold
        strict_component = {
            "verdict": parsed is not None and parsed.get("verdict") == expected["verdict"],
            "applied_amendment": parsed is not None
            and parsed.get("applied_amendment") is expected["applied_amendment"],
            "final_amount": parsed is not None
            and amount_matches(parsed.get("final_amount"), expected["final_amount"]),
        }
        row = {
            "suite_position": position,
            "task_id": task.id,
            "eval_seed": eval_seed_for_position(position),
            "scenario": scenario_for_position(position),
            "strict_parse_ok": parsed is not None,
            "answered": answered_strict(parsed),
            "model_correct": correct,
            "lenient_parse_ok": lenient is not None,
            "lenient_correct": lenient_ok,
            "component_correct_strict_parseable": strict_component,
            "control_correct": {name: vectors[name][position] for name in vectors},
            "verdict_gold": expected["verdict"],
            "verdict_model": parsed.get("verdict") if parsed else None,
            "severity": task.severity.value,
        }
        outcome_rows.append(row)
        model_correct.append(bool(correct))
        lenient_correct.append(bool(lenient_ok))
        strict_parse.append(parsed is not None)
        answered.append(row["answered"])

    endpoints = {}
    bootstraps = {}
    for name in COMPARATORS:
        endpoints[name] = paired_comparison(model_correct, vectors[name])
        bootstraps[name] = bootstrap_difference(model_correct, vectors[name])
    apply_holm(endpoints)
    differences_count = {name: row["difference_count"] for name, row in endpoints.items()}

    repeat_by_position = {row["suite_position"]: row for row in repeat_rows}
    repeat_comparisons = []
    text_differ = 0
    answer_changed = 0
    correctness_changed = 0
    lenient_correctness_changed = 0
    for position in REPEAT_POSITIONS:
        first = eval_rows[position]
        repeat = repeat_by_position[position]
        repeat_text = repeat.get("text")
        repeat_parsed = (
            strict_parse_completion(repeat_text) if isinstance(repeat_text, str) else None
        )
        repeat_task = tasks[position]
        repeat_correct = repeat_parsed is not None and verifier_hidden_reconciliation_v0(
            repeat_task, repeat_parsed
        )
        repeat_lenient = parse_outcome(repeat_text) if isinstance(repeat_text, str) else None
        repeat_lenient_correct = repeat_lenient is not None and verifier_hidden_reconciliation_v0(
            repeat_task, repeat_lenient
        )
        first_correct = bool(outcome_rows[position]["model_correct"])
        first_lenient_correct = bool(outcome_rows[position]["lenient_correct"])
        text_differs = repeat.get("text") != first.get("text")
        answer_differs = answered_strict(repeat_parsed) != bool(outcome_rows[position]["answered"])
        correct_differs = repeat_correct != first_correct
        lenient_correct_differs = repeat_lenient_correct != first_lenient_correct
        text_differ += int(text_differs)
        answer_changed += int(answer_differs)
        correctness_changed += int(correct_differs)
        lenient_correctness_changed += int(lenient_correct_differs)
        repeat_comparisons.append(
            {
                "suite_position": position,
                "text_differ": text_differs,
                "answer_changed": answer_differs,
                "correctness_changed": correct_differs,
                "first_correct": first_correct,
                "repeat_correct": repeat_correct,
                "first_session": first.get("session"),
                "repeat_session": repeat.get("session"),
            }
        )

    strict_correct_count = sum(model_correct)
    strict_parse_count = sum(strict_parse)
    strict_parseable_correct = strict_correct_count
    label = outcome_label(
        strict_parse_count=strict_parse_count,
        strict_correct_count=strict_correct_count,
        strict_parseable_correct=strict_parseable_correct,
        differences_count=differences_count,
        repeat_correctness_changed=correctness_changed,
    )
    no_answer_rate = 1 - sum(answered) / EVAL_TASKS
    lenient_minus_strict = sum(lenient_correct) / EVAL_TASKS - strict_correct_count / EVAL_TASKS
    lenient_endpoints = {
        name: paired_comparison(lenient_correct, vectors[name]) for name in COMPARATORS
    }
    lenient_differences_count = {
        name: row["difference_count"] for name, row in lenient_endpoints.items()
    }
    lenient_parse_count = sum(row["lenient_parse_ok"] for row in outcome_rows)
    lenient_label = outcome_label(
        strict_parse_count=lenient_parse_count,
        strict_correct_count=sum(lenient_correct),
        strict_parseable_correct=sum(lenient_correct),
        differences_count=lenient_differences_count,
        repeat_correctness_changed=lenient_correctness_changed,
    )
    lenient_label_would_change = lenient_label != label
    format_limited = (
        no_answer_rate > 0.05 or lenient_minus_strict > 0.05 or lenient_label_would_change
    )

    floor_power_path = (
        ROOT / "experiments" / "vnext_hidden" / "results" / "floor_measurement_v0.json"
    )
    floor_power = json.loads(floor_power_path.read_text())["power"]

    components = {
        key: sum(row["component_correct_strict_parseable"][key] for row in outcome_rows)
        for key in ("verdict", "applied_amendment", "final_amount")
    }
    component_accuracy = {
        key: {
            "count": count,
            "rate_among_strict_parseable": count / strict_parse_count
            if strict_parse_count
            else 0.0,
        }
        for key, count in components.items()
    }
    eval_tokens = sum(row["token_usage"]["completion_tokens"] for row in eval_rows)
    eval_prompt_tokens = sum(row["token_usage"]["prompt_tokens"] for row in eval_rows)
    repeat_tokens = sum(row["token_usage"]["completion_tokens"] for row in repeat_rows)
    repeat_prompt_tokens = sum(row["token_usage"]["prompt_tokens"] for row in repeat_rows)
    health_tokens = sum(row["token_usage"]["completion_tokens"] for row in health_rows)
    health_prompt_tokens = sum(row["token_usage"]["prompt_tokens"] for row in health_rows)

    summary = {
        "schema_version": "vnext-hidden-pilot-summary-v1.0",
        "outcome_label": label + ("+FORMAT_LIMITED" if format_limited else ""),
        "primary_outcome_label": label,
        "format_modifier": "FORMAT_LIMITED" if format_limited else None,
        "estimand_frame": (
            "finite fixed artifact; p-values/bootstrap/binomial intervals are descriptive "
            "sensitivity calculations, not generator-population inference"
        ),
        "gates": {
            "strict_json_minimum_count": 540,
            "strict_correct_minimum_count": 375,
            "conditional_reconstruction_minimum": 0.65,
            "comparator_margin_count": 57,
            "strict_json_count": strict_parse_count,
            "strict_correct_count": strict_correct_count,
            "conditional_reconstruction": strict_parseable_correct / strict_parse_count
            if strict_parse_count
            else 0.0,
            "difference_counts": differences_count,
        },
        "endpoints": endpoints,
        "uncertainty": {
            "model_pass_exact_clopper_pearson_ci95_descriptive": clopper_pearson(
                strict_correct_count, EVAL_TASKS
            ),
            "difference_bootstrap_percentile_ci95_descriptive": bootstraps,
            "repeat_correctness_change_exact_ci95": clopper_pearson(correctness_changed, 60),
            "repeat_zero_change_one_sided_upper95_if_zero": 0.04870291331009749
            if correctness_changed == 0
            else None,
        },
        "strata": {
            "by_seed": _strata(outcome_rows, "eval_seed"),
            "by_scenario": _strata(outcome_rows, "scenario"),
        },
        "format": {
            "strict_parse_count": strict_parse_count,
            "strict_parse_rate": strict_parse_count / EVAL_TASKS,
            "answered_count": sum(answered),
            "no_answer_rate": no_answer_rate,
            "strict_correct_count": strict_correct_count,
            "strict_pass_rate": strict_correct_count / EVAL_TASKS,
            "lenient_correct_count": sum(lenient_correct),
            "lenient_pass_rate": sum(lenient_correct) / EVAL_TASKS,
            "lenient_minus_strict_pass_rate": lenient_minus_strict,
            "lenient_outcome_label_recompute": {
                "label": lenient_label,
                "would_change_primary_label": lenient_label_would_change,
                "lenient_parse_count": lenient_parse_count,
                "lenient_correct_count": sum(lenient_correct),
                "difference_counts": lenient_differences_count,
                "repeat_correctness_changed": lenient_correctness_changed,
            },
            "component_accuracy_strict_parseable": component_accuracy,
        },
        "repeat_audit": {
            "compared": 60,
            "text_differ": text_differ,
            "answer_changed": answer_changed,
            "correctness_changed": correctness_changed,
            "positions": REPEAT_POSITIONS,
            "rows": repeat_comparisons,
        },
        "integrity": integrity,
        "cost": {
            "generated_eval_calls": EVAL_TASKS,
            "repeat_generated_calls": 60,
            "health_calls": len(health_rows),
            "cache_hits": sum(row.get("cache") == "hit" for row in eval_rows + repeat_rows),
            "prompt_tokens": eval_prompt_tokens + repeat_prompt_tokens + health_prompt_tokens,
            "completion_tokens": eval_tokens + repeat_tokens + health_tokens,
            "eval_prompt_tokens": eval_prompt_tokens,
            "eval_completion_tokens": eval_tokens,
            "repeat_prompt_tokens": repeat_prompt_tokens,
            "repeat_completion_tokens": repeat_tokens,
            "health_prompt_tokens": health_prompt_tokens,
            "health_completion_tokens": health_tokens,
            "wall_seconds_in_model_eval": sum(
                float(row.get("wall_seconds") or 0) for row in eval_rows
            ),
            "wall_seconds_in_model_repeat": sum(
                float(row.get("wall_seconds") or 0) for row in repeat_rows
            ),
            "wall_seconds_in_model_health": sum(
                float(row.get("wall_seconds") or 0) for row in health_rows
            ),
            "cpu_seconds_eval": sum(float(row.get("cpu_seconds") or 0) for row in eval_rows),
            "cpu_seconds_repeat": sum(float(row.get("cpu_seconds") or 0) for row in repeat_rows),
            "cpu_seconds_health": sum(float(row.get("cpu_seconds") or 0) for row in health_rows),
            "scoring_wall_seconds": None,
            "scoring_cpu_seconds": None,
            "gpu_seconds": 0.0,
            "paid_api_usd": 0.0,
            "human_labels": 0,
            "download_bytes": MODEL_BYTES,
        },
        "power_table_planning_only": {
            "source_artifact": "experiments/vnext_hidden/results/floor_measurement_v0.json",
            "source_artifact_sha256": sha256_file(floor_power_path),
            "source_power_block_sha256": sha256_json(floor_power),
            "label": (
                "marginal independent-Bernoulli planning-only calculation; no role in "
                "fixed-artifact outcome labels"
            ),
            "table": floor_power,
        },
        "failure_interpretation": {
            "BELOW_COMPARATOR_FIXED_ARTIFACT": (
                "the exact arm/configuration is at least the registered fixed margin "
                "below a named deterministic comparator on this fixed suite"
            ),
            "FIXED_SUITE_COMPARATOR_SEPARATION_STABLE": (
                "finite-suite separation from the two named comparators under the exact "
                "serving fingerprint, with zero repeat correctness changes in the coarse audit"
            ),
            "FIXED_SUITE_COMPARATOR_SEPARATION_STABILITY_SENSITIVE": (
                "finite-suite gates hold but correctness is unstable under regeneration; "
                "not decisive model evidence"
            ),
            "EXPLICIT_LOOKUP_SEPARATION_ONLY": (
                "the arm clears only the explicit-lookup margin, not the noise-comparator margin"
            ),
            "SEPARATION_NOT_OBSERVED_FIXED_ARTIFACT": (
                "the registered finite-artifact separation was not observed; this is not "
                "evidence of general incapacity"
            ),
        }[label],
    }

    scoring_wall = time.perf_counter() - wall_start
    scoring_cpu = time.process_time() - cpu_start
    summary["cost"]["scoring_wall_seconds"] = scoring_wall
    summary["cost"]["scoring_cpu_seconds"] = scoring_cpu

    write_jsonl(out_dir / "task_outcomes.jsonl", outcome_rows)
    (out_dir / "control_vectors.json").write_text(
        json.dumps(
            {
                "schema_version": "vnext-hidden-control-vectors-v1",
                "pass_counts": {name: sum(values) for name, values in vectors.items()},
                "vectors": vectors,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    (out_dir / "repeat_audit.json").write_text(
        json.dumps(summary["repeat_audit"], indent=2, sort_keys=True) + "\n"
    )
    shutil.copyfile(manifest_dir / "manifest.json", out_dir / "run_manifest.json")
    shutil.copyfile(manifest_dir / "tasks.jsonl", out_dir / "pilot_tasks.jsonl")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = score(args.manifest, args.out)
    print(json.dumps({"outcome_label": summary["outcome_label"]}, sort_keys=True))


if __name__ == "__main__":
    main()
