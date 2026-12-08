"""HSR-micro primary scorer. Runs only after all registered generations exist."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lossbench.eval.harness import parse_outcome  # noqa: E402
from lossbench.vnext.hsr_micro import (  # noqa: E402
    ABSOLUTE_WALL_CAP_SECONDS,
    AGGREGATE_CPU_CAP_SECONDS,
    CONTROL_NAMES,
    EVAL_TASKS,
    POSITIVE_COUNT,
    REPEAT_POSITIONS,
    SCORING_WALL_CPU_CAP_SECONDS,
    atomic_write_json,
    calibration_statistics,
    clopper_pearson_upper,
    comparator_correct_vectors,
    correctness_components,
    eval_seed_for_position,
    fixed_stratified_bootstrap_difference,
    generation_manifest_rows,
    hidden_suites,
    outcome_label,
    read_jsonl,
    scenario_for_position,
    severity_cost_report,
    strict_parse_completion,
    strict_schema_valid,
    verifier_hsr_micro,
    write_jsonl,
)


def unchain(path: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    if rows and "payload" in rows[0] and "row_sha256" in rows[0]:
        return [row["payload"] for row in rows]
    return rows


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def score(evidence: Path) -> dict[str, Any]:
    wall0 = time.perf_counter()
    cpu0 = time.process_time()
    status = json.loads((evidence / "run_status.json").read_text())
    if status.get("outcome_label") != "ALL_GENERATIONS_COMPLETE_BLINDED":
        raise SystemExit("HSR-micro scorer refuses incomplete or unblinded generation evidence")
    try:
        operations = json.loads((evidence / "operations_effort_working.json").read_text())
        measurement_t0 = float(operations["measurement_t0_unix"])
        prior_cpu = (
            float(operations.get("download", {}).get("cpu_seconds", 0.0))
            + float(operations.get("preflight_cpu_seconds"))
            + float(operations.get("generation", {}).get("cpu_seconds"))
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(
            f"scoring refuses missing or malformed measurement accounting: {exc}"
        ) from exc
    if time.time() - measurement_t0 >= ABSOLUTE_WALL_CAP_SECONDS:
        raise SystemExit("absolute measurement wall hard stop reached before scoring")
    if prior_cpu >= AGGREGATE_CPU_CAP_SECONDS:
        raise SystemExit("aggregate measurement CPU cap reached before scoring")
    generation_rows = read_jsonl(evidence / "generation_input.jsonl")
    eval_rows = unchain(evidence / "completions_eval.jsonl")
    repeat_rows = unchain(evidence / "completions_repeat.jsonl")
    health_rows = unchain(evidence / "completions_health.jsonl")
    if len(eval_rows) != EVAL_TASKS or len(repeat_rows) != 36 or len(health_rows) != 3:
        raise SystemExit("registered completion counts are not 180/36/3")
    if [row.get("order_index") for row in eval_rows] != list(range(EVAL_TASKS)):
        raise SystemExit("eval completion order does not match generation input order")
    train, _by_seed, tasks = hidden_suites()
    manifest_rows, mapping = generation_manifest_rows(tasks)
    if manifest_rows != generation_rows:
        raise SystemExit("generation input does not regenerate exactly")
    row_to_position = {row["row_id"]: row["suite_position"] for row in mapping}
    vectors, outputs = comparator_correct_vectors(train, tasks)

    outcome_rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    model_correct: list[bool] = []
    lenient_correct: list[bool] = []
    for order_index, completion in enumerate(eval_rows):
        row_id = completion["row_id"]
        position = row_to_position[row_id]
        task = tasks[position]
        text = completion.get("text")
        parsed = strict_parse_completion(text) if isinstance(text, str) else None
        schema = strict_schema_valid(parsed)
        correct = schema and verifier_hsr_micro(task, parsed)
        lenient = parse_outcome(text) if isinstance(text, str) else None
        lenient_schema = strict_schema_valid(lenient)
        lenient_ok = lenient_schema and verifier_hsr_micro(task, lenient)
        components = correctness_components(task, parsed if schema else None)
        row = {
            "order_index": order_index,
            "row_id": row_id,
            "suite_position": position,
            "eval_seed": eval_seed_for_position(position),
            "scenario": scenario_for_position(position),
            "strict_parse": parsed is not None,
            "strict_schema_valid": schema,
            "strict_contract_correct": bool(correct),
            "lenient_parse": lenient is not None,
            "lenient_schema_valid": lenient_schema,
            "lenient_contract_correct": bool(lenient_ok),
            "component_correct": components,
            "comparator_correct": {name: vectors[name][position] for name in CONTROL_NAMES},
            "gold_verdict": task.gold["verdict"],
            "model_verdict": parsed.get("verdict") if parsed else None,
            "severity": task.severity.value,
        }
        outcome_rows.append(row)
        model_correct.append(bool(correct))
        lenient_correct.append(bool(lenient_ok))
        calibration_rows.append(
            {
                "strict_schema_valid": schema,
                "confidence": parsed.get("confidence") if parsed else None,
                "correct": bool(correct),
            }
        )
    outcome_rows.sort(key=lambda row: row["suite_position"])
    # Model/comparator vectors must align in suite-position order.
    model_by_position = [False] * EVAL_TASKS
    lenient_by_position = [False] * EVAL_TASKS
    lenient_schema_by_position = [False] * EVAL_TASKS
    for row in outcome_rows:
        model_by_position[row["suite_position"]] = row["strict_contract_correct"]
        lenient_by_position[row["suite_position"]] = row["lenient_contract_correct"]
        lenient_schema_by_position[row["suite_position"]] = row["lenient_schema_valid"]

    repeat_by_id = {row["row_id"]: row for row in repeat_rows}
    repeat_comparisons = []
    text_changes = parse_changes = schema_changes = answer_component_changes = (
        correctness_changes
    ) = 0
    for position in REPEAT_POSITIONS:
        first_order = next(
            i for i, row in enumerate(eval_rows) if row_to_position[row["row_id"]] == position
        )
        first = eval_rows[first_order]
        repeat = repeat_by_id.get(first["row_id"])
        if repeat is None:
            raise SystemExit("repeat row missing for registered row id")
        first_text = first.get("text")
        repeat_text = repeat.get("text")
        fp = strict_parse_completion(first_text) if isinstance(first_text, str) else None
        rp = strict_parse_completion(repeat_text) if isinstance(repeat_text, str) else None
        first_schema = strict_schema_valid(fp)
        repeat_schema = strict_schema_valid(rp)
        task = tasks[position]
        first_correct = first_schema and verifier_hsr_micro(task, fp)
        repeat_correct = repeat_schema and verifier_hsr_micro(task, rp)
        answer_fields = ("verdict", "applied_amendment", "final_amount")
        component_change = any((fp or {}).get(key) != (rp or {}).get(key) for key in answer_fields)
        changed = {
            "suite_position": position,
            "row_id": first["row_id"],
            "text_changed": first_text != repeat_text,
            "strict_parse_changed": (fp is not None) != (rp is not None),
            "schema_validity_changed": first_schema != repeat_schema,
            "answer_component_changed": component_change,
            "correctness_changed": first_correct != repeat_correct,
            "first_correct": bool(first_correct),
            "repeat_correct": bool(repeat_correct),
        }
        text_changes += changed["text_changed"]
        parse_changes += changed["strict_parse_changed"]
        schema_changes += changed["schema_validity_changed"]
        answer_component_changes += changed["answer_component_changed"]
        correctness_changes += changed["correctness_changed"]
        repeat_comparisons.append(changed)

    strict_correct_count = sum(model_by_position)

    by_scenario: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_seed: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in outcome_rows:
        by_scenario[row["scenario"]].append(row)
        by_seed[str(row["eval_seed"])].append(row)

    strict_correct_count = sum(model_by_position)
    worst_family_correct = min(
        sum(row["strict_contract_correct"] for row in rows) for rows in by_scenario.values()
    )
    schema_valid_count = sum(row["strict_schema_valid"] for row in outcome_rows)
    label = outcome_label(
        strict_correct_count,
        correctness_changes,
        worst_family_correct,
        strict_schema_valid_count=schema_valid_count,
    )
    no_answer_rate = 1 - mean([float(row["strict_schema_valid"]) for row in outcome_rows])
    lenient_minus_strict = sum(lenient_by_position) / EVAL_TASKS - strict_correct_count / EVAL_TASKS
    lenient_worst_family_correct = min(
        sum(row["lenient_contract_correct"] for row in rows) for rows in by_scenario.values()
    )
    lenient_schema_valid_count = sum(lenient_schema_by_position)
    # Frozen lenient-relabelling semantics: a counterfactual sensitivity label
    # replaces strict parse/schema/correctness and the schema/worst-family gate
    # inputs with their lenient counterparts. Repeat correctness changes remain
    # the strict repeat-stability screen. Lenient output never upgrades strict
    # evidence or the primary label.
    lenient_label = outcome_label(
        sum(lenient_by_position),
        correctness_changes,
        lenient_worst_family_correct,
        strict_schema_valid_count=lenient_schema_valid_count,
    )
    format_limited = no_answer_rate > 0.05 or lenient_minus_strict > 0.05 or lenient_label != label

    def breakdown(grouped):
        return {
            name: {
                "tasks": len(rows),
                "strict_contract_correct": sum(row["strict_contract_correct"] for row in rows),
                "strict_schema_valid": sum(row["strict_schema_valid"] for row in rows),
                "severity_weighted_incorrect_mass": sum(
                    {"LOW": 0.2, "MEDIUM": 1.0, "HIGH": 10.0, "CRITICAL": 50.0}[row["severity"]]
                    for row in rows
                    if not row["strict_contract_correct"]
                ),
            }
            for name, rows in sorted(grouped.items())
        }

    seed_list = [eval_seed_for_position(i) for i in range(EVAL_TASKS)]
    comparator_name = "consensus_amount_only"
    repeat_audit = {
        "schema_version": "hsr-micro-repeat-audit-v1",
        "repeat_positions": REPEAT_POSITIONS,
        "n": 36,
        "text_changes": text_changes,
        "strict_parse_changes": parse_changes,
        "schema_validity_changes": schema_changes,
        "answer_component_changes": answer_component_changes,
        "correctness_changes": correctness_changes,
        "correctness_change_exact_one_sided_upper_95_if_zero_or_cp": clopper_pearson_upper(
            correctness_changes, 36
        ),
        "rows": repeat_comparisons,
        "interpretation": "correctness-stability screen only; text changes are reported separately and serving determinism is not proven",
    }
    atomic_write_json(evidence / "repeat_audit.json", repeat_audit)
    write_jsonl(evidence / "task_outcomes.jsonl", outcome_rows)
    endpoints = {}
    for name in CONTROL_NAMES:
        diff = sum(model_by_position) - sum(vectors[name])
        endpoints[name] = {
            "comparator_correct_count": sum(vectors[name]),
            "model_minus_comparator_count": diff,
            "model_minus_comparator_rate": diff / EVAL_TASKS,
        }
    summary = {
        "schema_version": "hsr-micro-summary-v1.0",
        "outcome_label": label + ("+FORMAT_LIMITED" if format_limited else ""),
        "primary_outcome_label": label,
        "format_modifier": "FORMAT_LIMITED" if format_limited else None,
        "accuracy_scored": True,
        "counts": {
            "strict_parse": sum(row["strict_parse"] for row in outcome_rows),
            "strict_schema_valid": sum(row["strict_schema_valid"] for row in outcome_rows),
            "strict_contract_correct": strict_correct_count,
            "positive_threshold_count": POSITIVE_COUNT,
            "schema_valid_threshold_count": 162,
            "worst_family_correct": worst_family_correct,
            "worst_family_minimum_correct": 1,
            "scenario_correct_counts": {
                name: sum(row["strict_contract_correct"] for row in rows)
                for name, rows in sorted(by_scenario.items())
            },
            "consensus_amount_only_count": sum(vectors[comparator_name]),
        },
        "endpoints": endpoints,
        "descriptive_seed_cluster_bootstrap_vs_consensus_amount_only": {
            "interval": fixed_stratified_bootstrap_difference(
                model_by_position, vectors[comparator_name], seed_list
            ),
            "warning": "three seeds are strata, not replication; descriptive only",
        },
        "scenario_breakdown": breakdown(by_scenario),
        "seed_breakdown": breakdown(by_seed),
        "component_correct_counts": {
            key: sum(row["component_correct"][key] for row in outcome_rows)
            for key in ("verdict", "applied_amendment", "final_amount")
        },
        "calibration": calibration_statistics(calibration_rows),
        "severity_cost": severity_cost_report(outcome_rows),
        "repeat_audit": {key: repeat_audit[key] for key in repeat_audit if key != "rows"},
        "lenient_diagnostic": {
            "never_upgrades_strict_evidence": True,
            "exact_relabelling_semantics": (
                "counterfactual label replaces strict parse/schema/correctness, schema-valid count, "
                "and worst-family correct count with lenient counterparts; strict repeat correctness "
                "changes remain the stability input"
            ),
            "lenient_parse_count": sum(row["lenient_parse"] for row in outcome_rows),
            "lenient_schema_valid_count": lenient_schema_valid_count,
            "lenient_contract_correct_count": sum(lenient_by_position),
            "lenient_minus_strict_correct_rate": lenient_minus_strict,
            "counterfactual_lenient_label": lenient_label,
            "strict_repeat_correctness_changes_used_in_counterfactual": correctness_changes,
        },
        "construct_limitations": [
            "finite fixed artifact only; no generator-population or model-family inference",
            "strict printed-rule machine-contract execution on a narrow synthetic artifact, not general hidden-state reasoning",
            "no multi-amendment chains, settlement-consensus failures, competing valid amendments, amendment-order conflicts, or adversarial beneficiary/reference alphabet exist in this artifact",
            "evidence_oracle is circular as truth validation but is the economically dominant programmatic competitor",
            "positive separation is only from non-oracle comparators and does not establish economic usefulness",
            "severity-cost mass is descriptive unitless analyst-review weighting, not calibrated financial loss",
        ],
        "cost": {
            "schema_version": "hsr-micro-summary-cost-v1",
            "download": dict(
                operations.get("download", {}),
                tokens=operations.get("download", {}).get("tokens", 0),
            ),
            "preflight": {
                "wall_seconds": operations.get("preflight_wall_seconds"),
                "cpu_seconds": operations.get("preflight_cpu_seconds"),
                "tokens": 0,
                "bytes": 0,
            },
            "health": {
                "wall_seconds": sum(
                    float(row.get("request_wall_seconds") or 0.0) for row in health_rows
                ),
                "cpu_seconds": sum(
                    float(row.get("request_cpu_seconds") or 0.0) for row in health_rows
                ),
                "tokens": sum(
                    int(row.get("token_usage", {}).get("completion_tokens", 0))
                    for row in health_rows
                ),
                "bytes": sum(int(row.get("wire_response_bytes") or 0) for row in health_rows),
            },
            "eval": {
                "wall_seconds": sum(
                    float(row.get("request_wall_seconds") or 0.0) for row in eval_rows
                ),
                "cpu_seconds": sum(
                    float(row.get("request_cpu_seconds") or 0.0) for row in eval_rows
                ),
                "tokens": sum(
                    int(row.get("token_usage", {}).get("completion_tokens", 0)) for row in eval_rows
                ),
                "bytes": sum(int(row.get("wire_response_bytes") or 0) for row in eval_rows),
            },
            "repeat": {
                "wall_seconds": sum(
                    float(row.get("request_wall_seconds") or 0.0) for row in repeat_rows
                ),
                "cpu_seconds": sum(
                    float(row.get("request_cpu_seconds") or 0.0) for row in repeat_rows
                ),
                "tokens": sum(
                    int(row.get("token_usage", {}).get("completion_tokens", 0))
                    for row in repeat_rows
                ),
                "bytes": sum(int(row.get("wire_response_bytes") or 0) for row in repeat_rows),
            },
            "cache_hit": {
                "wall_seconds": sum(
                    float(row.get("request_wall_seconds") or 0.0)
                    for row in health_rows + eval_rows
                    if row.get("cache") == "hit"
                ),
                "cpu_seconds": sum(
                    float(row.get("request_cpu_seconds") or 0.0)
                    for row in health_rows + eval_rows
                    if row.get("cache") == "hit"
                ),
                "tokens": 0,
                "bytes": sum(
                    int(row.get("wire_response_bytes") or 0)
                    for row in health_rows + eval_rows
                    if row.get("cache") == "hit"
                ),
            },
            "scoring": {
                "wall_seconds": time.perf_counter() - wall0,
                "cpu_seconds": time.process_time() - cpu0,
                "tokens": 0,
                "bytes": 0,
            },
            "validation": {"wall_seconds": None, "cpu_seconds": None, "tokens": 0, "bytes": 0},
            "finalization": {"wall_seconds": None, "cpu_seconds": None, "tokens": 0, "bytes": 0},
            "generation_total_including_model_load_idle_and_client": {
                "wall_seconds": status.get("generation_wall_seconds"),
                "cpu_seconds": status.get(
                    "generation_cpu_seconds_including_model_load_idle_and_client"
                ),
                "tokens": sum(
                    int(row.get("token_usage", {}).get("completion_tokens", 0))
                    for row in health_rows + eval_rows + repeat_rows
                ),
                "bytes": sum(
                    int(row.get("wire_response_bytes") or 0)
                    for row in health_rows + eval_rows + repeat_rows
                ),
            },
            "paid_api_usd": 0.0,
            "gpu_seconds": 0.0,
            "human_labels": 0,
            "closure_semantics": "validation/finalization are completed in the external post-seal cost closure; this sealed summary is not mutated after sealing",
        },
    }
    scoring_wall = time.perf_counter() - wall0
    scoring_cpu = time.process_time() - cpu0
    if scoring_wall > SCORING_WALL_CPU_CAP_SECONDS or scoring_cpu > SCORING_WALL_CPU_CAP_SECONDS:
        raise SystemExit("scoring wall/CPU hard cap exceeded; artifact fails closed")
    if prior_cpu + scoring_cpu > AGGREGATE_CPU_CAP_SECONDS:
        raise SystemExit("aggregate measurement CPU cap would be exceeded by scoring")
    if time.time() - measurement_t0 > ABSOLUTE_WALL_CAP_SECONDS:
        raise SystemExit("absolute measurement wall hard stop reached during scoring")
    operations["scoring"] = {
        "wall_seconds": scoring_wall,
        "cpu_seconds": scoring_cpu,
        "tokens": 0,
        "bytes": 0,
    }
    atomic_write_json(evidence / "operations_effort.json", operations)
    atomic_write_json(evidence / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    summary = score(args.evidence)
    print(json.dumps({"outcome_label": summary["outcome_label"]}, sort_keys=True))


if __name__ == "__main__":
    main()
