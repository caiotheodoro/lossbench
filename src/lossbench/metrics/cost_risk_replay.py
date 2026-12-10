"""Zero-inference cost/risk replay over committed stored completions.

This module re-parses stored completion text and recomputes verifier outcomes.
It never calls a model, never creates labels, and never rewrites the frozen
finance-v1 result. The output is a post hoc sensitivity artifact for the
review-cost semantics in ``lossbench.costs.review``.
"""

from __future__ import annotations

import numbers
from collections.abc import Mapping, Sequence
from typing import Any

from lossbench.costs.registry import load_cost_profile
from lossbench.costs.review import (
    C_HUMAN_YAML_FIELD,
    REVIEW_COST_SEMANTICS_V1,
    c_human,
    is_reconciliation_false_positive,
    outcome_error_cost,
)
from lossbench.eval.harness import domain_verifier, is_blank_completion, parse_outcome
from lossbench.metrics.coverage import risk_coverage_curve
from lossbench.metrics.severity_construct import (
    CANONICAL_ARM_A,
    CANONICAL_ARM_B,
    CANONICAL_COMPLETIONS_SHA256,
    CANONICAL_SOURCE_ARTIFACT,
    CANONICAL_SUITE_SEED,
    CANONICAL_TASKS_PER_DOMAIN,
    score_stored_rows,
    task_manifest_hash,
    task_order_hash,
)
from lossbench.schema import Task

COST_RISK_REPLAY_SCHEMA = "lossbench.cost-risk-replay.v1"
REPLAY_PROFILES = ("flat", "reconciliation", "principal_risk", "review_heavy")
COVERAGE_POINTS = 20


def _stated_p_error(outcome: dict[str, Any] | None) -> float | None:
    """Invert the model's stated P(correct) exactly once, or return None."""
    if not isinstance(outcome, dict):
        return None
    raw = outcome.get("confidence")
    if isinstance(raw, bool) or not isinstance(raw, numbers.Real):
        return None
    confidence = float(raw)
    if not 0.0 <= confidence <= 1.0:
        return None
    return 1.0 - confidence


def _rows_by_arm(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["arm"]), []).append(row)
    return grouped


def build_cost_risk_replay(
    tasks: Sequence[Task],
    rows: Sequence[Mapping[str, Any]],
    *,
    completions_sha256: str,
    source_runconfig_sha256: str,
    module_sha256: str,
) -> dict[str, Any]:
    """Build the deterministic cost/risk replay document.

    ``score_stored_rows`` is the exact coverage gate: one stored row per task
    per arm, in generated order, at the frozen episode seed/step. Only after
    that gate passes are the same stored texts parsed again for cost mechanism
    classification and stated-confidence inversion.
    """
    scored = score_stored_rows(tasks, rows)
    task_by_id = {task.id: task for task in tasks}
    models: dict[str, Any] = {}
    for arm, arm_rows in sorted(_rows_by_arm(rows).items()):
        classifications: list[str] = []
        outcomes: list[dict[str, Any] | None] = []
        errors: list[bool] = []
        p_errors: list[float] = []
        missing_p_error = 0
        for row in arm_rows:
            task = task_by_id[str(row["task_id"])]
            provider_error = row.get("error") is not None or is_blank_completion(row.get("text"))
            outcome = None if provider_error else parse_outcome(str(row["text"]))
            correct = outcome is not None and domain_verifier(task, outcome)
            outcomes.append(outcome)
            errors.append(not correct)
            if correct:
                classifications.append("correct")
            elif is_reconciliation_false_positive(task, outcome):
                classifications.append("false_positive_review")
            else:
                classifications.append("other_error")
            p_error = _stated_p_error(outcome)
            if p_error is None:
                missing_p_error += 1
                p_errors.append(0.0)  # never used: the curve is marked not measurable
            else:
                p_errors.append(p_error)

        profile_rows: dict[str, Any] = {}
        for profile_id in REPLAY_PROFILES:
            profile = load_cost_profile(profile_id)
            frozen_losses = [
                float(error) * profile.cost(task.severity)
                for error, task in zip(errors, tasks, strict=True)
            ]
            review_losses = [
                0.0 if not error else outcome_error_cost(task, outcome, profile)
                for error, task, outcome in zip(errors, tasks, outcomes, strict=True)
            ]
            fp_indices = [
                index
                for index, kind in enumerate(classifications)
                if kind == "false_positive_review"
            ]
            other_indices = [
                index for index, kind in enumerate(classifications) if kind == "other_error"
            ]
            coverage = None
            coverage_note = (
                "cost-included risk-coverage curve over stated P(error); missing stated "
                "confidence makes the curve not measurable rather than imputed"
            )
            if missing_p_error == 0:
                coverage = risk_coverage_curve(
                    p_errors,
                    errors,
                    [task.severity for task in tasks],
                    profile,
                    n_points=COVERAGE_POINTS,
                    error_costs=review_losses,
                )
            else:
                coverage_note = (
                    f"not measurable: {missing_p_error} rows lack usable stated confidence"
                )
            profile_rows[profile_id] = {
                "c_human": c_human(profile),
                "frozen_v1_loss": round(sum(frozen_losses), 4),
                "review_semantics_loss": round(sum(review_losses), 4),
                "loss_delta_review_minus_frozen": round(sum(review_losses) - sum(frozen_losses), 4),
                "false_positive_review_cost": round(sum(review_losses[i] for i in fp_indices), 4),
                "other_error_cost": round(sum(review_losses[i] for i in other_indices), 4),
                "coverage_curve": coverage,
                "coverage_note": coverage_note,
                "coverage_curve_points": COVERAGE_POINTS + 1 if coverage is not None else 0,
            }
        counts = {
            kind: classifications.count(kind)
            for kind in ("correct", "false_positive_review", "other_error")
        }
        error_counts_by_severity = {
            severity.value: sum(
                1 for error, task in zip(errors, tasks, strict=True)
                if error and task.severity is severity
            )
            for severity in sorted({task.severity for task in tasks}, key=lambda item: item.value)
        }
        models[arm] = {
            "n_rows": len(arm_rows),
            "error_count": scored[arm]["error_count"],
            "error_rate": scored[arm]["error_rate"],
            "parse_rate": scored[arm]["parse_rate"],
            "answer_rate": scored[arm]["answer_rate"],
            "provider_error_count": scored[arm]["provider_error_count"],
            "outcome_classes": counts,
            "error_counts_by_severity": error_counts_by_severity,
            "missing_stated_p_error_count": missing_p_error,
            "profiles": profile_rows,
        }

    document = {
        "schema": COST_RISK_REPLAY_SCHEMA,
        "status": (
            "post hoc stored-completion sensitivity; zero inference; "
            "not a new measurement outcome"
        ),
        "source_artifact": CANONICAL_SOURCE_ARTIFACT,
        "suite": {
            "seed": CANONICAL_SUITE_SEED,
            "tasks_per_domain": CANONICAL_TASKS_PER_DOMAIN,
            "n_tasks": len(tasks),
            "task_manifest_sha256": task_manifest_hash(tasks),
            "task_order_sha256": task_order_hash(tasks),
        },
        "review_cost_semantics": {
            "id": REVIEW_COST_SEMANTICS_V1,
            "c_human_yaml_field": C_HUMAN_YAML_FIELD,
            "c_human_meaning": "cost of one human review, charged once per escalation",
            "false_positive_rule": (
                "an explicit EXCEPTION verdict on a clean reconciliation MATCH task is "
                "priced at c_human instead of the task LOW severity band; the review "
                "cost is not charged twice"
            ),
            "other_errors_rule": "all other verifier-failed outcomes keep K(task.severity)",
            "coverage_rule": (
                "risk-coverage loss uses exact per-outcome error costs under the same "
                "review-cost semantics (false-positive reviews at c_human, other errors at "
                "K(task.severity), correct rows zero), plus c_human times escalated cases; "
                "reviewer_error_rate defaults to the explicit perfect-review assumption 0.0"
            ),
        },
        "provenance": {
            "completion_rows": len(rows),
            "completion_rows_sha256": completions_sha256,
            "expected_completion_rows_sha256": CANONICAL_COMPLETIONS_SHA256,
            "source_runconfig_sha256": source_runconfig_sha256,
            "module_sha256": module_sha256,
            "canonical_arms": [CANONICAL_ARM_A, CANONICAL_ARM_B],
        },
        "models": models,
    }
    return document
