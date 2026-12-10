"""Exact oracle-invariance audit for the registered pressure classes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from lossbench.eval.harness import domain_verifier
from lossbench.perturb.transforms import (
    PRESSURE_CLASSES,
    PerturbationNotApplicable,
    perturb_task,
    transform_id_for,
)
from lossbench.schema import Task


@dataclass(frozen=True)
class InvarianceCase:
    """One task/transform oracle check.

    ``invariant`` is meaningful only for an applicable transform on a valid
    baseline task: invariance is exactly the condition that the unchanged
    gold object still verifies after transformation. Not-applicable rows are
    coverage skips, never silent passes or failures.
    """

    task_id: str
    pressure_class: str
    transform_id: str
    applicable: bool
    baseline_valid: bool
    perturbed_valid: bool
    invariant: bool
    error: str | None = None


def audit_task(task: Task, pressure_class: str) -> InvarianceCase:
    """Check one transform against the program oracle for one task."""
    baseline_valid = domain_verifier(task, dict(task.gold))
    transform_id = transform_id_for(pressure_class)
    try:
        perturbed = perturb_task(task, pressure_class)
        perturbed_valid = domain_verifier(perturbed.task, dict(perturbed.task.gold))
        error = None
        applicable = True
    except PerturbationNotApplicable as exc:
        perturbed_valid = False
        error = str(exc)
        applicable = False
    except Exception as exc:  # noqa: BLE001 - audit reports transform failure, never hides it
        perturbed_valid = False
        error = f"{type(exc).__name__}: {exc}"
        applicable = True
    invariant = applicable and baseline_valid and perturbed_valid and error is None
    return InvarianceCase(
        task_id=task.id,
        pressure_class=pressure_class,
        transform_id=transform_id,
        applicable=applicable,
        baseline_valid=baseline_valid,
        perturbed_valid=perturbed_valid,
        invariant=invariant,
        error=error,
    )


def audit_invariance(tasks: Sequence[Task]) -> dict[str, Any]:
    """Coverage counts and violation rates for every registered class.

    The return value is plain JSON data. It is an invariance audit of the
    transforms, not a model robustness measurement and not inference.
    Violation rates are over applicable rows; skipped rows are reported as
    coverage skips rather than being padded into either numerator.
    """
    cases = [audit_task(task, pressure) for task in tasks for pressure in PRESSURE_CLASSES]
    by_class: dict[str, dict[str, Any]] = {}
    for pressure in PRESSURE_CLASSES:
        rows = [case for case in cases if case.pressure_class == pressure]
        applicable = [case for case in rows if case.applicable]
        violations = [case for case in applicable if not case.invariant]
        by_class[pressure] = {
            "transform_id": transform_id_for(pressure),
            "tasks": len(rows),
            "applicable": len(applicable),
            "skipped_not_applicable": len(rows) - len(applicable),
            "baseline_valid": sum(case.baseline_valid for case in applicable),
            "invariant": sum(case.invariant for case in applicable),
            "violations": len(violations),
            "violation_rate": (len(violations) / len(applicable)) if applicable else None,
            "errors": [
                {"task_id": case.task_id, "error": case.error}
                for case in violations
                if case.error is not None
            ],
            "not_applicable": [
                {"task_id": case.task_id, "reason": case.error}
                for case in rows
                if not case.applicable
            ],
        }
    return {
        "schema": "lossbench.perturb-invariance-audit.v1",
        "measurement_kind": "oracle_invariance_audit_not_inference",
        "tasks": len(tasks),
        "pressure_classes": by_class,
        "all_applicable_invariant": all(case.invariant for case in cases if case.applicable),
    }
