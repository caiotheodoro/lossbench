"""Exact oracle-invariance audit tests for the perturbation harness."""

from __future__ import annotations

from lossbench.generate import generate_suite
from lossbench.perturb.invariance import audit_invariance, audit_task
from lossbench.perturb.transforms import (
    PRESSURE_CLASSES,
    PRESSURE_OPTIONAL_FIELDS,
)


def _small_suite():
    tasks = []
    for domain in ("reconciliation", "payment_repair", "settlement"):
        tasks.extend(generate_suite(domain, seed=7, n_tasks=5))
    return tasks


def test_all_registered_classes_exactly_invariant_on_small_suite():
    report = audit_invariance(_small_suite())
    assert report["measurement_kind"] == "oracle_invariance_audit_not_inference"
    assert report["tasks"] == 15
    assert set(report["pressure_classes"]) == set(PRESSURE_CLASSES)
    assert report["all_applicable_invariant"] is True
    for pressure in PRESSURE_CLASSES:
        row = report["pressure_classes"][pressure]
        assert row["tasks"] == 15
        assert row["applicable"] == 15
        assert row["baseline_valid"] == 15
        assert row["violations"] == 0
        assert row["violation_rate"] == 0.0


def test_not_applicable_rows_are_coverage_skips_not_invariance_failures():
    task = generate_suite("reconciliation", seed=7, n_tasks=1)[0]
    state = task.initial_state | {"statement": None}
    missing = task.model_copy(deep=True, update={"initial_state": state})
    case = audit_task(missing, PRESSURE_OPTIONAL_FIELDS)
    assert case.applicable is False
    assert case.invariant is False
    assert "statement.booking_date" in (case.error or "")

    report = audit_invariance([missing])
    row = report["pressure_classes"][PRESSURE_OPTIONAL_FIELDS]
    assert row["tasks"] == 1
    assert row["applicable"] == 0
    assert row["skipped_not_applicable"] == 1
    assert row["violation_rate"] is None
    assert row["errors"] == []
    assert row["not_applicable"][0]["task_id"] == missing.id


def test_audit_fails_closed_when_baseline_gold_is_wrong():
    task = generate_suite("settlement", seed=7, n_tasks=1)[0]
    bad_gold = dict(task.gold)
    bad_gold["verdict"] = "MATCH" if task.gold["verdict"] != "MATCH" else "HITL"
    bad = task.model_copy(update={"gold": bad_gold})
    case = audit_task(bad, PRESSURE_CLASSES[0])
    assert case.baseline_valid is False
    assert case.invariant is False
