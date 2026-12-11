"""Prefreeze scaffold tests for issue #23.

These tests pin zero-inference machinery only. They do not smoke registered
seeds, call a model, inspect finance-v2 outcomes, or claim measurement
readiness.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.finance_v2.build_manifest import (
    H1_ALPHA,
    H1_MIN_ERRING_TASKS_PER_ARM,
    H1_PROFILES,
    SUITE_MANIFEST_SCHEMA_ID,
    build_suite_manifest,
    canonical_task_sha256,
    power_arithmetic,
    prefreeze_registration_skeleton,
)
from lossbench.generate import generate_suite
from lossbench.generate.finance_v2 import (
    EXCLUDED_SEEDS,
    NO_EVENT_RECONCILIATION_CLASS,
    FinanceV2PrefreezeError,
    event_class_of,
    generate_suite_v2,
    registered_seed_plan,
    registered_seeds,
    seed_rule_value,
)
from lossbench.generate.taxonomy import task_signature
from lossbench.schema import Severity
from lossbench.severity_v1 import (
    FUTURE_FINANCE_SUITE_SCHEMA_ID,
    finance_v2_loss_severity,
)


def test_registered_seeds_are_fresh_and_rule_deterministic() -> None:
    assert seed_rule_value(1) == 3959706994
    assert seed_rule_value(2) == 871680463
    assert seed_rule_value(3) == 1454494251
    assert seed_rule_value(4) == 1628375728
    seeds = registered_seeds()
    assert seeds == (3959706994, 871680463, 1454494251, 1628375728)
    assert len(set(seeds)) == 4
    assert set(seeds).isdisjoint(EXCLUDED_SEEDS)
    plan = registered_seed_plan()
    assert [row["index"] for row in plan] == [1, 2, 3, 4]
    assert all(row["accepted"] for row in plan)
    assert all(row["status"] == "accepted" for row in plan)


def test_event_class_extraction_uses_domain_gold_or_state() -> None:
    payment = generate_suite("payment_repair", seed=123, n_tasks=3)
    settlement = generate_suite("settlement", seed=123, n_tasks=3)
    for task in payment:
        assert event_class_of(task) == task.gold["exception_type"]
        assert event_class_of(task) == task.initial_state["exception_signal"]["signal"]
    for task in settlement:
        assert event_class_of(task) == task.initial_state["settlement_signal"]["signal"]


@pytest.mark.parametrize("domain", ("payment_repair", "settlement"))
def test_loss_severity_is_v1_for_mapped_payment_and_settlement(domain: str) -> None:
    tasks, annotations = generate_suite_v2(domain, seed=123456, n_tasks=12)
    assert len(tasks) == len(annotations) == 12
    for index, (task, annotation) in enumerate(zip(tasks, annotations, strict=True)):
        event_class = event_class_of(task)
        assert task.id == f"finance-v2:{domain}:123456:eval:{index}"
        assert task.severity is finance_v2_loss_severity(domain, event_class, task.initial_state)
        assert annotation["schema"] == FUTURE_FINANCE_SUITE_SCHEMA_ID
        assert annotation["loss_severity_schema_id"] == FUTURE_FINANCE_SUITE_SCHEMA_ID
        assert annotation["event_class"] == event_class
        assert annotation["loss_severity"] == task.severity.value
        assert annotation["loss_severity_provenance"] == (
            "computed before outcome inspection by lossbench.loss-severity.v1"
        )
        assert task.signature == task_signature(task)


def test_reconciliation_clean_match_uses_d060_minimum_low_band() -> None:
    tasks, annotations = generate_suite_v2("reconciliation", seed=7, n_tasks=1)
    assert tasks[0].gold == {"verdict": "MATCH", "exception_type": None}
    assert event_class_of(tasks[0]) == NO_EVENT_RECONCILIATION_CLASS
    assert tasks[0].severity is Severity.LOW
    assert annotations[0]["event_class"] == NO_EVENT_RECONCILIATION_CLASS
    assert annotations[0]["loss_severity"] == "LOW"
    assert annotations[0]["loss_severity_derivation"] == "d060_no_event_minimum_loss_band"
    assert finance_v2_loss_severity(
        "reconciliation", NO_EVENT_RECONCILIATION_CLASS, {}
    ) is Severity.LOW


def test_manifest_builder_binds_ordered_ids_hashes_and_critical_counts() -> None:
    payment = generate_suite_v2("payment_repair", seed=223344, n_tasks=40)
    settlement = generate_suite_v2("settlement", seed=223344, n_tasks=40)
    manifest = build_suite_manifest(
        {223344: {"payment_repair": payment, "settlement": settlement}},
        allow_incomplete_domains=True,
    )
    assert manifest["schema"] == SUITE_MANIFEST_SCHEMA_ID
    assert manifest["status"] == "prefreeze_scaffold_not_registered"
    assert manifest["suite_severity_schema"] == FUTURE_FINANCE_SUITE_SCHEMA_ID
    assert manifest["material_completeness"] == "incomplete_domains_for_prefreeze_testing"
    assert manifest["missing_domains"] == {223344: ["reconciliation"]}
    assert manifest["suite_count"] == 1
    suite = manifest["suites"][0]
    assert suite["seed"] == 223344
    assert suite["task_count"] == 80
    expected_critical = sum(
        task.severity is Severity.CRITICAL for task in payment[0] + settlement[0]
    )
    assert expected_critical > 0
    assert suite["critical_count"] == expected_critical
    for domain, generated in (("payment_repair", payment), ("settlement", settlement)):
        rows = suite["domains"][domain]["tasks"]
        assert [row["task_id"] for row in rows] == [task.id for task in generated[0]]
        assert [row["sha256"] for row in rows] == [
            canonical_task_sha256(task) for task in generated[0]
        ]
        assert [row["index"] for row in rows] == list(range(40))
        assert suite["domains"][domain]["critical_count"] == sum(
            task.severity is Severity.CRITICAL for task in generated[0]
        )


def test_h1_rule_is_d002_and_owner_unknowns_are_blank() -> None:
    skeleton = prefreeze_registration_skeleton()
    assert skeleton["measurement_readiness"] == "not_ready"
    assert skeleton["h1"]["profiles"] == list(H1_PROFILES) == ["reconciliation", "principal_risk"]
    assert skeleton["h1"]["alpha"] == H1_ALPHA == 0.05
    assert skeleton["h1"]["gates"] == {
        "both_arms_above_modal_floor": True,
        "min_erring_tasks_per_arm": H1_MIN_ERRING_TASKS_PER_ARM,
    }
    assert skeleton["h1"]["rule_source"] == "D002"
    assert skeleton["stakes"] == {
        "user_statement": (
            "A payments-operations or reconciliation team deciding whether a model or "
            "rule should enter the exception queue"
        ),
        "usd_profile": "usd_back_office_v1",
        "status": "intended_prefreeze_input_not_registered",
    }
    assert skeleton["h2"]["reference_arm"] == "cheap_lookup"
    assert len(skeleton["h2"]["beats_requires_all_three"]) == 3
    for field in (
        "model_roster",
        "model_revisions",
        "endpoint",
        "provider_prices",
        "budget_cap",
        "smoke_sigma",
    ):
        assert skeleton[field] is None
    assert all(
        "MATCH/no-exception mapping" not in item for item in skeleton["blocking_open_items"]
    )


def test_power_arithmetic_is_generic_formula_not_transcribed_result() -> None:
    result = power_arithmetic(
        sigma_loss=2.0,
        sigma_error=0.5,
        planning_delta_loss=1.0,
        tasks_per_arm=10_000,
        family_size=10,
    )
    assert result["required_tasks_for_planning_delta"] == math.ceil(
        (result["z_sum"] * 2.0) ** 2
    )
    assert result["minimum_detectable_loss_per_task"] == pytest.approx(
        result["z_sum"] * 2.0 / 100.0
    )
    assert result["minimum_detectable_error_rate"] == pytest.approx(
        result["z_sum"] * 0.5 / 100.0
    )
    assert result["adjusted_alpha_two_sided"] == pytest.approx(0.005)
    with pytest.raises(ValueError, match="positive"):
        power_arithmetic(
            sigma_loss=0.0,
            sigma_error=0.5,
            planning_delta_loss=1.0,
            tasks_per_arm=10_000,
            family_size=10,
        )


def test_manifest_builder_refuses_incomplete_domains_by_default() -> None:
    payment = generate_suite_v2("payment_repair", seed=445566, n_tasks=2)
    with pytest.raises(FinanceV2PrefreezeError, match="incomplete finance-v2 domain material"):
        build_suite_manifest({445566: {"payment_repair": payment}})


def test_manifest_builder_rejects_identity_mismatch() -> None:
    tasks, annotations = generate_suite_v2("payment_repair", seed=998877, n_tasks=2)
    bad = tasks[0].model_copy(update={"id": "finance-v2:payment_repair:998877:eval:wrong"})
    with pytest.raises(FinanceV2PrefreezeError, match="task identity mismatch"):
        build_suite_manifest(
            {998877: {"payment_repair": ([bad, tasks[1]], annotations)}},
            allow_incomplete_domains=True,
        )
