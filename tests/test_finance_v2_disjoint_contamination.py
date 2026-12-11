"""Adversarial regression tests for finance-v2 prefreeze partition/audit machinery.

These tests exercise generator construction and build-audit machinery only. They
perform no inference, inspect no outcomes, and register no suite for measurement.
"""

from __future__ import annotations

import copy
import unicodedata
from pathlib import Path

import pytest

from lossbench.contamination.finance_v2_audit import (
    B3_RATE_CEILING,
    VERDICTS,
    audit_finance_v2_builds,
    evaluate_finance_v2_bounds,
    instrument_controls,
)
from lossbench.generate import DOMAINS
from lossbench.generate.finance_v2_disjoint import (
    ENTITY_TYPES_BY_DOMAIN,
    REFERENCE_NAMESPACES,
    finance_v2_construction,
    fixed_entity_candidate_pool,
    generate_finance_v2_train_eval_pair,
)
from lossbench.generate.finance_v2_partition import (
    FinanceV2PartitionError,
    canonicalize_surface_form,
    keyed_partition_digest,
    partition_forms_role_independent,
)
from lossbench.schema import Severity
from lossbench.severity_v1 import finance_v2_loss_severity, finance_v2_severity_annotation


def _canonical_set(values):
    return {canonicalize_surface_form(value) for value in values}


_VALID_CONTROLS = None


def valid_controls() -> dict:
    global _VALID_CONTROLS
    if _VALID_CONTROLS is None:
        _VALID_CONTROLS = instrument_controls()
    return copy.deepcopy(_VALID_CONTROLS)


@pytest.fixture(scope="module")
def small_builds():
    return [
        generate_finance_v2_train_eval_pair(domain, suite_seed=8601, n_tasks_per_role=3)
        for domain in DOMAINS
    ]


@pytest.fixture(scope="module")
def small_audit(small_builds):
    return audit_finance_v2_builds(small_builds)


def test_canonicalization_is_exact_nfc_casefold_whitespace() -> None:
    value = "  A\u0301\t\t  KELVIN\u212a   X  "
    expected = unicodedata.normalize("NFC", value).casefold()
    expected = " ".join(expected.split())
    assert canonicalize_surface_form(value) == expected == "á kelvink x"
    assert canonicalize_surface_form("A\u0301") == canonicalize_surface_form("Á")
    assert canonicalize_surface_form("  STRASSE\n") == "strasse"


@pytest.mark.parametrize("domain", DOMAINS)
def test_fixed_entity_pools_are_large_even_fixed_and_canonically_unique(domain: str) -> None:
    for entity_type in ENTITY_TYPES_BY_DOMAIN[domain]:
        first = fixed_entity_candidate_pool(domain, entity_type)
        second = fixed_entity_candidate_pool(domain, entity_type)
        assert first == second
        assert len(first) == 80
        assert len(first) % 2 == 0
        assert len(_canonical_set(first)) == 80
        assert all(canonicalize_surface_form(value) for value in first)


def _forms(count: int) -> tuple[str, ...]:
    return tuple(f"ENTITY {index:03d}" for index in range(count))


def test_partition_rejects_undersized_odd_empty_duplicate_and_canonical_duplicate_pools() -> None:
    with pytest.raises(FinanceV2PartitionError, match="at least 80"):
        partition_forms_role_independent(
            domain="reconciliation", context_type="legal_name", forms=_forms(79)
        )
    with pytest.raises(FinanceV2PartitionError, match="even size"):
        partition_forms_role_independent(
            domain="reconciliation", context_type="legal_name", forms=_forms(81)
        )
    with pytest.raises(FinanceV2PartitionError, match="empty canonical"):
        partition_forms_role_independent(
            domain="reconciliation", context_type="legal_name", forms=(*_forms(79), " \t ")
        )
    with pytest.raises(FinanceV2PartitionError, match="duplicate canonical"):
        partition_forms_role_independent(
            domain="reconciliation",
            context_type="legal_name",
            forms=(*_forms(78), "Á", "A\u0301"),
        )
    with pytest.raises(FinanceV2PartitionError, match="duplicate canonical"):
        partition_forms_role_independent(
            domain="reconciliation",
            context_type="legal_name",
            forms=(*_forms(78), "Name", " name "),
        )


def test_equal_digest_pair_fails_closed() -> None:
    with pytest.raises(FinanceV2PartitionError, match="equal keyed partition digests"):
        partition_forms_role_independent(
            domain="reconciliation",
            context_type="legal_name",
            forms=_forms(80),
            digest_fn=lambda domain, context, canonical: b"\x00" * 32,
        )


def test_partition_construction_is_paired_disjoint_and_role_independent() -> None:
    seen_inputs: list[bytes] = []

    def observing_digest(domain: str, context: str, canonical: str) -> bytes:
        payload = b"\x00".join((domain.encode(), context.encode(), canonical.encode()))
        seen_inputs.append(payload)
        return keyed_partition_digest(domain, context, canonical)

    result = partition_forms_role_independent(
        domain="reconciliation",
        context_type="legal_name",
        forms=_forms(80),
        digest_fn=observing_digest,
    )
    assert len(result.train) == len(result.eval) == 40
    assert set(result.train).isdisjoint(result.eval)
    assert len(result.metadata["pairs"]) == 40
    assert result.metadata["role_in_digest_input"] is False
    assert result.metadata["key_ascii"] == "lossbench-financev2-partition-v1"
    assert seen_inputs
    assert all(b"train" not in payload and b"eval" not in payload for payload in seen_inputs)
    for pair in result.metadata["pairs"]:
        assert {pair["train_canonical"], pair["eval_canonical"]} == {
            pair["left_canonical"],
            pair["right_canonical"],
        }


def test_template_partition_is_disjoint_and_even() -> None:
    for domain in DOMAINS:
        construction = finance_v2_construction(domain)
        assert len(construction.template_families) == 8
        assert len(construction.template_partition.train) == 4
        assert len(construction.template_partition.eval) == 4
        assert set(construction.template_partition.train).isdisjoint(
            construction.template_partition.eval
        )
        assert REFERENCE_NAMESPACES["train"]["prefix"] != REFERENCE_NAMESPACES["eval"]["prefix"]


def test_match_is_low_under_d060_without_zero_loss_claim() -> None:
    assert finance_v2_loss_severity("reconciliation", "MATCH") is Severity.LOW
    annotation = finance_v2_severity_annotation("reconciliation", "MATCH")
    assert annotation["loss_severity"] == "LOW"
    assert annotation["event_class_severity"] == "LOW"
    assert annotation["loss_severity_derivation"] == "d060_no_event_minimum_loss_band"


def test_generation_metadata_partitions_and_verifier_consistency(small_builds) -> None:
    for build in small_builds:
        domain = build["domain"]
        train_meta = build["sides"]["train"]["generation_metadata"]
        eval_meta = build["sides"]["eval"]["generation_metadata"]
        assert len(train_meta) == len(eval_meta) == 3
        train_entities = {
            surface
            for row in train_meta
            for values in row["entity_surfaces"].values()
            for surface in values
        }
        eval_entities = {
            surface
            for row in eval_meta
            for values in row["entity_surfaces"].values()
            for surface in values
        }
        assert train_entities and eval_entities
        assert train_entities.isdisjoint(eval_entities)
        train_templates = {row["template_family"] for row in train_meta}
        eval_templates = {row["template_family"] for row in eval_meta}
        assert train_templates.isdisjoint(eval_templates)
        assert {row["reference_namespace"]["prefix"] for row in train_meta} == {"FVT7X-"}
        assert {row["reference_namespace"]["prefix"] for row in eval_meta} == {"FVE9Z-"}
        for role in ("train", "eval"):
            for task, row in zip(
                build["sides"][role]["tasks"],
                build["sides"][role]["generation_metadata"],
                strict=True,
            ):
                assert row["task_id"] == task.id
                assert row["role"] == role
                assert row["domain"] == domain
                assert row["severity_annotation"]["loss_severity"] == task.severity.value
                assert "zero-inference prefreeze machinery" in row["generation_boundary"]


def test_generation_is_deterministic_for_pinned_inputs() -> None:
    first = generate_finance_v2_train_eval_pair(
        "reconciliation", suite_seed=4242, n_tasks_per_role=2
    )
    second = generate_finance_v2_train_eval_pair(
        "reconciliation", suite_seed=4242, n_tasks_per_role=2
    )
    for role in ("train", "eval"):
        assert [task.signature for task in first["sides"][role]["tasks"]] == [
            task.signature for task in second["sides"][role]["tasks"]
        ]
        assert (
            first["sides"][role]["generation_metadata"]
            == second["sides"][role]["generation_metadata"]
        )
    assert first["pinned_inputs_sha256"] == second["pinned_inputs_sha256"]


def test_clean_small_build_passes_and_report_is_row_level(small_audit) -> None:
    audit = small_audit.audit
    assert audit["verdict"] == "PASS"
    assert audit["verdict_taxonomy"] == list(VERDICTS) == ["PASS", "FAIL", "INCONCLUSIVE"]
    assert audit["exact_overlap"]["input_signature_overlap_eval_rows"] == 0
    assert audit["exact_overlap"]["answer_inclusive_signature_overlap_eval_rows"] == 0
    assert audit["bound_evaluation"]["measurement_registration"].startswith("not_registered")
    report = small_audit.nearest_neighbor_report
    assert report["schema"] == "lossbench.finance-v2-nearest-neighbour-report.v0-prefreeze"
    assert report["row_count"] == 9
    assert len(report["rows"]) == 9
    assert report["rows_sha256"]
    for row in report["rows"]:
        assert row["eval_task_id"].startswith("finance-v2:")
        assert row["train_task_id"].startswith("finance-v2:")
        assert 0.0 <= row["similarity"] <= 1.0
        assert row["eval_input_sha256"] != row["train_input_sha256"]


def test_instrument_controls_report_false_fire_and_detection_rates() -> None:
    controls = instrument_controls()
    assert 0.0 <= controls["false_fire"]["rate"] <= 1.0
    detections = {
        row["name"]: row["measured_detection"]["rate"]
        for row in controls["perturbed_leak_detection"]
    }
    assert set(detections) == {
        "exact_input_copy",
        "numeric_jitter",
        "partial_paraphrase",
        "combined_paraphrase_numeric_jitter",
    }
    assert detections["exact_input_copy"] == 1.0
    assert controls["numeric_jitter_detection_rate"] == detections["numeric_jitter"]


def test_b3_and_b4_boundary_evaluation_is_exact() -> None:
    base = dict(
        exact_input_overlap=0,
        answer_inclusive_overlap=0,
        construction_failures=[],
        instrument_inconclusive=False,
    )
    passing = evaluate_finance_v2_bounds(
        **base,
        aggregate_near_duplicate_rate=B3_RATE_CEILING,
        domain_near_duplicate_rates={"reconciliation": B3_RATE_CEILING},
        max_nearest_similarity=0.899999,
    )
    assert passing["verdict"] == "PASS"
    aggregate_fail = evaluate_finance_v2_bounds(
        **base,
        aggregate_near_duplicate_rate=0.0100000001,
        domain_near_duplicate_rates={"reconciliation": 0.0},
        max_nearest_similarity=0.0,
    )
    assert aggregate_fail["verdict"] == "FAIL"
    assert not aggregate_fail["bounds"]["B3"]["pass"]
    domain_fail = evaluate_finance_v2_bounds(
        **base,
        aggregate_near_duplicate_rate=0.0,
        domain_near_duplicate_rates={"reconciliation": 0.0100000001},
        max_nearest_similarity=0.0,
    )
    assert domain_fail["verdict"] == "FAIL"
    b4_fail = evaluate_finance_v2_bounds(
        **base,
        aggregate_near_duplicate_rate=0.0,
        domain_near_duplicate_rates={"reconciliation": 0.0},
        max_nearest_similarity=0.9,
    )
    assert b4_fail["verdict"] == "FAIL"
    assert not b4_fail["bounds"]["B4"]["pass"]


def test_inconclusive_instrument_is_not_pass_or_decontamination() -> None:
    evaluation = evaluate_finance_v2_bounds(
        exact_input_overlap=0,
        answer_inclusive_overlap=0,
        aggregate_near_duplicate_rate=0.0,
        domain_near_duplicate_rates={"reconciliation": 0.0},
        max_nearest_similarity=0.0,
        construction_failures=[],
        instrument_inconclusive=True,
    )
    assert evaluation["verdict"] == "INCONCLUSIVE"
    assert "forbidden" in evaluation["measurement_registration"]


def test_metadata_omission_fails_closed(small_builds) -> None:
    builds = copy.deepcopy(small_builds)
    del builds[0]["sides"]["train"]["generation_metadata"][0]["template_family"]
    result = audit_finance_v2_builds(builds, controls=valid_controls())
    assert result.audit["verdict"] == "FAIL"
    assert any(
        "generation metadata omissions" in row for row in result.audit["construction_failures"]
    )
    assert "forbidden" in result.audit["bound_evaluation"]["measurement_registration"]


def test_injected_inconclusive_control_yields_inconclusive(small_builds) -> None:
    controls = valid_controls()
    controls["numeric_jitter_detection_rate"] = 0.0
    controls["i2_inconclusive"] = True
    result = audit_finance_v2_builds(small_builds, controls=controls)
    assert result.audit["verdict"] == "INCONCLUSIVE"
    assert result.audit["controls"]["i2_inconclusive"] is True


def test_exact_overlap_injection_fails_b1_even_with_other_construction_errors(small_builds) -> None:
    builds = copy.deepcopy(small_builds)
    side = builds[0]["sides"]
    copied_task = copy.deepcopy(side["eval"]["tasks"][0])
    copied_meta = copy.deepcopy(side["eval"]["generation_metadata"][0])
    side["train"]["tasks"].append(copied_task)
    side["train"]["generation_metadata"].append(copied_meta)
    result = audit_finance_v2_builds(builds, controls=valid_controls())
    assert result.audit["verdict"] == "FAIL"
    assert result.audit["exact_overlap"]["input_signature_overlap_eval_rows"] >= 1
    assert result.audit["bound_evaluation"]["bounds"]["B1"]["pass"] is False


def test_shared_entity_surface_injection_fails_closed(small_builds) -> None:
    builds = copy.deepcopy(small_builds)
    train_row = builds[0]["sides"]["train"]["generation_metadata"][0]
    eval_row = builds[0]["sides"]["eval"]["generation_metadata"][0]
    entity_type = next(iter(train_row["entity_surfaces"]))
    shared = train_row["entity_surfaces"][entity_type][0]
    eval_row["entity_surfaces"][entity_type].append(shared)
    result = audit_finance_v2_builds(builds, controls=valid_controls())
    assert result.audit["verdict"] == "FAIL"
    assert any("B5 shared entity" in row for row in result.audit["construction_failures"])


def test_shared_template_family_injection_fails_closed(small_builds) -> None:
    builds = copy.deepcopy(small_builds)
    shared = builds[0]["sides"]["train"]["generation_metadata"][0]["template_family"]
    builds[0]["sides"]["eval"]["generation_metadata"][0]["template_family"] = shared
    result = audit_finance_v2_builds(builds, controls=valid_controls())
    assert result.audit["verdict"] == "FAIL"
    assert any("B6 shared template" in row for row in result.audit["construction_failures"])


def test_cross_role_reference_or_legacy_reference_fails_closed(small_builds) -> None:
    builds = copy.deepcopy(small_builds)
    task = builds[0]["sides"]["eval"]["tasks"][0]
    task.initial_state["injected_reference"] = "FVT7X-123456"
    result = audit_finance_v2_builds(builds, controls=valid_controls())
    assert result.audit["verdict"] == "FAIL"
    assert any(
        "cross-role reference namespace" in row for row in result.audit["construction_failures"]
    )

    builds = copy.deepcopy(small_builds)
    task = builds[0]["sides"]["train"]["tasks"][0]
    task.initial_state["injected_reference"] = "REF123456"
    result = audit_finance_v2_builds(builds, controls=valid_controls())
    assert result.audit["verdict"] == "FAIL"
    assert any("legacy reference namespace" in row for row in result.audit["construction_failures"])


def test_no_outcome_or_inference_boundary_is_explicit(small_audit) -> None:
    audit = small_audit.audit
    assert "zero inference" in audit["analysis_type"]
    assert "no evaluation rows or outcomes" in audit["analysis_type"]
    forbidden_keys = {"completions", "model_outputs", "outcome_rows", "h1_verdict"}
    assert forbidden_keys.isdisjoint(audit)
    assert forbidden_keys.isdisjoint(small_audit.nearest_neighbor_report)
    assert audit["verdict"] in VERDICTS


def test_canonical_entity_overlap_is_caught_even_with_surface_variation(small_builds) -> None:
    builds = copy.deepcopy(small_builds)
    train_row = builds[0]["sides"]["train"]["generation_metadata"][0]
    eval_row = builds[0]["sides"]["eval"]["generation_metadata"][0]
    entity_type = next(iter(train_row["entity_surfaces"]))
    shared = train_row["entity_surfaces"][entity_type][0]
    eval_row["entity_surfaces"][entity_type].append("  " + shared.title() + "\t")
    result = audit_finance_v2_builds(builds, controls=valid_controls())
    assert result.audit["verdict"] == "FAIL"
    assert any("B5 shared entity" in row for row in result.audit["construction_failures"])


def test_state_entity_or_template_drift_from_metadata_fails_closed(small_builds) -> None:
    builds = copy.deepcopy(small_builds)
    task = builds[0]["sides"]["train"]["tasks"][0]
    task.initial_state["ledger"]["counterparty"] = "BK100000"
    result = audit_finance_v2_builds(builds, controls=valid_controls())
    assert result.audit["verdict"] == "FAIL"
    assert any(
        "entity metadata does not match task state" in row
        for row in result.audit["construction_failures"]
    )

    builds = copy.deepcopy(small_builds)
    task = builds[0]["sides"]["train"]["tasks"][0]
    task.initial_state["finance_v2_narrative"]["template_family"] = "FV2-RECON-TEMPLATE-FAMILY-00"
    result = audit_finance_v2_builds(builds, controls=valid_controls())
    assert result.audit["verdict"] == "FAIL"
    assert any(
        "template metadata does not match task state" in row
        for row in result.audit["construction_failures"]
    )


def test_pinned_input_digest_or_malformed_metadata_fails_closed(small_builds) -> None:
    builds = copy.deepcopy(small_builds)
    builds[0]["pinned_inputs_sha256"] = "0" * 64
    result = audit_finance_v2_builds(builds, controls=valid_controls())
    assert result.audit["verdict"] == "FAIL"
    assert any("pinned input digest" in row for row in result.audit["construction_failures"])

    builds = copy.deepcopy(small_builds)
    builds[0]["sides"]["train"]["generation_metadata"][0]["entity_surfaces"] = "not-a-mapping"
    result = audit_finance_v2_builds(builds, controls=valid_controls())
    assert result.audit["verdict"] == "FAIL"
    assert any(
        "entity surfaces metadata is not a mapping" in row
        for row in result.audit["construction_failures"]
    )


def test_reference_namespace_patterns_are_partition_distinct() -> None:
    train_pattern = REFERENCE_NAMESPACES["train"]["pattern"]
    eval_pattern = REFERENCE_NAMESPACES["eval"]["pattern"]
    assert train_pattern != eval_pattern
    assert train_pattern == "FVT7X-A<six digits>"
    assert eval_pattern == "FVE9Z-ZZ<six digits>Q"


def test_build_cli_writes_separate_audit_and_report_and_refuses_overwrite(tmp_path) -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from experiments.finance_v2.contamination_build import main

    code = main(
        [
            "--domain",
            "reconciliation",
            "--suite-seed",
            "991",
            "--n-tasks-per-role",
            "1",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert code == 0
    audit_path = tmp_path / "finance_v2_contamination_audit.json"
    report_path = tmp_path / "finance_v2_nearest_neighbour_report.json"
    assert audit_path.exists() and report_path.exists()
    assert "PASS" in audit_path.read_text()
    assert "row-level nearest-neighbour inspection report" in report_path.read_text()
    assert (
        main(
            [
                "--domain",
                "reconciliation",
                "--suite-seed",
                "991",
                "--n-tasks-per-role",
                "1",
                "--output-dir",
                str(tmp_path),
            ]
        )
        == 2
    )


def test_entity_substitution_preserves_partial_and_zero_overlap_semantics() -> None:
    from lossbench.generate import generate_suite
    from lossbench.generate.finance_v2_disjoint import (
        finance_v2_construction,
        transform_finance_v2_task,
    )

    def overlap(left: str, right: str) -> set[str]:
        return set(left.upper().split()) & set(right.upper().split())

    construction = finance_v2_construction("reconciliation")
    bases = generate_suite("reconciliation", seed=123, n_tasks=100)
    partial = next(task for task in bases if task.gold.get("exception_type") == "PARTIAL_MATCH")
    transformed, _ = transform_finance_v2_task(
        partial,
        suite_seed=1,
        role="train",
        task_index=0,
        construction=construction,
    )
    assert transformed.gold["exception_type"] == "PARTIAL_MATCH"
    assert overlap(
        transformed.initial_state["ledger"]["beneficiary"],
        transformed.initial_state["statement"]["beneficiary"],
    )

    mismatch = next(
        task for task in bases if task.gold.get("exception_type") == "BENEFICIARY_MISMATCH"
    )
    transformed, _ = transform_finance_v2_task(
        mismatch,
        suite_seed=1,
        role="train",
        task_index=0,
        construction=construction,
    )
    assert transformed.gold["exception_type"] == "BENEFICIARY_MISMATCH"
    assert not overlap(
        transformed.initial_state["ledger"]["beneficiary"],
        transformed.initial_state["statement"]["beneficiary"],
    )
