"""Regression tests for frozen loss-severity schema v1."""

from __future__ import annotations

from pathlib import Path

import pytest

from lossbench.generate.payment_repair import SEVERITY_BY_SIGNAL as PAYMENT_LEGACY
from lossbench.generate.reconciliation import SEVERITY_BY_EXCEPTION as RECONCILIATION_LEGACY
from lossbench.generate.settlement import SEVERITY_BY_SIGNAL as SETTLEMENT_LEGACY
from lossbench.schema import Severity
from lossbench.severity_v1 import (
    DECISION_REF,
    EVENT_CLASS_SEVERITY,
    FUTURE_FINANCE_SUITE_SCHEMA_ID,
    HIDDEN_RECONCILIATION_V0_DESCRIPTIVE_SEVERITY_BY_VERDICT,
    LEGACY_EVIDENCE_PROVENANCE,
    SCHEMA_ID,
    SETTLEMENT_LOSS_RULE,
    event_class_severity,
    finance_v1_migration_provenance,
    finance_v2_loss_severity,
    finance_v2_severity_annotation,
    settlement_loss_severity_from_state,
)
from lossbench.vnext.hidden_state import SEVERITY_BY_VERDICT

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/LOSS-SEVERITY-V1.md"


def settlement_state(
    signal: str,
    *,
    detail: dict | None = None,
    exposure: str = "90.00",
    limit: str = "100.00",
) -> dict:
    return {
        "settlement_signal": {"signal": signal, "detail": detail or {}},
        "trade": {"counterparty_exposure": exposure, "counterparty_limit": limit},
    }


def test_versioned_schema_identity_is_explicit() -> None:
    assert SCHEMA_ID == "lossbench.loss-severity.v1"
    assert FUTURE_FINANCE_SUITE_SCHEMA_ID == "finance-v2.loss-severity.v1"
    assert DECISION_REF == "D042"
    text = DOC.read_text()
    assert "frozen before any outcome inspection" in text
    assert "does not mutate or re-read" in text
    assert "exposure-aligned relabelling reverses the frozen loss ordering" in text


def test_event_class_mappings_match_legacy_bytes_exactly_as_provenance() -> None:
    assert EVENT_CLASS_SEVERITY["reconciliation"] == RECONCILIATION_LEGACY
    assert EVENT_CLASS_SEVERITY["payment_repair"] == PAYMENT_LEGACY
    assert EVENT_CLASS_SEVERITY["settlement"] == SETTLEMENT_LEGACY
    assert EVENT_CLASS_SEVERITY["reconciliation"] == {
        "AMOUNT_MISMATCH": Severity.HIGH,
        "FX_CONVERSION_ERROR": Severity.HIGH,
        "BENEFICIARY_MISMATCH": Severity.HIGH,
        "COUNTERPARTY_MISMATCH": Severity.HIGH,
        "VALUE_DATE_MISMATCH": Severity.MEDIUM,
        "MISSING_MESSAGE": Severity.MEDIUM,
        "PARTIAL_MATCH": Severity.MEDIUM,
        "DUPLICATE": Severity.LOW,
        "FIELD_CORRUPTION": Severity.LOW,
    }
    assert EVENT_CLASS_SEVERITY["payment_repair"] == {
        "FRAUD_HOLD": Severity.CRITICAL,
        "AMOUNT_MISMATCH": Severity.HIGH,
        "BENEFICIARY_MISMATCH": Severity.HIGH,
        "RETURNED": Severity.MEDIUM,
        "REJECTED": Severity.MEDIUM,
        "VALUE_DATE": Severity.MEDIUM,
        "DUPLICATE_ALERT": Severity.LOW,
        "MISSING_FIELD": Severity.LOW,
    }
    assert EVENT_CLASS_SEVERITY["settlement"] == {
        "ON_TIME": Severity.LOW,
        "DELAYED": Severity.MEDIUM,
        "MISSING_CONFIRMATION": Severity.MEDIUM,
        "LIMIT_BREACH": Severity.HIGH,
        "COUNTERPARTY_MISMATCH": Severity.HIGH,
        "HERSTATT_EXPOSURE": Severity.CRITICAL,
    }


def test_reconciliation_and_payment_forward_loss_mapping_is_event_class() -> None:
    assert finance_v2_loss_severity("reconciliation", "AMOUNT_MISMATCH") is Severity.HIGH
    assert finance_v2_loss_severity("reconciliation", "FIELD_CORRUPTION") is Severity.LOW
    assert finance_v2_loss_severity("reconciliation", "MATCH") is Severity.LOW
    assert finance_v2_loss_severity("payment_repair", "FRAUD_HOLD") is Severity.CRITICAL
    assert finance_v2_loss_severity("payment_repair", "MISSING_FIELD") is Severity.LOW


def test_settlement_forward_loss_mapping_exact_state_rule() -> None:
    assert finance_v2_loss_severity(
        "settlement", "HERSTATT_EXPOSURE", settlement_state("HERSTATT_EXPOSURE")
    ) is Severity.CRITICAL
    assert finance_v2_loss_severity(
        "settlement",
        "LIMIT_BREACH",
        settlement_state("LIMIT_BREACH", exposure="100.01", limit="100.00"),
    ) is Severity.HIGH
    assert finance_v2_loss_severity(
        "settlement",
        "LIMIT_BREACH",
        settlement_state("LIMIT_BREACH", exposure="100.00", limit="100.00"),
    ) is Severity.LOW
    assert finance_v2_loss_severity(
        "settlement", "DELAYED", settlement_state("DELAYED", detail={"delay_days": 3})
    ) is Severity.HIGH
    assert finance_v2_loss_severity(
        "settlement", "DELAYED", settlement_state("DELAYED", detail={"delay_days": 2})
    ) is Severity.LOW
    assert finance_v2_loss_severity(
        "settlement",
        "MISSING_CONFIRMATION",
        settlement_state("MISSING_CONFIRMATION", detail={"days_missing": 3}),
    ) is Severity.HIGH
    assert finance_v2_loss_severity(
        "settlement",
        "MISSING_CONFIRMATION",
        settlement_state("MISSING_CONFIRMATION", detail={"days_missing": 2}),
    ) is Severity.LOW
    assert finance_v2_loss_severity(
        "settlement", "COUNTERPARTY_MISMATCH", settlement_state("COUNTERPARTY_MISMATCH")
    ) is Severity.LOW
    assert finance_v2_loss_severity(
        "settlement", "ON_TIME", settlement_state("ON_TIME")
    ) is Severity.LOW


def test_settlement_loss_severity_ignores_static_event_class_label() -> None:
    state = settlement_state("COUNTERPARTY_MISMATCH")
    assert event_class_severity("settlement", "COUNTERPARTY_MISMATCH") is Severity.HIGH
    assert settlement_loss_severity_from_state(state) is Severity.LOW


def test_finance_v2_annotation_is_explicit_and_schema_versioned() -> None:
    assert finance_v2_severity_annotation(
        "settlement", "COUNTERPARTY_MISMATCH", settlement_state("COUNTERPARTY_MISMATCH")
    ) == {
        "loss_severity_schema_id": "finance-v2.loss-severity.v1",
        "event_class": "COUNTERPARTY_MISMATCH",
        "event_class_severity": "HIGH",
        "loss_severity": "LOW",
        "loss_severity_derivation": "state_derived_exposure_class",
        "loss_severity_provenance": (
            "computed before outcome inspection by lossbench.loss-severity.v1"
        ),
    }
    assert finance_v2_severity_annotation("reconciliation", "MATCH") == {
        "loss_severity_schema_id": "finance-v2.loss-severity.v1",
        "event_class": "MATCH",
        "event_class_severity": "LOW",
        "loss_severity": "LOW",
        "loss_severity_derivation": "d060_no_event_minimum_loss_band",
        "loss_severity_provenance": (
            "computed before outcome inspection by lossbench.loss-severity.v1"
        ),
    }
    assert finance_v2_severity_annotation("reconciliation", "DUPLICATE") == {
        "loss_severity_schema_id": "finance-v2.loss-severity.v1",
        "event_class": "DUPLICATE",
        "event_class_severity": "LOW",
        "loss_severity": "LOW",
        "loss_severity_derivation": "event_class_severity",
        "loss_severity_provenance": (
            "computed before outcome inspection by lossbench.loss-severity.v1"
        ),
    }


def test_settlement_loss_rule_text_and_boundary_are_frozen() -> None:
    assert SETTLEMENT_LOSS_RULE["kind"] == "state_derived_exposure_class"
    assert SETTLEMENT_LOSS_RULE["grace_days"] == 2
    assert "DELAYED -> HIGH iff delay_days > 2 else LOW" in SETTLEMENT_LOSS_RULE["rules"]
    assert (
        "MISSING_CONFIRMATION -> HIGH iff days_missing > 2 else LOW"
        in SETTLEMENT_LOSS_RULE["rules"]
    )


def test_hidden_reconciliation_descriptive_severity_has_no_loss_migration_lane() -> None:
    assert HIDDEN_RECONCILIATION_V0_DESCRIPTIVE_SEVERITY_BY_VERDICT == SEVERITY_BY_VERDICT
    assert HIDDEN_RECONCILIATION_V0_DESCRIPTIVE_SEVERITY_BY_VERDICT == {
        "BOOK_AS_IS": Severity.LOW,
        "REPAIR_AMOUNT": Severity.HIGH,
        "REPAIR_BENEFICIARY": Severity.HIGH,
        "REPAIR_DATE": Severity.MEDIUM,
        "HOLD_REVIEW": Severity.MEDIUM,
        "REJECT_DUPLICATE": Severity.CRITICAL,
    }
    with pytest.raises(ValueError, match="no loss-severity migration lane"):
        finance_v2_loss_severity("hidden_reconciliation_v0", "HOLD_REVIEW", {})


def test_unknown_or_missing_loss_inputs_fail_closed() -> None:
    with pytest.raises(ValueError, match="requires initial_state"):
        finance_v2_loss_severity("settlement", "DELAYED")
    with pytest.raises(ValueError, match="does not match initial_state signal"):
        finance_v2_loss_severity(
            "settlement", "DELAYED", settlement_state("MISSING_CONFIRMATION")
        )
    with pytest.raises(ValueError, match="unknown event-class"):
        finance_v2_loss_severity("reconciliation", "INVENTED_EXCEPTION")
    with pytest.raises(ValueError, match="unknown event-class"):
        finance_v2_loss_severity(
            "settlement", "INVENTED_SIGNAL", settlement_state("INVENTED_SIGNAL")
        )
    with pytest.raises(ValueError, match="no loss-severity migration lane"):
        finance_v2_loss_severity("finance_v1", "AMOUNT_MISMATCH")


def test_migration_provenance_preserves_legacy_rows_without_relabelling() -> None:
    row = finance_v1_migration_provenance("settlement:7:0", "settlement", Severity.MEDIUM)
    assert row == {
        "schema_id": SCHEMA_ID,
        "task_id": "settlement:7:0",
        "domain": "settlement",
        "legacy_stored_task_severity": "MEDIUM",
        "legacy_loss_input": "stored task.severity",
        "migration": "none; frozen evidence is preserved and may not be overwritten",
        "forward_use": "create a new finance-v2 task identity before any outcome inspection",
    }


def test_existing_evidence_provenance_and_reversal_sensitivity_are_not_hidden() -> None:
    h1 = LEGACY_EVIDENCE_PROVENANCE["finance_v1_h1"]
    assert h1["artifact"] == "artifacts/2026-12-05T003713-openai_compat-seed7-steps1"
    assert h1["legacy_loss_input"] == "stored task.severity"
    assert h1["migration"].startswith("none")
    assert h1["sensitivity_artifact"] == (
        "derived-artifacts/severity-construct-seed7/severity_construct.json"
    )
    assert "exposure-aligned reversal is preserved" in h1["sensitivity_status"]
    assert "not confirmatory H1 evidence" in h1["sensitivity_status"]

    for key, artifact in (
        ("d030_hidden_pilot", "experiments/vnext_hidden/results/model_pilot_v0_phi4mini"),
        ("d034_hidden_successor", "experiments/vnext_hidden_v1/results/model_pilot_v1_phi4mini"),
        ("hsr_hidden_family", "experiments/hsr_micro_v1/results"),
    ):
        entry = LEGACY_EVIDENCE_PROVENANCE[key]
        assert entry["artifact"] == artifact
        assert entry["migration"] == "none"
        assert "not financial loss_severity" in entry["semantic_status"]
        assert "descriptive incorrect-mass weighting" in entry["legacy_loss_input"]
