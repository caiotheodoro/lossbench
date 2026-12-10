"""Frozen loss-severity schema v1 for post-finance-v1 suites.

This module is a semantic contract only. It performs no generation, inference,
or measurement, and it never rewrites the bytes or labels of frozen evidence.
The binding human-readable amendment surface is ``docs/LOSS-SEVERITY-V1.md``.
"""

from __future__ import annotations

from typing import Any

from lossbench.generate.settlement import compute_verdict_from_state
from lossbench.schema import Severity

SCHEMA_ID = "lossbench.loss-severity.v1"
FUTURE_FINANCE_SUITE_SCHEMA_ID = "finance-v2.loss-severity.v1"
DECISION_REF = "D042"
FROZEN_BEFORE_OUTCOME_INSPECTION = True

SEVERITY_BANDS = ("LOW", "MEDIUM", "HIGH", "CRITICAL")
RECONCILIATION_NO_EVENT_CLASS = "MATCH"

# Legacy finance-v1 event-class labels, copied as constants so this contract is
# not silently changed by a later generator edit. Regression tests compare them
# with the generator mappings to make the migration boundary explicit.
RECONCILIATION_EVENT_CLASS_SEVERITY = {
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

PAYMENT_REPAIR_EVENT_CLASS_SEVERITY = {
    "FRAUD_HOLD": Severity.CRITICAL,
    "AMOUNT_MISMATCH": Severity.HIGH,
    "BENEFICIARY_MISMATCH": Severity.HIGH,
    "RETURNED": Severity.MEDIUM,
    "REJECTED": Severity.MEDIUM,
    "VALUE_DATE": Severity.MEDIUM,
    "DUPLICATE_ALERT": Severity.LOW,
    "MISSING_FIELD": Severity.LOW,
}

SETTLEMENT_EVENT_CLASS_SEVERITY = {
    "ON_TIME": Severity.LOW,
    "DELAYED": Severity.MEDIUM,
    "MISSING_CONFIRMATION": Severity.MEDIUM,
    "LIMIT_BREACH": Severity.HIGH,
    "COUNTERPARTY_MISMATCH": Severity.HIGH,
    "HERSTATT_EXPOSURE": Severity.CRITICAL,
}

EVENT_CLASS_SEVERITY = {
    "reconciliation": RECONCILIATION_EVENT_CLASS_SEVERITY,
    "payment_repair": PAYMENT_REPAIR_EVENT_CLASS_SEVERITY,
    "settlement": SETTLEMENT_EVENT_CLASS_SEVERITY,
}

# Hidden-reconciliation severity is preserved here only as provenance for the
# existing v0 evidence family. It is deliberately absent from the forward loss
# mapping: those labels are descriptive incorrect-mass weights, not a frozen
# financial loss severity construct.
HIDDEN_RECONCILIATION_V0_DESCRIPTIVE_SEVERITY_BY_VERDICT = {
    "BOOK_AS_IS": Severity.LOW,
    "REPAIR_AMOUNT": Severity.HIGH,
    "REPAIR_BENEFICIARY": Severity.HIGH,
    "REPAIR_DATE": Severity.MEDIUM,
    "HOLD_REVIEW": Severity.MEDIUM,
    "REJECT_DUPLICATE": Severity.CRITICAL,
}

SETTLEMENT_LOSS_RULE = {
    "kind": "state_derived_exposure_class",
    "grace_days": 2,
    "rules": (
        "HERSTATT_EXPOSURE -> CRITICAL",
        "LIMIT_BREACH -> HIGH iff counterparty_exposure > counterparty_limit else LOW",
        "DELAYED -> HIGH iff delay_days > 2 else LOW",
        "MISSING_CONFIRMATION -> HIGH iff days_missing > 2 else LOW",
        "COUNTERPARTY_MISMATCH -> LOW",
        "ON_TIME -> LOW",
    ),
}

LEGACY_EVIDENCE_PROVENANCE = {
    "finance_v1_h1": {
        "suite": "finance-v1",
        "evidence": "D016/H1",
        "artifact": "artifacts/2026-12-05T003713-openai_compat-seed7-steps1",
        "legacy_loss_input": "stored task.severity",
        "semantic_status": "legacy under-specified; preserved exactly and never migrated in place",
        "migration": "none; any use of this v1 contract requires new versioned task identities",
        "sensitivity_artifact": (
            "derived-artifacts/severity-construct-seed7/severity_construct.json"
        ),
        "sensitivity_status": (
            "post hoc construct-fragility evidence; the exposure-aligned reversal is preserved "
            "and is not confirmatory H1 evidence"
        ),
    },
    "d030_hidden_pilot": {
        "suite": "hidden_reconciliation_v0",
        "evidence": "D030",
        "artifact": "experiments/vnext_hidden/results/model_pilot_v0_phi4mini",
        "legacy_loss_input": "none; severity is descriptive incorrect-mass weighting only",
        "semantic_status": "frozen legacy descriptive severity; not financial loss_severity",
        "migration": "none",
    },
    "d034_hidden_successor": {
        "suite": "hidden_reconciliation_v0",
        "evidence": "D034/D035/D036",
        "artifact": "experiments/vnext_hidden_v1/results/model_pilot_v1_phi4mini",
        "legacy_loss_input": "none; severity is descriptive incorrect-mass weighting only",
        "semantic_status": "frozen legacy descriptive severity; not financial loss_severity",
        "migration": "none",
    },
    "hsr_hidden_family": {
        "suite": "hidden_reconciliation_v0/hsr-micro",
        "evidence": "D038/D039/D040/D041 and HSR-micro artifacts",
        "artifact": "experiments/hsr_micro_v1/results",
        "legacy_loss_input": "none; severity is descriptive incorrect-mass weighting only",
        "semantic_status": "frozen legacy descriptive severity; not financial loss_severity",
        "migration": "none",
    },
}


def event_class_severity(domain: str, event_class: str) -> Severity:
    """Return the frozen static event-class severity for a finance domain."""

    try:
        return EVENT_CLASS_SEVERITY[domain][event_class]
    except KeyError as exc:
        raise ValueError(
            f"unknown event-class severity mapping for {domain}:{event_class}"
        ) from exc


def settlement_loss_severity_from_state(initial_state: dict[str, Any]) -> Severity:
    """Return v1 settlement loss severity from state-derived exposure only."""

    return Severity(compute_verdict_from_state(initial_state)["exposure_class"])


def finance_v2_loss_severity(
    domain: str,
    event_class: str,
    initial_state: dict[str, Any] | None = None,
) -> Severity:
    """Resolve the only severity band future finance-v2 loss math may use.

    Reconciliation and payment-repair use the explicit event-class mapping.
    Settlement uses the state-derived exposure band. Hidden-reconciliation v0
    has no migration lane into this construct and is rejected rather than
    silently reinterpreted.
    """

    if domain == "reconciliation" and event_class == RECONCILIATION_NO_EVENT_CLASS:
        # D060 pre-outcome completion: a clean no-exception MATCH carries the
        # minimum existing loss band. LOW is not represented as calibrated zero
        # loss and no finance-v1 stored row is reinterpreted.
        return Severity.LOW
    if domain in ("reconciliation", "payment_repair"):
        return event_class_severity(domain, event_class)
    if domain == "settlement":
        event_class_severity(domain, event_class)
        if initial_state is None:
            raise ValueError("settlement loss_severity requires initial_state")
        state_signal = initial_state.get("settlement_signal", {}).get("signal")
        if state_signal != event_class:
            raise ValueError("settlement event_class does not match initial_state signal")
        return settlement_loss_severity_from_state(initial_state)
    raise ValueError(f"no loss-severity migration lane for domain {domain!r}")


def finance_v2_severity_annotation(
    domain: str,
    event_class: str,
    initial_state: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Return the explicit severity fields required on a future finance-v2 task."""

    loss = finance_v2_loss_severity(domain, event_class, initial_state)
    if domain == "settlement":
        derivation = "state_derived_exposure_class"
    elif domain == "reconciliation" and event_class == RECONCILIATION_NO_EVENT_CLASS:
        derivation = "d060_no_event_minimum_loss_band"
    else:
        derivation = "event_class_severity"
    event_band = (
        Severity.LOW
        if domain == "reconciliation" and event_class == RECONCILIATION_NO_EVENT_CLASS
        else event_class_severity(domain, event_class)
    )
    return {
        "loss_severity_schema_id": FUTURE_FINANCE_SUITE_SCHEMA_ID,
        "event_class": event_class,
        "event_class_severity": event_band.value,
        "loss_severity": loss.value,
        "loss_severity_derivation": derivation,
        "loss_severity_provenance": (
            "computed before outcome inspection by lossbench.loss-severity.v1"
        ),
    }


def finance_v1_migration_provenance(
    task_id: str, domain: str, stored_severity: Severity
) -> dict[str, str]:
    """Describe a legacy finance-v1 row without relabelling it."""

    return {
        "schema_id": SCHEMA_ID,
        "task_id": task_id,
        "domain": domain,
        "legacy_stored_task_severity": stored_severity.value,
        "legacy_loss_input": "stored task.severity",
        "migration": "none; frozen evidence is preserved and may not be overwritten",
        "forward_use": "create a new finance-v2 task identity before any outcome inspection",
    }
