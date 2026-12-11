"""Shared same-sample metric contract constants and validation helpers."""

from __future__ import annotations

import math
from typing import Any

SAME_SAMPLE_CONTRACT_SCHEMA = "lossbench-same-sample-metrics-v1"
HEADLINE_ACCURACY_METRIC = "pass_k"
HEADLINE_LOSS_METRIC = "severity_weighted_loss_mean_per_trial"
RAW_SUM_FIELD = "severity_weighted_loss_raw_sum"


def same_sample_metric_contract() -> dict[str, str]:
    """Machine-readable metric-contract metadata for metric-version-2 runs."""
    return {
        "schema": SAME_SAMPLE_CONTRACT_SCHEMA,
        "trial_set": "all_scored_trials",
        "headline_accuracy_metric": HEADLINE_ACCURACY_METRIC,
        "headline_loss_metric": HEADLINE_LOSS_METRIC,
        "pass_at_1_use": "secondary_descriptive_only_never_divergence_claim",
        "raw_sum_field": RAW_SUM_FIELD,
        "raw_sum_use": "secondary_provenance_only_not_headline_not_cross_run_comparable",
    }


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_same_sample_row(row: dict, index: int, trials: int) -> None:
    """Validate the metric-version-2 loss fields of one leaderboard row.

    The compatibility alias must carry the headline mean exactly, and the raw
    sum is retained only as auditable secondary provenance. This aggregate
    check complements the runner's complete-matrix gate; it does not re-create
    trial-level evidence that a malformed artifact does not contain.
    """
    if not isinstance(trials, int) or isinstance(trials, bool) or trials < 1:
        raise ValueError("same-sample metric validation requires positive integer trials")
    required = {HEADLINE_LOSS_METRIC, RAW_SUM_FIELD, "severity_weighted_loss"}
    missing = sorted(required - set(row))
    if missing:
        raise ValueError(
            f"leaderboard model row {index} is missing metric-contract fields: {missing}"
        )
    for key in sorted(required):
        if not _finite_number(row[key]) or float(row[key]) < 0.0:
            raise ValueError(
                f"leaderboard model row {index} field {key} must be a finite "
                f"nonnegative number, got {row[key]!r}"
            )
    mean = float(row[HEADLINE_LOSS_METRIC])
    alias = float(row["severity_weighted_loss"])
    if abs(mean - alias) > 1e-8:
        raise ValueError(
            f"leaderboard model row {index} is metric-contract incoherent: "
            "severity_weighted_loss must be the compatibility alias of "
            f"{HEADLINE_LOSS_METRIC} under metric version 2"
        )
    # Both published fields are rounded to four decimals. Validate within the
    # rounding envelope rather than demanding exact double-rounded equality.
    rounding_tolerance = 5e-5 + (5e-5 / trials) + 1e-12
    reconstructed = float(row[RAW_SUM_FIELD]) / trials
    if abs(reconstructed - mean) > rounding_tolerance:
        raise ValueError(
            f"leaderboard model row {index} is metric-contract incoherent: "
            f"{RAW_SUM_FIELD} divided by trials does not reproduce the mean-per-trial loss"
        )


def validate_metric_contract_metadata(data: dict) -> None:
    """Validate fixed-shape metric-version-2 same-sample metadata."""
    contract = data.get("metric_contract")
    if not isinstance(contract, dict):
        raise ValueError("metric-version-2 leaderboard is missing metric_contract metadata")
    expected = same_sample_metric_contract()
    unexpected = sorted(set(contract) - set(expected))
    if unexpected:
        raise ValueError(
            "metric_contract is fixed-shape for lossbench-same-sample-metrics-v1; "
            f"unexpected fields: {unexpected}"
        )
    for key, wanted in expected.items():
        if contract.get(key) != wanted:
            raise ValueError(
                f"metric_contract field {key} must be {wanted!r}, got {contract.get(key)!r}"
            )
