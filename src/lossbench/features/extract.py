"""Pure, deterministic feature extraction from DecisionEvent records.

The probability feature is ``p_error``: ``calibrated_probability`` is
P(error) everywhere in lossbench (see ``schema.DecisionEvent``). It used to
be published here under the name ``confidence`` with a missing value mapped
to 0.0, which named the quantity as its own complement and turned "no
estimate" into "certainly right". A missing estimate is now None in the
feature dicts and NaN in the numeric matrix, and is never counted as zero.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from lossbench.schema import DecisionEvent, DecisionKind, p_error_or_none

RISK_FEATURES = (
    "p_error",
    "input_length_tokens",
    "latency_ms",
    "tool_calls_so_far",
    "agreement_across_samples",
    "verifier_disagreement",
    "trajectory_len",
)

_AGGREGATE_KEYS = (
    "p_error_mean",
    "p_error_max",
    "p_error_std",
    "p_error_missing_count",
    "escalation_count",
    "abstain_count",
    "deny_count",
    "total_cost",
    "total_latency_ms",
    "mean_input_tokens",
)


def extract_risk_features(event: DecisionEvent) -> dict[str, float | None]:
    """Feature vector for one decision event. Keys exactly as in RISK_FEATURES.
    p_error = calibrated_probability, i.e. P(error); None when the event
    carries no usable estimate (never 0.0);
    verifier_disagreement = 1.0 when the observed_outcome contains a
    "verifier_disagreed": true marker else 0.0; agreement_across_samples comes
    from token_usage key "agreement" if present else 1.0; input_length_tokens
    from token_usage "prompt_tokens" (0 when absent)."""
    outcome = event.observed_outcome or {}
    return {
        "p_error": p_error_or_none(event.calibrated_probability),
        "input_length_tokens": float(event.token_usage.get("prompt_tokens", 0)),
        "latency_ms": float(event.latency_ms),
        "tool_calls_so_far": float(event.risk_features.get("tool_calls_so_far", 0.0)),
        "agreement_across_samples": float(event.token_usage.get("agreement", 1)),
        "verifier_disagreement": 1.0 if outcome.get("verifier_disagreed") else 0.0,
        "trajectory_len": float(event.risk_features.get("trajectory_len", 0.0)),
    }


def extract_trajectory_features(events: Sequence[DecisionEvent]) -> dict[str, float | None]:
    """Aggregates over a trajectory: mean/max/std of per-event P(error) over
    the events that carry an estimate (None when none does), the number of
    events without one, count of ESCALATE/ABSTAIN/DENY decisions, total model
    cost, total latency, mean input_length_tokens."""
    per_event = [extract_risk_features(event) for event in events]
    p_errors: list[float] = [
        value
        for feats in per_event
        if (value := feats["p_error"]) is not None
    ]
    input_lengths: list[float] = [
        value
        for feats in per_event
        if (value := feats["input_length_tokens"]) is not None
    ]
    n = len(events)
    return {
        "p_error_mean": sum(p_errors) / len(p_errors) if p_errors else None,
        "p_error_max": max(p_errors) if p_errors else None,
        "p_error_std": _std(p_errors) if p_errors else None,
        "p_error_missing_count": float(n - len(p_errors)),
        "escalation_count": float(
            sum(1 for event in events if event.decision == DecisionKind.ESCALATE)
        ),
        "abstain_count": float(
            sum(1 for event in events if event.decision == DecisionKind.ABSTAIN)
        ),
        "deny_count": float(
            sum(1 for event in events if event.decision == DecisionKind.DENY)
        ),
        "total_cost": float(sum(event.model_cost for event in events)),
        "total_latency_ms": float(sum(event.latency_ms for event in events)),
        "mean_input_tokens": sum(input_lengths) / n if n else 0.0,
    }


def feature_matrix(events: Sequence[DecisionEvent]) -> tuple[list[str], list[list[float]]]:
    """Returns (columns, rows) where columns = RISK_FEATURES + aggregate keys
    merged; rows aligned per event. A missing P(error) (per event or in the
    aggregates) is NaN: the matrix stays numeric and the gap stays visible."""
    aggregate = extract_trajectory_features(events)
    columns = list(RISK_FEATURES) + list(_AGGREGATE_KEYS)
    rows = [
        [_numeric(feats[key]) for key in RISK_FEATURES]
        + [_numeric(aggregate[key]) for key in _AGGREGATE_KEYS]
        for feats in (extract_risk_features(event) for event in events)
    ]
    return columns, rows


def _numeric(value: float | None) -> float:
    return math.nan if value is None else float(value)


def _std(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))
