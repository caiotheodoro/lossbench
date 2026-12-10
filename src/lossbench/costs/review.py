"""Canonical human-review and reconciliation false-positive cost semantics.

``CostProfile.escalate_cost`` is the serialized YAML field for historical
compatibility. Its measurement meaning is exactly ``c_human``: the cost of
one human review, charged once per escalated or falsely flagged case. New
code should read it through ``c_human`` rather than inventing a second review
cost constant.

For reconciliation, a clean MATCH pair has no underlying exception loss when
the model incorrectly flags it. The operational consequence is the review it
creates, so that false positive is priced at ``c_human`` instead of the LOW
severity band. This is a versioned sensitivity semantics for replay and future
suites; it does not rewrite finance-v1 frozen losses.
"""

from __future__ import annotations

from typing import Any

from lossbench.economic import finite_nonnegative, validate_cost_profile_economics
from lossbench.schema import CostProfile, Task

REVIEW_COST_SEMANTICS_V1 = "review-cost-semantics-v1"
C_HUMAN_YAML_FIELD = "escalate_cost"


def c_human(profile: CostProfile) -> float:
    """The canonical per-human-review cost from a cost profile.

    The YAML key remains ``escalate_cost``; there is no second numeric review
    price. Invalid profile economics fail closed.
    """
    validate_cost_profile_economics(profile)
    return finite_nonnegative(profile.escalate_cost, name="c_human")


def is_clean_reconciliation_match(task: Task) -> bool:
    """Whether the generated task is a clean reconciliation MATCH pair."""
    return (
        task.domain == "reconciliation"
        and task.gold.get("verdict") == "MATCH"
        and task.gold.get("exception_type") is None
    )


def is_reconciliation_false_positive(task: Task, outcome: dict[str, Any] | None) -> bool:
    """Whether a failed answer operationally flags a clean MATCH pair.

    Only an explicit ``verdict == "EXCEPTION"`` is a false-positive review.
    Blank, unparseable, malformed, or non-answer output is an error but is not
    evidence that a human review was operationally triggered.
    """
    return (
        is_clean_reconciliation_match(task)
        and isinstance(outcome, dict)
        and outcome.get("verdict") == "EXCEPTION"
    )


def outcome_error_cost(
    task: Task, outcome: dict[str, Any] | None, profile: CostProfile
) -> float:
    """Cost of one verifier-failed outcome under review-cost semantics v1.

    A reconciliation false positive on a clean MATCH pair costs ``c_human``
    and does not also charge the task's LOW severity band. Every other failed
    outcome keeps the severity-priced failure cost ``K(task.severity)``.
    Correct outcomes must not be passed to this function; the caller owns the
    verifier decision so this helper cannot mask a success as zero-cost error.
    """
    validate_cost_profile_economics(profile)
    if is_reconciliation_false_positive(task, outcome):
        return c_human(profile)
    return finite_nonnegative(
        profile.cost(task.severity), name="outcome error severity cost"
    )
