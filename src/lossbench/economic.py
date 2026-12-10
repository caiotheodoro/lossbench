"""Validation for economic scalar inputs at module ingress boundaries.

Money-valued inputs are control inputs, not ordinary floats: infinity, NaN,
a negative value, a boolean, or a non-numeric object must not enter price or
budget accounting. The schema package is byte-frozen for other governance
reasons, so this small validator is the shared enforcement point for modules
that accept economic values after schema validation.
"""

from __future__ import annotations

import math
import numbers
from decimal import Decimal
from typing import Any

from lossbench.schema import CostProfile


def finite_nonnegative(value: Any, *, name: str) -> float:
    """Return ``value`` as a float iff it is a finite non-negative real.

    Booleans are rejected even though ``bool`` is an ``int`` subclass: in a
    price or spend field ``True`` is malformed input, not one dollar. The
    ``ValueError`` message deliberately names no offending value so callers
    can safely surface it without copying tenant-controlled payloads.
    """
    if isinstance(value, bool) or not isinstance(value, (numbers.Real, Decimal)):
        raise ValueError(f"{name} must be a finite nonnegative number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a finite nonnegative number") from None
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return number


def finite_nonnegative_sum(total: Any, amount: Any, *, name: str) -> float:
    """Atomically validated sum for finite accounting accumulators.

    Individual inputs can be finite while their sum overflows to infinity.
    The accumulator itself is validated too, because these objects are simple
    mutable accounting records rather than protected numeric types.
    """
    current = finite_nonnegative(total, name=f"{name} accumulator")
    increment = finite_nonnegative(amount, name=name)
    result = current + increment
    if not math.isfinite(result):
        raise ValueError(f"{name} accumulator must remain finite")
    return result


def validate_cost_profile_economics(profile: CostProfile) -> None:
    """Fail closed on non-finite or negative money values in a cost profile.

    ``CostProfile`` lives in the frozen schema module. YAML-loaded shipped
    profiles already receive some validation, but a programmatically built or
    otherwise supplied profile can still carry NaN, infinity, or negative
    economics. Consumers that price decisions with a profile need one check
    that covers every money-valued field the schema cannot tighten.
    """
    problems: list[str] = []
    for field in ("escalate_cost", "judge_cost", "latency_penalty_per_s"):
        try:
            finite_nonnegative(getattr(profile, field), name=f"cost profile {field}")
        except ValueError:
            problems.append(field)
    for key, value in profile.severity_costs.items():
        try:
            finite_nonnegative(value, name=f"cost profile severity_costs[{key!r}]")
        except ValueError:
            problems.append(f"severity_costs[{key!r}]")
    for key, value in profile.model_cost_per_1k_out_tokens.items():
        try:
            finite_nonnegative(
                value, name=f"cost profile model_cost_per_1k_out_tokens[{key!r}]"
            )
        except ValueError:
            problems.append(f"model_cost_per_1k_out_tokens[{key!r}]")
    if problems:
        raise ValueError(
            f"cost profile {profile.id!r} has invalid economic inputs "
            f"(finite nonnegative numbers required): {sorted(problems)}"
        )


__all__ = [
    "finite_nonnegative",
    "finite_nonnegative_sum",
    "validate_cost_profile_economics",
]
