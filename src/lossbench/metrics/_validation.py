"""Shared fail-closed validation for metric ingress values."""

from __future__ import annotations

import math
import numbers
from typing import Any


def unit_interval_real(value: Any, *, name: str) -> float:
    """Return ``value`` as a float iff it is a finite non-boolean real in [0, 1].

    Metric scores and probabilities are control inputs. Booleans are malformed
    ingress rather than numeric zero or one, and NaN/infinity/out-of-range
    values must never be silently interpreted as escalation behavior.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite real number in [0.0, 1.0]")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a finite real number in [0.0, 1.0]") from None
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be a finite real number in [0.0, 1.0]")
    return number
