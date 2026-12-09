"""Core runner contracts shared by all model runner implementations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class ModelRunner(Protocol):
    """A model backend that turns a prompt into a priced response."""

    name: str

    def decide(self, prompt: str, **params) -> RunnerResult:
        """Run one prompt through the model and return the priced result."""
        ...


@dataclass
class RunnerResult:
    """A single model call outcome with token and cost accounting."""

    text: str | None
    model_id: str
    latency_ms: float
    token_usage: dict[str, int] = field(default_factory=dict)
    cost: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)
    # False when the provider returned a completion without token usage. The
    # cost is then an upper bound, not a metered figure (DECISIONS D007).
    usage_reported: bool = True
    # Upper bound on what earlier, failed attempts of this same call may
    # have been billed. Not part of ``cost``; the budget tracker adds it.
    failed_attempt_charge: float = 0.0


# Attributes a runner may set on an exception it raises (DECISIONS D007).
# ``RETRYABLE_ATTR = False`` tells RetryingRunner not to call again;
# ``POSSIBLE_CHARGE_ATTR`` is an upper bound in USD on what the failed call
# may still have been billed, which the budget tracker charges.
RETRYABLE_ATTR = "lossbench_retryable"
POSSIBLE_CHARGE_ATTR = "lossbench_possible_charge_usd"


class CompletedCallError(RuntimeError):
    """The endpoint answered, but the response cannot be used.

    Never retried: the call returned, so asking again would pay twice for
    the same task and would let a second sample replace the first.
    """


def possible_charge(exc: BaseException) -> float:
    """What a failed call may have cost, as the runner that raised it stated."""
    value = getattr(exc, POSSIBLE_CHARGE_ATTR, 0.0)
    return float(value) if isinstance(value, (int, float)) else 0.0


def compute_cost(
    token_usage: dict[str, int],
    cost_per_1k_in: float,
    cost_per_1k_out: float,
) -> float:
    """Dollar cost of a call from token counts and per-1k-token rates."""
    prompt_tokens = token_usage.get("prompt_tokens", 0)
    completion_tokens = token_usage.get("completion_tokens", 0)
    in_cost = (prompt_tokens / 1000.0) * cost_per_1k_in
    out_cost = (completion_tokens / 1000.0) * cost_per_1k_out
    return in_cost + out_cost
