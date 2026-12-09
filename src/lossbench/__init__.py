"""LossBench: expected-loss evaluation and control for agentic back-office."""

from lossbench.extensions import (  # noqa: E402
    register_domain,
    register_runner_kind,
    registered_domains,
    registered_runner_kinds,
    validate_domain,
)
from lossbench.policy.engine import PolicyEngine  # noqa: E402
from lossbench.schema import (
    CostProfile,
    DecisionEvent,
    DecisionKind,
    DecisionRequest,
    DecisionResponse,
    PolicyBundle,
    Severity,
    Task,
)


def __getattr__(name: str):
    """Lazily expose optional control-plane adapters.

    Importing the benchmark core must not require the recorder/OpenTelemetry
    control plane; the adapter is loaded only when a caller uses it.
    """
    if name == "LossGuardMiddleware":
        from lossbench.adapters.langgraph import LossGuardMiddleware

        return LossGuardMiddleware
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "LossGuardMiddleware",
    "register_domain",
    "register_runner_kind",
    "registered_domains",
    "registered_runner_kinds",
    "validate_domain",
    "PolicyEngine",
    "CostProfile",
    "DecisionEvent",
    "DecisionKind",
    "DecisionRequest",
    "DecisionResponse",
    "PolicyBundle",
    "Severity",
    "Task",
]
