"""Seeded, verifier-validated task generation for finance back-office domains.

The generator loop guarantees 100% verifier agreement: every candidate task
runs through its domain verifier before acceptance, and failed draws are
rejected and re-drawn deterministically from the same seeded stream.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from lossbench.extensions import (
    domain_spec,
    register_domain,
    registered_domains,
    validate_domain,
)
from lossbench.generate.payment_repair import (
    generate_payment_repair_suite_internal,
    verifier_payment_repair,
)
from lossbench.generate.reconciliation import (
    generate_suite_internal as _generate_reconciliation_suite,
)
from lossbench.generate.reconciliation import (
    verifier_reconciliation,
)
from lossbench.generate.settlement import (
    generate_settlement_suite_internal,
    verifier_settlement,
)
from lossbench.generate.taxonomy import task_signature
from lossbench.schema import Task

DOMAINS = ("reconciliation", "payment_repair", "settlement")

def generate_suite(
    domain: str,
    seed: int,
    n_tasks: int,
    severity_mix: dict[str, float] | None = None,
    difficulty: tuple[float, float] = (0.0, 1.0),
    verifier: Callable[[Task, dict[str, Any]], bool] | None = None,
) -> list[Task]:
    """Generate `n_tasks` deterministic, verifier-validated tasks.

    Same seed => byte-identical Task list (compared via model_dump_json) for
    a deterministic registered generator. For the shipped finance-v1 domains,
    severity_mix maps Severity.value -> weight; observed mix honors the
    request within +/-5 percentage points, and difficulty is (min, max) and
    scales near-miss adversarial generation. Third-party domains receive both
    arguments and define their own semantics for them.
    """
    spec = domain_spec(domain)
    if spec.generator is None:
        raise ValueError(f"domain '{domain}' has no registered generator")
    return spec.generator(
        seed=seed,
        n_tasks=n_tasks,
        severity_mix=severity_mix,
        difficulty=difficulty,
        verifier=verifier or spec.verifier,
    )


def verifier_for(domain: str) -> Callable[[Task, dict[str, Any]], bool]:
    """Domain verifier registry lookup."""
    try:
        return domain_spec(domain).verifier
    except ValueError as exc:
        raise ValueError(f"no verifier registered for domain '{domain}'") from exc


# The shipped finance-v1 domains enter the same registry as third-party
# domains. DOMAINS remains the frozen canonical trio for backwards-compatible
# measurement selection; use registered_domains() when extension names matter.
for _name, _generator, _verifier in (
    ("reconciliation", _generate_reconciliation_suite, verifier_reconciliation),
    ("payment_repair", generate_payment_repair_suite_internal, verifier_payment_repair),
    ("settlement", generate_settlement_suite_internal, verifier_settlement),
):
    register_domain(
        _name,
        generator=_generator,
        verifier=_verifier,
        verifier_name=_verifier.__name__,
    )


__all__ = [
    "DOMAINS",
    "generate_suite",
    "register_domain",
    "registered_domains",
    "task_signature",
    "validate_domain",
    "verifier_for",
]
