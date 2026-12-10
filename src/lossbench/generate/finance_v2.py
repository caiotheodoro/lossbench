"""Prefreeze finance-v2 suite scaffold.

This module is zero-inference suite machinery only. It creates versioned task
identities and explicit severity annotations for a future finance-v2 suite, but
it is not a registered suite, a smoke run, a measurement, or evidence of
measurement readiness.

The current frozen loss-severity v1 contract has no mapping for a clean
reconciliation ``MATCH`` task. This module deliberately fails closed on that
unmapped class instead of carrying forward the legacy LOW label silently.
"""

from __future__ import annotations

import hashlib
from typing import Any

from lossbench.generate import DOMAINS, generate_suite
from lossbench.generate.taxonomy import task_signature
from lossbench.schema import Task
from lossbench.severity_v1 import (
    FUTURE_FINANCE_SUITE_SCHEMA_ID,
    finance_v2_loss_severity,
    finance_v2_severity_annotation,
)

FINANCE_V2_ID_PREFIX = "finance-v2"
TASKS_PER_DOMAIN = 1_000
REGISTERED_SUITE_COUNT = 4
TRIALS_PER_TASK = 3
EXCLUDED_SEEDS = frozenset({7, 101, 777, 2024})
SEED_RULE_PREFIX = b"lossbench finance-v2 prereg suite "
NO_EVENT_RECONCILIATION_CLASS = "MATCH"


class FinanceV2PrefreezeError(ValueError):
    """Base error for fail-closed finance-v2 prefreeze scaffolding."""


class UnmappedFinanceV2EventClassError(FinanceV2PrefreezeError):
    """Raised when frozen severity v1 has no mapping for a generated class."""


def seed_rule_value(index: int) -> int:
    """Return the deterministic seed-rule value for one positive suite index."""

    if index < 1:
        raise ValueError("finance-v2 seed-rule indices are positive integers")
    digest = hashlib.sha256(SEED_RULE_PREFIX + str(index).encode()).hexdigest()
    return int(digest[:8], 16)


def registered_seed_plan(
    count: int = REGISTERED_SUITE_COUNT,
    excluded: frozenset[int] = EXCLUDED_SEEDS,
) -> list[dict[str, int | str | bool]]:
    """Evaluate the written seed rule without cherry-picking.

    Every inspected index is recorded. An index is accepted only when its value
    is neither already spent nor already accepted for another suite. This is a
    deterministic plan only; it does not generate, smoke, or inspect a suite.
    """

    if count < 1:
        raise ValueError("at least one finance-v2 suite seed is required")
    plan: list[dict[str, int | str | bool]] = []
    accepted_values: set[int] = set()
    index = 1
    while len(accepted_values) < count:
        seed = seed_rule_value(index)
        if seed in excluded:
            status = "rejected_spent_seed"
            accepted = False
        elif seed in accepted_values:
            status = "rejected_collision"
            accepted = False
        else:
            status = "accepted"
            accepted = True
            accepted_values.add(seed)
        plan.append({"index": index, "seed": seed, "accepted": accepted, "status": status})
        index += 1
    return plan


def registered_seeds(count: int = REGISTERED_SUITE_COUNT) -> tuple[int, ...]:
    """Return only the accepted seeds from ``registered_seed_plan``."""

    return tuple(
        int(row["seed"]) for row in registered_seed_plan(count=count) if row["accepted"]
    )


def event_class_of(task: Task) -> str:
    """Read the finance-v2 event class from gold/state using domain rules.

    Reconciliation clean matches have no exception class. They are represented
    as ``MATCH`` here only so the frozen severity contract can reject them
    explicitly; ``MATCH`` is not asserted to be part of that contract.
    """

    if task.domain == "reconciliation":
        exception_type = task.gold.get("exception_type")
        if exception_type is not None:
            return str(exception_type)
        if task.gold.get("verdict") == "MATCH":
            return NO_EVENT_RECONCILIATION_CLASS
        raise FinanceV2PrefreezeError("reconciliation task has neither exception nor MATCH verdict")

    if task.domain == "payment_repair":
        exception_type = task.gold.get("exception_type")
        state_signal = task.initial_state.get("exception_signal", {}).get("signal")
        if exception_type is None or state_signal is None:
            raise FinanceV2PrefreezeError("payment_repair task lacks gold/state exception signal")
        if str(exception_type) != str(state_signal):
            raise FinanceV2PrefreezeError("payment_repair gold and state signals disagree")
        return str(exception_type)

    if task.domain == "settlement":
        state_signal = task.initial_state.get("settlement_signal", {}).get("signal")
        if state_signal is None:
            raise FinanceV2PrefreezeError("settlement task lacks state settlement signal")
        gold_exception = task.gold.get("exception_type")
        if gold_exception is not None and str(gold_exception) != str(state_signal):
            raise FinanceV2PrefreezeError("settlement gold and state signals disagree")
        return str(state_signal)

    raise FinanceV2PrefreezeError(f"unsupported finance-v2 domain {task.domain!r}")


def finance_v2_task_identity(
    task: Task, suite_seed: int, task_index: int
) -> tuple[Task, dict[str, Any]]:
    """Return one versioned task and its explicit severity annotation.

    The frozen ``finance_v2_loss_severity`` contract is the only severity
    resolver used. If it rejects the event class, this function wraps that
    rejection in a domain/task-specific error and never falls back to the
    legacy stored severity.
    """

    event_class = event_class_of(task)
    try:
        loss_severity = finance_v2_loss_severity(task.domain, event_class, task.initial_state)
        severity_annotation = finance_v2_severity_annotation(
            task.domain, event_class, task.initial_state
        )
    except ValueError as exc:
        raise UnmappedFinanceV2EventClassError(
            "frozen finance-v2 loss-severity v1 has no mapping for "
            f"{task.domain}:{event_class} at source task {task.id!r}"
        ) from exc

    reidentified = task.model_copy(
        update={
            "id": f"{FINANCE_V2_ID_PREFIX}:{task.domain}:{suite_seed}:{task_index}",
            "severity": loss_severity,
        }
    )
    versioned = reidentified.model_copy(update={"signature": task_signature(reidentified)})
    annotation: dict[str, Any] = {
        "task_id": versioned.id,
        "domain": versioned.domain,
        "suite_seed": suite_seed,
        "task_index": task_index,
        "schema": FUTURE_FINANCE_SUITE_SCHEMA_ID,
        **severity_annotation,
    }
    return versioned, annotation


def generate_suite_v2(
    domain: str,
    seed: int,
    n_tasks: int,
    severity_mix: dict[str, float] | None = None,
    difficulty: tuple[float, float] = (0.0, 1.0),
) -> tuple[list[Task], list[dict[str, Any]]]:
    """Generate one zero-inference finance-v2 domain suite scaffold.

    The same seed produces the same tasks and annotations because generation is
    entirely delegated to the deterministic finance-v1 generator before
    reidentification. This function performs no model call and does not smoke a
    registered seed.
    """

    if domain not in DOMAINS:
        raise FinanceV2PrefreezeError(f"unsupported finance-v2 domain {domain!r}")
    source_tasks = generate_suite(
        domain,
        seed=seed,
        n_tasks=n_tasks,
        severity_mix=severity_mix,
        difficulty=difficulty,
    )
    tasks: list[Task] = []
    annotations: list[dict[str, Any]] = []
    for index, source in enumerate(source_tasks):
        versioned, annotation = finance_v2_task_identity(source, seed, index)
        tasks.append(versioned)
        annotations.append(annotation)
    return tasks, annotations
