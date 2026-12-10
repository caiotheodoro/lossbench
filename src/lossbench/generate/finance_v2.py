"""Prefreeze finance-v2 suite scaffold.

This module is zero-inference suite machinery only. It creates versioned task
identities and explicit severity annotations for a future finance-v2 suite, but
it is not a registered suite, a smoke run, a measurement, or evidence of
measurement readiness.

D060 completed the clean reconciliation ``MATCH`` forward mapping before any
finance-v2 outcome: the no-event class uses the minimum existing ``LOW`` loss
band, explicitly not a calibrated zero-loss claim or a reinterpretation of
finance-v1 rows.
"""

from __future__ import annotations

import hashlib
from typing import Any

from lossbench.generate import DOMAINS
from lossbench.schema import Task
from lossbench.severity_v1 import FUTURE_FINANCE_SUITE_SCHEMA_ID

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
    as ``MATCH`` here so the D060 pre-outcome minimum-band severity rule is
    explicit rather than silently inherited from finance-v1 labels.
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
    """Return one eval-side disjoint finance-v2 task and explicit annotations.

    This compatibility helper deliberately routes through the same disjoint
    entity/template/reference transformation as paired generation. There is no
    non-disjoint finance-v2 reidentification path.
    """

    from lossbench.generate.finance_v2_disjoint import (
        finance_v2_construction,
        transform_finance_v2_task,
    )

    versioned, generation = transform_finance_v2_task(
        task,
        suite_seed=suite_seed,
        role="eval",
        task_index=task_index,
        construction=finance_v2_construction(task.domain),
    )
    annotation: dict[str, Any] = {
        "task_id": versioned.id,
        "domain": versioned.domain,
        "suite_seed": suite_seed,
        "task_index": task_index,
        "schema": FUTURE_FINANCE_SUITE_SCHEMA_ID,
        **generation["severity_annotation"],
        "generation": generation,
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

    The same seed produces the same eval-side tasks and annotations because the
    deterministic finance-v1 base draw is transformed by the fixed disjoint
    finance-v2 construction. This function performs no model call and does not
    smoke a registered seed.
    """

    if domain not in DOMAINS:
        raise FinanceV2PrefreezeError(f"unsupported finance-v2 domain {domain!r}")
    # Import inside the function: the disjoint implementation imports
    # event_class_of from this module. The eval role is the compatibility
    # surface for the zero-inference manifest scaffold; paired train/eval
    # builds use generate_finance_v2_train_eval_pair directly.
    from lossbench.generate.finance_v2_disjoint import generate_finance_v2_partition_side

    if severity_mix is not None or difficulty != (0.0, 1.0):
        raise FinanceV2PrefreezeError(
            "finance-v2 disjoint generation does not accept finance-v1 severity/difficulty tuning"
        )
    tasks, generation_metadata = generate_finance_v2_partition_side(
        domain,
        suite_seed=seed,
        role="eval",
        n_tasks=n_tasks,
    )
    annotations: list[dict[str, Any]] = []
    for row in generation_metadata:
        annotations.append(
            {
                "task_id": row["task_id"],
                "domain": row["domain"],
                "suite_seed": row["suite_seed"],
                "task_index": row["task_index"],
                "schema": FUTURE_FINANCE_SUITE_SCHEMA_ID,
                **row["severity_annotation"],
                "generation": row,
            }
        )
    return tasks, annotations
