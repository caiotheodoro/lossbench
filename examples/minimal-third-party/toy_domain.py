"""Minimal third-party LossBench extension used by the test suite.

It is deliberately deterministic, network-free and inference-free. The rule
runner is a consumer-supplied model adapter fixture, not a model result.
"""

from __future__ import annotations

import json
import random
import re
import time
from collections.abc import Callable
from typing import Any

from lossbench import register_domain, register_runner_kind
from lossbench.generate.taxonomy import task_signature
from lossbench.runners.base import RunnerResult
from lossbench.schema import Severity, Task

DOMAIN = "toy_payment_check"
VERIFIER_NAME = "verifier_toy_payment_check"
RUNNER_KIND = "toy_payment_rule"

_DUE_RE = re.compile(r"amount_due_cents=(\d+)")
_PAID_RE = re.compile(r"amount_paid_cents=(\d+)")


def verifier_toy_payment_check(task: Task, outcome: dict[str, Any]) -> bool:
    """Exact programmatic verifier for the toy payment-check contract."""
    return (
        outcome.get("verdict") == task.gold["verdict"]
        and outcome.get("difference_cents") == task.gold["difference_cents"]
    )


def generate_toy_payment_suite(
    seed: int,
    n_tasks: int,
    severity_mix: dict[str, float] | None = None,
    difficulty: tuple[float, float] = (0.0, 1.0),
    verifier: Callable[[Task, dict[str, Any]], bool] = verifier_toy_payment_check,
) -> list[Task]:
    """Generate deterministic payment-comparison tasks.

    The optional arguments are part of the LossBench generator contract. This
    tiny example does not sample severities, so `severity_mix` is accepted but
    unused; `difficulty` scales the nonzero cent differences.
    """
    if n_tasks < 1:
        raise ValueError("n_tasks must be positive")
    rng = random.Random(seed)
    tasks: list[Task] = []
    scale = max(1, round(10 * (difficulty[1] - difficulty[0])))
    for index in range(n_tasks):
        due = rng.randrange(100, 10_000)
        mode = rng.choice(("exact", "underpaid", "overpaid"))
        delta = 0 if mode == "exact" else rng.randrange(1, 25 + scale)
        paid = due if mode == "exact" else due - delta if mode == "underpaid" else due + delta
        difference = paid - due
        verdict = "exact" if difference == 0 else "underpaid" if difference < 0 else "overpaid"
        gold = {"verdict": verdict, "difference_cents": difference}
        prompt = (
            "Compare the paid amount with the amount due. Return exactly one JSON object "
            "with keys verdict, difference_cents and confidence. verdict is exact, "
            "underpaid or overpaid; difference_cents is amount_paid_cents minus "
            "amount_due_cents.\n"
            f"amount_due_cents={due}\n"
            f"amount_paid_cents={paid}\n"
        )
        severity = Severity.LOW if abs(difference) < 100 else Severity.MEDIUM
        task = Task(
            id=f"{DOMAIN}:{seed}:{index}",
            domain=DOMAIN,
            prompt=prompt,
            initial_state={"amount_due_cents": due, "amount_paid_cents": paid},
            available_tools=[],
            policy_id="toy-payment-policy",
            gold=gold,
            severity=severity,
            verifier=VERIFIER_NAME,
            cost_model_ref="toy_payment_costs",
            difficulty=max(0.0, min(1.0, abs(difference) / 100.0)),
            seed=seed,
        )
        if not verifier(task, gold):
            raise RuntimeError(f"toy generator produced invalid task {task.id}")
        task.signature = task_signature(task)
        tasks.append(task)
    return tasks


class ToyPaymentRuleRunner:
    """Network-free deterministic adapter that applies the toy input rule."""

    def __init__(self, name: str = "toy-payment-rule") -> None:
        self.name = name

    def decide(self, prompt: str, **params: Any) -> RunnerResult:
        start = time.perf_counter()
        due = int(_DUE_RE.search(prompt).group(1))
        paid = int(_PAID_RE.search(prompt).group(1))
        difference = paid - due
        verdict = "exact" if difference == 0 else "underpaid" if difference < 0 else "overpaid"
        text = json.dumps(
            {"verdict": verdict, "difference_cents": difference, "confidence": 1.0},
            sort_keys=True,
        )
        return RunnerResult(
            text=text,
            model_id=self.name,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            token_usage={
                "prompt_tokens": max(1, len(prompt.split())),
                "completion_tokens": max(1, len(text.split())),
            },
            cost=0.0,
            raw={},
        )


def make_toy_payment_rule_runner(**config: Any) -> ToyPaymentRuleRunner:
    """Factory registered under RUNNER_KIND."""
    return ToyPaymentRuleRunner(name=config.pop("name", "toy-payment-rule"))


def register_example(*, replace: bool = False) -> None:
    """Register this example through LossBench's public extension API."""
    register_domain(
        DOMAIN,
        generator=generate_toy_payment_suite,
        verifier=verifier_toy_payment_check,
        verifier_name=VERIFIER_NAME,
        replace=replace,
    )
    register_runner_kind(RUNNER_KIND, make_toy_payment_rule_runner, replace=replace)
