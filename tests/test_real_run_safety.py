"""Three ways a paid run could be corrupted by the harness, pinned shut.

1. A budget abort was caught as a provider failure, so every remaining task
   was scored as a model error and the abort was published as an accuracy.
2. A completion with no text (``None``) raised ``AttributeError`` inside
   ``parse_outcome`` and killed the run, losing the calls already paid for.
3. A completion carrying its own ``"severity"`` key chose the band its error
   was priced at.
"""

from __future__ import annotations

import json

import pytest

from lossbench.cache.store import ResponseCache
from lossbench.eval.harness import EvalHarness, summarize_suite
from lossbench.generate import generate_suite
from lossbench.runners.base import RunnerResult
from lossbench.runners.budget import BudgetedRunner, BudgetExceeded, BudgetTracker
from lossbench.schema import Severity


class _Scripted:
    name = "scripted"

    def __init__(self, texts, cost=0.0):
        self._texts = list(texts)
        self._cost = cost
        self.calls = 0

    def decide(self, prompt: str, **params) -> RunnerResult:
        text = self._texts[min(self.calls, len(self._texts) - 1)]
        self.calls += 1
        return RunnerResult(text=text, model_id=self.name, latency_ms=0.0, cost=self._cost)


def test_budget_exceeded_ends_the_run_instead_of_being_scored_as_errors():
    tasks = generate_suite("reconciliation", seed=3, n_tasks=6)
    inner = _Scripted(["not json"], cost=1.0)
    runner = BudgetedRunner(inner, BudgetTracker(ceiling_usd=2.5))
    with pytest.raises(BudgetExceeded):
        EvalHarness(runner).run_suite(tasks, trials=1)
    assert inner.calls < len(tasks)


def test_other_provider_failures_still_end_only_the_trial():
    class Boom:
        name = "boom"

        def decide(self, prompt, **params):
            raise RuntimeError("503")

    tasks = generate_suite("reconciliation", seed=3, n_tasks=3)
    results = EvalHarness(Boom()).run_suite(tasks, trials=1)
    assert [r.errored for r in results] == [True, True, True]
    assert summarize_suite(results)["error_rate"] == 1.0


@pytest.mark.parametrize("empty", [None, 17, {"choices": []}])
def test_a_non_string_completion_is_a_provider_failure_not_a_crash(empty, tmp_path):
    """Until D008 this was scored as the model's parse failure (errored False).
    A completion with no content is the provider's failure, not an answer."""
    tasks = generate_suite("settlement", seed=3, n_tasks=3)
    good = json.dumps(tasks[1].gold)
    runner = _Scripted([empty, good, empty])
    cache = ResponseCache(str(tmp_path / "cache.sqlite"))
    results = EvalHarness(runner, cache=cache).run_suite(tasks, trials=1)
    assert [r.parse_ok for r in results] == [False, True, False]
    assert [r.success for r in results] == [False, True, False]
    assert [r.errored for r in results] == [True, False, True]
    assert [r.answered for r in results] == [False, True, False]
    first = results[0].events[-1]
    assert first.observed_outcome["error"] is True
    assert first.calibrated_probability is None
    summary = summarize_suite(results)
    assert summary["parse_rate"] == pytest.approx(1 / 3)
    assert summary["error_rate"] == pytest.approx(2 / 3)


def test_the_model_cannot_choose_the_severity_its_error_is_priced_at():
    task = next(
        t for t in generate_suite("settlement", seed=3, n_tasks=60)
        if t.severity in (Severity.HIGH, Severity.CRITICAL)
    )
    wrong = {"severity": "LOW", "confidence": 0.9, "verdict": "definitely-not-a-verdict"}
    result = EvalHarness(_Scripted([json.dumps(wrong)])).run_task(task)
    assert not result.success
    assert result.events[-1].observed_outcome["severity"] == task.severity.value
