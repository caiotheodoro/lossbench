"""Hard spend ceiling for paid runs.

A full run is `domains x n_tasks x trials x max_steps x models` calls, and
a failed verify triggers a retry, so the call count is bounded by the
retry budget rather than by the task count. Wrap paid runners in
`BudgetedRunner` and share one `BudgetTracker` across every model so the
ceiling covers the run, not each model separately.

What is charged (docs/DECISIONS.md D007):

* a completion with token usage: its metered cost;
* a completion WITHOUT token usage: the runner's upper bound for the call;
* a failed call or failed attempt that may have been billed (timeout,
  dropped connection, 5xx, unusable response): the runner's upper bound;
* a call the provider rejected with a 4xx: nothing.

``spent`` is therefore an upper bound on the bill whenever
``spent_upper_bound`` is above zero; ``spent - spent_upper_bound`` is the
metered part.
"""

from __future__ import annotations

from lossbench.runners.base import ModelRunner, RunnerResult, possible_charge


class BudgetExceeded(RuntimeError):
    """Raised when cumulative spend crosses the configured ceiling."""


class BudgetTracker:
    """Cumulative spend against a ceiling. A ceiling of 0.0 means unlimited.

    The ceiling is enforced *before* a call goes out, using the previous
    call's cost as the estimate for the next one. Checking only after the
    fact would let the run keep issuing paid calls past the limit, which
    is the failure this class exists to prevent.
    """

    def __init__(self, ceiling_usd: float) -> None:
        self.ceiling_usd = ceiling_usd
        self.spent = 0.0
        # The part of ``spent`` that is an upper bound rather than metered.
        self.spent_upper_bound = 0.0
        self.n_unmetered_completions = 0
        self.n_possibly_billed_failures = 0
        self._last_cost = 0.0

    def check(self) -> None:
        """Raise if the next call is likely to cross the ceiling."""
        if self.ceiling_usd <= 0.0:
            return
        if self.spent + self._last_cost > self.ceiling_usd:
            raise BudgetExceeded(
                f"spend ceiling reached: ${self.spent:.2f} spent of "
                f"${self.ceiling_usd:.2f}, next call ~${self._last_cost:.2f}"
            )

    def charge(self, cost: float) -> None:
        """Record what a completed call actually cost."""
        self.spent += cost
        self._last_cost = cost

    def charge_upper_bound(self, cost: float) -> None:
        """Record an amount that is a bound on a charge nobody metered.

        The next-call estimate is raised, never lowered, by it: one cheap
        bound must not hide that the last metered call was expensive.
        """
        self.spent += cost
        self.spent_upper_bound += cost
        self._last_cost = max(self._last_cost, cost)


class BudgetedRunner:
    """Runner wrapper that stops the run once the shared ceiling is crossed."""

    def __init__(self, runner: ModelRunner, tracker: BudgetTracker) -> None:
        self._runner = runner
        self._tracker = tracker

    @property
    def name(self) -> str:
        return self._runner.name

    def decide(self, prompt: str, **params) -> RunnerResult:
        """Refuse if the ceiling is in reach, else call and charge the tracker."""
        self._tracker.check()
        try:
            result = self._runner.decide(prompt, **params)
        except BudgetExceeded:
            raise
        except Exception as exc:
            bound = possible_charge(exc)
            if bound > 0.0:
                self._tracker.n_possibly_billed_failures += 1
                self._tracker.charge_upper_bound(bound)
            raise
        if result.usage_reported:
            self._tracker.charge(result.cost)
        else:
            self._tracker.n_unmetered_completions += 1
            self._tracker.charge_upper_bound(result.cost)
        if result.failed_attempt_charge > 0.0:
            self._tracker.n_possibly_billed_failures += 1
            self._tracker.charge_upper_bound(result.failed_attempt_charge)
        return result


__all__ = ["BudgetExceeded", "BudgetTracker", "BudgetedRunner"]
