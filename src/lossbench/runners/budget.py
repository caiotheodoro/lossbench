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
metered part. Every value entering this accounting must be finite and
non-negative: NaN would disable comparisons, and infinity would make the
ceiling meaningless.
"""

from __future__ import annotations

from lossbench.economic import finite_nonnegative, finite_nonnegative_sum
from lossbench.runners.base import POSSIBLE_CHARGE_ATTR, ModelRunner, RunnerResult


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

    @property
    def ceiling_usd(self) -> float:
        return self._ceiling_usd

    @ceiling_usd.setter
    def ceiling_usd(self, value: float) -> None:
        self._ceiling_usd = finite_nonnegative(value, name="budget ceiling_usd")

    def check(self) -> None:
        """Raise if the next call is likely to cross the ceiling."""
        spent = finite_nonnegative(self.spent, name="budget spend accumulator")
        last_cost = finite_nonnegative(self._last_cost, name="budget next-call estimate")
        if self.ceiling_usd <= 0.0:
            return
        prospective = finite_nonnegative_sum(
            spent, last_cost, name="budget prospective spend"
        )
        if prospective > self.ceiling_usd:
            raise BudgetExceeded(
                f"spend ceiling reached: ${spent:.2f} spent of "
                f"${self.ceiling_usd:.2f}, next call ~${last_cost:.2f}"
            )

    def charge(self, cost: float) -> None:
        """Record what a completed call actually cost."""
        amount = finite_nonnegative(cost, name="metered completion cost")
        new_spent = finite_nonnegative_sum(self.spent, amount, name="budget spend")
        self.spent = new_spent
        self._last_cost = amount

    def charge_upper_bound(self, cost: float) -> None:
        """Record an amount that is a bound on a charge nobody metered.

        The next-call estimate is raised, never lowered, by it: one cheap
        bound must not hide that the last metered call was expensive.
        """
        amount = finite_nonnegative(cost, name="unmetered or failure charge upper bound")
        new_spent = finite_nonnegative_sum(self.spent, amount, name="budget spend")
        new_upper = finite_nonnegative_sum(
            self.spent_upper_bound, amount, name="budget upper-bound spend"
        )
        self.spent = new_spent
        self.spent_upper_bound = new_upper
        self._last_cost = max(self._last_cost, amount)


class BudgetedRunner:
    """Runner wrapper that stops the run once the shared ceiling is crossed."""

    def __init__(self, runner: ModelRunner, tracker: BudgetTracker) -> None:
        self._runner = runner
        self._tracker = tracker

    @property
    def name(self) -> str:
        return self._runner.name

    @staticmethod
    def _valid_result_amount(value: float, *, name: str) -> float:
        return finite_nonnegative(value, name=name)

    def decide(self, prompt: str, **params) -> RunnerResult:
        """Refuse if the ceiling is in reach, else call and charge the tracker."""
        self._tracker.check()
        try:
            result = self._runner.decide(prompt, **params)
        except BudgetExceeded:
            raise
        except Exception as exc:
            raw_bound = getattr(exc, POSSIBLE_CHARGE_ATTR, 0.0)
            try:
                bound = finite_nonnegative(
                    raw_bound, name="possible charge reported by a failed runner call"
                )
            except ValueError as invalid:
                raise ValueError(
                    "runner reported a non-finite or negative possible charge"
                ) from invalid
            if bound > 0.0:
                self._tracker.n_possibly_billed_failures += 1
                self._tracker.charge_upper_bound(bound)
            raise
        # Validate every economic field before mutating any accounting. A
        # provider/runner bug must not leave a half-charged success behind.
        cost = self._valid_result_amount(result.cost, name="runner completion cost")
        failed_attempt_charge = self._valid_result_amount(
            result.failed_attempt_charge, name="runner failed-attempt charge"
        )
        if result.usage_reported:
            self._tracker.charge(cost)
        else:
            self._tracker.n_unmetered_completions += 1
            self._tracker.charge_upper_bound(cost)
        if failed_attempt_charge > 0.0:
            self._tracker.n_possibly_billed_failures += 1
            self._tracker.charge_upper_bound(failed_attempt_charge)
        return result


__all__ = ["BudgetExceeded", "BudgetTracker", "BudgetedRunner"]
