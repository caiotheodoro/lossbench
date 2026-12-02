"""Retry wrapper for transient gateway failures.

A benchmark run is thousands of sequential calls over hours. Without this a
single upstream timeout ends the run and discards every result collected so
far. Retries cover the transient case; a call that still fails is raised so
the harness can record it as an error rather than as a model mistake.

Not every failure is retried (docs/DECISIONS.md D007). An exception that
carries ``lossbench_retryable = False`` is raised at once: the runner that
raised it knows the endpoint already answered, or that it rejected the
request in a way a second attempt repeats. An exception without the
attribute is retried, as before.

Failed attempts may have been billed. Each exception can carry an upper
bound on that (``lossbench_possible_charge_usd``). The bounds of the failed
attempts are summed and passed on: on the exception finally raised, or on
``RunnerResult.failed_attempt_charge`` when a later attempt succeeds.
"""

from __future__ import annotations

import time

from lossbench.runners.base import (
    POSSIBLE_CHARGE_ATTR,
    RETRYABLE_ATTR,
    ModelRunner,
    RunnerResult,
    possible_charge,
)

DEFAULT_ATTEMPTS = 3
DEFAULT_BACKOFF_SECONDS = 2.0


class RetryingRunner:
    """Retry a runner on a retryable exception, with linear backoff."""

    def __init__(
        self,
        runner: ModelRunner,
        attempts: int = DEFAULT_ATTEMPTS,
        backoff_seconds: float = DEFAULT_BACKOFF_SECONDS,
    ) -> None:
        if attempts < 1:
            raise ValueError("attempts must be at least 1")
        self._runner = runner
        self._attempts = attempts
        self._backoff = backoff_seconds

    @property
    def name(self) -> str:
        return self._runner.name

    def decide(self, prompt: str, **params) -> RunnerResult:
        """Call the wrapped runner, retrying transient failures.

        Re-raises the last exception once the attempt budget is spent, so a
        genuinely unreachable endpoint stays visible instead of turning into
        a silent zero.
        """
        last: Exception | None = None
        charged = 0.0
        for attempt in range(self._attempts):
            try:
                result = self._runner.decide(prompt, **params)
            except Exception as exc:  # noqa: BLE001 - retryable unless the runner says not
                last = exc
                charged += possible_charge(exc)
                if getattr(exc, RETRYABLE_ATTR, True) is False:
                    break
                if attempt + 1 < self._attempts and self._backoff > 0:
                    time.sleep(self._backoff * (attempt + 1))
            else:
                result.failed_attempt_charge += charged
                return result
        setattr(last, POSSIBLE_CHARGE_ATTR, charged)
        raise last  # type: ignore[misc]


__all__ = ["DEFAULT_ATTEMPTS", "DEFAULT_BACKOFF_SECONDS", "RetryingRunner"]
