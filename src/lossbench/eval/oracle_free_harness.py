"""Oracle-free evaluation harness v1.

This is the successor path for the frozen ``lossbench.eval.harness`` module.
It preserves single-shot scoring semantics, and it permits recovery attempts
only after a response fails the domain's published output contract. A
well-formed answer that the domain verifier rejects ends the episode without
feedback: verdict pass/fail is answer-key information and is never sent back
to the model.

The module makes no model calls by itself; callers supply the runner. Its
explicit version stamps are intended for runconfig, leaderboard/card, and
ledger-event provenance when a future suite selects this harness.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from lossbench.cache.store import ResponseCache
from lossbench.eval.harness import (
    TrialResult,
    domain_verifier,
    is_answer,
    is_blank_completion,
)
from lossbench.generate.prompt import OUTPUT_SCHEMAS
from lossbench.runners.base import ModelRunner, RunnerResult
from lossbench.runners.budget import BudgetExceeded
from lossbench.schema import DecisionEvent, DecisionKind, Task
from lossbench.util.strict_json import strict_json_loads

HARNESS_ID = "lossbench.eval.oracle-free"
HARNESS_REVISION = "v1"
HARNESS_VERSION = f"{HARNESS_ID}.{HARNESS_REVISION}"

REGIME_SINGLE_SHOT: Literal["single_shot"] = "single_shot"
REGIME_SCHEMA_RECOVERY: Literal["schema_recovery"] = "schema_recovery"
Regime = Literal["single_shot", "schema_recovery"]

_EPOCH = datetime(2026, 1, 1, tzinfo=UTC)

# The fields the domain verifier itself consumes. ``confidence`` is declared
# by the prompt but optional for scoring, so it is validated when present
# rather than required.
_REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "reconciliation": ("verdict", "exception_type"),
    "payment_repair": ("verdict", "exception_type", "repair_safe", "repair"),
    "settlement": ("verdict", "exception_type", "exposure_class"),
}

_FORBIDDEN_FEEDBACK_MARKERS = (
    "verifier",
    "gold",
    "answer key",
    "correct outcome",
    "expected outcome",
    "correct answer",
    "correctness",
    "expected answer",
    "did not pass",
    "failed verification",
    "pass/fail",
    "pass or fail",
    "wrong answer",
    "incorrect answer",
    "answer was wrong",
    "answer was incorrect",
)


@dataclass(frozen=True)
class ContractViolation:
    """A production-visible output-contract failure.

    ``model_feedback`` names the malformed field/class only. It deliberately
    contains no task-specific expected value and no statement that the domain
    verifier accepted or rejected anything.
    """

    code: str
    field: str | None
    model_feedback: str


@dataclass
class OracleFreeTrialResult(TrialResult):
    """Trial outcome plus the regime stamps future artifacts must carry."""

    harness_id: str = HARNESS_ID
    harness_revision: str = HARNESS_REVISION
    max_steps: int = 1
    regime: Regime = REGIME_SINGLE_SHOT
    contract_feedback_codes: tuple[str, ...] = ()
    steps_executed: int = 1


def regime_for_max_steps(max_steps: int) -> Regime:
    """The only regimes this harness can produce.

    ``max_steps=1`` is the clean scored single-shot regime. ``max_steps>1``
    is schema recovery: a retry may carry only the published output-contract
    violation, never domain-verifier information.
    """

    if isinstance(max_steps, bool) or not isinstance(max_steps, int):
        raise TypeError("max_steps must be an integer")
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")
    return REGIME_SINGLE_SHOT if max_steps == 1 else REGIME_SCHEMA_RECOVERY


def harness_metadata(max_steps: int) -> dict[str, Any]:
    """Stable artifact/runconfig stamp for a run configured with this harness."""

    return {
        "harness_id": HARNESS_ID,
        "harness_revision": HARNESS_REVISION,
        "harness_version": HARNESS_VERSION,
        "max_steps": max_steps,
        "task_regime": regime_for_max_steps(max_steps),
        "feedback_scope": "published_output_contract_only",
        "oracle_feedback": False,
    }


def validate_output_contract(
    task: Task,
    outcome: Mapping[str, Any],
    *,
    output_schemas: Mapping[str, Mapping[str, tuple[str, ...] | None]] | None = None,
    required_fields: Mapping[str, tuple[str, ...]] | None = None,
) -> ContractViolation | None:
    """Validate the fields a production parser/schema check can legitimately know.

    The validator checks required-key presence, declared enum membership, and
    primitive types against ``generate.prompt.OUTPUT_SCHEMAS`` (or an
    explicitly injected schema for a future domain). It does not compare any
    value to ``task.gold`` and does not call a domain verifier.
    """

    schemas = OUTPUT_SCHEMAS if output_schemas is None else output_schemas
    schema = schemas.get(task.domain)
    if schema is None:
        return ContractViolation(
            "unsupported_output_contract",
            None,
            "the task domain has no registered output contract for this harness",
        )

    required_map = _REQUIRED_FIELDS if required_fields is None else required_fields
    required = required_map.get(task.domain)
    if required is None:
        return ContractViolation(
            "unsupported_required_fields",
            None,
            "the task domain has no registered required-field contract for this harness",
        )
    missing = [key for key in required if key not in outcome]
    if missing:
        key = missing[0]
        return ContractViolation(
            "missing_required_field",
            key,
            f"the response object is missing required field {key!r}",
        )

    unknown = sorted(key for key in outcome if key not in schema)
    if unknown:
        return ContractViolation(
            "unknown_response_field",
            unknown[0],
            f"the response object contains undeclared field {unknown[0]!r}",
        )

    for key, allowed in schema.items():
        if key not in outcome:
            continue
        value = outcome[key]
        if value is None:
            continue
        if allowed is not None:
            if not isinstance(value, str) or value not in allowed:
                return ContractViolation(
                    "invalid_declared_value",
                    key,
                    f"field {key!r} is not one of the declared values or null",
                )
            continue
        if key == "confidence":
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or not 0.0 <= float(value) <= 1.0
            ):
                return ContractViolation(
                    "invalid_field_type",
                    key,
                    "field 'confidence' must be a number from 0 to 1 or null",
                )
        elif key == "repair_safe":
            if not isinstance(value, bool):
                return ContractViolation(
                    "invalid_field_type",
                    key,
                    "field 'repair_safe' must be true, false, or null",
                )
        elif not isinstance(value, str):
            return ContractViolation(
                "invalid_field_type",
                key,
                f"field {key!r} must be a declared string value or null",
            )
    return None


def feedback_prompt(task: Task, violation: ContractViolation) -> str:
    """Build the only recovery prompt this harness may send.

    The text is intentionally generic and contains no prior-answer value, no
    domain-verifier name, no task.gold content, and no semantic verdict. It
    says only that the published output contract rejected the response shape.
    """

    notice = (
        "The previous response for task "
        f"'{task.id}' failed output-contract validation "
        f"({violation.code}): {violation.model_feedback}. "
        "Return one JSON object that satisfies the published contract. "
        "This notice reports contract validation only.\n\n"
    )
    lowered = notice.lower()
    leaked = [marker for marker in _FORBIDDEN_FEEDBACK_MARKERS if marker in lowered]
    if leaked:
        raise AssertionError(f"oracle-free feedback contains forbidden text: {leaked}")
    return notice + task.prompt


def parse_exact_contract_object(text: str) -> dict[str, Any] | None:
    """Parse the strict published raw-output contract, or return None.

    Unlike the frozen legacy extraction parser, this admits no prose, Markdown
    fencing, trailing text, or additional JSON values. Duplicate object keys
    are malformed as well: silently retaining the last key would make the
    measured object depend on a parser differential.
    """

    try:
        value = strict_json_loads(text)
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


class OracleFreeEvalHarness:
    """Run tasks with optional output-contract recovery and no oracle feedback.

    ``max_steps`` bounds total model calls. A parse failure, empty completion,
    missing/undeclared field, invalid declared value, or invalid primitive
    field type may be retried with contract feedback. A provider exception is
    still a provider failure and ends the trial. A contract-valid completion
    is scored once by the domain verifier; semantic failure is final and is
    not disclosed to the model.
    """

    def __init__(
        self,
        runner: ModelRunner,
        cache: ResponseCache | None = None,
        max_steps: int = 1,
        *,
        output_schemas: Mapping[str, Mapping[str, tuple[str, ...] | None]] | None = None,
        required_fields: Mapping[str, tuple[str, ...]] | None = None,
    ) -> None:
        self.regime = regime_for_max_steps(max_steps)
        self.runner = runner
        self.cache = cache
        self.max_steps = max_steps
        self._output_schemas = OUTPUT_SCHEMAS if output_schemas is None else output_schemas
        self._required_fields = _REQUIRED_FIELDS if required_fields is None else required_fields

    def run_task(self, task: Task, seed: int = 0) -> OracleFreeTrialResult:
        """Run one episode and stamp the harness/regime on every event."""

        if (
            task.domain not in self._output_schemas
            or task.domain not in self._required_fields
        ):
            raise ValueError(
                f"oracle-free harness {HARNESS_VERSION} has no output contract "
                f"for domain {task.domain!r}"
            )
        start = time.perf_counter()
        input_hash = _sha256(_canonical_json(task.initial_state))
        events: list[DecisionEvent] = []
        prompt = task.prompt
        feedback_codes: list[str] = []
        success = False
        parse_ok = False
        errored = False
        answered = False
        steps_executed = 0

        for step in range(self.max_steps):
            prompt_hash = _sha256(prompt)
            params = {
                "task_id": task.id,
                "step": step,
                "regime_schema": "lossbench-run-regime-v1",
                "harness_id": HARNESS_ID,
                "harness_revision": HARNESS_REVISION,
                "harness_version": HARNESS_VERSION,
                "max_steps": self.max_steps,
                "task_regime": self.regime,
                "feedback_scope": "published_output_contract_only",
                "oracle_feedback": False,
                "pass1_eligible": self.regime == REGIME_SINGLE_SHOT,
                "headline_eligible": self.regime == REGIME_SINGLE_SHOT,
            }
            try:
                result = self._decide(task, prompt, prompt_hash, params, seed, input_hash)
            except BudgetExceeded:
                raise
            except Exception:  # noqa: BLE001 - provider failures end this trial only
                errored = True
                break
            steps_executed = step + 1
            blank = is_blank_completion(result.text)
            parsed = None if blank else parse_exact_contract_object(result.text or "")
            parse_ok = parsed is not None
            outcome = parsed if parsed is not None else {}
            violation: ContractViolation | None
            if blank:
                violation = ContractViolation(
                    "empty_completion",
                    None,
                    "the response contained no JSON object",
                )
            elif parsed is None:
                violation = ContractViolation(
                    "unparseable_json",
                    None,
                    "the response was not exactly one parseable JSON object",
                )
            else:
                violation = validate_output_contract(
                    task,
                    parsed,
                    output_schemas=self._output_schemas,
                    required_fields=self._required_fields,
                )

            answered = is_answer(parsed)
            if violation is not None:
                matched = False
                # Blank/null content is a provider no-answer failure (D008), not
                # a repairable answer shape. It ends this trial without feedback
                # even when the configured episode has recovery steps left.
                can_retry = step + 1 < self.max_steps and not blank
                if can_retry:
                    feedback_codes.append(violation.code)
                events.append(
                    self._build_event(
                        task,
                        result,
                        prompt_hash,
                        input_hash,
                        seed,
                        step,
                        outcome,
                        matched=False,
                        is_final=blank or not can_retry,
                        violation=violation,
                    )
                )
                if blank:
                    errored = True
                    break
                if not can_retry:
                    break
                prompt = feedback_prompt(task, violation)
                continue

            matched = domain_verifier(task, outcome)
            success = matched
            answered = True
            events.append(
                self._build_event(
                    task,
                    result,
                    prompt_hash,
                    input_hash,
                    seed,
                    step,
                    outcome,
                    matched=matched,
                    is_final=True,
                    violation=None,
                )
            )
            # A semantic verifier failure is scored, then the episode stops.
            # There is no production-visible reason to tell the model that the
            # answer key rejected a syntactically valid answer.
            break

        duration_ms = (time.perf_counter() - start) * 1000.0
        return OracleFreeTrialResult(
            task_id=task.id,
            model_id=self.runner.name,
            success=success,
            events=events,
            duration_ms=duration_ms,
            cost=sum(event.model_cost for event in events),
            parse_ok=parse_ok,
            errored=errored,
            answered=answered,
            max_steps=self.max_steps,
            regime=self.regime,
            contract_feedback_codes=tuple(feedback_codes),
            steps_executed=steps_executed,
        )

    def run_suite(
        self, tasks: Sequence[Task], trials: int = 3, seed: int = 0
    ) -> list[OracleFreeTrialResult]:
        """Run independent task-major trials with the same seed rule as v1."""

        results: list[OracleFreeTrialResult] = []
        for task in tasks:
            for trial in range(trials):
                results.append(self.run_task(task, seed=seed + trial))
        return results

    def _decide(
        self,
        task: Task,
        prompt: str,
        prompt_hash: str,
        params: dict[str, Any],
        seed: int,
        input_hash: str,
    ) -> RunnerResult:
        if self.cache is None:
            return self.runner.decide(prompt, **params, seed=seed)
        key = self.cache.cache_key(
            self.runner.name, prompt_hash, params, seed, input_hash
        )
        cached = self.cache.get(key)
        if cached is not None:
            return RunnerResult(
                text=cached,
                model_id=self.runner.name,
                latency_ms=0.0,
                token_usage={
                    "prompt_tokens": max(1, len(prompt.split())),
                    "completion_tokens": max(1, len(cached.split())),
                },
                cost=0.0,
                raw={},
            )
        result = self.runner.decide(prompt, **params, seed=seed)
        if isinstance(result.text, str):
            self.cache.put(key, result.text)
        return result

    def _build_event(
        self,
        task: Task,
        result: RunnerResult,
        prompt_hash: str,
        input_hash: str,
        seed: int,
        step: int,
        outcome: dict[str, Any],
        *,
        matched: bool,
        is_final: bool,
        violation: ContractViolation | None,
    ) -> DecisionEvent:
        timestamp = _EPOCH + timedelta(seconds=(abs(seed) % (1 << 24)) * 60 + step)
        confidence = _model_confidence(outcome)
        p_error = None if confidence is None else 1.0 - confidence
        enriched = dict(outcome)
        enriched["severity"] = task.severity.value
        enriched["confidence"] = confidence
        enriched["confidence_source"] = "model" if confidence is not None else "fallback"
        enriched["harness_feedback_code"] = None if violation is None else violation.code
        enriched["harness_feedback_field"] = None if violation is None else violation.field
        enriched["regime_schema"] = "lossbench-run-regime-v1"
        enriched["harness_id"] = HARNESS_ID
        enriched["harness_revision"] = HARNESS_REVISION
        enriched["harness_version"] = HARNESS_VERSION
        enriched["max_steps"] = self.max_steps
        enriched["task_regime"] = self.regime
        enriched["feedback_scope"] = "published_output_contract_only"
        enriched["oracle_feedback"] = False
        enriched["pass1_eligible"] = self.regime == REGIME_SINGLE_SHOT
        enriched["headline_eligible"] = self.regime == REGIME_SINGLE_SHOT
        enriched["measurement_status"] = "current"
        if is_final:
            enriched["error"] = not matched
        return DecisionEvent(
            event_id=f"evt-{HARNESS_ID}-{result.model_id}-{task.id}-{seed}-{step}",
            trace_id=f"trace-{HARNESS_ID}-{result.model_id}-{task.id}-{seed}",
            trajectory_id=f"traj-{HARNESS_ID}-{result.model_id}-{task.id}-{seed}",
            task_id=task.id,
            timestamp=timestamp,
            created_at=timestamp,
            input_snapshot_hash=input_hash,
            prompt_hash=prompt_hash,
            model_id=result.model_id,
            harness_id=HARNESS_ID,
            harness_revision=HARNESS_REVISION,
            decision=DecisionKind.ALLOW if is_final else DecisionKind.VERIFY,
            observed_outcome=enriched,
            risk_features={} if p_error is None else {"calibrated_p": p_error},
            calibrated_probability=p_error,
            policy_id=task.policy_id,
            cost_model_id=task.cost_model_ref,
            token_usage=dict(result.token_usage),
            latency_ms=result.latency_ms,
            model_cost=result.cost,
        )


def _model_confidence(outcome: Mapping[str, Any]) -> float | None:
    """Model-stated P(correct), or None when absent/malformed."""

    raw = outcome.get("confidence")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    value = float(raw)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        return None
    return value


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


__all__ = [
    "HARNESS_ID",
    "HARNESS_REVISION",
    "HARNESS_VERSION",
    "REGIME_SCHEMA_RECOVERY",
    "REGIME_SINGLE_SHOT",
    "ContractViolation",
    "parse_exact_contract_object",
    "OracleFreeEvalHarness",
    "OracleFreeTrialResult",
    "feedback_prompt",
    "harness_metadata",
    "regime_for_max_steps",
    "validate_output_contract",
]
