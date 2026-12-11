"""Oracle-free harness v1: recovery can report only contract failures."""

import ast
import inspect
import json

import pytest

import lossbench.eval.oracle_free_harness as oracle_free
from lossbench.eval.harness import summarize_suite
from lossbench.eval.oracle_free_harness import (
    HARNESS_ID,
    HARNESS_REVISION,
    HARNESS_VERSION,
    REGIME_SCHEMA_RECOVERY,
    REGIME_SINGLE_SHOT,
    ContractViolation,
    OracleFreeEvalHarness,
    feedback_prompt,
    harness_metadata,
    regime_for_max_steps,
    validate_output_contract,
)
from lossbench.generate import generate_suite
from lossbench.runners.base import RunnerResult
from lossbench.schema import DecisionKind, Severity, Task


class ScriptedRunner:
    def __init__(self, texts: list[str | None]) -> None:
        self.name = "scripted"
        self.texts = list(texts)
        self.prompts: list[str] = []
        self.calls = 0

    def decide(self, prompt: str, **params) -> RunnerResult:
        self.calls += 1
        self.prompts.append(prompt)
        text = self.texts.pop(0) if self.texts else json.dumps({"verdict": "MATCH"})
        return RunnerResult(
            text=text,
            model_id=self.name,
            latency_ms=0.0,
            token_usage={"prompt_tokens": 1, "completion_tokens": 1},
            cost=0.0,
        )


def _task() -> Task:
    return generate_suite("reconciliation", seed=17, n_tasks=1)[0]


def _gold(task: Task) -> str:
    return json.dumps({**task.gold, "confidence": 0.7}, sort_keys=True)


def test_schema_recovery_feedback_never_mentions_verifier_or_answer_key() -> None:
    task = _task()
    runner = ScriptedRunner(["not JSON at all", _gold(task)])
    result = OracleFreeEvalHarness(runner, max_steps=3).run_task(task, seed=4)

    assert result.success
    assert result.regime == REGIME_SCHEMA_RECOVERY
    assert result.contract_feedback_codes == ("unparseable_json",)
    assert result.steps_executed == 2
    assert len(result.events) == 2
    assert result.events[0].decision == DecisionKind.VERIFY
    assert result.events[0].harness_id == HARNESS_ID
    assert result.events[0].harness_revision == HARNESS_REVISION
    assert result.events[0].observed_outcome is not None
    assert result.events[0].observed_outcome["harness_feedback_code"] == "unparseable_json"
    assert result.events[1].decision == DecisionKind.ALLOW

    retry_notice = runner.prompts[1].removesuffix(task.prompt)
    assert "failed output-contract validation" in retry_notice
    assert "unparseable_json" in retry_notice
    assert "contract validation only" in retry_notice
    for forbidden in (
        "verifier",
        "gold",
        "answer key",
        "correct outcome",
        "correctness",
        "expected outcome",
        "did not pass",
        "failed verification",
        "pass/fail",
        "pass or fail",
        "wrong answer",
        "incorrect answer",
        "answer was wrong",
        "answer was incorrect",
    ):
        assert forbidden not in retry_notice.lower()
    assert runner.prompts[0] == task.prompt
    assert runner.prompts[1].endswith(task.prompt)


def test_contract_valid_wrong_answer_gets_no_oracle_retry() -> None:
    task = _task()
    assert task.gold["verdict"] == "EXCEPTION"
    # Structurally valid but semantically wrong. A production system cannot
    # know it is wrong without reading the answer key, so no retry is legal.
    wrong = json.dumps(
        {"verdict": "MATCH", "exception_type": None, "confidence": 0.9},
        sort_keys=True,
    )
    runner = ScriptedRunner([wrong, _gold(task)])
    result = OracleFreeEvalHarness(runner, max_steps=4).run_task(task, seed=0)

    assert runner.calls == 1
    assert runner.prompts == [task.prompt]
    assert not result.success
    assert result.answered
    assert result.contract_feedback_codes == ()
    assert result.steps_executed == 1
    assert len(result.events) == 1
    assert result.events[0].decision == DecisionKind.ALLOW
    assert result.events[0].observed_outcome is not None
    assert result.events[0].observed_outcome["harness_feedback_code"] is None


def test_invalid_declared_value_can_be_retried_without_expected_value() -> None:
    task = _task()
    invalid = json.dumps(
        {"verdict": "PROBABLY", "exception_type": None, "confidence": 0.5}
    )
    runner = ScriptedRunner([invalid, _gold(task)])
    result = OracleFreeEvalHarness(runner, max_steps=2).run_task(task)

    assert result.success
    assert result.contract_feedback_codes == ("invalid_declared_value",)
    retry_notice = runner.prompts[1].removesuffix(task.prompt)
    assert "field 'verdict'" in retry_notice
    assert task.gold["verdict"] not in retry_notice
    assert "EXCEPTION" not in retry_notice.split("INPUT:", 1)[0]


def test_single_shot_regime_stamps_and_never_retries_contract_failure() -> None:
    task = _task()
    runner = ScriptedRunner(["not JSON", _gold(task)])
    result = OracleFreeEvalHarness(runner, max_steps=1).run_task(task)

    assert runner.calls == 1
    assert not result.success
    assert not result.answered
    assert result.regime == REGIME_SINGLE_SHOT
    assert result.contract_feedback_codes == ()
    metadata = harness_metadata(1)
    assert metadata == {
        "harness_id": HARNESS_ID,
        "harness_revision": HARNESS_REVISION,
        "harness_version": HARNESS_VERSION,
        "max_steps": 1,
        "task_regime": REGIME_SINGLE_SHOT,
        "feedback_scope": "published_output_contract_only",
        "oracle_feedback": False,
    }


def test_contract_validator_uses_declared_schema_not_gold() -> None:
    task = _task()
    assert validate_output_contract(task, task.gold) is None
    missing = dict(task.gold)
    missing.pop("verdict")
    violation = validate_output_contract(task, missing)
    assert violation == ContractViolation(
        "missing_required_field",
        "verdict",
        "the response object is missing required field 'verdict'",
    )
    extra = {**task.gold, "rationale": "because"}
    assert validate_output_contract(task, extra).code == "unknown_response_field"


def test_result_shape_still_summarizes_like_a_trial_result() -> None:
    task = _task()
    runner = ScriptedRunner([_gold(task)])
    results = OracleFreeEvalHarness(runner).run_suite([task], trials=2, seed=8)
    summary = summarize_suite(results)

    assert summary["tasks"] == 1
    assert summary["trials"] == 2
    assert summary["pass_at_1"] == 1.0
    assert summary["parse_rate"] == 1.0
    assert summary["error_rate"] == 0.0


def test_regime_validation_and_feedback_notice_guard() -> None:
    assert regime_for_max_steps(1) == REGIME_SINGLE_SHOT
    assert regime_for_max_steps(2) == REGIME_SCHEMA_RECOVERY
    with pytest.raises(ValueError):
        regime_for_max_steps(0)
    with pytest.raises(TypeError):
        regime_for_max_steps(True)

    task = _task()
    violation = ContractViolation(
        "invalid_field_type", "confidence", "field 'confidence' must be a number"
    )
    prompt = feedback_prompt(task, violation)
    assert prompt.endswith(task.prompt)


def test_domain_without_a_declared_contract_fails_before_model_call() -> None:
    task = Task(
        id="new-domain",
        domain="new_domain",
        prompt="answer",
        policy_id="policy",
        gold={"verdict": "MATCH"},
        severity=Severity.LOW,
        verifier="verifier_reconciliation",
        cost_model_ref="cost",
        seed=1,
    )
    runner = ScriptedRunner([json.dumps({"verdict": "MATCH"})])

    with pytest.raises(ValueError, match="no output contract"):
        OracleFreeEvalHarness(runner).run_task(task)
    assert runner.calls == 0


def test_contract_feedback_construction_never_reads_gold_or_verifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Static shape plus dynamic ordering: scoring stays after a valid reply."""

    for fn in (validate_output_contract, feedback_prompt):
        tree = ast.parse(inspect.getsource(fn))
        assert not any(
            isinstance(node, ast.Attribute) and node.attr == "gold"
            for node in ast.walk(tree)
        )
        assert not any(
            isinstance(node, ast.Name) and node.id == "domain_verifier"
            for node in ast.walk(tree)
        )

    task = _task()
    verifier_calls: list[Task] = []
    real_verifier = oracle_free.domain_verifier

    def watched_verifier(task_arg: Task, outcome: dict) -> bool:
        verifier_calls.append(task_arg)
        return real_verifier(task_arg, outcome)

    monkeypatch.setattr(oracle_free, "domain_verifier", watched_verifier)

    class NoEarlyVerifierRunner:
        name = "no-early-verifier"

        def __init__(self) -> None:
            self.prompts: list[str] = []

        def decide(self, prompt: str, **params) -> RunnerResult:
            self.prompts.append(prompt)
            assert verifier_calls == []
            text = (
                "not JSON"
                if len(self.prompts) == 1
                else _gold(task)
            )
            return RunnerResult(
                text=text,
                model_id=self.name,
                latency_ms=0.0,
                token_usage={},
                cost=0.0,
            )

    runner = NoEarlyVerifierRunner()
    result = OracleFreeEvalHarness(runner, max_steps=2).run_task(task)

    assert result.success
    assert len(runner.prompts) == 2
    assert verifier_calls == [task]


def test_oracle_free_event_and_result_provenance_is_exact() -> None:
    task = _task()
    runner = ScriptedRunner([_gold(task)])
    result = OracleFreeEvalHarness(runner, max_steps=1).run_task(task, seed=2)

    assert result.max_steps == 1
    assert result.regime == REGIME_SINGLE_SHOT
    assert result.steps_executed == 1
    outcome = result.events[0].observed_outcome
    assert outcome is not None
    assert outcome["regime_schema"] == "lossbench-run-regime-v1"
    assert outcome["harness_id"] == HARNESS_ID
    assert outcome["harness_revision"] == HARNESS_REVISION
    assert outcome["harness_version"] == HARNESS_VERSION
    assert outcome["max_steps"] == 1
    assert outcome["task_regime"] == REGIME_SINGLE_SHOT
    assert outcome["feedback_scope"] == "published_output_contract_only"
    assert outcome["oracle_feedback"] is False
    assert outcome["pass1_eligible"] is True
    assert outcome["headline_eligible"] is True
    assert outcome["measurement_status"] == "current"
    assert result.events[0].harness_id == HARNESS_ID
    assert result.events[0].harness_revision == HARNESS_REVISION
