"""One field, one meaning: ``calibrated_probability`` is P(error).

The harness used to write P(correct) into the field that the replay lab,
the policy engine, the trajectory score and the calibration pipeline all
read as P(error). End to end that escalated the confident-correct cases and
auto-allowed the errors. These tests run the producer and each consumer
together, so the two halves cannot drift apart again.
"""

from __future__ import annotations

import json

import pytest

from lossbench.costs.registry import load_cost_profile
from lossbench.eval import EvalHarness
from lossbench.generate import generate_suite
from lossbench.ledger.store import AuditLedger
from lossbench.policy import PolicyEngine
from lossbench.replay.simulator import ReplayLab
from lossbench.runners.base import RunnerResult
from lossbench.schema import DecisionKind, DecisionRequest, PolicyBundle
from lossbench.scoring.tps import tps_report

RECON = load_cost_profile("reconciliation")


class _Scripted:
    """Answers from a task_id -> payload map; states the confidence it is given."""

    name = "scripted"

    def __init__(self, answers: dict[str, dict]) -> None:
        self._answers = answers

    def decide(self, prompt: str, **params) -> RunnerResult:
        return RunnerResult(
            text=json.dumps(self._answers[params["task_id"]], sort_keys=True),
            model_id=self.name,
            latency_ms=0.0,
            token_usage={},
            cost=0.0,
            raw={},
        )


def _wrong(task) -> dict:
    """A well-formed answer that fails the verifier."""
    wrong = dict(task.gold)
    wrong["verdict"] = "MATCH" if task.gold.get("verdict") != "MATCH" else "EXCEPTION"
    return wrong


def _run(confident_when_right: float, confident_when_wrong: float):
    """Every third task is answered wrongly; confidence tracks correctness."""
    tasks = generate_suite("reconciliation", seed=7, n_tasks=60)
    answers = {}
    for i, task in enumerate(tasks):
        if i % 3 == 0:
            answers[task.id] = {**_wrong(task), "confidence": confident_when_wrong}
        else:
            answers[task.id] = {**task.gold, "confidence": confident_when_right}
    results = EvalHarness(_Scripted(answers)).run_suite(tasks, trials=1, seed=0)
    return tasks, results


def test_replay_escalates_the_errors_not_the_correct_cases():
    """harness -> ledger -> ReplayLab: lowering the threshold must cut loss."""
    tasks, results = _run(confident_when_right=0.95, confident_when_wrong=0.2)
    assert sum(not r.success for r in results) == 20

    ledger = AuditLedger(":memory:")
    for result in results:
        for event in result.events:
            ledger.append(event)
    events = ledger.read_all(limit=1000)
    assert len(events) == len(tasks)

    threshold = 0.5
    escalated = [e for e in events if e.calibrated_probability >= threshold]
    errors = [e for e in events if e.observed_outcome["error"]]
    # zero correct cases are sent to review; every low-confidence error is.
    assert all(e.observed_outcome["error"] for e in escalated)
    assert {e.event_id for e in escalated} == {e.event_id for e in errors}

    policy = PolicyBundle(id="p", cost_model_id="reconciliation", escalation_threshold=1.01)
    outcome = ReplayLab(RECON).simulate(events, policy, new_threshold=threshold)
    assert outcome.before_review_load == 0.0
    assert outcome.after_review_load == pytest.approx(20 / 60, abs=1e-4)
    assert outcome.total_after < outcome.total_before
    # all that remains is the review cost of the 20 escalated cases
    assert outcome.total_after == pytest.approx(20 * RECON.escalate_cost)


def test_replay_direction_would_fail_under_the_old_meaning():
    """Negative control: feed P(correct) where P(error) belongs and the same
    replay makes things worse. This is the defect the fix removes."""
    _, results = _run(confident_when_right=0.95, confident_when_wrong=0.2)
    events = [r.events[-1] for r in results]
    inverted = [
        e.model_copy(update={"calibrated_probability": e.observed_outcome["confidence"]})
        for e in events
    ]
    policy = PolicyBundle(id="p", cost_model_id="reconciliation", escalation_threshold=1.01)
    outcome = ReplayLab(RECON).simulate(inverted, policy, new_threshold=0.5)
    assert outcome.total_after > outcome.total_before


def test_perfect_confident_agent_gets_a_low_trajectory_score():
    """TPS is lower-is-better. Confident and right must beat confident and wrong."""
    tasks = generate_suite("settlement", seed=7, n_tasks=30)
    right = EvalHarness(
        _Scripted({t.id: {**t.gold, "confidence": 0.99} for t in tasks})
    ).run_suite(tasks, trials=1, seed=0)
    wrong = EvalHarness(
        _Scripted({t.id: {**_wrong(t), "confidence": 0.99} for t in tasks})
    ).run_suite(tasks, trials=1, seed=0)
    assert all(r.success for r in right) and not any(r.success for r in wrong)
    good = tps_report([(r.events, r.success) for r in right])["mean_tps"]
    bad = tps_report([(r.events, r.success) for r in wrong])["mean_tps"]
    assert good == pytest.approx(0.0001, abs=1e-6)  # (0.99 - 1)^2
    assert bad == pytest.approx(0.9801, abs=1e-6)  # (0.99 - 0)^2
    assert good < bad


def _request(severity: str, risk_features: dict) -> DecisionRequest:
    return DecisionRequest(
        tenant_id="t1",
        task_type="reconciliation",
        trajectory_state={"severity": severity},
        proposed_action={"tool": "post"},
        risk_features=risk_features,
        available_models=[],
        policy_ref="p",
    )


@pytest.mark.parametrize("severity", ["HIGH", "CRITICAL"])
def test_policy_never_auto_allows_high_severity_with_unknown_risk(severity: str):
    """Unknown risk is not zero risk: a missing calibrated_p used to read 0.0."""
    engine = PolicyEngine(
        PolicyBundle(id="p", cost_model_id="reconciliation", escalation_threshold=0.7), RECON
    )
    response = engine.decide(_request(severity, {}))
    assert response.decision == DecisionKind.ESCALATE
    assert response.requires_human is True
    # a stated low risk on the same case is still allowed through
    assert engine.decide(_request(severity, {"calibrated_p": 0.0})).decision == DecisionKind.ALLOW


def test_harness_events_without_confidence_carry_no_risk_estimate():
    """No stated confidence -> None, never a number derived from correctness."""
    tasks = generate_suite("reconciliation", seed=7, n_tasks=9)
    results = EvalHarness(_Scripted({t.id: dict(t.gold) for t in tasks})).run_suite(
        tasks, trials=1, seed=0
    )
    for result in results:
        event = result.events[-1]
        assert event.calibrated_probability is None
        assert "calibrated_p" not in event.risk_features
        assert event.observed_outcome["confidence_source"] == "fallback"
