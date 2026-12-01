"""``calibrated_probability`` is P(error) and None is "no estimate", in every
consumer and adapter, not only the harness, policy engine, replay and TPS.

Each test below pins one module that used to read the field another way:
the feature extractor (named it ``confidence``, None -> 0.0), the replay lab
(never escalated a None, unlike the policy engine), the LangGraph adapter
(defaulted a missing value to 0.0 and stored ``response.confidence``), the
dsh plugin (passed out-of-range values through) and the drift monitor
(None -> 0.5).
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from lossbench.adapters import LossGuardMiddleware
from lossbench.adapters.dsh import DshPluginBridge
from lossbench.costs.registry import load_cost_profile
from lossbench.drift import DriftMonitor, realized_ece
from lossbench.policy import PolicyEngine
from lossbench.record import TrajectoryRecorder
from lossbench.replay.simulator import ReplayLab
from lossbench.schema import (
    DecisionEvent,
    DecisionKind,
    DecisionRequest,
    PolicyBundle,
    Severity,
    p_error_or_none,
)

RECON = load_cost_profile("reconciliation")


def _event(event_id, p, severity=Severity.LOW, error=None, loss=1.0) -> DecisionEvent:
    outcome: dict = {"severity": severity.value}
    if error is not None:
        outcome["error"] = error
    return DecisionEvent(
        event_id=event_id,
        trace_id="t",
        trajectory_id="tr",
        task_id="task",
        timestamp=datetime(2026, 8, 1),
        input_snapshot_hash="i",
        prompt_hash="p",
        model_id="m",
        calibrated_probability=p,
        expected_loss=loss,
        observed_outcome=outcome,
        decision=DecisionKind.ALLOW,
        policy_id="pol",
        cost_model_id="reconciliation",
    )


def _engine(threshold: float = 0.7) -> PolicyEngine:
    bundle = PolicyBundle(id="pol", cost_model_id=RECON.id, escalation_threshold=threshold)
    return PolicyEngine(bundle, RECON)


# --- the shared rule ---------------------------------------------------------


@pytest.mark.parametrize("value", [None, "0.3", True, False, float("nan"), -0.01, 1.01, [0.2]])
def test_p_error_or_none_rejects_unusable_values(value):
    assert p_error_or_none(value) is None


@pytest.mark.parametrize("value", [0, 0.0, 0.25, 1, 1.0])
def test_p_error_or_none_keeps_probabilities(value):
    assert p_error_or_none(value) == float(value)


# --- replay ------------------------------------------------------------------


@pytest.mark.parametrize("severity", list(Severity))
def test_replay_treats_unknown_risk_exactly_as_the_policy_engine_does(severity):
    """One event with no P(error): the replay's review decision must equal
    the engine's decision for the same severity, at any threshold."""
    event = _event("e", None, severity=severity, error=True)
    policy = PolicyBundle(id="pol", cost_model_id=RECON.id, escalation_threshold=0.9)
    engine_escalates = (
        PolicyEngine(policy, RECON)
        .decide(
            DecisionRequest(
                tenant_id="default",
                task_type="t",
                trajectory_state={"severity": severity.value},
                proposed_action={"tool": "post"},
                risk_features={},
                policy_ref="pol",
            )
        )
        .decision
        is DecisionKind.ESCALATE
    )
    assert engine_escalates == (severity in (Severity.HIGH, Severity.CRITICAL))
    for threshold in (0.0, 0.5, 1.0):
        outcome = ReplayLab(RECON).simulate([event], policy, threshold)
        assert (outcome.after_review_load == 1.0) is engine_escalates
        expected = RECON.escalate_cost if engine_escalates else RECON.cost(severity)
        assert outcome.after_loss == pytest.approx(expected)


# --- LangGraph adapter -------------------------------------------------------


def test_langgraph_missing_p_error_is_unknown_not_zero():
    recorder = TrajectoryRecorder()
    middleware = LossGuardMiddleware(_engine(), recorder=recorder)
    request = middleware.to_request({"model": "m", "messages": ["x"]})
    assert "calibrated_p" not in request.risk_features  # was 0.0

    middleware.before_model(
        {"model": "m", "messages": ["x"], "trajectory_state": {"severity": "HIGH"}}
    )
    (event,) = recorder.flush()
    # Unknown risk on a HIGH case is escalated; it used to be allowed at p=0.
    assert event.decision is DecisionKind.ESCALATE
    assert event.calibrated_probability is None
    assert "calibrated_p" not in event.risk_features


def test_langgraph_records_the_p_error_it_was_given():
    recorder = TrajectoryRecorder()
    middleware = LossGuardMiddleware(_engine(threshold=0.3), recorder=recorder)
    middleware.before_model({"model": "m", "messages": ["x"], "calibrated_p": 0.9})
    (event,) = recorder.flush()
    assert event.decision is DecisionKind.ESCALATE
    assert event.calibrated_probability == 0.9  # was response.confidence, i.e. None
    assert event.risk_features["calibrated_p"] == 0.9


@pytest.mark.parametrize("bad", [1.7, -0.2, float("nan"), "0.4", True])
def test_langgraph_unusable_p_error_is_unknown(bad):
    request = LossGuardMiddleware(_engine()).to_request({"model": "m", "calibrated_p": bad})
    assert "calibrated_p" not in request.risk_features


# --- dsh plugin --------------------------------------------------------------


def test_dsh_missing_p_error_escalates_high_severity_and_records_none():
    recorder = TrajectoryRecorder()
    bridge = DshPluginBridge(_engine(), recorder)
    envelope = bridge.on_before_tool("post", {"severity": "CRITICAL", "trajectory_id": "tj"})
    assert envelope["action"] == "escalate"
    (event,) = recorder.trajectory_events("tj")
    assert event.calibrated_probability is None
    assert "calibrated_p" not in event.risk_features


@pytest.mark.parametrize("bad", [1.7, -0.2, float("nan")])
def test_dsh_out_of_range_p_error_is_unknown(bad):
    recorder = TrajectoryRecorder()
    bridge = DshPluginBridge(_engine(), recorder)
    envelope = bridge.on_before_tool(
        "post", {"severity": "HIGH", "calibrated_p": bad, "trajectory_id": "tj"}
    )
    # A negative "probability" used to reach the engine as a number and the
    # HIGH case was allowed; it is now unknown risk and escalates.
    assert envelope["action"] == "escalate"
    (event,) = recorder.trajectory_events("tj")
    assert event.calibrated_probability is None
    assert "calibrated_p" not in event.risk_features


def test_dsh_valid_p_error_passes_through_unchanged():
    recorder = TrajectoryRecorder()
    bridge = DshPluginBridge(_engine(), recorder)
    envelope = bridge.on_before_tool("read", {"calibrated_p": 0.2, "trajectory_id": "tj"})
    assert envelope["action"] == "continue"
    (event,) = recorder.trajectory_events("tj")
    assert event.calibrated_probability == 0.2
    assert event.risk_features["calibrated_p"] == 0.2


# --- drift monitor -----------------------------------------------------------


def test_realized_ece_ignores_events_with_no_estimate():
    labelled = [_event(f"a{i}", 1.0 if i % 2 else 0.0, error=bool(i % 2)) for i in range(20)]
    unknown = [_event(f"u{i}", None, error=True) for i in range(20)]
    assert realized_ece(labelled) == pytest.approx(0.0)
    # Entered as 0.5, the twenty unknowns would add 0.25 of ECE.
    assert realized_ece(labelled + unknown) == pytest.approx(0.0)


def test_drift_ks_uses_only_real_estimates():
    """Same P(error) distribution on both sides; half the window has no
    estimate. Filling the gaps with 0.5 used to fake a distribution shift."""
    rng = np.random.default_rng(5)
    values = rng.uniform(0.05, 0.15, 400).tolist()
    baseline = [_event(f"b{i}", p) for i, p in enumerate(values)]
    window = [_event(f"w{i}", p) for i, p in enumerate(values)]
    window += [_event(f"n{i}", None) for i in range(400)]
    monitor = DriftMonitor()
    monitor.fit_baseline(baseline)
    reports = {r.feature: r for r in monitor.detect(window)}
    assert reports["calibrated_p"].alert is False
    assert reports["calibrated_p"].p_value == 1.0
    # The gap is reported as what it is: estimates went missing.
    missing = reports["calibrated_p_missing"]
    assert missing.statistic == pytest.approx(0.5)
    assert missing.alert is True and missing.direction == "recalibrate"
    assert monitor.recalibration_needed(list(reports.values())) is True


def test_drift_without_any_estimate_reports_no_ks_and_no_ece():
    baseline = [_event(f"b{i}", None, error=bool(i % 2)) for i in range(50)]
    window = [_event(f"w{i}", None, error=bool(i % 2)) for i in range(50)]
    monitor = DriftMonitor()
    monitor.fit_baseline(baseline)
    features = [r.feature for r in monitor.detect(window)]
    # Nothing to compare: no KS verdict and no ECE delta are invented.
    assert features == ["expected_loss_distribution", "calibrated_p_missing"]


def test_drift_reports_are_unchanged_when_every_event_has_an_estimate():
    events = [_event(f"e{i}", 0.1 + 0.001 * i, error=False) for i in range(100)]
    monitor = DriftMonitor()
    monitor.fit_baseline(events)
    assert [r.feature for r in monitor.detect(events)] == [
        "expected_loss_distribution",
        "calibrated_p",
        "realized_ece",
    ]


# --- calibration pipeline ----------------------------------------------------


def test_calibration_pipeline_excludes_events_with_no_estimate_from_the_fit():
    """The pipeline's docstring promised this; the extractor's 0.0 default
    made every event look as if it had an estimate, so it was not true."""
    from lossbench.calibrate.pipeline import run_calibration_pipeline

    rng = np.random.default_rng(3)
    known = [
        _event(f"k{i}", float(p), error=bool(rng.uniform() < p))
        for i, p in enumerate(rng.uniform(0.05, 0.95, 80))
    ]
    unknown = [_event(f"u{i}", None, error=True) for i in range(20)]
    result = run_calibration_pipeline(known + unknown, RECON)
    assert result.n_labeled == 80
    assert result.n_unlabeled == 20
    assert all(value is None for value in result.calibrated[80:])
    assert all(value is not None for value in result.calibrated[:80])
    # The fit is the one the 80 known events alone produce.
    alone = run_calibration_pipeline(known, RECON)
    assert result.threshold == alone.threshold
    assert result.calibrated[:80] == alone.calibrated
