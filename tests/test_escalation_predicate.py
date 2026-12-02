"""One escalation rule: the engine, the replay and the threshold fit agree.

Before ``policy.escalation`` the engine applied an expected-loss guard that
the replay and the fit did not, and it read NaN / out-of-range P(error) as a
number while the replay read them as "no estimate". These tests walk one
grid through all three and require zero disagreements.
"""

from __future__ import annotations

import itertools
import math
from datetime import datetime

import numpy as np
import pytest

from lossbench.costs.registry import list_cost_profiles, load_cost_profile
from lossbench.policy import PolicyEngine, fit_escalation_threshold
from lossbench.policy.escalation import (
    REASON_EXPECTED_LOSS,
    REASON_THRESHOLD,
    REASON_UNKNOWN_RISK,
    escalation_verdict,
    should_escalate,
)
from lossbench.replay.simulator import ReplayLab, _escalated
from lossbench.schema import (
    DecisionEvent,
    DecisionKind,
    DecisionRequest,
    PolicyBundle,
    Severity,
    p_error_or_none,
)

PROFILES = [load_cost_profile(p) for p in list_cost_profiles()]
THRESHOLDS = (0.1, 0.5)
ABSENT = object()
# Values a producer can hand over. The last column is what they must mean.
P_VALUES = [
    (ABSENT, None),
    (0.05, 0.05),
    (0.2, 0.2),
    (0.0, 0.0),
    (1.0, 1.0),
    (math.nan, None),
    (1.5, None),
    (-0.2, None),
    (math.inf, None),
    (-math.inf, None),
    (np.float64(0.2), 0.2),
    (np.float32(0.25), 0.25),
    (np.float64("nan"), None),
]


def _request(p, severity: Severity) -> DecisionRequest:
    return DecisionRequest(
        tenant_id="t",
        task_type="reconciliation",
        trajectory_state={"severity": severity.value},
        proposed_action={"tool": "post"},
        risk_features={} if p is ABSENT else {"calibrated_p": p},
        policy_ref="p",
    )


def _event(p, severity: Severity, error: bool = False, event_id: str = "e") -> DecisionEvent:
    return DecisionEvent.model_construct(
        event_id=event_id,
        tenant_id="default",
        trace_id="t",
        trajectory_id="tr",
        task_id="task",
        timestamp=datetime(2026, 8, 1),
        input_snapshot_hash="i",
        prompt_hash="p",
        model_id="m",
        decision=DecisionKind.ALLOW,
        observed_outcome={"severity": severity.value, "error": error},
        risk_features={},
        calibrated_probability=None if p is ABSENT else p,
        expected_loss=None,
        policy_id="p",
        cost_model_id="c",
    )


def _grid():
    return itertools.product(PROFILES, Severity, P_VALUES, THRESHOLDS)


def test_grid_is_the_documented_size():
    assert len(PROFILES) == 4
    assert len(list(_grid())) == 4 * 4 * len(P_VALUES) * len(THRESHOLDS)


def test_engine_replay_and_predicate_agree_on_every_cell():
    disagreements = []
    for profile, severity, (raw, _meaning), tau in _grid():
        bundle = PolicyBundle(id="b", cost_model_id=profile.id, escalation_threshold=tau)
        engine = PolicyEngine(bundle, profile).decide(_request(raw, severity))
        engine_escalates = engine.decision == DecisionKind.ESCALATE
        replay_escalates = _escalated(_event(raw, severity), tau, profile, True)
        rule = should_escalate(None if raw is ABSENT else raw, severity, tau, profile)
        if not (engine_escalates == replay_escalates == rule):
            disagreements.append((profile.id, severity.value, raw, tau))
    assert disagreements == []


def test_an_invalid_p_error_is_treated_exactly_like_an_absent_one():
    """NaN, 1.5, -0.2 and inf used to reach the engine as numbers: NaN and
    -0.2 failed OPEN on a CRITICAL action."""
    cells = 0
    for profile, severity, (raw, meaning), tau in _grid():
        if meaning is not None or raw is ABSENT:
            continue
        bundle = PolicyBundle(id="b", cost_model_id=profile.id, escalation_threshold=tau)
        engine = PolicyEngine(bundle, profile)
        got = engine.decide(_request(raw, severity))
        absent = engine.decide(_request(ABSENT, severity))
        assert (got.decision, got.requires_human, got.expected_loss) == (
            absent.decision, absent.requires_human, absent.expected_loss,
        ), (profile.id, severity.value, raw, tau)
        cells += 1
    assert cells == 4 * 4 * 6 * len(THRESHOLDS)


@pytest.mark.parametrize("raw, meaning", P_VALUES[1:])
def test_p_error_or_none_normalises_real_number_types(raw, meaning):
    got = p_error_or_none(raw)
    assert got == (None if meaning is None else pytest.approx(meaning))


def test_numpy_bool_and_python_bool_are_not_estimates():
    assert p_error_or_none(True) is None
    assert p_error_or_none(np.bool_(True)) is None
    assert p_error_or_none("0.2") is None


def test_verdict_reasons():
    recon = load_cost_profile("reconciliation")  # HIGH = 10, escalate_cost = 1
    assert escalation_verdict(None, Severity.CRITICAL, 0.5, recon).reason == REASON_UNKNOWN_RISK
    assert escalation_verdict(None, Severity.LOW, 0.5, recon).escalate is False
    guard = escalation_verdict(0.2, Severity.HIGH, 0.5, recon)
    assert guard.escalate and guard.reason == REASON_EXPECTED_LOSS
    assert guard.expected_loss == pytest.approx(2.0)
    assert escalation_verdict(0.6, Severity.LOW, 0.5, recon).reason == REASON_THRESHOLD
    assert escalation_verdict(0.2, Severity.LOW, 0.5, recon).escalate is False


def test_default_replay_differs_from_the_engine_only_where_the_guard_decides():
    """The default replay leaves the expected-loss guard out (D001). It must
    agree with the engine on every other cell, and every cell where it
    differs must be one the guard alone escalates."""
    differing = 0
    for profile, severity, (raw, _meaning), tau in _grid():
        bundle = PolicyBundle(id="b", cost_model_id=profile.id, escalation_threshold=tau)
        engine = PolicyEngine(bundle, profile).decide(_request(raw, severity))
        engine_escalates = engine.decision == DecisionKind.ESCALATE
        if _escalated(_event(raw, severity), tau, profile) == engine_escalates:
            continue
        differing += 1
        verdict = escalation_verdict(None if raw is ABSENT else raw, severity, tau, profile)
        assert verdict.reason == "expected_loss_guard", (profile.id, severity.value, raw, tau)
        assert engine_escalates
    assert differing > 0  # the gap is real; it is recorded, not hidden


def test_replay_prices_the_guard_the_engine_runs():
    """p = 0.2 on a HIGH case is below tau = 0.5 but its expected loss
    (2.0) exceeds the review cost (1.0): the engine escalates it, so the
    replay must charge a review, not the error."""
    recon = load_cost_profile("reconciliation")
    events = [_event(0.2, Severity.HIGH, error=True)]
    bundle = PolicyBundle(id="b", cost_model_id=recon.id, escalation_threshold=0.5)
    outcome = ReplayLab(recon, expected_loss_guard=True).simulate(
        events, bundle, new_threshold=0.9
    )
    assert outcome.before_loss == outcome.after_loss == recon.escalate_cost
    assert outcome.before_review_load == outcome.after_review_load == 1.0


def test_fit_scores_each_threshold_under_the_shared_rule():
    recon = load_cost_profile("reconciliation")
    probs = [0.05, 0.2, 0.3, None, None, 0.6, math.nan]
    errors = [False, True, False, True, True, True, True]
    sevs = [
        Severity.LOW, Severity.HIGH, Severity.LOW, Severity.CRITICAL,
        Severity.LOW, Severity.MEDIUM, Severity.HIGH,
    ]
    fitted = fit_escalation_threshold(
        probs, errors, sevs, recon, grid=20, expected_loss_guard=True
    )

    def cost(tau):
        total = 0.0
        for p, err, sev in zip(probs, errors, sevs, strict=True):
            if should_escalate(p, sev, tau, recon):
                total += recon.escalate_cost
            elif err:
                total += recon.cost(sev)
        return total

    assert fitted["best_cost"] == pytest.approx(min(cost(i / 20) for i in range(21)))
    assert cost(fitted["best_threshold"]) == pytest.approx(fitted["best_cost"])
    # The never-escalate baseline pays every error, including the two with
    # no estimate; the fitted policy must not be charged for the unknown
    # CRITICAL case, which the fail-safe sends to review at every tau.
    assert fitted["baseline_cost"] == pytest.approx(10.0 + 50.0 + 0.2 + 1.0 + 10.0)
    assert fitted["best_cost"] < fitted["baseline_cost"]
