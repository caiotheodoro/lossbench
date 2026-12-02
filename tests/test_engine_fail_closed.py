"""The controller must not route a case whose severity it cannot read.

Round-0 audit: ``"critical"``, ``"SEV1"`` and ``None`` were all read as LOW
and returned ROUTE with ``requires_human=False``.
"""

import pytest

from lossbench.policy.engine import PolicyEngine
from lossbench.schema import (
    CostProfile,
    DecisionKind,
    DecisionRequest,
    PolicyBundle,
    Severity,
)


def _engine(**bundle_kwargs) -> PolicyEngine:
    bundle = PolicyBundle(
        id="t",
        cost_model_id="p",
        escalation_threshold=0.5,
        model_tiers={"cheap": 1.0, "frontier": 10.0},
        **bundle_kwargs,
    )
    profile = CostProfile(
        id="p",
        description="test",
        severity_costs={"LOW": 1, "MEDIUM": 5, "HIGH": 50, "CRITICAL": 500},
        escalate_cost=10.0,
    )
    return PolicyEngine(bundle, profile)


def _request(state: dict, p: float | None = 0.3, tool: str = "post") -> DecisionRequest:
    return DecisionRequest(
        tenant_id="x",
        task_type="t",
        policy_ref="t@1",
        proposed_action={"tool": tool},
        available_models=["cheap", "frontier"],
        risk_features={} if p is None else {"calibrated_p": p},
        trajectory_state=state,
    )


@pytest.mark.parametrize("raw", ["critical", "Critical", " CRITICAL ", Severity.CRITICAL])
def test_miscased_critical_is_critical_and_escalates(raw):
    response = _engine().decide(_request({"severity": raw}))
    assert response.decision == DecisionKind.ESCALATE
    assert response.requires_human is True
    assert response.expected_loss == pytest.approx(0.3 * 500)


@pytest.mark.parametrize("raw", ["SEV1", "", "P0", None, 4, 1.0, True, ["CRITICAL"], {"x": 1}])
def test_unreadable_severity_escalates_and_is_never_routed(raw):
    response = _engine().decide(_request({"severity": raw}, p=0.0))
    assert response.decision == DecisionKind.ESCALATE
    assert response.requires_human is True
    assert response.selected_model is None
    assert "severity" in response.rationale


def test_unreadable_severity_with_no_risk_estimate_escalates():
    response = _engine().decide(_request({"severity": "sev-1"}, p=None))
    assert response.decision == DecisionKind.ESCALATE
    assert response.requires_human is True


def test_deny_still_precedes_the_severity_check():
    response = _engine(deny=["post"]).decide(_request({"severity": "SEV1"}))
    assert response.decision == DecisionKind.DENY


def test_lowercase_low_still_routes():
    response = _engine().decide(_request({"severity": "low"}, p=0.01))
    assert response.decision == DecisionKind.ROUTE
    assert response.requires_human is False


def test_absent_severity_key_is_the_documented_low_default():
    # Stated limit (SECURITY.md): an un-annotated request is LOW.
    response = _engine().decide(_request({}, p=0.01))
    assert response.decision == DecisionKind.ROUTE
