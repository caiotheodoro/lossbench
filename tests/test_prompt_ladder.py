"""Regression tests for the complete prompt-policy ladder (issue #15)."""

from lossbench.generate import generate_suite
from lossbench.generate.prompt import POLICY_RULES
from lossbench.generate.settlement import compute_verdict_from_state


def test_reconciliation_prompt_states_every_first_match_verifier_rule():
    task = generate_suite("reconciliation", seed=777, n_tasks=1)[0]
    for rule in POLICY_RULES["reconciliation"]:
        assert rule in task.prompt
    assert "0.01" in task.prompt
    assert "Saturday or Sunday" in task.prompt
    assert "first rule that matches" in task.prompt


def test_settlement_on_time_is_match_not_an_exception():
    state = {
        "trade": {"counterparty_exposure": "0.00", "counterparty_limit": "1.00"},
        "settlement_signal": {
            "signal": "ON_TIME",
            "detail": {
                "status": "SETTLED",
                "confirmation_received": True,
                "expected_settlement": "2026-08-03",
            },
        },
    }
    assert compute_verdict_from_state(state) == {
        "verdict": "MATCH",
        "exception_type": None,
        "exposure_class": "LOW",
    }
    task = generate_suite("settlement", seed=777, n_tasks=1)[0]
    assert "signal ON_TIME -> MATCH with exception_type null" in task.prompt
