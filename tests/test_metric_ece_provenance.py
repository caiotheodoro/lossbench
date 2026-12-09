"""Regression tests for calibration provenance and versioned TPS (issue #13)."""

import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lossbench.schema import DecisionEvent, DecisionKind
from lossbench.scoring import trajectory_proper_score
from scripts.full_run import _calibration


def _event(confidence=None) -> DecisionEvent:
    return DecisionEvent(
        event_id="e",
        trace_id="t",
        trajectory_id="tr",
        task_id="task",
        timestamp=datetime.now(UTC),
        input_snapshot_hash="i",
        prompt_hash="p",
        model_id="m",
        decision=DecisionKind.ALLOW,
        policy_id="pol",
        cost_model_id="cm",
        calibrated_probability=confidence,
        observed_outcome=None if confidence is None else {"confidence": confidence},
    )


class _Result:
    def __init__(self, success: bool, events):
        self.success = success
        self.events = events


def test_missing_stated_confidence_is_not_measured_not_zero_point_one():
    results = [_Result(True, [_event(None)]), _Result(False, [_event(0.8)])]
    out = _calibration(results)
    assert out["ece"] is None
    assert out["n"] == 2
    assert out["n_stated_confidence"] == 1
    assert "not measured" in out["note"]


def test_tps_is_mean_per_step_and_length_invariant_at_v2():
    one = [_event(0.2)]
    repeated = [_event(0.2) for _ in range(5)]
    assert trajectory_proper_score(one, False, metric_version=2) == pytest.approx(
        trajectory_proper_score(repeated, False, metric_version=2)
    )
    assert trajectory_proper_score(repeated, False, metric_version=2) == pytest.approx(0.8**2)


def test_tps_v1_sum_is_preserved_for_replay():
    events = [_event(0.2), _event(0.2)]
    assert trajectory_proper_score(events, False, metric_version=1) == pytest.approx(2 * 0.8**2)
    assert trajectory_proper_score(events, False, metric_version=2) == pytest.approx(0.8**2)
    with pytest.raises(ValueError, match="metric_version"):
        trajectory_proper_score(events, True, metric_version=3)
