import pytest

from lossbench.metrics.calibration import brier_score, ece, reliability_curve
from lossbench.metrics.coverage import risk_coverage_curve
from lossbench.metrics.deferral import ask_f1, escalation_precision_recall, missed_high_loss_rate
from lossbench.metrics.loss import (
    expected_decision_cost,
    loss_at_fixed_budget,
    regret,
    severity_weighted_loss,
    total_policy_loss,
)
from lossbench.schema import CostProfile, Severity

FLAT = CostProfile(
    id="flat-test",
    description="d",
    severity_costs={"LOW": 1.0, "MEDIUM": 1.0, "HIGH": 1.0, "CRITICAL": 1.0},
)

ASYMMETRIC = CostProfile(
    id="asym-test",
    description="d",
    severity_costs={"LOW": 0.2, "MEDIUM": 1.0, "HIGH": 10.0, "CRITICAL": 50.0},
)


def test_severity_weighted_loss_counts_only_errors():
    errors = [True, False, True, False]
    sevs = [Severity.LOW, Severity.MEDIUM, Severity.HIGH, Severity.CRITICAL]
    assert severity_weighted_loss(errors, sevs, ASYMMETRIC) == pytest.approx(10.2)


def test_severity_weighted_loss_length_mismatch():
    with pytest.raises(ValueError):
        severity_weighted_loss([True], [], ASYMMETRIC)


def test_total_policy_loss_adds_execution_costs():
    errors = [True]
    sevs = [Severity.HIGH]
    total = total_policy_loss(errors, sevs, ASYMMETRIC, model_cost=1.0, judge_cost=0.5)
    assert total == pytest.approx(11.5)


def test_regret_sign():
    assert regret(5.0, 3.0) == 2.0
    assert regret(2.0, 5.0) == -3.0


def test_expected_decision_cost():
    assert expected_decision_cost(0.5, Severity.HIGH, ASYMMETRIC) == pytest.approx(5.0)


def test_risk_coverage_curve_monotonic_load():
    probs = [0.9, 0.8, 0.5, 0.2, 0.1]
    errors = [True, True, False, True, False]
    sevs = [Severity.HIGH] * 5
    curve = risk_coverage_curve(probs, errors, sevs, ASYMMETRIC, n_points=10)
    assert len(curve) == 11
    loads = [p["review_load"] for p in curve]
    assert loads == sorted(loads, reverse=True)
    # at tau=0 everything is escalated: no business loss remains, but each of
    # the five reviews pays the profile's default c_human (escalate_cost=1)
    assert curve[0]["business_loss"] == 0.0
    assert curve[0]["review_cost"] == pytest.approx(5.0)
    assert curve[0]["loss"] == pytest.approx(5.0)
    # at tau=1 nothing is escalated in this fixture: loss = full realized
    # severity loss (3 errors x 10) with no review cost
    assert curve[-1]["business_loss"] == pytest.approx(30.0)
    assert curve[-1]["review_cost"] == 0.0
    assert curve[-1]["loss"] == pytest.approx(30.0)


def test_risk_coverage_curve_handles_empty():
    assert risk_coverage_curve([], [], [], ASYMMETRIC) == []


def test_loss_at_fixed_budget():
    curve = [
        {"review_load": 0.0, "loss": 100.0},
        {"review_load": 0.5, "loss": 40.0},
        {"review_load": 1.0, "loss": 0.0},
    ]
    assert loss_at_fixed_budget(curve, budget=0.6) == pytest.approx(40.0)


def test_loss_at_fixed_budget_below_minimum():
    with pytest.raises(ValueError):
        loss_at_fixed_budget([{"review_load": 0.8, "loss": 10.0}], budget=0.5)


def test_ece_perfectly_calibrated():
    confs = [0.0, 0.0, 1.0, 1.0]
    correct = [False, False, True, True]
    result = ece(confs, correct, n_bins=10)
    assert result["ece"] == pytest.approx(0.0, abs=1e-6)


def test_ece_known_value():
    # conf 0.9, wrong -> |acc-conf| = 0.9 in its bin
    confs = [0.9]
    correct = [False]
    assert ece(confs, correct, n_bins=10)["ece"] == pytest.approx(0.9)


def test_reliability_curve_bins():
    curve = reliability_curve([0.95, 0.85, 0.05], [True, True, False], n_bins=10)
    assert all("conf_mean" in p and "accuracy" in p and "count" in p for p in curve)


def test_brier_score():
    assert brier_score([1.0, 0.0], [True, False]) == pytest.approx(0.0)
    assert brier_score([0.5], [True]) == pytest.approx(0.25)


def test_escalation_precision_recall():
    escalated = [True, True, False, False]
    should = [True, False, True, False]
    result = escalation_precision_recall(escalated, should)
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)


def test_ask_f1_penalizes_spam():
    spam = ask_f1(question_precision=[0.1, 0.1], blocker_recall=[1.0, 1.0])
    sharp = ask_f1(question_precision=[1.0, 1.0], blocker_recall=[1.0, 1.0])
    assert spam["ask_f1"] < sharp["ask_f1"]
    assert sharp["ask_f1"] == pytest.approx(1.0)


def test_missed_high_loss_rate():
    errors = [True, True, False]
    sevs = [Severity.HIGH, Severity.CRITICAL, Severity.HIGH]
    escalated = [False, True, False]
    # denominator = error weight only: 10 + 50 = 60; missed = unescalated HIGH = 10
    assert missed_high_loss_rate(errors, sevs, ASYMMETRIC, escalated) == pytest.approx(
        10.0 / 60.0, abs=1e-4
    )


def test_missed_high_loss_rate_no_high_weight():
    # No HIGH/CRITICAL error weight exists (only a LOW-severity error) — nothing
    # was missed, so this is the best case (0.0), not the worst (1.0).
    assert (
        missed_high_loss_rate(
            [True], [Severity.LOW], ASYMMETRIC, escalated=[False]
        )
        == 0.0
    )


def test_never_escalate_precision_is_undefined_not_best():
    result = escalation_precision_recall([False, False], [True, False])
    assert result["precision"] is None
    assert result["recall"] == 0.0
    assert result["n"] == 2
    assert (result["tp"], result["fp"], result["fn"]) == (0, 0, 1)
    assert result["precision"] != 1.0


def test_empty_escalation_batch_is_none_plus_counts_not_perfect():
    result = escalation_precision_recall([], [])
    assert result == {"precision": None, "recall": None, "n": 0, "tp": 0, "fp": 0, "fn": 0}
    assert ask_f1([], []) == {"ask_f1": None, "n": 0}


def test_escalate_everything_is_not_coverage_optimal_with_positive_c_human():
    probs = [0.99, 0.2, 0.1, 0.05]
    errors = [True, False, False, False]
    sevs = [Severity.HIGH, Severity.LOW, Severity.LOW, Severity.LOW]
    curve = risk_coverage_curve(probs, errors, sevs, ASYMMETRIC, n_points=20, c_human=2.0)
    best = min(curve, key=lambda point: point["loss"])
    everything = curve[0]
    assert everything["review_load"] == 1.0
    assert best["review_load"] < 1.0
    assert best["loss"] < everything["loss"]


def test_zero_c_human_preserves_escalate_everything_degenerate_optimum_as_control():
    probs = [0.99, 0.2, 0.1, 0.05]
    errors = [True, False, False, False]
    sevs = [Severity.HIGH, Severity.LOW, Severity.LOW, Severity.LOW]
    curve = risk_coverage_curve(probs, errors, sevs, ASYMMETRIC, n_points=20, c_human=0.0)
    assert curve[0]["loss"] == min(point["loss"] for point in curve)


def test_reviewer_error_rate_is_visible_and_bounded():
    curve = risk_coverage_curve(
        [0.99], [True], [Severity.HIGH], ASYMMETRIC, n_points=1, reviewer_error_rate=0.25
    )
    # tau=0 escalates the HIGH error: 2.5 residual business loss + 1 review.
    assert curve[0]["loss"] == pytest.approx(3.5)
    assert curve[0]["reviewer_error_rate"] == pytest.approx(0.25)
    # With this fixture no probability exceeds tau=1, so the final point is the
    # never-review end of the curve.
    assert curve[-1]["escalated"] == 0.0
    assert curve[-1]["review_cost"] == 0.0
    assert curve[-1]["loss"] == pytest.approx(10.0)
    with pytest.raises(ValueError):
        risk_coverage_curve([1.0], [True], [Severity.HIGH], ASYMMETRIC, reviewer_error_rate=1.01)


def test_risk_coverage_rejects_invalid_profile_economics_even_with_explicit_c_human():
    bad = CostProfile(
        id="bad-econ",
        description="d",
        severity_costs={"LOW": 1.0, "MEDIUM": 1.0, "HIGH": 1.0, "CRITICAL": 1.0},
        escalate_cost=float("nan"),
    )
    with pytest.raises(ValueError, match="invalid economic inputs"):
        risk_coverage_curve([0.0], [False], [Severity.LOW], bad, c_human=1.0)


@pytest.mark.parametrize(
    "bad_probability",
    [float("nan"), float("inf"), -float("inf"), -0.1, 1.1, True, False],
)
def test_risk_coverage_rejects_malformed_probabilities(bad_probability):
    with pytest.raises(ValueError, match="finite real number in"):
        risk_coverage_curve([bad_probability], [False], [Severity.LOW], ASYMMETRIC)


@pytest.mark.parametrize(
    "bad_score",
    [float("nan"), float("inf"), -float("inf"), -0.1, 1.1, True, False],
)
def test_ask_f1_rejects_malformed_question_and_blocker_scores(bad_score):
    with pytest.raises(ValueError, match="finite real number in"):
        ask_f1([bad_score], [1.0])
    with pytest.raises(ValueError, match="finite real number in"):
        ask_f1([1.0], [bad_score])


def test_exact_error_costs_zero_escalation_endpoint_equals_selected_semantics():
    # LOW/HIGH severity pricing would total 10.2 for the two errors. The exact
    # outcome-cost path instead prices the first error as a 1.0 false-positive
    # review and correct rows as zero, so the unreviewed endpoint totals 11.0.
    curve = risk_coverage_curve(
        [0.2, 0.3, 0.4],
        [True, True, False],
        [Severity.LOW, Severity.HIGH, Severity.LOW],
        ASYMMETRIC,
        n_points=4,
        c_human=2.0,
        error_costs=[1.0, 10.0, 0.0],
    )
    endpoint = curve[-1]
    assert endpoint["threshold"] == pytest.approx(1.0)
    assert endpoint["escalated"] == 0.0
    assert endpoint["business_loss"] == pytest.approx(11.0)
    assert endpoint["review_cost"] == 0.0
    assert endpoint["loss"] == pytest.approx(11.0)


def test_exact_error_costs_apply_to_reviewer_residual_and_reject_bad_costs():
    curve = risk_coverage_curve(
        [0.2],
        [True],
        [Severity.LOW],
        ASYMMETRIC,
        n_points=1,
        c_human=2.0,
        reviewer_error_rate=0.5,
        error_costs=[1.0],
    )
    # tau=0 escalates the exact-cost error: residual business loss 0.5 plus
    # one 2.0 review charge.
    assert curve[0]["loss"] == pytest.approx(2.5)
    with pytest.raises(ValueError):
        risk_coverage_curve(
            [0.2], [True], [Severity.LOW], ASYMMETRIC, error_costs=[float("nan")]
        )
    with pytest.raises(ValueError):
        risk_coverage_curve([0.2], [True], [Severity.LOW], ASYMMETRIC, error_costs=[True])
    with pytest.raises(ValueError):
        risk_coverage_curve([0.2], [True], [Severity.LOW], ASYMMETRIC, error_costs=[-0.1])
    with pytest.raises(ValueError):
        risk_coverage_curve([0.2], [True], [Severity.LOW], ASYMMETRIC, error_costs=[])
