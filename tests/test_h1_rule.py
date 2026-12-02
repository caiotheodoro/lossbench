"""The H1 decision rule (``metrics.h1``): what it fires on and what it must not.

All arms here are constructed. These tests show the rule behaves; they are
not evidence about models (docs/CLAIMS.md, C8).
"""

from __future__ import annotations

import numpy as np
import pytest

from lossbench.costs.registry import list_cost_profiles, load_cost_profile
from lossbench.metrics.h1 import (
    EVIDENCE_CONTROL,
    EVIDENCE_MODEL,
    EVIDENCE_NONE,
    H1_PROFILES,
    MAX_NO_ANSWER_RATE,
    MAX_RUNNER_ERROR_RATE,
    MIN_ERRING_TASKS,
    TAIL_ALPHA,
    flip_p_value,
    h1_report,
    zero_count_upper_bound,
)

PROFILES = {p: load_cost_profile(p) for p in list_cost_profiles()}
N_PER = 400
STRATA = ["reconciliation"] * N_PER + ["payment_repair"] * N_PER + ["settlement"] * N_PER
SEVS = (["LOW"] * 200 + ["MEDIUM"] * 100 + ["HIGH"] * 90 + ["CRITICAL"] * 10) * 3
FLOOR = 0.25


def _arm(low: float, medium: float, high: float, critical: float, seed: int) -> list[float]:
    rate = {"LOW": low, "MEDIUM": medium, "HIGH": high, "CRITICAL": critical}
    rng = np.random.default_rng(seed)
    return [float(rng.random() < rate[s]) for s in SEVS]


def _report(errors, classes=None, floor=FLOOR, **kwargs):
    classes = classes or {a: "llm_endpoint" for a in errors}
    return h1_report(errors, classes, SEVS, STRATA, PROFILES, floor, **kwargs)


def test_a_built_in_flip_is_supported_under_both_asymmetric_profiles():
    # A errs often on LOW tasks and never on HIGH; B the reverse. A has the
    # higher error rate and the lower loss.
    # Both arms err on HIGH and on CRITICAL tasks, so the D007 tail guard has
    # nothing to bound (the zero-error case is tested below).
    report = _report({"a": _arm(0.45, 0.05, 0.02, 0.1, 1), "b": _arm(0.02, 0.05, 0.35, 0.7, 2)})
    (pair,) = report["pairs"]
    assert report["evidence"] == EVIDENCE_MODEL
    assert report["family_size"] == len(H1_PROFILES) == 2
    assert pair["error_rate_diff"] > 0 and pair["severity_diff_mixed_sign"]
    for profile_id in H1_PROFILES:
        cell = pair["profiles"][profile_id]
        assert cell["loss_diff"] < 0 and cell["flip"] is True
        assert cell["tail_guard"]["zero_error_severities"] == []
        assert cell["tail_guard"]["margin"] == 0.0 and cell["tail_guard"]["clears"] is True
        assert cell["p_flip"] == max(cell["loss_diff_p"], pair["error_rate_diff_p"])
        assert cell["p_flip_holm"] >= cell["p_flip"]
    assert pair["verdict"] == "supported"
    assert report["n_supported"] == 1


def test_equal_accuracy_with_unequal_loss_is_not_a_flip():
    """The old rule adjusted only the loss p-value. Two arms with the same
    error rate and very different losses have no accuracy order to reverse."""
    rng = np.random.default_rng(5)
    a = np.zeros(len(SEVS))
    b = np.zeros(len(SEVS))
    low = [i for i, s in enumerate(SEVS) if s == "LOW"]
    high = [i for i, s in enumerate(SEVS) if s == "HIGH"]
    a[rng.choice(low, 120, replace=False)] = 1.0
    b[rng.choice(high, 120, replace=False)] = 1.0
    report = _report({"a": a.tolist(), "b": b.tolist()})
    (pair,) = report["pairs"]
    assert pair["error_rate_diff"] == 0.0
    for cell in pair["profiles"].values():
        assert cell["loss_diff_p"] < 0.01
        assert cell["p_flip"] == 1.0 and cell["flip"] is False
    assert pair["verdict"] == "not_observed"


def test_identical_arms_and_a_dominated_arm_are_not_observed():
    a = _arm(0.2, 0.2, 0.2, 0.2, 3)
    worse = [max(x, y) for x, y in zip(a, _arm(0.1, 0.1, 0.1, 0.1, 4), strict=True)]
    report = _report({"a": a, "same": list(a), "worse": worse})
    assert report["family_size"] == 3 * 2
    assert {p["verdict"] for p in report["pairs"]} == {"not_observed"}
    assert report["n_supported"] == 0


def test_flat_cost_can_never_produce_a_flip():
    flat_only = {**PROFILES, "reconciliation": PROFILES["flat"], "principal_risk": PROFILES["flat"]}
    errors = {"a": _arm(0.45, 0.05, 0.0, 0.0, 1), "b": _arm(0.02, 0.05, 0.35, 0.0, 2)}
    report = h1_report(
        errors, {"a": "llm_endpoint", "b": "llm_endpoint"}, SEVS, STRATA, flat_only, FLOOR
    )
    (pair,) = report["pairs"]
    assert all(c["p_flip"] == 1.0 and c["flip"] is False for c in pair["profiles"].values())
    assert pair["verdict"] == "not_observed"


def test_input_blind_constants_are_ineligible_even_when_their_ranks_flip():
    """Two constants flip by construction of the cost table. With class
    'reference' they are never tested; given a model class they are stopped
    by the modal-floor gate."""
    errors = {"modal": _arm(0.9, 0.9, 0.0, 0.0, 6), "loss_min": _arm(0.0, 0.9, 0.95, 0.0, 7)}
    as_reference = _report(errors, {"modal": "reference", "loss_min": "reference"})
    assert as_reference["pairs"] == [] and as_reference["family_size"] == 0
    assert as_reference["status"].startswith("no class-eligible pair")
    floor = max(1 - np.mean(v) for v in errors.values())
    as_models = _report(errors, floor=float(floor))
    (pair,) = as_models["pairs"]
    assert pair["verdict"] == "ineligible"
    assert "modal floor" in pair["verdict_reason"]
    assert as_models["n_supported"] == 0


def test_stub_arms_are_never_tested():
    errors = {"s1": [0.0] * len(SEVS), "s2": [0.0] * len(SEVS)}
    report = _report(errors, {"s1": "stub", "s2": "stub"})
    assert report["pairs"] == [] and report["n_resamples"] is None


def test_a_near_ceiling_arm_gets_no_verdict():
    few = [0.0] * len(SEVS)
    for i in range(MIN_ERRING_TASKS - 1):
        few[i] = 1.0
    report = _report({"few": few, "b": _arm(0.02, 0.05, 0.35, 0.0, 2)})
    (pair,) = report["pairs"]
    assert pair["verdict"] == "no_verdict"
    assert str(MIN_ERRING_TASKS) in pair["verdict_reason"]


def test_gated_pairs_stay_in_the_holm_family():
    """A gate withholds a verdict; it must not shrink the family, or the
    family would be chosen after looking at the data."""
    few = [0.0] * len(SEVS)
    few[0] = 1.0
    report = _report(
        {"few": few, "a": _arm(0.45, 0.05, 0.0, 0.0, 1), "b": _arm(0.02, 0.05, 0.35, 0.0, 2)}
    )
    assert report["family_size"] == 3 * 2
    assert report["n_no_verdict"] == 2 and report["n_supported"] == 1


def test_a_trained_local_family_is_a_positive_control_never_model_evidence():
    errors = {"a": _arm(0.45, 0.05, 0.0, 0.0, 1), "b": _arm(0.02, 0.05, 0.35, 0.0, 2)}
    classes = {"a": "trained_local", "b": "trained_local"}
    default = _report(errors, classes)
    assert default["pairs"] == [] and default["evidence"] == EVIDENCE_NONE
    control = _report(errors, classes, eligible_classes=("trained_local",))
    assert control["evidence"] == EVIDENCE_CONTROL
    assert control["n_supported"] == 1
    with pytest.raises(ValueError, match="never be H1-eligible"):
        _report(errors, classes, eligible_classes=("reference",))


def test_a_run_without_its_modal_floor_gets_no_verdict():
    report = _report(
        {"a": _arm(0.45, 0.05, 0.0, 0.0, 1), "b": _arm(0.02, 0.05, 0.35, 0.0, 2)}, floor=None
    )
    assert report["pairs"][0]["verdict"] == "no_verdict"


def test_severity_vector_reproduces_every_profile_loss_difference():
    errors = {"a": _arm(0.3, 0.1, 0.05, 0.1, 8), "b": _arm(0.1, 0.2, 0.1, 0.0, 9)}
    (pair,) = _report(errors, trials=1)["pairs"]
    for profile_id in H1_PROFILES:
        from_vector = sum(
            PROFILES[profile_id].severity_costs[s] * v["diff"]
            for s, v in pair["severity_error_diff"].items()
        )
        assert pair["profiles"][profile_id]["loss_diff"] == pytest.approx(from_vector)
    assert sum(v["n_tasks"] for v in pair["severity_error_diff"].values()) == len(SEVS)


def test_flip_p_value_is_one_unless_the_point_signs_oppose():
    assert flip_p_value(5.0, 0.1, 0.001, 0.001) == 1.0
    assert flip_p_value(0.0, 0.1, 0.001, 0.001) == 1.0
    assert flip_p_value(-5.0, 0.1, 0.01, 0.03) == 0.03


def test_review_heavy_is_a_multiple_of_reconciliation_so_it_adds_no_test():
    recon = PROFILES["reconciliation"].severity_costs
    heavy = PROFILES["review_heavy"].severity_costs
    assert {round(heavy[s] / recon[s], 9) for s in recon} == {5.0}


# D007: the tail guard ---------------------------------------------------------


def test_zero_count_upper_bound_is_the_exact_binomial_bound():
    assert zero_count_upper_bound(0) == 0.0
    for n in (1, 30, 309, 3000):
        bound = zero_count_upper_bound(n)
        # zero errors in n tasks has probability exactly TAIL_ALPHA at rate bound/n
        assert (1.0 - bound / n) ** n == pytest.approx(TAIL_ALPHA)
    assert zero_count_upper_bound(309) == pytest.approx(2.98, abs=0.01)  # the "rule of three"


def test_a_flip_that_rests_on_zero_observed_tail_errors_is_bounded_not_trusted():
    """The cheaper arm made no HIGH and no CRITICAL error. Its bootstrap
    gives those terms zero variance. The flip counts under a profile only if
    the interval clears what the unseen errors could cost."""
    report = _report({"a": _arm(0.45, 0.05, 0.0, 0.0, 1), "b": _arm(0.02, 0.05, 0.35, 0.0, 2)})
    (pair,) = report["pairs"]
    recon, risk = pair["profiles"]["reconciliation"], pair["profiles"]["principal_risk"]
    for cell in (recon, risk):
        assert cell["flip_before_tail_guard"] is True
        assert cell["tail_guard"]["lower_loss_arm"] == "arm_a"
        assert cell["tail_guard"]["zero_error_severities"] == ["HIGH", "CRITICAL"]
    n_high, n_crit = SEVS.count("HIGH"), SEVS.count("CRITICAL")
    assert risk["tail_guard"]["margin"] == pytest.approx(
        1000.0 * zero_count_upper_bound(n_high) + 100000.0 * zero_count_upper_bound(n_crit)
    )
    assert recon["tail_guard"]["margin"] == pytest.approx(
        10.0 * zero_count_upper_bound(n_high) + 50.0 * zero_count_upper_bound(n_crit)
    )
    assert recon["tail_guard"]["clears"] is True and recon["flip"] is True
    assert -risk["loss_diff_ci"][1] < risk["tail_guard"]["margin"]
    assert risk["tail_guard"]["clears"] is False and risk["flip"] is False
    assert pair["verdict"] == "supported"
    assert pair["verdict_reason"].endswith("reconciliation")


def _tail_arms():
    """B is cheaper under principal_risk only because it made no CRITICAL
    error; under reconciliation nothing separates. The verifier's probe
    (note 14, section 4.1) in miniature."""
    a = np.zeros(len(SEVS))
    b = np.zeros(len(SEVS))
    low = [i for i, s in enumerate(SEVS) if s == "LOW"]
    medium = [i for i, s in enumerate(SEVS) if s == "MEDIUM"]
    high = [i for i, s in enumerate(SEVS) if s == "HIGH"]
    a[low[:30]] = 1.0
    a[high[:20]] = 1.0  # 20 HIGH errors: 20,000 under principal_risk, 200 under reconciliation
    b[low[:300]] = 1.0
    b[medium[:150]] = 1.0  # no HIGH and no CRITICAL error
    return {"a": a.tolist(), "b": b.tolist()}


def test_a_flip_only_the_unseen_tail_could_undo_gets_no_verdict():
    report = _report(_tail_arms())
    (pair,) = report["pairs"]
    assert pair["error_rate_diff"] < 0  # a is the more accurate arm
    risk = pair["profiles"]["principal_risk"]
    assert risk["loss_diff"] > 0 and risk["flip_before_tail_guard"] is True
    assert risk["tail_guard"]["lower_loss_arm"] == "arm_b"
    assert risk["tail_guard"]["clears"] is False and risk["flip"] is False
    assert pair["profiles"]["reconciliation"]["flip"] is False
    assert pair["verdict"] == "no_verdict"
    assert "tail guard" in pair["verdict_reason"]
    assert report["n_supported"] == 0 and report["n_not_observed"] == 0


# D007: runner errors ----------------------------------------------------------


def _provider_failure_arms():
    """A is the more accurate arm. Its only costly errors are 10 CRITICAL
    tasks on which the PROVIDER call failed (10 of 1,200 trials, under the
    threshold). Without them A is also the cheaper arm."""
    a = np.zeros(len(SEVS))
    b = np.zeros(len(SEVS))
    failed = np.zeros(len(SEVS), dtype=bool)
    low = [i for i, s in enumerate(SEVS) if s == "LOW"]
    high = [i for i, s in enumerate(SEVS) if s == "HIGH"]
    crit = [i for i, s in enumerate(SEVS) if s == "CRITICAL"]
    a[low[:30]] = 1.0
    a[crit[:11]] = 1.0  # one CRITICAL error is the arm's own
    failed[crit[:10]] = True
    b[low[100:400]] = 1.0
    b[high[:6]] = 1.0
    b[crit[29:]] = 1.0
    return {"a": a.tolist(), "b": b.tolist()}, failed.tolist()


def _diagnostics(rate_a: float) -> dict:
    return {
        "a": {"runner_error_rate": rate_a, "parse_rate": 1.0},
        "b": {"runner_error_rate": 0.0, "parse_rate": 1.0},
    }


def test_provider_failures_under_the_threshold_cannot_make_the_flip():
    errors, failed = _provider_failure_arms()
    rate = sum(failed) / len(failed)
    assert 0 < rate <= MAX_RUNNER_ERROR_RATE
    # Scored without the per-task failures (as before D007) the pair flips.
    blind = _report(errors, arm_diagnostics=_diagnostics(rate))
    assert blind["runner_error_sensitivity"].startswith("not computed")
    assert blind["pairs"][0]["verdict"] == "supported"
    # With them, the tasks on which a call failed count as ties, the flip is
    # gone, and the pair gets no verdict.
    report = _report(
        errors,
        arm_diagnostics=_diagnostics(rate),
        runner_errors={"a": failed, "b": [False] * len(failed)},
    )
    (pair,) = report["pairs"]
    sens = pair["runner_error_sensitivity"]
    assert report["runner_error_sensitivity"] == "computed"
    assert sens["dropped_tasks"] == 10 and sens["verdict"] == "not_observed"
    assert pair["verdict"] == "no_verdict" and "must agree (D007)" in pair["verdict_reason"]
    assert report["evidence"] == EVIDENCE_MODEL and report["n_supported"] == 0


def test_an_arm_over_the_runner_error_threshold_gets_no_verdict():
    errors = {"a": _arm(0.45, 0.05, 0.02, 0.1, 1), "b": _arm(0.02, 0.05, 0.35, 0.7, 2)}
    at = _report(errors, arm_diagnostics=_diagnostics(MAX_RUNNER_ERROR_RATE))
    assert at["pairs"][0]["verdict"] == "supported"
    over = _report(errors, arm_diagnostics=_diagnostics(MAX_RUNNER_ERROR_RATE + 0.001))
    (pair,) = over["pairs"]
    assert pair["verdict"] == "no_verdict" and "exceeds 0.01 (D007)" in pair["verdict_reason"]
    assert over["n_supported"] == 0
    assert over["family_size"] == at["family_size"]  # gated pairs stay in the family


def test_no_provider_failures_leaves_the_sensitivity_equal_to_the_primary():
    errors = {"a": _arm(0.45, 0.05, 0.02, 0.1, 1), "b": _arm(0.02, 0.05, 0.35, 0.7, 2)}
    none = [False] * len(SEVS)
    report = _report(
        errors, arm_diagnostics=_diagnostics(0.0), runner_errors={"a": none, "b": none}
    )
    (pair,) = report["pairs"]
    sens = pair["runner_error_sensitivity"]
    assert sens["dropped_tasks"] == 0 and sens["verdict"] == pair["verdict"] == "supported"
    assert sens["profiles"] == pair["profiles"]


# D008: completions that are not answers -------------------------------------------


def _no_answer_diagnostics(rate_a: float) -> dict:
    return {
        "a": {"runner_error_rate": 0.0, "parse_rate": 1.0 - rate_a, "no_answer_rate": rate_a},
        "b": {"runner_error_rate": 0.0, "parse_rate": 1.0, "no_answer_rate": 0.0},
    }


def test_unanswered_tasks_under_the_threshold_cannot_make_the_flip():
    """The D007 fixture again, but the provider did not raise: it answered
    HTTP 200 with an error message on the 10 CRITICAL tasks. No runner error
    is on record, so D007 alone lets the flip through."""
    errors, unanswered = _provider_failure_arms()
    none = [False] * len(unanswered)
    rate = sum(unanswered) / len(unanswered)
    assert 0 < rate <= MAX_NO_ANSWER_RATE
    d007_only = _report(
        errors,
        arm_diagnostics=_no_answer_diagnostics(rate),
        runner_errors={"a": none, "b": none},
    )
    assert d007_only["pairs"][0]["verdict"] == "supported"
    assert "no_answer_sensitivity" not in d007_only  # the block says nothing about D008
    assert "no_answer_sensitivity" not in d007_only["pairs"][0]
    report = _report(
        errors,
        arm_diagnostics=_no_answer_diagnostics(rate),
        runner_errors={"a": none, "b": none},
        no_answer={"a": unanswered, "b": none},
    )
    (pair,) = report["pairs"]
    assert report["no_answer_sensitivity"] == "computed"
    assert report["max_no_answer_rate"] == MAX_NO_ANSWER_RATE
    assert pair["runner_error_sensitivity"]["verdict"] == "supported"  # D007 sees nothing
    sens = pair["no_answer_sensitivity"]
    assert sens["dropped_tasks"] == 10 and sens["verdict"] == "not_observed"
    assert pair["verdict"] == "no_verdict" and "must agree (D008)" in pair["verdict_reason"]
    assert report["evidence"] == EVIDENCE_MODEL and report["n_supported"] == 0


def test_a_failed_call_is_also_a_call_without_an_answer():
    errors, failed = _provider_failure_arms()
    none = [False] * len(failed)
    report = _report(
        errors,
        arm_diagnostics=_diagnostics(sum(failed) / len(failed)),
        runner_errors={"a": failed, "b": none},
        no_answer={"a": none, "b": none},  # the caller forgot to flag them
    )
    assert report["pairs"][0]["no_answer_sensitivity"]["dropped_tasks"] == 10


def test_an_arm_over_the_no_answer_threshold_gets_no_verdict():
    errors = {"a": _arm(0.45, 0.05, 0.02, 0.1, 1), "b": _arm(0.02, 0.05, 0.35, 0.7, 2)}
    none = {"a": [False] * len(SEVS), "b": [False] * len(SEVS)}
    at = _report(
        errors, arm_diagnostics=_no_answer_diagnostics(MAX_NO_ANSWER_RATE), no_answer=none
    )
    assert at["pairs"][0]["verdict"] == "supported"
    over = _report(
        errors,
        arm_diagnostics=_no_answer_diagnostics(MAX_NO_ANSWER_RATE + 0.001),
        no_answer=none,
    )
    (pair,) = over["pairs"]
    assert pair["verdict"] == "no_verdict" and "exceeds 0.05 (D008)" in pair["verdict_reason"]
    assert over["n_supported"] == 0 and over["family_size"] == at["family_size"]


@pytest.mark.parametrize("field", ["runner_error_rate", "no_answer_rate"])
@pytest.mark.parametrize("bad", [float("nan"), "0", True])
def test_a_rate_that_is_not_a_finite_number_gets_no_verdict(field, bad):
    """NaN compares false with every threshold and used to pass."""
    errors = {"a": _arm(0.45, 0.05, 0.02, 0.1, 1), "b": _arm(0.02, 0.05, 0.35, 0.7, 2)}
    none = {"a": [False] * len(SEVS), "b": [False] * len(SEVS)}
    diagnostics = _no_answer_diagnostics(0.0)
    diagnostics["a"][field] = bad
    report = _report(errors, arm_diagnostics=diagnostics, no_answer=none)
    assert report["pairs"][0]["verdict"] == "no_verdict"
    assert report["n_supported"] == 0
