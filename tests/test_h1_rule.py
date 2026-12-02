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
    MIN_ERRING_TASKS,
    flip_p_value,
    h1_report,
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
    report = _report({"a": _arm(0.45, 0.05, 0.0, 0.0, 1), "b": _arm(0.02, 0.05, 0.35, 0.0, 2)})
    (pair,) = report["pairs"]
    assert report["evidence"] == EVIDENCE_MODEL
    assert report["family_size"] == len(H1_PROFILES) == 2
    assert pair["error_rate_diff"] > 0 and pair["severity_diff_mixed_sign"]
    for profile_id in H1_PROFILES:
        cell = pair["profiles"][profile_id]
        assert cell["loss_diff"] < 0 and cell["flip"] is True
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
