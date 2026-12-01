"""Paired task bootstrap: a positive control, a null control, and Holm.

The positive control is CONSTRUCTED: arm A makes more errors, all on
LOW/MEDIUM tasks; arm B makes fewer, all on HIGH/CRITICAL tasks. It shows the
instrument can detect a loss ranking that disagrees with the accuracy
ranking when one exists. It is not evidence that real models behave this way
(H1); no model was run.
"""

from __future__ import annotations

import random

import pytest

from lossbench.costs.registry import load_cost_profile
from lossbench.generate import DOMAINS, generate_suite
from lossbench.metrics.bootstrap import (
    DEFAULT_RESAMPLES,
    RESOLUTION_FACTOR,
    flag_can_fire,
    holm_adjust,
    min_attainable_holm_p,
    p_value_floor,
    paired_task_bootstrap,
    required_resamples,
    resample_indices,
)
from lossbench.schema import Severity

N_LOW_ERRORS = 17  # arm A: more errors, cheap ones
N_HIGH_ERRORS = 10  # arm B: fewer errors, expensive ones


def _suite():
    tasks = []
    for domain in DOMAINS:
        tasks += generate_suite(domain, seed=7, n_tasks=100)
    return tasks


def _constructed_pair(tasks):
    rng = random.Random(0)
    cheap = [i for i, t in enumerate(tasks) if t.severity in (Severity.LOW, Severity.MEDIUM)]
    dear = [i for i, t in enumerate(tasks) if t.severity in (Severity.HIGH, Severity.CRITICAL)]
    a_wrong = set(rng.sample(cheap, N_LOW_ERRORS))
    b_wrong = set(rng.sample(dear, N_HIGH_ERRORS))
    errors_a = [1.0 if i in a_wrong else 0.0 for i in range(len(tasks))]
    errors_b = [1.0 if i in b_wrong else 0.0 for i in range(len(tasks))]
    return errors_a, errors_b


def _compare(profile_id: str, tasks, errors_a, errors_b) -> dict:
    profile = load_cost_profile(profile_id)
    loss_a = [e * profile.cost(t.severity) for e, t in zip(errors_a, tasks, strict=True)]
    loss_b = [e * profile.cost(t.severity) for e, t in zip(errors_b, tasks, strict=True)]
    return paired_task_bootstrap(loss_a, loss_b, errors_a, errors_b, [t.domain for t in tasks])


def test_positive_control_flips_rank_under_a_severity_profile():
    tasks = _suite()
    errors_a, errors_b = _constructed_pair(tasks)
    out = _compare("reconciliation", tasks, errors_a, errors_b)
    # A is less accurate ...
    assert out["error_rate_diff"] == pytest.approx((N_LOW_ERRORS - N_HIGH_ERRORS) / 300)
    # ... and yet cheaper, with an interval that excludes zero.
    assert out["loss_diff"] < 0
    assert out["loss_diff_ci"][1] < 0
    assert out["point_rank_disagrees"] is True
    assert out["rank_disagreement_share"] > 0.5


def test_positive_control_does_not_flip_under_flat_cost():
    """H0 at the level of every resample: flat loss is K x errors, so the
    loss ordering can never oppose the accuracy ordering."""
    tasks = _suite()
    errors_a, errors_b = _constructed_pair(tasks)
    out = _compare("flat", tasks, errors_a, errors_b)
    assert out["loss_diff"] > 0
    assert out["point_rank_disagrees"] is False
    assert out["rank_disagreement_share"] == 0.0


def test_null_control_identical_arms_is_exactly_zero():
    tasks = _suite()
    errors_a, _ = _constructed_pair(tasks)
    out = _compare("reconciliation", tasks, errors_a, list(errors_a))
    assert out["loss_diff"] == 0.0
    assert out["loss_diff_ci"] == [0.0, 0.0]
    assert out["error_rate_diff_ci"] == [0.0, 0.0]
    assert out["loss_diff_p"] == 1.0
    assert out["rank_disagreement_share"] == 0.0


def test_bootstrap_is_deterministic_and_seeded():
    tasks = _suite()
    errors_a, errors_b = _constructed_pair(tasks)
    assert _compare("reconciliation", tasks, errors_a, errors_b) == _compare(
        "reconciliation", tasks, errors_a, errors_b
    )


def test_resampling_is_stratified_by_domain():
    strata = ["a"] * 5 + ["b"] * 20
    idx = resample_indices(strata, n_resamples=50, seed=1)
    assert idx.shape == (50, 25)
    for row in idx:
        assert sum(1 for i in row if i < 5) == 5  # stratum sizes are preserved


def test_interval_widens_when_trials_are_clustered_not_pooled():
    """Three trials of a task are one observation. Treating them as three
    independent tasks would shrink the interval; the API takes per-task
    values so that cannot happen by accident."""
    rng = random.Random(3)
    per_task = [float(rng.random() < 0.3) for _ in range(120)]
    zeros = [0.0] * 120
    clustered = paired_task_bootstrap(
        [3 * v for v in per_task], zeros, per_task, zeros, ["d"] * 120
    )
    pooled_vals = [v for v in per_task for _ in range(3)]
    pooled = paired_task_bootstrap(
        pooled_vals, [0.0] * 360, pooled_vals, [0.0] * 360, ["d"] * 360
    )
    width = lambda o: o["loss_diff_ci"][1] - o["loss_diff_ci"][0]  # noqa: E731
    assert clustered["loss_diff"] == pooled["loss_diff"]
    assert width(clustered) > 1.4 * width(pooled)


def test_length_mismatch_rejected():
    with pytest.raises(ValueError):
        paired_task_bootstrap([1.0], [1.0, 2.0], [1.0], [1.0], ["d"])
    with pytest.raises(ValueError):
        paired_task_bootstrap([], [], [], [], [])


def test_holm_adjustment():
    assert holm_adjust([]) == []
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    # monotone, capped at 1, order preserved
    assert holm_adjust([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    # one of 84 comparisons at p=0.001 no longer clears 0.05
    adjusted = holm_adjust([0.001] + [0.9] * 83)
    assert adjusted[0] == pytest.approx(0.084)


def test_p_value_floor_is_reached_and_matches_the_formula():
    """A difference no resample ever reverses sits exactly on the floor."""
    out = paired_task_bootstrap([1.0] * 30, [0.0] * 30, [1.0] * 30, [0.0] * 30, ["d"] * 30)
    assert out["loss_diff_p"] == pytest.approx(p_value_floor(DEFAULT_RESAMPLES))
    assert p_value_floor(DEFAULT_RESAMPLES) == pytest.approx(2 / 10001)


def test_resamples_scale_with_the_family_so_the_flag_can_fire():
    # 84 and 264 are the family sizes the fixed count was measured at.
    assert min_attainable_holm_p(84, DEFAULT_RESAMPLES) == pytest.approx(0.0168, abs=1e-4)
    assert not flag_can_fire(264, DEFAULT_RESAMPLES)
    for family in (1, 12, 84, 252, 264, 480):
        n = required_resamples(family)
        assert n >= DEFAULT_RESAMPLES
        assert min_attainable_holm_p(family, n) <= 0.05 / RESOLUTION_FACTOR + 1e-12
        assert flag_can_fire(family, n)
    assert required_resamples(12) == DEFAULT_RESAMPLES  # small families are unchanged
    assert required_resamples(0) == DEFAULT_RESAMPLES
    assert not flag_can_fire(0, DEFAULT_RESAMPLES)
    # An explicit cap can put the flag out of reach; the helper says so.
    capped = required_resamples(10_000, maximum=20_000)
    assert capped == 20_000 and not flag_can_fire(10_000, capped)


def test_precomputed_indices_give_the_same_answer():
    tasks = _suite()
    errors_a, errors_b = _constructed_pair(tasks)
    strata = [t.domain for t in tasks]
    idx = resample_indices(strata, 6000, 11)
    direct = paired_task_bootstrap(
        errors_a, errors_b, errors_a, errors_b, strata, n_resamples=6000, seed=11
    )
    shared = paired_task_bootstrap(
        errors_a, errors_b, errors_a, errors_b, strata, n_resamples=6000, seed=11, indices=idx
    )
    assert direct == shared
    with pytest.raises(ValueError):
        paired_task_bootstrap(
            errors_a, errors_b, errors_a, errors_b, strata, n_resamples=5000, indices=idx
        )
