"""H0: the flat-cost identity, with a test that can fail.

Claim (design spec section 2.1, C2): when every severity costs the same K,
severity-weighted loss is exactly K x (number of errors), so the loss ranking
of any set of arms equals their error-count ranking.

The previous version of this test drew errors independently of severity and
asserted the ranking under ``flat`` only. That assertion holds for any cost
profile on such data, so it had no power. This version:

(a) checks the identity on error patterns that are deliberately correlated
    with severity, which is the only regime where it could break;
(b) runs the same assertion against a severity-weighted profile and requires
    it to FAIL there (``pytest.raises``), so the test is known to be able to
    tell the two apart.
"""

from __future__ import annotations

import random

import pytest

from lossbench.costs.registry import list_cost_profiles, load_cost_profile
from lossbench.metrics.loss import severity_weighted_loss
from lossbench.schema import Severity

_SEVERITIES = [Severity.LOW, Severity.MEDIUM, Severity.HIGH, Severity.CRITICAL]


def _severity_correlated_arms(seed: int, n_arms: int, n_tasks: int):
    """Arms whose error rate depends on severity, each in its own way."""
    rng = random.Random(seed)
    severities = [rng.choice(_SEVERITIES) for _ in range(n_tasks)]
    arms = []
    for _ in range(n_arms):
        rate_by_severity = {s: rng.random() * 0.6 for s in _SEVERITIES}
        arms.append([rng.random() < rate_by_severity[s] for s in severities])
    return severities, arms


def _assert_loss_is_k_times_errors(profile_id: str, severities, arms) -> None:
    profile = load_cost_profile(profile_id)
    k = profile.cost(Severity.LOW)
    for errors in arms:
        loss = severity_weighted_loss(errors, severities, profile)
        assert loss == pytest.approx(k * sum(errors)), (
            f"{profile_id}: loss {loss} != K x errors = {k * sum(errors)}"
        )


def _assert_loss_ranking_is_error_ranking(profile_id: str, severities, arms) -> None:
    profile = load_cost_profile(profile_id)
    losses = [severity_weighted_loss(errors, severities, profile) for errors in arms]
    counts = [sum(errors) for errors in arms]
    for i in range(len(arms)):
        for j in range(len(arms)):
            if counts[i] < counts[j]:
                assert losses[i] < losses[j], (
                    f"{profile_id}: arm {i} has fewer errors ({counts[i]} < "
                    f"{counts[j]}) but not lower loss ({losses[i]} vs {losses[j]})"
                )
            if counts[i] == counts[j]:
                assert losses[i] == pytest.approx(losses[j])


@pytest.mark.parametrize("seed", range(25))
def test_flat_loss_is_k_times_errors_for_severity_correlated_errors(seed: int):
    severities, arms = _severity_correlated_arms(seed, n_arms=4, n_tasks=240)
    _assert_loss_is_k_times_errors("flat", severities, arms)
    _assert_loss_ranking_is_error_ranking("flat", severities, arms)


def _rank_flipping_pair():
    """A: 6 errors, all LOW. B: 2 errors, all CRITICAL. Same 40 tasks."""
    severities = [Severity.LOW] * 20 + [Severity.CRITICAL] * 20
    arm_a = [i < 6 for i in range(40)]
    arm_b = [20 <= i < 22 for i in range(40)]
    return severities, [arm_a, arm_b]


def test_constructed_pair_keeps_rank_under_flat():
    severities, arms = _rank_flipping_pair()
    _assert_loss_is_k_times_errors("flat", severities, arms)
    _assert_loss_ranking_is_error_ranking("flat", severities, arms)


@pytest.mark.parametrize(
    "profile_id", [p for p in list_cost_profiles() if p != "flat"]
)
def test_the_h0_assertions_fail_under_every_non_flat_profile(profile_id: str):
    """Power check: the same assertions must be falsifiable.

    Under a severity-weighted profile the constructed pair flips rank (B has
    fewer errors and higher loss), so both H0 assertions have to raise. If
    this test ever stops raising, the H0 test above has lost its power.
    """
    severities, arms = _rank_flipping_pair()
    with pytest.raises(AssertionError):
        _assert_loss_is_k_times_errors(profile_id, severities, arms)
    with pytest.raises(AssertionError):
        _assert_loss_ranking_is_error_ranking(profile_id, severities, arms)
    profile = load_cost_profile(profile_id)
    loss_a, loss_b = (severity_weighted_loss(e, severities, profile) for e in arms)
    assert sum(arms[0]) > sum(arms[1]) and loss_a < loss_b


def test_h0_fails_on_generic_severity_correlated_data_under_reconciliation():
    """Not only on a hand-built pair: on the random severity-correlated arms
    the K x errors identity is violated under ``reconciliation``."""
    severities, arms = _severity_correlated_arms(seed=0, n_arms=4, n_tasks=240)
    with pytest.raises(AssertionError):
        _assert_loss_is_k_times_errors("reconciliation", severities, arms)
