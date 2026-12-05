"""Exact discrete planning calculations for hidden-state v0.

The calculations here are exact enumerations of the stated discrete models.
They do not make asymptotic normal approximations. The independence model
used for McNemar planning is a predeclared power assumption, not an empirical
claim about any future model.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.stats import beta, binom


def upper_binomial_bound(successes: int, trials: int, confidence: float = 0.95) -> float:
    """One-sided Clopper-Pearson upper bound for a binomial proportion."""

    if not 0 <= successes <= trials:
        raise ValueError("successes must be in [0, trials]")
    if successes == trials:
        return 1.0
    return float(beta.ppf(confidence, successes + 1, trials - successes))


@lru_cache(maxsize=16)
def _mcnemar_rejection_table(n_tasks: int, alpha: float) -> tuple[tuple[bool, ...], ...]:
    """Cached exact critical regions for every discordant count up to n."""

    rows: list[tuple[bool, ...]] = [(False,)]
    for discordant in range(1, n_tasks + 1):
        counts = np.arange(discordant + 1)
        lower = binom.cdf(counts, discordant, 0.5)
        upper = binom.sf(counts - 1, discordant, 0.5)
        # At p0=0.5 the exact probability-ordered two-sided binomial test is
        # symmetric and equals the smaller tail doubled (capped at one). This
        # identity is checked in tests against scipy.stats.binomtest.
        pvalues = np.minimum(1.0, 2.0 * np.minimum(lower, upper))
        rows.append(tuple(bool(value <= alpha) for value in pvalues))
    return tuple(rows)


def exact_mcnemar_power_independent(
    n_tasks: int,
    model_pass: float,
    control_pass: float,
    alpha: float = 0.05,
) -> float:
    """Exact McNemar power under independent binary correctness outcomes.

    Events are correctness indicators. ``b`` is the count where the model is
    correct and the control wrong; ``c`` the reverse. Under the planning
    assumption of independence conditional on task, ``D=b+c`` is binomial and
    ``b | D`` is binomial with probability ``b/(b+c)``. The exact two-sided
    conditional binomial test is then enumerated without approximation.
    """

    for value in (model_pass, control_pass):
        if not 0.0 <= value <= 1.0 or math.isnan(value):
            raise ValueError("pass rates must be finite values in [0, 1]")
    if n_tasks < 1:
        raise ValueError("n_tasks must be positive")
    prob_b = model_pass * (1.0 - control_pass)
    prob_c = (1.0 - model_pass) * control_pass
    prob_discordant = prob_b + prob_c
    if prob_discordant == 0.0:
        return 0.0
    conditional_b = prob_b / prob_discordant
    power = 0.0
    rejection_table = _mcnemar_rejection_table(n_tasks, alpha)
    for discordant in range(n_tasks + 1):
        weight = float(binom.pmf(discordant, n_tasks, prob_discordant))
        if weight == 0.0:
            continue
        rejects = np.array(rejection_table[discordant], dtype=bool)
        probabilities = binom.pmf(np.arange(discordant + 1), discordant, conditional_b)
        power += weight * float(probabilities[rejects].sum())
    return float(power)


def minimum_pass_for_power(
    n_tasks: int,
    control_pass: float,
    target_power: float,
    alpha: float = 0.05,
    grid_step: float = 0.001,
) -> dict[str, float | int | None]:
    """First model pass rate on a fixed grid reaching target power.

    Returns ``None`` for the pass rate when no grid point reaches the target.
    The grid step is part of the registered calculation, so the result is not
    presented as a continuous exact boundary.
    """

    if grid_step <= 0:
        raise ValueError("grid_step must be positive")
    points = round(1.0 / grid_step)
    best: dict[str, float | int | None] = {
        "model_pass": None,
        "power": None,
        "target_power": target_power,
        "grid_step": grid_step,
    }
    if exact_mcnemar_power_independent(n_tasks, 1.0, control_pass, alpha) < target_power:
        return best

    # For model pass rates above the control this exact power is monotone.
    # Bisect the continuous boundary, then scan a few surrounding grid points
    # and report the first registered grid point that clears the target. This
    # is still the exact discrete power at every reported/evaluated point; only
    # the search is accelerated.
    low, high = control_pass, 1.0
    for _ in range(35):
        middle = (low + high) / 2.0
        if exact_mcnemar_power_independent(n_tasks, middle, control_pass, alpha) >= target_power:
            high = middle
        else:
            low = middle
    start = max(0, int(math.floor((high - 2 * grid_step) / grid_step)))
    stop = min(points, int(math.ceil((high + 2 * grid_step) / grid_step)))
    for index in range(start, stop + 1):
        candidate = round(index * grid_step, 10)
        if candidate < control_pass:
            continue
        power = exact_mcnemar_power_independent(n_tasks, candidate, control_pass, alpha)
        if power >= target_power:
            best["model_pass"] = candidate
            best["power"] = power
            return best
    # Defensive fallback for a floating-point edge: the grid is only 1001
    # points at the registered step, so scanning it remains bounded.
    for index in range(points + 1):
        candidate = round(index * grid_step, 10)
        if candidate < control_pass:
            continue
        power = exact_mcnemar_power_independent(n_tasks, candidate, control_pass, alpha)
        if power >= target_power:
            best["model_pass"] = candidate
            best["power"] = power
            return best
    return best


__all__ = [
    "exact_mcnemar_power_independent",
    "minimum_pass_for_power",
    "upper_binomial_bound",
]
