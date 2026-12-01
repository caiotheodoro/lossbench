"""Paired bootstrap over tasks for loss and pass-rate differences.

Unit of randomness: the TASK. Two arms are scored on the same tasks, so the
resample is paired (one draw of task indices is applied to both arms), and
repeated trials of a task are clustered inside it (callers pass one value per
task, already aggregated over trials) so trials are never treated as
independent observations. Resampling is stratified by domain, because the
suite fixes the number of tasks per domain by design.

Everything is deterministic for a fixed seed. Nothing here calls a model.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

DEFAULT_RESAMPLES = 10000
DEFAULT_SEED = 20260828
# The smoothed p-value cannot go below 2/(n_resamples+1). Holm multiplies the
# smallest p by the family size m, so with a fixed resample count the best
# attainable adjusted p is 2m/(n_resamples+1): at 10,000 resamples and m = 264
# that is 0.0528 and NO comparison can clear alpha = 0.05, whatever the data.
# The resample count therefore scales with the family: it is chosen so the
# best attainable Holm-adjusted p is at most alpha / RESOLUTION_FACTOR.
RESOLUTION_FACTOR = 5
# Memory bound for the (n_resamples, n_tasks) index matrix. Above the family
# size this supports, the flag is withheld (None) rather than reported as
# "not separated" (see ``flag_can_fire``).
MAX_RESAMPLES = 100000
_CHUNK_ROWS = 4096


def _strata_indices(strata: Sequence[str]) -> list[np.ndarray]:
    labels = np.asarray([str(s) for s in strata])
    return [np.flatnonzero(labels == label) for label in sorted(set(labels.tolist()))]


def resample_indices(
    strata: Sequence[str], n_resamples: int = DEFAULT_RESAMPLES, seed: int = DEFAULT_SEED
) -> np.ndarray:
    """(n_resamples, n_tasks) task indices, drawn with replacement per stratum."""
    rng = np.random.default_rng(seed)
    blocks = [
        idx[rng.integers(0, len(idx), size=(n_resamples, len(idx)))]
        for idx in _strata_indices(strata)
    ]
    return np.concatenate(blocks, axis=1)


def p_value_floor(n_resamples: int) -> float:
    """Smallest value ``_two_sided_p`` can return for ``n_resamples`` draws."""
    return 2.0 / (n_resamples + 1)


def min_attainable_holm_p(family_size: int, n_resamples: int) -> float:
    """Best Holm-adjusted p any member of a family of ``family_size`` can reach."""
    if family_size <= 0:
        return 1.0
    return min(1.0, family_size * p_value_floor(n_resamples))


def flag_can_fire(family_size: int, n_resamples: int, alpha: float = 0.05) -> bool:
    """Whether "adjusted p < alpha" is reachable at all at this resolution."""
    return family_size > 0 and min_attainable_holm_p(family_size, n_resamples) < alpha


def required_resamples(
    family_size: int,
    alpha: float = 0.05,
    minimum: int = DEFAULT_RESAMPLES,
    maximum: int = MAX_RESAMPLES,
) -> int:
    """Resamples needed so a family of ``family_size`` keeps a usable flag.

    Smallest n with ``family_size * 2/(n+1) <= alpha / RESOLUTION_FACTOR``,
    never below ``minimum`` and never above ``maximum``. When the cap binds,
    callers must check ``flag_can_fire`` and withhold the flag if it is False.
    """
    if family_size <= 0:
        return minimum
    needed = math.ceil(RESOLUTION_FACTOR * 2.0 * family_size / alpha) - 1
    return max(minimum, min(maximum, needed))


def _resampled(values: np.ndarray, idx: np.ndarray, mean: bool) -> np.ndarray:
    """Row sums (or means) of ``values[idx]``, in row chunks to bound memory.

    Each row is reduced on its own, so the result is identical to
    ``values[idx].sum(axis=1)`` whatever the chunk size.
    """
    out = np.empty(idx.shape[0], dtype=float)
    for start in range(0, idx.shape[0], _CHUNK_ROWS):
        block = values[idx[start : start + _CHUNK_ROWS]]
        out[start : start + _CHUNK_ROWS] = block.mean(axis=1) if mean else block.sum(axis=1)
    return out


def _interval(samples: np.ndarray, alpha: float) -> tuple[float, float]:
    lo, hi = np.quantile(samples, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


def _two_sided_p(samples: np.ndarray) -> float:
    """Percentile-bootstrap two-sided p-value for H0: difference = 0.

    Add-one smoothed, so it is never exactly 0 and its floor is
    1/(n_resamples+1); a degenerate all-zero difference returns 1.0.
    """
    n = samples.size
    le = (np.count_nonzero(samples <= 0.0) + 1) / (n + 1)
    ge = (np.count_nonzero(samples >= 0.0) + 1) / (n + 1)
    return float(min(1.0, 2.0 * min(le, ge)))


def paired_task_bootstrap(
    loss_a: Sequence[float],
    loss_b: Sequence[float],
    errors_a: Sequence[float],
    errors_b: Sequence[float],
    strata: Sequence[str],
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
    indices: np.ndarray | None = None,
) -> dict:
    """Paired, domain-stratified, task-level bootstrap of arm A minus arm B.

    ``indices`` may carry a precomputed ``resample_indices(strata,
    n_resamples, seed)`` so a caller comparing many pairs draws it once; it
    must have been drawn with the same strata, count and seed.

    ``loss_*`` are per-task losses (summed over that task's trials);
    ``errors_*`` are per-task error fractions over trials. Returns the point
    estimate, percentile interval and two-sided p-value for the total loss
    difference and the mean error-rate difference, plus
    ``rank_disagreement_share``: the share of resamples in which the loss
    ordering of the two arms is strictly opposite to their error-rate
    ordering. That share is the quantity H1 is about.
    """
    la, lb = np.asarray(loss_a, dtype=float), np.asarray(loss_b, dtype=float)
    ea, eb = np.asarray(errors_a, dtype=float), np.asarray(errors_b, dtype=float)
    n = len(strata)
    if not (la.size == lb.size == ea.size == eb.size == n):
        raise ValueError("all per-task sequences and strata must have equal length")
    if n == 0:
        raise ValueError("at least one task is required")
    d_loss = la - lb
    d_err = ea - eb
    idx = resample_indices(strata, n_resamples, seed) if indices is None else indices
    if idx.shape != (n_resamples, n):
        raise ValueError("indices must have shape (n_resamples, n_tasks)")
    loss_samples = _resampled(d_loss, idx, mean=False)
    err_samples = _resampled(d_err, idx, mean=True)
    loss_lo, loss_hi = _interval(loss_samples, alpha)
    err_lo, err_hi = _interval(err_samples, alpha)
    disagree = np.count_nonzero(np.sign(loss_samples) * np.sign(err_samples) < 0)
    point_loss = float(d_loss.sum())
    point_err = float(d_err.mean())
    return {
        "n_tasks": n,
        "n_resamples": n_resamples,
        "seed": seed,
        "alpha": alpha,
        "loss_diff": point_loss,
        "loss_diff_ci": [loss_lo, loss_hi],
        "loss_diff_p": _two_sided_p(loss_samples),
        "error_rate_diff": point_err,
        "error_rate_diff_ci": [err_lo, err_hi],
        "error_rate_diff_p": _two_sided_p(err_samples),
        "point_rank_disagrees": bool(point_loss * point_err < 0),
        "rank_disagreement_share": float(disagree / n_resamples),
    }


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


__all__ = [
    "DEFAULT_RESAMPLES",
    "DEFAULT_SEED",
    "MAX_RESAMPLES",
    "RESOLUTION_FACTOR",
    "flag_can_fire",
    "holm_adjust",
    "min_attainable_holm_p",
    "p_value_floor",
    "paired_task_bootstrap",
    "required_resamples",
    "resample_indices",
]
