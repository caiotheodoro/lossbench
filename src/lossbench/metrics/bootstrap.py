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

from collections.abc import Sequence

import numpy as np

DEFAULT_RESAMPLES = 10000
DEFAULT_SEED = 20260828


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
) -> dict:
    """Paired, domain-stratified, task-level bootstrap of arm A minus arm B.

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
    idx = resample_indices(strata, n_resamples, seed)
    loss_samples = d_loss[idx].sum(axis=1)
    err_samples = d_err[idx].mean(axis=1)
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
    "holm_adjust",
    "paired_task_bootstrap",
    "resample_indices",
]
