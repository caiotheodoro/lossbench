"""Offline routing rules in the RouteLLM decision form.

RouteLLM source opened: https://github.com/lm-sys/RouteLLM, commit
0b64fdafe049e596a3f5657c219329f24af24198 (HEAD verified 2026-12-09),
Apache-2.0 LICENSE verified at the same time. No RouteLLM code or model
checkpoint is copied here: the hosted/learned routers are outside this
offline comparison. What is reused is the decision form — calibrate a score
threshold so a target share of calls goes to the strong arm.
"""

from __future__ import annotations

import numpy as np


def threshold_for_share(scores, share: float) -> float:
    """Smallest threshold routing no more than ``share`` of scores to strong."""
    if not 0.0 <= share <= 1.0:
        raise ValueError("share must be in [0, 1]")
    values = np.sort(np.asarray(scores, dtype=float))[::-1]
    k = int(np.floor(share * len(values)))
    if k == 0:
        return float("inf")
    return float(values[k - 1])


def cost_only_route(scores, threshold: float) -> np.ndarray:
    """Route to strong when the severity-blind strong-win score clears threshold."""
    return np.asarray(scores, dtype=float) >= threshold


def loss_aware_route(expected_loss_gaps, threshold: float) -> np.ndarray:
    """Route to strong when strong-minus-weak expected loss is below threshold.

    ``expected_loss_gaps`` is expected loss(strong) minus expected loss(weak),
    so negative values favor the strong arm.
    """
    return np.asarray(expected_loss_gaps, dtype=float) <= threshold


def random_route(n: int, share: float, seed: int) -> np.ndarray:
    """Deterministic Bernoulli strong-routing floor at the requested share."""
    rng = np.random.default_rng(seed)
    return rng.random(n) < share
