"""Conformal risk control lambda selection.

Source: https://github.com/aangelopoulos/conformal-risk/blob/main/core/get_lhat.py
Copied from commit 3eff946390a8f188b1e5ab700fce21a66a215e7c (HEAD as verified
on 2026-12-09). License: MIT, verified in the upstream repository's LICENSE
file at the same commit date. The five-line implementation is upstream's;
the loss-table ordering contract is documented by its docstring.
"""

from __future__ import annotations

import numpy as np


def get_lhat(calib_loss_table, lambdas, alpha, B=1):
    """Gets the value of lambda hat that controls the marginal risk for a monotone risk function.
    The calib loss table should be ordered from small loss to large loss.
    """
    n = calib_loss_table.shape[0]
    rhat = calib_loss_table.mean(axis=0)
    lhat_idx = max(np.argmax(((n / (n + 1)) * rhat + B / (n + 1)) >= alpha) - 1, 0)  # Can't be -1.
    return lambdas[lhat_idx]
