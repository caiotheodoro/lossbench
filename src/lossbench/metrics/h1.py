"""The H1 decision rule: does loss ranking reverse accuracy ranking?

H1 (docs/CLAIMS.md) says that for real models the ranking by
severity-weighted loss diverges from the ranking by accuracy under
asymmetric cost. For one pair of arms and one cost profile that is a
statement about two signs: the arm with the LOWER error rate has the HIGHER
loss. Both halves have to be established, so the test is an
intersection-union test:

    p_flip = max(p_error, p_loss)   if the point estimates have opposite
                                    signs, else 1.0

where ``p_error`` and ``p_loss`` are the two-sided paired task-bootstrap
p-values of the error-rate difference and the loss difference
(``metrics.bootstrap``: the task is the unit, trials are clustered inside
it, resampling is stratified by domain, one index draw is applied to both
arms). Two-sided, not one-sided, because the direction of the flip is read
off the data: rejecting needs "error significantly below zero at alpha/2
AND loss significantly above zero at alpha/2" or the mirror image, and the
two regions are disjoint, so the size is at most alpha whatever the
dependence between the two statistics.

The earlier rule adjusted only the loss p-value and let the error-rate half
pass on an unadjusted interval, which is not a family-wise valid test of a
conjunction. It also carried a "suggestive" tier; that tier is gone.

Multiplicity. The family is fixed before any output is seen: every pair of
arms whose CLASS is eligible, times the H1 cost profiles
(``H1_PROFILES``). Holm step-down is applied to ``p_flip`` over that
family. The data-dependent gates below never remove a test from the family
(that would be selecting hypotheses on the data); they only withhold its
verdict.

Gates, per pair:

* class: both arms must be of an eligible class. Reference arms, the
  gold-keyed stub and (unless asked for as a positive control) locally
  trained classifiers are ``ineligible`` and are not tested at all.
* floor: both arms must pass strictly more tasks than the input-blind modal
  constant. Two arms that never read the input flip rankings by
  construction of the cost table; such a flip says nothing about models.
* power: both arms need at least ``MIN_ERRING_TASKS`` erring tasks, else
  ``no_verdict``.

Verdicts: ``supported``, ``not_observed``, ``no_verdict``, ``ineligible``.

Severity is a fixed property of the task, so the loss difference under any
profile K is ``sum_s K_s * (difference in error counts at severity s)``.
The per-severity difference vector is reported with intervals: it is the
whole of what a profile can see, and a flip needs it to have mixed signs.

Nothing here calls a model.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence

import numpy as np

from lossbench.metrics.bootstrap import (
    DEFAULT_SEED,
    _interval,
    _resampled,
    _two_sided_p,
    flag_can_fire,
    holm_adjust,
    min_attainable_holm_p,
    required_resamples,
    resample_indices,
)
from lossbench.schema import CostProfile, Severity

# The asymmetric profiles H1 is tested under. ``flat`` cannot flip (loss is
# K x errors, tests/test_flat_cost_theorem.py) and ``review_heavy`` is
# 5 x ``reconciliation`` on every severity, so it ranks every pair of arms
# identically and would only add a duplicate test to the family.
H1_PROFILES = ("reconciliation", "principal_risk")
MIN_ERRING_TASKS = 20
# Arm classes whose result can count toward H1. ``llm_endpoint`` is an
# OpenAI-compatible endpoint (hosted or locally served).
MODEL_CLASSES = ("llm_endpoint",)
# Classes allowed in a positive-control family, never in a model family.
CONTROL_CLASSES = ("trained_local",)
EVIDENCE_MODEL = "model"
EVIDENCE_CONTROL = "positive_control"
EVIDENCE_NONE = "none"
_SEVERITIES = tuple(s.value for s in Severity)

VERDICT_SUPPORTED = "supported"
VERDICT_NOT_OBSERVED = "not_observed"
VERDICT_NO_VERDICT = "no_verdict"
VERDICT_INELIGIBLE = "ineligible"

RULE_TEXT = (
    "p_flip = max(two-sided bootstrap p of the error-rate difference, two-sided "
    "bootstrap p of the loss difference) when the two point estimates have "
    "opposite signs, else 1. Holm step-down over (class-eligible pairs) x "
    f"{list(H1_PROFILES)}. A pair is 'supported' when any of its profiles has "
    "Holm-adjusted p_flip < alpha and both arms clear the modal floor and have "
    f">= {MIN_ERRING_TASKS} erring tasks."
)


def flip_p_value(
    loss_diff: float, error_rate_diff: float, loss_p: float, error_p: float
) -> float:
    """Intersection-union p-value for "loss order is opposite to error order"."""
    if loss_diff * error_rate_diff >= 0.0:
        return 1.0
    return float(max(loss_p, error_p))


def _pair_statistics(
    err_a: np.ndarray,
    err_b: np.ndarray,
    severities: np.ndarray,
    profiles: Mapping[str, CostProfile],
    trials: int,
    idx: np.ndarray,
    alpha: float,
) -> dict:
    d_err = err_a - err_b
    err_samples = _resampled(d_err, idx, mean=True)
    err_p = _two_sided_p(err_samples)
    point_err = float(d_err.mean())
    by_severity = {}
    for sev in _SEVERITIES:
        mask = severities == sev
        d_count = np.where(mask, d_err * trials, 0.0)
        lo, hi = _interval(_resampled(d_count, idx, mean=False), alpha)
        by_severity[sev] = {
            "n_tasks": int(mask.sum()),
            "errors_a": float((err_a[mask] * trials).sum()),
            "errors_b": float((err_b[mask] * trials).sum()),
            "diff": float(d_count.sum()),
            "diff_ci": [lo, hi],
        }
    signs = {np.sign(v["diff"]) for v in by_severity.values()} - {0.0}
    per_profile = {}
    for profile_id, profile in profiles.items():
        k = np.asarray([profile.severity_costs[s] for s in severities.tolist()], dtype=float)
        d_loss = d_err * trials * k
        loss_samples = _resampled(d_loss, idx, mean=False)
        lo, hi = _interval(loss_samples, alpha)
        loss_p = _two_sided_p(loss_samples)
        point_loss = float(d_loss.sum())
        disagree = np.count_nonzero(np.sign(loss_samples) * np.sign(err_samples) < 0)
        per_profile[profile_id] = {
            "loss_diff": point_loss,
            "loss_diff_ci": [lo, hi],
            "loss_diff_p": loss_p,
            "point_rank_disagrees": bool(point_loss * point_err < 0),
            "rank_disagreement_share": float(disagree / idx.shape[0]),
            "p_flip": flip_p_value(point_loss, point_err, loss_p, err_p),
            "p_flip_holm": None,
            "flip": None,
        }
    lo, hi = _interval(err_samples, alpha)
    return {
        "error_rate_diff": point_err,
        "error_rate_diff_ci": [lo, hi],
        "error_rate_diff_p": err_p,
        "severity_error_diff": by_severity,
        "severity_diff_mixed_sign": len(signs) == 2,
        "profiles": per_profile,
    }


def h1_report(
    errors: Mapping[str, Sequence[float]],
    arm_class: Mapping[str, str],
    severities: Sequence[Severity | str],
    strata: Sequence[str],
    profiles: Mapping[str, CostProfile],
    floor_pass_rate: float | None,
    *,
    trials: int = 1,
    eligible_classes: Sequence[str] = MODEL_CLASSES,
    alpha: float = 0.05,
    seed: int = DEFAULT_SEED,
    n_resamples: int | None = None,
    indices: np.ndarray | None = None,
    arm_diagnostics: Mapping[str, Mapping[str, float]] | None = None,
) -> dict:
    """H1 verdict for every pair of arms, with one Holm family.

    ``errors`` maps arm id -> per-task error fraction over ``trials`` (the
    same tasks, in the same order, for every arm). ``arm_class`` gives each
    arm's class; a pair is tested only when both classes are in
    ``eligible_classes``. ``floor_pass_rate`` is the modal-constant arm's
    pass rate on this suite (None withholds every verdict: a run without
    its floor cannot be gated). ``profiles`` must contain every profile in
    ``H1_PROFILES``.

    The returned ``evidence`` is ``"model"`` only when every eligible class
    is a model class; a family that admits a locally trained classifier is a
    ``"positive_control"`` and cannot be cited for H1. With no eligible pair
    it is ``"none"``.

    ``arm_diagnostics`` maps arm id -> extra per-arm fields (the runner's
    provider-error rate and parse rate) that are copied into the arm rows.
    A provider failure is scored as an error, so an arm's error count is
    only a statement about the model when its runner error rate is read
    next to it. The fields are reported, never gated on.
    """
    missing = [p for p in H1_PROFILES if p not in profiles]
    if missing:
        raise ValueError(f"profiles missing for H1: {missing}")
    unknown = sorted(set(eligible_classes) - set(MODEL_CLASSES) - set(CONTROL_CLASSES))
    if unknown:
        raise ValueError(f"classes that can never be H1-eligible: {unknown}")
    h1_profiles = {p: profiles[p] for p in H1_PROFILES}
    sev = np.asarray([getattr(s, "value", s) for s in severities])
    n = len(strata)
    arm_ids = list(errors)
    arrays = {a: np.asarray(errors[a], dtype=float) for a in arm_ids}
    if sev.size != n or any(v.size != n for v in arrays.values()):
        raise ValueError("every arm, severities and strata must have equal length")
    evidence = (
        EVIDENCE_MODEL if set(eligible_classes) <= set(MODEL_CLASSES) else EVIDENCE_CONTROL
    )
    eligible = [a for a in arm_ids if arm_class.get(a) in eligible_classes]
    pairs = list(itertools.combinations(eligible, 2))
    family_size = len(pairs) * len(h1_profiles)
    if not pairs:
        evidence = EVIDENCE_NONE  # nothing was tested, so there is nothing to cite
    if n_resamples is None:
        n_resamples = (
            indices.shape[0] if indices is not None else required_resamples(family_size, alpha)
        )
    can_fire = flag_can_fire(family_size, n_resamples, alpha)
    arm_rows = {
        a: {
            "class": arm_class.get(a),
            "class_eligible": a in eligible,
            "pass_rate": float(1.0 - arrays[a].mean()) if n else None,
            "erring_tasks": int(np.count_nonzero(arrays[a] > 0.0)),
            **dict((arm_diagnostics or {}).get(a, {})),
        }
        for a in arm_ids
    }
    rows = []
    if pairs:
        idx = indices if indices is not None else resample_indices(strata, n_resamples, seed)
        if idx.shape != (n_resamples, n):
            raise ValueError("indices must have shape (n_resamples, n_tasks)")
        for a, b in pairs:
            stats = _pair_statistics(
                arrays[a], arrays[b], sev, h1_profiles, trials, idx, alpha
            )
            rows.append({"arm_a": a, "arm_b": b, **stats})
        flat = [(row, pid) for row in rows for pid in h1_profiles]
        adjusted = holm_adjust([row["profiles"][pid]["p_flip"] for row, pid in flat])
        for (row, pid), p_adj in zip(flat, adjusted, strict=True):
            cell = row["profiles"][pid]
            cell["p_flip_holm"] = p_adj
            cell["flip"] = bool(p_adj < alpha) if can_fire else None
    for row in rows:
        gates = []
        for arm in (row["arm_a"], row["arm_b"]):
            info = arm_rows[arm]
            if floor_pass_rate is None:
                gates.append((VERDICT_NO_VERDICT, "no modal-floor arm on this suite"))
            elif info["pass_rate"] <= floor_pass_rate:
                gates.append(
                    (VERDICT_INELIGIBLE, f"{arm} does not pass more tasks than the modal floor")
                )
            elif info["erring_tasks"] < MIN_ERRING_TASKS:
                gates.append(
                    (VERDICT_NO_VERDICT, f"{arm} has fewer than {MIN_ERRING_TASKS} erring tasks")
                )
        blocking = sorted(gates, key=lambda g: g[0] != VERDICT_INELIGIBLE)
        if blocking:
            row["verdict"], row["verdict_reason"] = blocking[0]
        elif not can_fire:
            row["verdict"] = VERDICT_NO_VERDICT
            row["verdict_reason"] = "family too large for the resample count"
        elif any(cell["flip"] for cell in row["profiles"].values()):
            row["verdict"] = VERDICT_SUPPORTED
            row["verdict_reason"] = "Holm-adjusted p_flip < alpha under " + ", ".join(
                pid for pid, cell in row["profiles"].items() if cell["flip"]
            )
        else:
            row["verdict"] = VERDICT_NOT_OBSERVED
            row["verdict_reason"] = "no profile has Holm-adjusted p_flip < alpha"
    verdicts = [row["verdict"] for row in rows]
    return {
        "hypothesis": "H1: loss ranking reverses accuracy ranking under asymmetric cost",
        "evidence": evidence,
        "rule": RULE_TEXT,
        "profiles": list(h1_profiles),
        "eligible_classes": list(eligible_classes),
        "alpha": alpha,
        "min_erring_tasks": MIN_ERRING_TASKS,
        "modal_floor_pass_rate": floor_pass_rate,
        "unit": "task (trials clustered within task; resampling stratified by domain)",
        "n_tasks": n,
        "trials": trials,
        "n_resamples": n_resamples if pairs else None,
        "bootstrap_seed": seed if pairs else None,
        "family_size": family_size,
        "min_attainable_p_holm": (
            min_attainable_holm_p(family_size, n_resamples) if pairs else None
        ),
        "arms": arm_rows,
        "pairs": rows,
        "n_supported": verdicts.count(VERDICT_SUPPORTED),
        "n_not_observed": verdicts.count(VERDICT_NOT_OBSERVED),
        "n_no_verdict": verdicts.count(VERDICT_NO_VERDICT),
        "n_ineligible": verdicts.count(VERDICT_INELIGIBLE),
        "status": (
            "no class-eligible pair: H1 is not tested by this run"
            if not pairs
            else "tested"
        ),
    }


__all__ = [
    "CONTROL_CLASSES",
    "EVIDENCE_CONTROL",
    "EVIDENCE_MODEL",
    "EVIDENCE_NONE",
    "H1_PROFILES",
    "MIN_ERRING_TASKS",
    "MODEL_CLASSES",
    "RULE_TEXT",
    "VERDICT_INELIGIBLE",
    "VERDICT_NOT_OBSERVED",
    "VERDICT_NO_VERDICT",
    "VERDICT_SUPPORTED",
    "flip_p_value",
    "h1_report",
]
