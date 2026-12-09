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

* runner errors (docs/DECISIONS.md D007): a provider failure is scored as
  an error, so a failure pattern can imitate a severity skew. Two guards.
  An arm whose runner error rate is above ``MAX_RUNNER_ERROR_RATE`` gets
  ``no_verdict``. Below it, the rule is run a second time with every task
  on which either arm's call failed at the provider counted as a tie (zero
  difference for both arms, which for these sign tests is the same as
  dropping the task from both). A pair keeps ``supported`` or
  ``not_observed`` only when both analyses give it; otherwise
  ``no_verdict``.
* no answer (docs/DECISIONS.md D008): a provider can fail without raising,
  by returning HTTP 200 with empty content or with an error message as the
  completion. Empty content is a provider failure and falls under the two
  guards above. A completion that is not an answer (no JSON object, or an
  object with no ``verdict`` field) cannot be told from a provider message,
  so, when the caller passes ``no_answer``: an arm whose no-answer rate is
  above ``MAX_NO_ANSWER_RATE`` gets ``no_verdict``, and the rule is run a
  third time with every task on which either arm failed or gave no answer
  counted as a tie. All analyses must agree.
* tail (D007): a bootstrap that saw zero errors at a severity gives that
  term zero variance. When the arm with the LOWER loss under a profile has
  zero observed errors at a severity, a flip under that profile counts only
  if the loss interval clears zero by ``K_s`` times the one-sided
  ``1 - TAIL_ALPHA`` upper bound on the expected error count given zero
  observed in ``n_s`` tasks (about three errors), summed over such
  severities. A flip that fails this is withheld; if no other profile
  flips the pair gets ``no_verdict``. The guard covers the zero-observed
  case only; with one or more observed errors the interval is the
  bootstrap's.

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
from typing import Any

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
# docs/DECISIONS.md D007. An arm with a higher share of trials that failed at
# the provider (after retries) gets no verdict.
MAX_RUNNER_ERROR_RATE = 0.01
# docs/DECISIONS.md D008. An arm with a higher share of trials that ended
# without an answer (provider failure, empty content, no JSON object, or an
# object without a verdict) gets no verdict. Equal to the share the D005
# smoke already allows (parse rate at least 95%).
MAX_NO_ANSWER_RATE = 0.05
NO_ANSWER_RULE_TEXT = (
    f"D008: no verdict for an arm whose no-answer rate exceeds {MAX_NO_ANSWER_RATE} "
    "(no answer: the provider call failed, the content was empty, no JSON object "
    "could be read, or the object has no verdict field); the verdict must also "
    "hold with every task on which either arm gave no answer counted as a tie."
)
# One-sided level of the zero-observed tail bound (the "rule of three").
TAIL_ALPHA = 0.05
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
    f">= {MIN_ERRING_TASKS} erring tasks. D007: no verdict for an arm whose runner "
    f"error rate exceeds {MAX_RUNNER_ERROR_RATE}; the verdict must also hold with "
    "tasks on which either arm's provider call failed counted as ties; a flip "
    "under a profile is withheld when the lower-loss arm has zero observed errors "
    "at a severity and the loss interval does not clear zero by the cost of the "
    f"{1 - TAIL_ALPHA:.0%} upper bound on its unobserved error count there."
)


def zero_count_upper_bound(n_tasks: int, alpha: float = TAIL_ALPHA) -> float:
    """Upper bound on the expected error count given zero errors in ``n_tasks``.

    One-sided ``1 - alpha`` Clopper-Pearson bound on the rate, times
    ``n_tasks``: ``n * (1 - alpha ** (1 / n))``, which tends to
    ``-ln(alpha)`` (3.0 at 0.05) as n grows.
    """
    if n_tasks <= 0:
        return 0.0
    return float(n_tasks * (1.0 - alpha ** (1.0 / n_tasks)))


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
    keep: np.ndarray | None = None,
) -> dict:
    """Paired statistics for one pair. ``keep`` (bool per task) marks the
    tasks that count; the others contribute a zero difference for both arms
    and are left out of the per-severity task counts."""
    if keep is None:
        keep = np.ones(err_a.shape[0], dtype=bool)
    err_a = np.where(keep, err_a, 0.0)
    err_b = np.where(keep, err_b, 0.0)
    d_err = err_a - err_b
    err_samples = _resampled(d_err, idx, mean=True)
    err_p = _two_sided_p(err_samples)
    point_err = float(d_err.mean())
    by_severity: dict[str, dict[str, Any]] = {}
    for sev in _SEVERITIES:
        mask = (severities == sev) & keep
        d_count = np.where(mask, d_err * trials, 0.0)
        lo, hi = _interval(_resampled(d_count, idx, mean=False), alpha)
        by_severity[sev] = {
            "n_tasks": int(mask.sum()),
            "errors_a": float((err_a[mask] * trials).sum()),
            "errors_b": float((err_b[mask] * trials).sum()),
            "diff": float(d_count.sum()),
            "diff_ci": [lo, hi],
        }
    signs = {np.sign(float(v["diff"])) for v in by_severity.values()} - {0.0}
    per_profile = {}
    for profile_id, profile in profiles.items():
        k = np.asarray([profile.severity_costs[s] for s in severities.tolist()], dtype=float)
        d_loss = d_err * trials * k
        loss_samples = _resampled(d_loss, idx, mean=False)
        lo, hi = _interval(loss_samples, alpha)
        loss_p = _two_sided_p(loss_samples)
        point_loss = float(d_loss.sum())
        disagree = np.count_nonzero(np.sign(loss_samples) * np.sign(err_samples) < 0)
        # Tail guard (D007). The arm with the lower loss is the one whose
        # unobserved errors would shrink or reverse the difference.
        lower = None if point_loss == 0.0 else ("arm_b" if point_loss > 0.0 else "arm_a")
        zero_sevs: list[str] = []
        for sev_name in _SEVERITIES:
            n_tasks_at_sev = int(by_severity[sev_name]["n_tasks"])
            lower_errors = float(by_severity[sev_name]["errors_" + lower[-1]]) if lower else 1.0
            if lower is not None and n_tasks_at_sev > 0 and lower_errors == 0.0:
                zero_sevs.append(sev_name)
        margin = float(
            sum(
                profile.severity_costs[sev_name]
                * trials
                * zero_count_upper_bound(int(by_severity[sev_name]["n_tasks"]))
                for sev_name in zero_sevs
            )
        )
        clears = margin == 0.0 or (lo > margin if point_loss > 0.0 else hi < -margin)
        per_profile[profile_id] = {
            "loss_diff": point_loss,
            "loss_diff_ci": [lo, hi],
            "loss_diff_p": loss_p,
            "point_rank_disagrees": bool(point_loss * point_err < 0),
            "rank_disagreement_share": float(disagree / idx.shape[0]),
            "p_flip": flip_p_value(point_loss, point_err, loss_p, err_p),
            "p_flip_holm": None,
            "flip": None,
            "flip_before_tail_guard": None,
            "tail_guard": {
                "lower_loss_arm": lower,
                "zero_error_severities": zero_sevs,
                "margin": margin,
                "clears": bool(clears),
            },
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


def _apply_holm(rows: list[dict], profile_ids: Sequence[str], alpha: float, can_fire: bool):
    """Holm over (rows x profiles); sets p_flip_holm and the two flip flags."""
    flat = [(row, pid) for row in rows for pid in profile_ids]
    adjusted = holm_adjust([row["profiles"][pid]["p_flip"] for row, pid in flat])
    for (row, pid), p_adj in zip(flat, adjusted, strict=True):
        cell = row["profiles"][pid]
        cell["p_flip_holm"] = p_adj
        if can_fire:
            raw = bool(p_adj < alpha)
            cell["flip_before_tail_guard"] = raw
            cell["flip"] = raw and cell["tail_guard"]["clears"]


def _outcome(profiles: Mapping[str, dict]) -> tuple[str, str]:
    """(verdict, reason) from one analysis' profile cells, gates aside."""
    flipped = [pid for pid, cell in profiles.items() if cell["flip"]]
    if flipped:
        return VERDICT_SUPPORTED, "Holm-adjusted p_flip < alpha under " + ", ".join(flipped)
    withheld = [
        pid
        for pid, cell in profiles.items()
        if cell["flip_before_tail_guard"] and not cell["tail_guard"]["clears"]
    ]
    if withheld:
        return VERDICT_NO_VERDICT, (
            "flip under " + ", ".join(withheld) + " withheld by the tail guard: the "
            "lower-loss arm has zero observed errors at "
            + ", ".join(
                sorted({s for p in withheld for s in profiles[p]["tail_guard"][
                    "zero_error_severities"]})
            )
            + " and the loss interval does not clear the bound on what it could not see"
        )
    return VERDICT_NOT_OBSERVED, "no profile has Holm-adjusted p_flip < alpha"


def _shown(value: object) -> str:
    """A rate as the gate reasons print it; a value that is no number, as it is."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return repr(value)
    return f"{value:.4f}"


def _exceeds(value: object, limit: float) -> bool:
    """Is a stated rate above ``limit``? None means "not stated" and does
    not gate; anything else that is not a finite number does (a NaN compares
    false with everything and would otherwise pass)."""
    if value is None:
        return False
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return True
    return not value <= limit


def _tie_sensitivity(
    rows: list[dict],
    arrays: Mapping[str, np.ndarray],
    drop: Mapping[str, np.ndarray],
    sev: np.ndarray,
    profiles: Mapping[str, CostProfile],
    trials: int,
    idx: np.ndarray,
    alpha: float,
    can_fire: bool,
) -> list[dict]:
    """Every pair scored again, same family and indices, with each task
    flagged in ``drop`` for either arm counted as a tie."""
    n = sev.size
    sens_rows = []
    for row in rows:
        a, b = row["arm_a"], row["arm_b"]
        keep = ~(drop[a] | drop[b])
        dropped = int(n - np.count_nonzero(keep))
        if dropped == 0:
            stats = {k: row[k] for k in ("error_rate_diff", "error_rate_diff_p")}
            stats["profiles"] = {
                pid: dict(cell, tail_guard=dict(cell["tail_guard"]))
                for pid, cell in row["profiles"].items()
            }
        else:
            full = _pair_statistics(arrays[a], arrays[b], sev, profiles, trials, idx, alpha, keep)
            stats = {k: full[k] for k in ("error_rate_diff", "error_rate_diff_p", "profiles")}
        sens_rows.append(
            {
                "dropped_tasks": dropped,
                "erring_tasks_a": int(np.count_nonzero((arrays[a] > 0.0) & keep)),
                "erring_tasks_b": int(np.count_nonzero((arrays[b] > 0.0) & keep)),
                **stats,
            }
        )
    _apply_holm(sens_rows, list(profiles), alpha, can_fire)
    return sens_rows


# (pair-row key, what was set aside, what counted as ties, decision entry)
_SENSITIVITIES = (
    (
        "runner_error_sensitivity",
        "provider-failed tasks are set aside",
        "tasks on which a provider call failed counted as ties",
        "D007",
    ),
    (
        "no_answer_sensitivity",
        "tasks without an answer are set aside",
        "tasks on which an arm gave no answer counted as ties",
        "D008",
    ),
)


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
    runner_errors: Mapping[str, Sequence[bool]] | None = None,
    no_answer: Mapping[str, Sequence[bool]] | None = None,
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
    next to it. An arm whose ``runner_error_rate`` is above
    ``MAX_RUNNER_ERROR_RATE`` gets ``no_verdict`` (D007).

    ``runner_errors`` maps arm id -> per-task flag, true when any trial of
    that task failed at the provider. When given, every pair is also scored
    with the tasks flagged for either arm counted as ties, and a verdict
    stands only if both analyses agree (D007). When it is None the block
    says so and ``lossbench.eval.h1_protocol`` rejects it for a model run.

    ``no_answer`` maps arm id -> per-task flag, true when any trial of that
    task ended without an answer (D008; a provider failure is one such
    case). When given, every pair is scored once more with the tasks flagged
    for either arm counted as ties, an arm whose ``no_answer_rate`` is above
    ``MAX_NO_ANSWER_RATE`` gets ``no_verdict``, and the block carries the
    D008 fields. When it is None the block carries none of them (so a
    family that has no completions, such as the trained-local control, is
    scored exactly as before D008) and ``h1_protocol`` rejects it for a
    model run.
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
    failed = None
    if runner_errors is not None:
        failed = {a: np.asarray(runner_errors.get(a, [False] * n), dtype=bool) for a in arm_ids}
        if any(v.size != n for v in failed.values()):
            raise ValueError("runner_errors must have one flag per task for every arm")
    unanswered = None
    if no_answer is not None:
        unanswered = {a: np.asarray(no_answer.get(a, [False] * n), dtype=bool) for a in arm_ids}
        if any(v.size != n for v in unanswered.values()):
            raise ValueError("no_answer must have one flag per task for every arm")
        if failed is not None:  # a failed call is a call without an answer
            unanswered = {a: unanswered[a] | failed[a] for a in arm_ids}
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
        _apply_holm(rows, list(h1_profiles), alpha, can_fire)
        if failed is not None:
            # D007 sensitivity: same family, same indices, with every task on
            # which either arm's provider call failed counted as a tie.
            sens_rows = _tie_sensitivity(
                rows, arrays, failed, sev, h1_profiles, trials, idx, alpha, can_fire
            )
            for row, sens in zip(rows, sens_rows, strict=True):
                row["runner_error_sensitivity"] = sens
        else:
            for row in rows:
                row["runner_error_sensitivity"] = None
        if unanswered is not None:
            # D008 sensitivity: the same again for every task without an answer.
            sens_rows = _tie_sensitivity(
                rows, arrays, unanswered, sev, h1_profiles, trials, idx, alpha, can_fire
            )
            for row, sens in zip(rows, sens_rows, strict=True):
                row["no_answer_sensitivity"] = sens
    for row in rows:
        gates = []
        for arm in (row["arm_a"], row["arm_b"]):
            info = arm_rows[arm]
            if floor_pass_rate is None:
                gates.append((VERDICT_NO_VERDICT, "no modal-floor arm on this suite"))
            elif not isinstance(info["pass_rate"], (int, float)):
                gates.append((VERDICT_NO_VERDICT, f"{arm} has no pass rate"))
            elif info["pass_rate"] <= floor_pass_rate:
                gates.append(
                    (VERDICT_INELIGIBLE, f"{arm} does not pass more tasks than the modal floor")
                )
            elif not isinstance(info["erring_tasks"], (int, float)):
                gates.append((VERDICT_NO_VERDICT, f"{arm} has no erring-task count"))
            elif info["erring_tasks"] < MIN_ERRING_TASKS:
                gates.append(
                    (VERDICT_NO_VERDICT, f"{arm} has fewer than {MIN_ERRING_TASKS} erring tasks")
                )
            elif _exceeds(info.get("runner_error_rate"), MAX_RUNNER_ERROR_RATE):
                gates.append(
                    (
                        VERDICT_NO_VERDICT,
                        f"{arm} runner error rate {_shown(info['runner_error_rate'])} exceeds "
                        f"{MAX_RUNNER_ERROR_RATE} (D007): its errors are not all the model's",
                    )
                )
            elif unanswered is not None and _exceeds(
                info.get("no_answer_rate"), MAX_NO_ANSWER_RATE
            ):
                gates.append(
                    (
                        VERDICT_NO_VERDICT,
                        f"{arm} no-answer rate {_shown(info.get('no_answer_rate'))} exceeds "
                        f"{MAX_NO_ANSWER_RATE} (D008): its errors may not all be the model's",
                    )
                )
        blocking = sorted(gates, key=lambda g: g[0] != VERDICT_INELIGIBLE)
        if blocking:
            row["verdict"], row["verdict_reason"] = blocking[0]
        elif not can_fire:
            row["verdict"] = VERDICT_NO_VERDICT
            row["verdict_reason"] = "family too large for the resample count"
        else:
            row["verdict"], row["verdict_reason"] = _outcome(row["profiles"])
            primary = row["verdict"]
            for key, set_aside, as_ties, entry in _SENSITIVITIES:
                sensitivity = row.get(key)
                if not isinstance(sensitivity, dict):
                    continue
                min_erring = min(
                    sensitivity["erring_tasks_a"], sensitivity["erring_tasks_b"]
                )
                if min_erring < MIN_ERRING_TASKS:
                    sensitivity["verdict"] = VERDICT_NO_VERDICT
                    sensitivity["verdict_reason"] = (
                        f"fewer than {MIN_ERRING_TASKS} erring tasks for an arm once "
                        f"{set_aside}"
                    )
                else:
                    sensitivity["verdict"], sensitivity["verdict_reason"] = _outcome(
                        sensitivity["profiles"]
                    )
                if (
                    row["verdict"] in (VERDICT_SUPPORTED, VERDICT_NOT_OBSERVED)
                    and sensitivity["verdict"] != primary
                ):
                    row["verdict_reason"] = (
                        f"all tasks: {primary}; with the {sensitivity['dropped_tasks']} "
                        f"{as_ties}: "
                        f"{sensitivity['verdict']} ({sensitivity['verdict_reason']}). The two must "
                        f"agree ({entry})"
                    )
                    row["verdict"] = VERDICT_NO_VERDICT
    verdicts = [row["verdict"] for row in rows]
    d008 = (
        {}
        if unanswered is None
        else {
            "max_no_answer_rate": MAX_NO_ANSWER_RATE,
            "no_answer_sensitivity": "computed",
            "no_answer_rule": NO_ANSWER_RULE_TEXT,
        }
    )
    return {
        "hypothesis": "H1: loss ranking reverses accuracy ranking under asymmetric cost",
        "evidence": evidence,
        "rule": RULE_TEXT,
        "profiles": list(h1_profiles),
        "eligible_classes": list(eligible_classes),
        "alpha": alpha,
        "min_erring_tasks": MIN_ERRING_TASKS,
        "max_runner_error_rate": MAX_RUNNER_ERROR_RATE,
        "runner_error_sensitivity": (
            "computed" if failed is not None else "not computed: no per-task runner errors given"
        ),
        **d008,
        "tail_guard_alpha": TAIL_ALPHA,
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
    "MAX_NO_ANSWER_RATE",
    "MAX_RUNNER_ERROR_RATE",
    "MIN_ERRING_TASKS",
    "MODEL_CLASSES",
    "NO_ANSWER_RULE_TEXT",
    "RULE_TEXT",
    "TAIL_ALPHA",
    "VERDICT_INELIGIBLE",
    "VERDICT_NOT_OBSERVED",
    "VERDICT_NO_VERDICT",
    "VERDICT_SUPPORTED",
    "flip_p_value",
    "h1_report",
    "zero_count_upper_bound",
]
