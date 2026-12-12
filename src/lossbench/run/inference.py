"""Paired inference, H1 reporting, and bootstrap intervals for benchmark runs."""

import itertools
from collections.abc import Sequence

from lossbench.costs.registry import list_cost_profiles, load_cost_profile
from lossbench.metrics.bootstrap import (
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    MAX_RESAMPLES,
    RESOLUTION_FACTOR,
    flag_can_fire,
    holm_adjust,
    min_attainable_holm_p,
    p_value_floor,
    paired_task_bootstrap,
    required_resamples,
    resample_indices,
)
from lossbench.metrics.h1 import H1_PROFILES, h1_report
from lossbench.run.arms import _arm_classes, _arm_diagnostics, _no_answer
from lossbench.run.common import (
    _STUB_INTERVALS_NOTE,
    CLASS_LLM,
    CLASS_LLM_RETRY,
    CLASS_REPLAY,
    METRIC_VERSION,
    RUNNER_REAL,
    RUNNER_STUB,
    STUB_BANNER,
)
from lossbench.run.scoring import _kind, _per_task
from lossbench.runners.floors import FLOOR_ARMS


def _h1(
    arms: dict,
    trials: int,
    references: set[str],
    use_stub: bool,
    alpha: float,
    model_class: str | None = None,
) -> dict:
    """H1 verdict block for intervals.json (``metrics.h1.h1_report``)."""
    arm_ids = list(arms)
    tasks = arms[arm_ids[0]][0] if arm_ids else []
    errors = {}
    runner_errors = {}
    for arm_id, (_tasks, results) in arms.items():
        errors[arm_id] = [
            sum(not r.success for r in results[i * trials : (i + 1) * trials]) / trials
            for i in range(len(tasks))
        ]
        # D007: a task counts as provider-failed when any of its trials did.
        runner_errors[arm_id] = [
            any(r.errored for r in results[i * trials : (i + 1) * trials])
            for i in range(len(tasks))
        ]
    # D008: ... and as unanswered when any of its trials gave no answer.
    no_answer = {
        arm_id: [
            any(_no_answer(r) for r in results[i * trials : (i + 1) * trials])
            for i in range(len(tasks))
        ]
        for arm_id, (_tasks, results) in arms.items()
    }
    floor = errors.get("modal_constant")
    floor_pass = None if not floor else 1.0 - sum(floor) / len(floor)
    report = h1_report(
        errors,
        _arm_classes(arm_ids, references, use_stub, model_class),
        [t.severity for t in tasks],
        [t.domain for t in tasks],
        {p: load_cost_profile(p) for p in H1_PROFILES},
        floor_pass,
        trials=trials,
        alpha=alpha,
        arm_diagnostics=_arm_diagnostics(arms),
        runner_errors=runner_errors,
        no_answer=no_answer,
    )
    if not report["pairs"] and model_class == CLASS_LLM_RETRY:
        report["status"] = (
            "retry-assisted run: corrective retries leak the verifier's verdict, "
            "so H1 is not tested by this run"
        )
    elif not report["pairs"] and model_class == CLASS_REPLAY:
        report["status"] = (
            "replay of stored completions: a re-score, not a run; H1 is read "
            "from the original artifact"
        )
    return report

def _paired_intervals(
    arms: dict,
    trials: int,
    reference_arms: Sequence[str] = FLOOR_ARMS,
    use_stub: bool = False,
    alpha: float = 0.05,
    model_class: str | None = None,
    runner_label: str | None = None,
    metric_version: int = METRIC_VERSION,
    regime_metadata: dict | None = None,
) -> dict:
    """Paired task-bootstrap for every pair of arms under every cost profile.

    ``arms`` maps arm id -> (tasks, results). All arms were scored on the
    same tasks in the same order, so the comparison is paired.

    Multiplicity. Comparisons are split into families by the ROLE of the two
    arms, which is fixed before any data is seen (never by the observed
    difference, which would be selecting hypotheses on the data):

    * ``models``: every comparison that involves a model arm (model vs model,
      model vs reference), under every cost profile. This is the family any
      claim about models belongs to.
    * ``reference_controls``: the key-free reference arms against each other.
      These are instrument controls, not hypotheses about models, so they do
      not dilute the model family and are adjusted on their own.

    Holm step-down is applied within each family to the loss-difference
    p-values. Family-wise error is controlled at ``alpha`` per family, not
    across the two together.

    Resolution. The bootstrap p-value has a floor of 2/(n_resamples+1), so
    the resample count is scaled with the largest family
    (``required_resamples``). If a family is still too large for
    "adjusted p < alpha" to be reachable, its ``separated`` flags are None:
    a flag that cannot fire is not reported as "not separated".

    Stub runs. A stub model arm is gold-keyed; comparisons involving one are
    kept for pipeline coverage but marked ``measurement: false``, placed in
    no family, and never flagged.
    """
    arm_ids = list(arms)
    if metric_version >= 2:
        expected = None
        for arm_id in arm_ids:
            tasks, results = arms[arm_id]
            ids = [task.id for task in tasks]
            if expected is None:
                expected = ids
            elif ids != expected:
                raise ValueError(
                    "metric v2 requires identical same-sample task order for every arm; "
                        f"{arm_id} differs"
                )
            if len(results) != len(tasks) * trials:
                raise ValueError(
                    f"metric v2 requires complete same-sample trials for {arm_id}: "
                    f"{len(results)} results for {len(tasks)} tasks x {trials} trials"
                )
            expected_trial_order = [
                task.id for task in tasks for _ in range(trials)
            ]
            try:
                result_trial_order = [result.task_id for result in results]
            except AttributeError as exc:
                raise ValueError(
                    f"metric v2 requires complete same-sample trials for {arm_id}: "
                    "every result must carry task_id in task-major trial order"
                ) from exc
            if result_trial_order != expected_trial_order:
                raise ValueError(
                    f"metric v2 requires complete same-sample trials for {arm_id}: "
                    "result task IDs must exactly match task-major trial order"
                )
    references = set(reference_arms)
    stub_arms = [a for a in arm_ids if a not in references] if use_stub else []
    strata = [t.domain for t in arms[arm_ids[0]][0]] if arm_ids else []
    profiles = list_cost_profiles()
    pairs = list(itertools.combinations(arm_ids, 2))

    def family_of(a: str, b: str) -> str | None:
        if a in stub_arms or b in stub_arms:
            return None
        return (
            "reference_controls"
            if _kind(a, b, references) == "reference_vs_reference"
            else "models"
        )

    family_sizes: dict[str, int] = {}
    for a, b in pairs:
        family = family_of(a, b)
        if family is not None:
            family_sizes[family] = family_sizes.get(family, 0) + len(profiles)
    n_resamples = required_resamples(max(family_sizes.values(), default=0), alpha)
    indices = resample_indices(strata, n_resamples, DEFAULT_SEED) if pairs else None

    comparisons = []
    for profile_id in profiles:
        per = {
            a: _per_task(arms[a][0], arms[a][1], trials, profile_id, metric_version)
            for a in arm_ids
        }
        for a, b in pairs:
            stats = paired_task_bootstrap(
                per[a][0], per[b][0], per[a][1], per[b][1], strata,
                n_resamples=n_resamples, alpha=alpha, indices=indices,
            )
            lo, hi = stats["loss_diff_ci"]
            family = family_of(a, b)
            comparisons.append(
                {
                    "cost_model": profile_id,
                    "arm_a": a,
                    "arm_b": b,
                    "kind": _kind(a, b, references),
                    "family": family,
                    "measurement": family is not None,
                    **stats,
                    # Descriptive and unadjusted: the percentile interval
                    # excludes zero. Not a multiplicity-controlled claim.
                    "loss_ci_excludes_zero": bool(lo > 0.0 or hi < 0.0),
                    "loss_diff_p_holm": None,
                    "separated": None,
                    "separated_note": (
                        "stub arm: not a measurement" if family is None else None
                    ),
                }
            )

    families = {}
    for family, size in sorted(family_sizes.items()):
        members = [c for c in comparisons if c["family"] == family]
        can_fire = flag_can_fire(size, n_resamples, alpha)
        adjusted = holm_adjust([c["loss_diff_p"] for c in members])
        for comparison, p_adj in zip(members, adjusted, strict=True):
            comparison["loss_diff_p_holm"] = p_adj
            if can_fire:
                comparison["separated"] = p_adj < alpha
            else:
                comparison["separated_note"] = (
                    "flag withheld: the family is too large for an adjusted "
                    "p below alpha to be reachable at this resample count"
                )
        families[family] = {
            "n_comparisons": size,
            "alpha": alpha,
            "min_attainable_p_holm": min_attainable_holm_p(size, n_resamples),
            "flag_can_fire": can_fire,
            "n_separated": sum(c["separated"] is True for c in members),
        }

    doc = {
        "runner": runner_label or (RUNNER_STUB if use_stub else RUNNER_REAL),
        "unit": "task (trials clustered within task; resampling stratified by domain)",
        "statistic": (
            "arm_a minus arm_b; total severity-weighted loss and mean error rate"
            if metric_version == 1
            else "arm_a minus arm_b; mean severity-weighted loss per trial and mean error rate"
        ),
        "n_resamples": n_resamples,
        "n_resamples_rule": (
            f"max({DEFAULT_RESAMPLES}, smallest n with m * 2/(n+1) <= alpha/"
            f"{RESOLUTION_FACTOR} for the largest family m), capped at {MAX_RESAMPLES}"
        ),
        "p_value_floor": p_value_floor(n_resamples),
        "bootstrap_seed": DEFAULT_SEED,
        **({"metric_version": metric_version} if metric_version >= 2 else {}),
        **(regime_metadata or {}),
        "n_comparisons": len(comparisons),
        "n_measurements": sum(c["measurement"] for c in comparisons),
        "reference_arms": [a for a in arm_ids if a in references],
        "multiplicity": (
            "Holm step-down on loss_diff_p within each family; families are "
            "fixed by arm role (models: any comparison involving a model arm; "
            "reference_controls: reference arms against each other), x cost "
            "profiles. Error is controlled at alpha per family, not jointly. "
            "'separated' is null when the comparison is not a measurement or "
            "the flag cannot fire."
        ),
        "families": families,
        "arm_class": _arm_classes(arm_ids, references, use_stub, model_class),
        "h1": _h1(arms, trials, references, use_stub, alpha, model_class),
        "comparisons": comparisons,
    }
    if model_class == CLASS_REPLAY:
        # A replay is never H1 evidence, so its own h1 block tests nothing.
        # This second block applies the rule to the replayed arms as if they
        # were endpoint arms, so `make artifact-check` can compare every pair
        # verdict with the original run's. It is a re-score, labelled as one.
        rescored = _h1(arms, trials, references, use_stub, alpha, CLASS_LLM)
        rescored["evidence"] = "none"
        rescored["status"] = (
            "re-score of stored completions under the endpoint-arm rule, for "
            "comparison with the original artifact only; never cite this block"
        )
        doc["h1_rescored_for_comparison"] = rescored
    if use_stub:
        # Same marker the leaderboard, certificate and model cards carry, so
        # this file cannot be read on its own as a set of model results.
        doc = {
            "banner": STUB_BANNER,
            "stub_note": _STUB_INTERVALS_NOTE,
            "stub_model_arms": stub_arms,
            **doc,
        }
    return doc
