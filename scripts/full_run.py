"""Full benchmark run: generate -> evaluate -> audit -> certificate -> report.

Produces the P3.6 release artifacts under a per-run directory
``artifacts/<run_id>/`` (run_id = UTC timestamp + runner + seed + max_steps)
so runs from different invocations never pile up in one directory:

    artifacts/<run_id>/leaderboard.json                machine-readable results, incl. floors
    artifacts/<run_id>/intervals.json                  paired task-bootstrap intervals, arm pairs
    artifacts/<run_id>/report.md                       frontier report (losses, sensitivities)
    artifacts/<run_id>/contamination_certificate.json  train/eval split certificate
    artifacts/<run_id>/model_cards/*.md                per-model cards
    artifacts/<run_id>/runconfig.json                  seed / runner / models / git revision
    artifacts/<run_id>/workload.duckdb                 audit ledger (fresh file per run)
    artifacts/<run_id>/completions.jsonl               every completion (real runs only)
    artifacts/<run_id>/artifact_manifest.json          hash/file manifest (real runs only)

The default runner is the deterministic stub (gold-keyed by task_id), so the
full pipeline runs anywhere with zero API keys. When LOSSBENCH_API_KEY is set
(plus LOSSBENCH_BASE_URL or --base-url), an OpenAI-compatible runner is used
for real inference. A real run must name its models (--models), and must
either set --max-cost with a --price for every model or say --unmetered:
a spend ceiling over an unpriced model never fires. Every completion is
written to completions.jsonl, and --replay-completions re-scores a run from
that file with zero calls (labelled `replay`, never H1 evidence).

Every run, stub or real, also scores three key-free arms on the same suite
(lossbench.runners.floors): a modal-constant floor, an input-blind enumerator
and a rule-oracle ceiling. They are the only non-degenerate numbers a stub
run contains, and the reference points a real run is read against.

The scored configuration is single-shot (--max-steps 1). Corrective retries
leak the verifier's verdict; a run with --max-steps > 1 is labelled
retry-assisted and carries no pass@1.

Usage:
    uv run python -m scripts.full_run --out artifacts --seed 7 --n-tasks 300
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from lossbench.artifact_manifest import write_manifest
from lossbench.contamination.monitor import monitor_report
from lossbench.costs.registry import list_cost_profiles, load_cost_profile
from lossbench.eval import EvalHarness, summarize_suite
from lossbench.generate import DOMAINS, generate_suite
from lossbench.generate.prompt import prompt_version
from lossbench.ledger import AuditLedger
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
from lossbench.metrics.calibration import ece
from lossbench.metrics.h1 import H1_PROFILES, h1_report
from lossbench.metrics.loss import severity_weighted_loss
from lossbench.report.frontier import frontier_report
from lossbench.runners import make_runner, make_stub_runner
from lossbench.runners.budget import BudgetedRunner, BudgetExceeded, BudgetTracker
from lossbench.runners.floors import FLOOR_ARMS, FLOOR_TRAIN_SEED, make_floor_runner
from lossbench.runners.openai_compat import DEFAULT_MAX_TOKENS
from lossbench.runners.recording import (
    COMPLETIONS_FILE,
    CompletionLog,
    RecordingRunner,
    ReplayRunner,
    ReplaySource,
)
from lossbench.runners.retry import RetryingRunner

# The split the floors are fitted on and the certificate compares against.
# The eval side of the certificate is the suite this run actually scores
# (args.seed), not a fixed seed nobody evaluated.
TRAIN_SEED = FLOOR_TRAIN_SEED
CERT_TRAIN_TASKS_PER_DOMAIN = 200

MODEL_IDS = [
    "reconforge-1.7b",
    "qwen3.8-27b",
    "nemotron-3.5-lightning",
    "deepseek-v4-flash",
]


RUNNER_STUB = "stub"
RUNNER_REAL = "openai_compat"
RUNNER_REPLAY = "replay"

# Arm classes (see _arm_classes). Only CLASS_LLM can count toward H1.
CLASS_LLM = "llm_endpoint"
CLASS_LLM_RETRY = "llm_endpoint_retry_assisted"
CLASS_REPLAY = "replayed_completions"

# Metric semantics written by new runs. Version 1 is the historical total-loss
# scoring of the committed seed-7 artifact; version 2 is mean-loss-per-trial,
# same-sample validated comparisons, and ranking-stability reporting.
METRIC_VERSION = 2


def parse_prices(specs: Sequence[str]) -> dict[str, tuple[float, float]]:
    """``MODEL=IN,OUT`` in USD per 1,000,000 tokens -> {model: (in, out)}.

    Per million because that is the unit providers publish. The in-repo
    registry (runners/baselines.py) is not consulted: its figures are
    unverified placeholders for placeholder model names.
    """
    prices: dict[str, tuple[float, float]] = {}
    for spec in specs:
        model, sep, rest = spec.partition("=")
        parts = rest.split(",")
        try:
            if not sep or not model.strip() or len(parts) != 2:
                raise ValueError
            price_in, price_out = float(parts[0]), float(parts[1])
        except ValueError:
            raise ValueError(
                f"--price {spec!r}: expected MODEL=IN,OUT in USD per 1M tokens"
            ) from None
        if not (price_in >= 0.0 and price_out >= 0.0):  # also rejects NaN
            raise ValueError(f"--price {spec!r}: prices must be non-negative numbers")
        prices[model.strip()] = (price_in, price_out)
    return prices


def real_run_refusals(
    model_ids: Sequence[str],
    models_given: bool,
    prices: dict[str, tuple[float, float]],
    max_cost: float,
    unmetered: bool,
    base_url: str | None,
) -> list[str]:
    """Reasons a real-inference run must not start. Empty means go.

    Checked before the first call. The failure this exists for: a model id
    with no price was charged at 0.0, so --max-cost never fired and the run
    reported a spend of $0.
    """
    refusals = []
    if not models_given:
        refusals.append(
            "a real run must name its models with --models; the default ids "
            "are placeholders that no provider serves"
        )
    if not base_url:
        refusals.append(
            "a real run must name its endpoint (--base-url or "
            "LOSSBENCH_BASE_URL) so it can be recorded"
        )
    unpriced = [m for m in model_ids if m not in prices]
    stray = sorted(set(prices) - set(model_ids))
    if stray:
        refusals.append(f"--price given for models that are not in the run: {stray}")
    if max_cost > 0.0:
        if unmetered:
            refusals.append("--unmetered and --max-cost are mutually exclusive")
        if unpriced:
            refusals.append(
                f"--max-cost is set but these models have no --price: {unpriced}. "
                "An unpriced model is charged 0, so the ceiling would never fire"
            )
        zero = [m for m in model_ids if m in prices and prices[m] == (0.0, 0.0)]
        if zero:
            refusals.append(
                f"--max-cost is set but these models are priced at 0: {zero}. "
                "Use --unmetered for an endpoint that costs nothing"
            )
    elif not unmetered:
        refusals.append(
            "a real run needs a spend ceiling: set --max-cost with a --price "
            "for every model, or pass --unmetered for a free endpoint"
        )
    return refusals


def _public_url(url: str | None) -> str | None:
    """The endpoint URL without userinfo, query or fragment (no credentials)."""
    if not url:
        return None
    parts = urlsplit(url)
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


def _runner_for(
    model_id: str,
    tasks,
    mode: str,
    tracker=None,
    base_url=None,
    prices=None,
    sampling=None,
    log=None,
    replay=None,
):
    """Build the runner for one model.

    The stub is gold-keyed by task id, so it bypasses the prompt entirely
    and every model scores perfectly; it is a pipeline smoke path, never a
    result. Real runners are wrapped in BudgetedRunner so one ceiling
    covers the whole run rather than one ceiling per model, and in
    RecordingRunner so every completion is kept. ``model_id`` is sent to the
    provider verbatim. Prices are USD per 1M tokens from --price; a model
    without one is charged 0, which real_run_refusals only allows under
    --unmetered.
    """
    if mode == RUNNER_STUB:
        return make_stub_runner(
            model_id, {t.id: json.dumps(t.gold, sort_keys=True) for t in tasks}
        )
    if mode == RUNNER_REPLAY:
        return ReplayRunner(model_id, replay)
    price_in, price_out = (prices or {}).get(model_id, (0.0, 0.0))
    runner = make_runner(
        "openai_compat",
        model_id=model_id,
        base_url=base_url,
        api_key_env="LOSSBENCH_API_KEY",
        cost_per_1k_in=price_in / 1000.0,
        cost_per_1k_out=price_out / 1000.0,
        **(sampling or {}),
    )
    runner = RetryingRunner(runner)
    if log is not None:
        runner = RecordingRunner(runner, log)
    return runner if tracker is None else BudgetedRunner(runner, tracker)


def _evaluate_arm(runner_for_domain, seed: int, n_tasks: int, trials: int, max_steps: int):
    """Evaluate one arm across all domains; returns (tasks, results, summary).

    ``runner_for_domain(domain, domain_tasks)`` builds the runner. Results
    are ordered task-major (all trials of task 0, then task 1, ...).
    """
    tasks = []
    results = []
    for domain in DOMAINS:
        domain_tasks = generate_suite(domain, seed=seed, n_tasks=n_tasks // len(DOMAINS))
        harness = EvalHarness(runner_for_domain(domain, domain_tasks), max_steps=max_steps)
        tasks.extend(domain_tasks)
        results.extend(harness.run_suite(domain_tasks, trials=trials, seed=1))
    return tasks, results, summarize_suite(results)


def _evaluate_model(
    model_id: str,
    seed: int,
    n_tasks: int,
    trials: int,
    mode: str,
    max_steps: int = 1,
    tracker=None,
    base_url=None,
    prices=None,
    sampling=None,
    log=None,
    replay=None,
):
    """Evaluate one model across all domains; returns (tasks, results, summary)."""
    return _evaluate_arm(
        lambda _domain, domain_tasks: _runner_for(
            model_id, domain_tasks, mode, tracker, base_url, prices, sampling, log, replay
        ),
        seed,
        n_tasks,
        trials,
        max_steps,
    )


def _severity_weighted_loss(
    tasks,
    results,
    trials: int,
    profile_id: str = "reconciliation",
    metric_version: int = METRIC_VERSION,
):
    profile = load_cost_profile(profile_id)
    errors = [not r.success for r in results]
    severities = [t.severity for t in tasks for _ in range(trials)]
    loss = severity_weighted_loss(errors, severities, profile)
    return loss if metric_version == 1 else loss / trials


def _per_task(
    tasks, results, trials: int, profile_id: str, metric_version: int = METRIC_VERSION
):
    """Per-task loss and error fraction: the bootstrap unit.

    Version 1 preserves the historical sum over trials. Version 2 is mean loss
    per trial, so a run with more repetitions does not mechanically report a
    larger operational loss for identical per-trial behavior.
    """
    profile = load_cost_profile(profile_id)
    losses, error_fracs = [], []
    scale = 1.0 if metric_version == 1 else 1.0 / trials
    for i, task in enumerate(tasks):
        n_err = sum(not r.success for r in results[i * trials : (i + 1) * trials])
        losses.append(n_err * profile.cost(task.severity) * scale)
        error_fracs.append(n_err / trials)
    return losses, error_fracs


def _calibration(results) -> dict:
    """ECE over the arm's own stated confidence, or an explicit non-measurement.

    If any trial has no usable stated confidence the ECE is None: computing
    it over a stand-in would publish a constant as if it were a measurement
    (the previous fallback gave exactly 0.1 for every arm).
    """
    confs = [
        (t.events[-1].observed_outcome or {}).get("confidence") if t.events else None
        for t in results
    ]
    n_stated = sum(c is not None for c in confs)
    if not results or n_stated < len(results):
        return {
            "ece": None,
            "n": len(results),
            "n_stated_confidence": n_stated,
            "note": "not measured: the arm did not state a usable confidence on every trial",
        }
    measured = ece(confs, [r.success for r in results])
    return {**measured, "n": len(results), "n_stated_confidence": n_stated}


def _row(arm_id: str, summary: dict, loss: float, calibration: dict, max_steps: int) -> dict:
    """One leaderboard row. pass@1 exists only for a single-shot run."""
    single_shot = max_steps == 1
    return {
        "model_id": arm_id,
        "pass_at_1": summary["pass_at_1"] if single_shot else None,
        "retry_assisted_pass": None if single_shot else summary["pass_at_1"],
        "pass_at_k": summary["pass_at_k"],
        "pass_k": summary["pass_k"],
        "false_success_rate": summary["false_success_rate"],
        "false_success_applicable": summary["false_success_applicable"],
        "parse_rate": summary["parse_rate"],
        "error_rate": summary["error_rate"],
        "severity_weighted_loss": round(loss, 4),
        "ece": calibration["ece"],
        "total_cost": summary["total_cost"],
        "mean_duration_ms": summary["mean_duration_ms"],
    }


STUB_BANNER = "STUB PIPELINE SMOKE OUTPUT"
_STUB_INTERVALS_NOTE = (
    "Model arms in this run are the gold-keyed stub (answers looked up by "
    "task id), not models. A comparison that involves one is arithmetic on "
    "the answer key, not a measurement: it is listed with measurement=false, "
    "belongs to no multiplicity family, and its 'separated' flag is null. "
    "Only reference_vs_reference comparisons are measurements here."
)


def _kind(a: str, b: str, reference_arms: set[str]) -> str:
    n_ref = (a in reference_arms) + (b in reference_arms)
    return ("model_vs_model", "model_vs_reference", "reference_vs_reference")[n_ref]


def _arm_classes(
    arm_ids: Sequence[str],
    references: set[str],
    use_stub: bool,
    model_class: str | None = None,
) -> dict:
    """Class of every arm: what kind of thing produced its answers.

    ``reference`` arms are the key-free floors and ceiling and ``stub`` is
    the gold-keyed smoke runner. A non-stub model arm has ``model_class``:
    ``llm_endpoint`` for a single-shot run against an OpenAI-compatible
    endpoint, ``llm_endpoint_retry_assisted`` when corrective retries were
    on (the retry tells the arm its answer failed, so its errors are not
    single-shot errors) and ``replayed_completions`` for a re-score from a
    completions file. Only ``llm_endpoint`` can count toward H1
    (``metrics.h1``).

    The class says which code path produced the answers. It does not prove
    that the endpoint is a language model; runconfig.json records the
    endpoint and the model ids the provider reported so that can be checked.
    """
    model = "stub" if use_stub else (model_class or CLASS_LLM)
    return {a: "reference" if a in references else model for a in arm_ids}


def _no_answer(result) -> bool:
    return bool(result.errored or not result.answered)


def _arm_diagnostics(arms: dict) -> dict:
    """Per-arm runner error rate and parse rate, over trials.

    A provider failure (after retries) is scored as an error. Reported in
    the H1 block so an arm's error count can be read against it.
    """
    out = {}
    for arm_id, (_tasks, results) in arms.items():
        n = len(results)
        out[arm_id] = {
            "runner_error_rate": sum(r.errored for r in results) / n if n else None,
            "runner_errored_trials": sum(r.errored for r in results),
            "parse_rate": sum(r.parse_ok for r in results) / n if n else None,
            # D008: a trial without an answer (failed call, empty content, no
            # JSON object, or an object with no verdict field).
            "no_answer_rate": sum(_no_answer(r) for r in results) / n if n else None,
            "no_answer_trials": sum(_no_answer(r) for r in results),
        }
    return out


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


def _certificate(args, use_stub: bool, runner_label: str | None = None) -> dict:
    """Train/eval certificate for the suite THIS run scored.

    Train is the seed the floor arms are fitted on (and the seed
    experiments/finetune exports); eval is exactly generate_suite(args.seed,
    args.n_tasks // domains) -- the scored tasks. An earlier revision
    certified seed 101 against seed 777 regardless of what was evaluated.
    ``valid`` requires zero exact AND zero content overlap, so evaluating on
    the train seed fails the certificate, as it must.
    """
    per_domain = args.n_tasks // len(DOMAINS)
    train = []
    eval_set = []
    for domain in DOMAINS:
        train += generate_suite(domain, seed=TRAIN_SEED, n_tasks=CERT_TRAIN_TASKS_PER_DOMAIN)
        eval_set += generate_suite(domain, seed=args.seed, n_tasks=per_domain)
    check = monitor_report(train, eval_set)
    return {
        # Same stub/real distinction the leaderboard and model cards carry --
        # without this, a stub run's certificate is byte-for-byte the same
        # shape a real run produces, silently undermining the "every artifact
        # carries an unmissable stub marker" guarantee.
        "runner": runner_label or (RUNNER_STUB if use_stub else RUNNER_REAL),
        "train_seed": TRAIN_SEED,
        "eval_seed": args.seed,
        "train_tasks": len(train),
        "eval_tasks": len(eval_set),
        "signature_overlap": check["overlap"],
        "content_overlap": check["content_overlap"],
        "template_twin_rate": check["template_twin_rate"],
        "template_twin_note": (
            "share of scored tasks whose digit-masked content also occurs in "
            "train; descriptive, a lower bound on template reuse, not a "
            "pass/fail criterion"
        ),
        "clean": check["clean"],
        "valid": check["overlap"] == 0.0 and check["content_overlap"] == 0.0,
    }


_STUB_CARD_BANNER = (
    "## ⚠️ STUB PIPELINE SMOKE OUTPUT\n\n"
    "This card is **not** a LossBench result. The runner is gold-keyed by task "
    "id, so every model scores perfectly by construction. Set LOSSBENCH_API_KEY "
    "for real inference.\n\n"
)

def _provenance() -> dict:
    """Full SHA, dirty flag and lockfile hash of this repo's state.

    Pinned to this file's own repo via -C -- otherwise a caller with a
    different cwd would record some *other* repository's SHA. The full SHA
    is recorded (a short one is ambiguous and the previous artifact's did not
    resolve); ``git_dirty`` says whether the tree matched it.
    """
    repo_root = Path(__file__).resolve().parent.parent

    def _git(*argv: str) -> str | None:
        try:
            return subprocess.check_output(
                ["git", "-C", str(repo_root), *argv], text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    revision = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no")
    lock = repo_root / "uv.lock"
    return {
        "git_revision": revision or "unknown",
        "git_dirty": None if status is None else bool(status),
        "uv_lock_sha256": (
            hashlib.sha256(lock.read_bytes()).hexdigest() if lock.exists() else None
        ),
    }


def _write_model_card(
    path: Path,
    model_id: str,
    summary: dict,
    loss: float,
    use_stub: bool,
    seed: int,
    max_steps: int,
) -> None:
    pass_label = "pass@1" if max_steps == 1 else f"retry-assisted pass ({max_steps} steps)"
    banner = _STUB_CARD_BANNER if use_stub else ""
    path.write_text(
        banner
        + f"""# {model_id} — LossBench finance-v1

| Metric | Value |
|---|---|
| {pass_label} | {summary['pass_at_1']:.3f} |
| pass^k | {summary['pass_k']:.3f} |
| false-success rate | n/a — self-verifying harness (see issue #10) |
| severity-weighted loss | {loss:.4f} |
| total cost | {summary['total_cost']:.4f} |

Evaluation: LossBench finance-v1 (reconciliation / payment_repair /
settlement), seed {seed}, max_steps {max_steps}, verifier-as-oracle. Severity costs are
pluggable inputs; see the severity-cost registry.

Run: `uv run python -m scripts.full_run`
"""
    )


def _honest_limits(use_stub: bool, max_steps: int, prompt_ver: int) -> list[str]:
    """Limits that match the run that actually happened."""
    limits = [
        "synthetic data only; severity costs are contested, sourced inputs",
        "floor and ceiling arms (modal_constant, blind_enumerator, rule_oracle) "
        "are key-free reference points, not models; an interval between two of "
        "them shows the instrument can separate arms, it is not evidence for H1",
        "intervals resample tasks within one generated suite (one suite seed); "
        "they do not cover variation across suite seeds or across model samples",
    ]
    if prompt_ver == 1:
        # True of prompt version 1 only. Version 2 (D011) states the
        # reconciliation rules in the verifier's own order, so emitting this
        # line for a version-2 run asserts a limitation the run does not have.
        limits.append(
            "the reconciliation prompt does not state every rule its verifier "
            "applies (amount tolerance, value-date rule); see docs/CLAIMS.md"
        )
    if use_stub:
        limits.insert(
            1,
            "STUB RUN: the runner is gold-keyed by task id, so every model "
            "scores perfectly by construction. These are not model results. "
            "Set LOSSBENCH_API_KEY for real inference.",
        )
    else:
        limits.insert(
            1,
            "single run, one seed; parse failures count as misses, and so do "
            "provider failures that survive the retries, a completion with "
            "no content among them (per-arm runner_error_rate, parse_rate and "
            "no_answer_rate are in the H1 block of intervals.json)",
        )
    if max_steps > 1:
        limits.insert(
            1,
            f"RETRY-ASSISTED RUN (max_steps={max_steps}): each corrective retry "
            "tells the arm its previous answer failed the verifier. Pass rates "
            "here are not pass@1; compare against blind_enumerator, which reads "
            "no input and still benefits.",
        )
    return limits


def _fmt_separated(comparison: dict) -> str:
    if not comparison["measurement"]:
        return "n/a (stub arm, not a measurement)"
    if comparison["separated"] is None:
        return "withheld (flag cannot fire)"
    return "yes" if comparison["separated"] else "no"


def _interval_notes(intervals: dict) -> list[str]:
    """Limit lines for the interval table: stub marking and the families."""
    notes = []
    if intervals.get("banner"):
        notes.append(f"paired intervals, {intervals['banner']}: {intervals['stub_note']}")
    for name, fam in intervals["families"].items():
        notes.append(
            f"paired intervals, family `{name}`: Holm over "
            f"{fam['n_comparisons']} comparisons across all cost "
            f"profiles; best attainable Holm-adjusted p "
            f"{fam['min_attainable_p_holm']:.4f} against alpha {fam['alpha']}; "
            f"{fam['n_separated']} separated."
        )
    if not intervals["families"]:
        notes.append("paired intervals: no comparison in this run is a measurement")
    h1 = intervals["h1"]
    if h1["pairs"]:
        notes.append(
            f"H1 ({h1['evidence']}): {h1['family_size']} tests (pairs x "
            f"{', '.join(h1['profiles'])}), Holm-adjusted intersection-union "
            f"p_flip; supported {h1['n_supported']}, not observed "
            f"{h1['n_not_observed']}, no verdict {h1['n_no_verdict']}, "
            f"ineligible {h1['n_ineligible']}."
        )
    else:
        notes.append(f"H1: {h1['status']} (arm classes: {intervals['arm_class']}).")
    return notes


def _fmt_ci(ci: list[float]) -> str:
    return f"[{ci[0]:.4f}, {ci[1]:.4f}]"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--n-tasks", type=int, default=300)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--cost-model", default="reconciliation")
    parser.add_argument(
        "--models",
        default=None,
        help="comma-separated model ids to evaluate (default: the placeholder set)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=1,
        help=(
            "1 (default) is the scored single-shot configuration. >1 enables "
            "corrective retries, which leak the verifier's verdict; such a run "
            "is labelled retry-assisted and reports no pass@1"
        ),
    )
    parser.add_argument(
        "--max-cost",
        type=float,
        default=0.0,
        help="hard USD ceiling for the whole run; 0 means unlimited",
    )
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint")
    parser.add_argument(
        "--price",
        action="append",
        default=[],
        metavar="MODEL=IN,OUT",
        help=(
            "price of one model in USD per 1M prompt,completion tokens; "
            "repeat per model. Required for every model when --max-cost is set"
        ),
    )
    parser.add_argument(
        "--unmetered",
        action="store_true",
        help="real run against an endpoint that costs nothing: no spend ceiling",
    )
    parser.add_argument(
        "--metric-version",
        type=int,
        choices=(1, 2),
        default=METRIC_VERSION,
        help=(
            "scoring semantics to write: 1 replays historical total-loss artifacts; "
            "2 (default) is mean-loss-per-trial with same-sample validation"
        ),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="sampling temperature sent to the endpoint (default: not sent)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="completion token cap sent with every call",
    )
    parser.add_argument(
        "--replay-completions",
        type=Path,
        default=None,
        metavar="COMPLETIONS_JSONL",
        help=(
            "re-score a real run from its completions.jsonl with zero calls; "
            "the output is labelled `replay` and is never H1 evidence"
        ),
    )
    args = parser.parse_args(argv)
    if args.max_steps < 1:
        parser.error("--max-steps must be >= 1")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be >= 1")
    # n_tasks is split evenly across the domains. Validating here, before the
    # run directory or any partial output exists, because the integer division
    # in _evaluate_arm/_certificate used to round a non-divisible count down
    # silently while runconfig.json and the leaderboard went on recording the
    # requested number -- so the metadata said more tasks were scored than
    # ever were. Zero or negative counts crashed halfway through the floors,
    # after some arms had already been written to the ledger.
    if args.n_tasks < 1:
        parser.error("--n-tasks must be >= 1")
    if args.n_tasks % len(DOMAINS) != 0:
        lower = args.n_tasks - args.n_tasks % len(DOMAINS)
        upper = lower + len(DOMAINS)
        valid_nearby = [str(v) for v in (lower, upper) if v >= 1]
        parser.error(
            f"--n-tasks must be divisible by {len(DOMAINS)} so every domain gets "
            f"an equal share; got {args.n_tasks} (nearest valid: "
            f"{' or '.join(valid_nearby)})"
        )
    if args.trials < 1:
        parser.error("--trials must be >= 1")
    model_ids = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models
        else list(MODEL_IDS)
    )
    clash = sorted(set(model_ids) & set(FLOOR_ARMS))
    if clash:
        parser.error(f"model ids collide with reserved floor arm names: {clash}")
    if args.replay_completions is not None:
        mode = RUNNER_REPLAY
    elif "LOSSBENCH_API_KEY" in os.environ:
        mode = RUNNER_REAL
    else:
        mode = RUNNER_STUB
    use_stub = mode == RUNNER_STUB
    runner_slug = mode
    try:
        prices = parse_prices(args.price)
    except ValueError as exc:
        parser.error(str(exc))
    base_url = args.base_url or os.environ.get("LOSSBENCH_BASE_URL")
    replay = None
    if mode == RUNNER_REAL:
        refusals = real_run_refusals(
            model_ids, bool(args.models), prices, args.max_cost, args.unmetered, base_url
        )
        if refusals:
            parser.error("refusing to start a real run:\n  - " + "\n  - ".join(refusals))
    elif mode == RUNNER_REPLAY:
        if not args.models:
            parser.error("--replay-completions needs --models (the arms to re-score)")
        replay = ReplaySource(args.replay_completions)
        absent = [m for m in model_ids if m not in replay.arms()]
        if absent or replay.problems:
            parser.error(
                f"cannot replay {args.replay_completions}: "
                f"arms not in the file {absent}; {replay.problems[:3]}"
            )
    if mode == RUNNER_REAL:
        model_class = CLASS_LLM if args.max_steps == 1 else CLASS_LLM_RETRY
    else:
        model_class = CLASS_REPLAY if mode == RUNNER_REPLAY else None
    sampling: dict = {"max_tokens": args.max_tokens}
    if args.temperature is not None:
        sampling["temperature"] = args.temperature
    # Seconds-precision timestamp, not just a date: two invocations with the
    # same seed/max_steps on the same day must not collide on run_dir and
    # silently share (and re-append to) one workload.duckdb.
    run_stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H%M%S")
    run_id = f"{run_stamp}-{runner_slug}-seed{args.seed}-steps{args.max_steps}"
    run_dir = args.out / run_id
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise SystemExit(
            f"run_dir {run_dir} already exists -- refusing to reuse/append to "
            "an existing run's artifacts and ledger. Re-run (the timestamp "
            "will differ) or remove the stale directory first."
        ) from None
    (run_dir / "model_cards").mkdir(exist_ok=True)

    metric_mode = "single_shot" if args.max_steps == 1 else "retry_assisted"
    runconfig = {
        "run_id": run_id,
        "seed": args.seed,
        "runner": runner_slug,
        "model_ids": model_ids,
        "floor_arms": list(FLOOR_ARMS),
        "floor_train_seed": TRAIN_SEED,
        "trials": args.trials,
        "max_steps": args.max_steps,
        "metric_mode": metric_mode,
        **({"metric_version": args.metric_version} if args.metric_version >= 2 else {}),
        "n_tasks": args.n_tasks,
        "cost_model": args.cost_model,
        # D011: which prompt text the tasks carried (generate/prompt.py).
        "prompt_version": prompt_version(),
        # n_resamples is a minimum: it scales with the comparison family so
        # the Holm flag stays reachable; intervals.json records the count used.
        "bootstrap": {"min_n_resamples": DEFAULT_RESAMPLES, "seed": DEFAULT_SEED},
        **_provenance(),
    }
    log = None
    if mode == RUNNER_REAL:
        log = CompletionLog(run_dir / COMPLETIONS_FILE)
        # What was asked of which endpoint. No credential is written: the
        # URL is stripped of userinfo and query, and the key never leaves
        # the environment. provider_model_ids and the completions hash are
        # filled in when the run ends (the file is rewritten below).
        runconfig["endpoint"] = {
            "base_url": _public_url(base_url),
            "requested_model_ids": {m: m for m in model_ids},
            "provider_model_ids": {},
            "temperature": args.temperature,
            "temperature_note": (
                "null means no temperature was sent and the endpoint's default applied"
            ),
            "max_tokens": args.max_tokens,
            "prices_usd_per_1m_tokens": {
                m: {"prompt": prices[m][0], "completion": prices[m][1]}
                for m in model_ids
                if m in prices
            },
            "max_cost_usd": args.max_cost if args.max_cost > 0.0 else None,
            "unmetered": bool(args.unmetered),
            "completions": {"file": COMPLETIONS_FILE, "status": "run in progress"},
        }
    elif mode == RUNNER_REPLAY:
        runconfig["replay"] = {
            "completions_sha256": replay.sha256,
            "n_records": len(replay),
            "note": (
                "re-score of stored completions; no endpoint was called and "
                "this directory is not a real-inference artifact"
            ),
        }
    (run_dir / "runconfig.json").write_text(json.dumps(runconfig, indent=2))

    tracker = BudgetTracker(args.max_cost) if mode == RUNNER_REAL else None
    ledger = AuditLedger(str(run_dir / "workload.duckdb"))

    model_rows = []
    floor_rows = []
    losses: dict[str, float] = {}
    ece_results: dict[str, dict] = {}
    arms: dict[str, tuple] = {}
    budget_abort_msg: str | None = None

    # Floors and ceiling first: key-free, deterministic, and scored on exactly
    # the suite, trials and max_steps the models get.
    for arm in FLOOR_ARMS:
        tasks, results, summary = _evaluate_arm(
            lambda domain, _tasks, arm=arm: make_floor_runner(arm, domain, TRAIN_SEED),
            args.seed,
            args.n_tasks,
            args.trials,
            args.max_steps,
        )
        loss = _severity_weighted_loss(
                tasks, results, args.trials, args.cost_model, args.metric_version
            )
        losses[arm] = round(loss, 4)
        ece_results[arm] = _calibration(results)
        arms[arm] = (tasks, results)
        floor_rows.append(_row(arm, summary, loss, ece_results[arm], args.max_steps))
        print(f"  [floor] {arm}: pass={summary['pass_at_1']:.4f} loss={loss:.4f}")

    for model_id in model_ids:
        try:
            tasks, results, summary = _evaluate_model(
                model_id,
                args.seed,
                args.n_tasks,
                args.trials,
                mode,
                max_steps=args.max_steps,
                tracker=tracker,
                base_url=base_url,
                prices=prices,
                sampling=sampling,
                log=log,
                replay=replay,
            )
        except BudgetExceeded as exc:
            print(f"  ABORT before finishing {model_id}: {exc}")
            budget_abort_msg = (
                f"Run aborted by BudgetExceeded before {model_id} "
                f"({len(model_rows)} of {len(model_ids)} models completed): {exc}"
            )
            break
        for trial in results:
            for event in trial.events:
                ledger.append(event)
        loss = _severity_weighted_loss(
                tasks, results, args.trials, args.cost_model, args.metric_version
            )
        losses[model_id] = round(loss, 4)
        ece_results[model_id] = _calibration(results)
        arms[model_id] = (tasks, results)
        model_rows.append(_row(model_id, summary, loss, ece_results[model_id], args.max_steps))
        _write_model_card(
            run_dir / "model_cards" / f"{model_id}.md",
            model_id,
            summary,
            loss,
            use_stub,
            args.seed,
            args.max_steps,
        )
        print(f"  {model_id}: pass={summary['pass_at_1']:.3f} "
              f"pass^k={summary['pass_k']:.3f} parse={summary['parse_rate']:.3f} "
              f"err={summary['error_rate']:.3f} loss={loss:.4f}")

    # Sensitivity curves from what each arm actually got wrong, at the real
    # severity of each item (an earlier revision gave every model the same
    # synthetic i % 9 == 0 pattern, so all curves were identical).
    patterns = {
        arm_id: {
            "errors": [not r.success for r in results],
            "severities": [t.severity for t in tasks for _ in range(args.trials)],
        }
        for arm_id, (tasks, results) in arms.items()
    }
    if replay is not None and (replay.problems or replay.unserved()):
        # The harness records a runner exception as a provider failure, so an
        # unfaithful replay would otherwise be scored and written as a result.
        raise SystemExit(
            f"replay does not reproduce the recorded run: {len(replay.problems)} "
            f"calls had no faithful record ({replay.problems[:3]}), "
            f"{replay.unserved()} recorded calls were never requested. "
            "Check --seed, --n-tasks, --trials, --max-steps and --models."
        )
    if log is not None:
        runconfig["endpoint"]["provider_model_ids"] = {
            m: ids for m in model_ids if (ids := log.provider_models(m))
        }
        runconfig["endpoint"]["completions"] = {
            "file": COMPLETIONS_FILE,
            "sha256": log.sha256(),
            "n_calls": log.n_calls,
            "n_provider_errors": log.n_errors,
            "status": "complete" if budget_abort_msg is None else "budget-aborted",
        }
        runconfig["endpoint"]["completions"]["n_without_usage"] = log.n_without_usage
        runconfig["endpoint"]["spend_usd"] = tracker.spent
        # D007. spend_usd includes upper bounds for completions that came
        # back without token usage and for failed calls or attempts that may
        # have been billed. The metered part is the difference.
        runconfig["endpoint"]["spend_upper_bound_part_usd"] = tracker.spent_upper_bound
        runconfig["endpoint"]["n_completions_without_usage"] = tracker.n_unmetered_completions
        runconfig["endpoint"]["n_possibly_billed_failures"] = (
            tracker.n_possibly_billed_failures
        )
        runconfig["endpoint"]["spend_note"] = (
            "spend_usd is metered cost plus spend_upper_bound_part_usd; the "
            "bound is (prompt bytes + 64) prompt tokens and max_tokens "
            "completion tokens per unmetered or possibly billed call"
        )
        (run_dir / "runconfig.json").write_text(json.dumps(runconfig, indent=2))
    intervals = _paired_intervals(
        arms, args.trials, FLOOR_ARMS, use_stub,
        model_class=model_class, runner_label=runner_slug,
        metric_version=args.metric_version,
    )
    pass_header = "pass@1" if args.max_steps == 1 else "retry-assisted pass"
    floor_section = {
        "id": "floors",
        "heading": "Floors and ceiling",
        "header": ("Arm", pass_header, "Loss", "ECE"),
        "rows": [
            (
                row["model_id"],
                f"{shown_pass:.4f}",
                f"{row['severity_weighted_loss']:.4f}",
                "not measured" if row["ece"] is None else f"{row['ece']:.4f}",
            )
            for row in floor_rows
            for shown_pass in [
                row["pass_at_1"] if args.max_steps == 1 else row["retry_assisted_pass"]
            ]
        ],
    }
    interval_section = {
        "id": "paired-intervals",
        "heading": (
            f"Paired intervals ({args.cost_model}; task bootstrap, "
            f"{intervals['n_resamples']} resamples, Holm-adjusted within family)"
        ),
        "header": (
            "A", "B", "loss A-B", "95% CI", "err-rate A-B", "95% CI",
            "family", "p (Holm)", "separated", "rank-disagreement share",
        ),
        "rows": [
            (
                c["arm_a"],
                c["arm_b"],
                f"{c['loss_diff']:.4f}",
                _fmt_ci(c["loss_diff_ci"]),
                f"{c['error_rate_diff']:.4f}",
                _fmt_ci(c["error_rate_diff_ci"]),
                c["family"] or "none (stub arm)",
                "n/a" if c["loss_diff_p_holm"] is None else f"{c['loss_diff_p_holm']:.4f}",
                _fmt_separated(c),
                f"{c['rank_disagreement_share']:.4f}",
            )
            for c in intervals["comparisons"]
            if c["cost_model"] == args.cost_model
        ],
    }
    report, markdown = frontier_report(
        model_losses=losses,
        severities=[],
        model_error_patterns=patterns,
        ece_results=ece_results,
        honest_limits=_honest_limits(use_stub, args.max_steps, prompt_version())
        + _interval_notes(intervals),
        suite="finance-v1",
        cost_model=args.cost_model,
        extra_sections=[floor_section, interval_section],
        include_ranking_stability=args.metric_version >= 2,
    )

    certificate = _certificate(args, use_stub, runner_slug)
    # partial is true for a stub run (always) OR a real run that a BudgetExceeded
    # abort cut short (model_rows has fewer entries than model_ids) -- either
    # way this is not a complete, final result and must not render as one.
    is_partial = use_stub or budget_abort_msg is not None or mode == RUNNER_REPLAY
    leaderboard_doc: dict = {
        "generated_at": report["metadata"]["generated_at"],
        "suite": "finance-v1",
        "cost_model": args.cost_model,
        "runner": runner_slug,
        "partial": is_partial,
        "seed": args.seed,
        "n_tasks": args.n_tasks,
        "trials": args.trials,
        "max_steps": args.max_steps,
        "metric_mode": metric_mode,
        **({"metric_version": args.metric_version} if args.metric_version >= 2 else {}),
        "models": model_rows,
        "floors": floor_rows,
        "floors_note": (
            "Key-free reference arms scored on the same suite: modal_constant "
            "and blind_enumerator never read the input (chance floor); "
            "rule_oracle applies the published domain rules to the prompt's "
            "INPUT block (ceiling). They are measurements even in a stub run."
        ),
        "calibration": {
            arm_id: {k: v for k, v in entry.items() if k != "curve"}
            for arm_id, entry in ece_results.items()
        },
    }
    if use_stub:
        # The stub is gold-keyed, so every model scores perfectly — this file
        # is a pipeline smoke artifact, never a result. The leaderboard Space
        # renders this banner as a loud warning (see issue #2); the publish
        # gate stays closed until a real run replaces it (issue #23).
        leaderboard_doc["banner"] = STUB_BANNER
        leaderboard_doc["partial_note"] = "Stub pipeline smoke output, not a real run."
    elif budget_abort_msg is not None:
        leaderboard_doc["banner"] = "PARTIAL RUN — BUDGET-ABORTED"
        leaderboard_doc["partial_note"] = budget_abort_msg
    elif mode == RUNNER_REPLAY:
        leaderboard_doc["banner"] = "REPLAY OF STORED COMPLETIONS — NOT A NEW RUN"
        leaderboard_doc["partial_note"] = (
            "Re-scored from a completions file with zero calls. It checks that "
            "stored completions give the stored scores; cite the original run."
        )
    (run_dir / "leaderboard.json").write_text(json.dumps(leaderboard_doc, indent=2))
    (run_dir / "report.md").write_text(markdown)
    (run_dir / "intervals.json").write_text(json.dumps(intervals, indent=2))
    (run_dir / "contamination_certificate.json").write_text(
        json.dumps(certificate, indent=2)
    )
    if mode == RUNNER_REAL:
        # A real artifact is not re-derivable. Seal the file set the run itself
        # wrote; later annexes (server_calls.jsonl/full_run.log/h1_validity...)
        # must be followed by an explicit manifest rewrite before commit.
        write_manifest(run_dir)

    print(f"artifacts written to {run_dir}/")
    print(f"  run_id                        {run_id}")
    print(f"  leaderboard.json              {len(model_rows)} models, {len(floor_rows)} floors")
    print(f"  intervals.json                {intervals['n_comparisons']} comparisons")
    print(f"  report.md                     {len(markdown.splitlines())} lines")
    print(f"  contamination certificate:    valid={certificate['valid']}")
    print(f"  ledger verify:                {ledger.verify()}")
    if tracker is not None:
        print(f"  spend:                        ${tracker.spent:.4f}")


if __name__ == "__main__":
    main()
