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

The default runner is the deterministic stub (gold-keyed by task_id), so the
full pipeline runs anywhere with zero API keys. When LOSSBENCH_API_KEY is set
(plus optional LOSSBENCH_BASE_URL / LOSSBENCH_MODEL_ID), an OpenAI-compatible
runner is used for real inference.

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
from datetime import UTC, datetime
from pathlib import Path

from lossbench.contamination.monitor import monitor_report
from lossbench.costs.registry import list_cost_profiles, load_cost_profile
from lossbench.eval import EvalHarness, summarize_suite
from lossbench.generate import DOMAINS, generate_suite
from lossbench.ledger import AuditLedger
from lossbench.metrics.bootstrap import (
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    holm_adjust,
    paired_task_bootstrap,
)
from lossbench.metrics.calibration import ece
from lossbench.metrics.loss import severity_weighted_loss
from lossbench.report.frontier import frontier_report
from lossbench.runners import make_runner, make_stub_runner
from lossbench.runners.baselines import BASELINE_MODELS
from lossbench.runners.budget import BudgetedRunner, BudgetExceeded, BudgetTracker
from lossbench.runners.floors import FLOOR_ARMS, FLOOR_TRAIN_SEED, make_floor_runner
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


def _runner_for(model_id: str, tasks, use_stub: bool, tracker=None, base_url=None):
    """Build the runner for one model.

    The stub is gold-keyed by task id, so it bypasses the prompt entirely
    and every model scores perfectly; it is a pipeline smoke path, never a
    result. Real runners are wrapped in BudgetedRunner so one ceiling
    covers the whole run rather than one ceiling per model.
    """
    if use_stub:
        return make_stub_runner(
            model_id, {t.id: json.dumps(t.gold, sort_keys=True) for t in tasks}
        )
    pricing = BASELINE_MODELS.get(model_id, {})
    runner = make_runner(
        "openai_compat",
        model_id=model_id,
        base_url=base_url or os.environ.get("LOSSBENCH_BASE_URL"),
        api_key_env="LOSSBENCH_API_KEY",
        cost_per_1k_in=pricing.get("cost_per_1k_in", 0.0),
        cost_per_1k_out=pricing.get("cost_per_1k_out", 0.0),
    )
    runner = RetryingRunner(runner)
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
    use_stub: bool,
    max_steps: int = 1,
    tracker=None,
    base_url=None,
):
    """Evaluate one model across all domains; returns (tasks, results, summary)."""
    return _evaluate_arm(
        lambda _domain, domain_tasks: _runner_for(
            model_id, domain_tasks, use_stub, tracker, base_url
        ),
        seed,
        n_tasks,
        trials,
        max_steps,
    )


def _severity_weighted_loss(tasks, results, trials: int, profile_id: str = "reconciliation"):
    profile = load_cost_profile(profile_id)
    errors = [not r.success for r in results]
    severities = [t.severity for t in tasks for _ in range(trials)]
    return severity_weighted_loss(errors, severities, profile)


def _per_task(tasks, results, trials: int, profile_id: str):
    """Per-task loss (summed over trials) and error fraction: the bootstrap unit."""
    profile = load_cost_profile(profile_id)
    losses, error_fracs = [], []
    for i, task in enumerate(tasks):
        n_err = sum(not r.success for r in results[i * trials : (i + 1) * trials])
        losses.append(n_err * profile.cost(task.severity))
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


def _paired_intervals(arms: dict, trials: int) -> dict:
    """Paired task-bootstrap for every pair of arms under every cost profile.

    ``arms`` maps arm id -> (tasks, results). All arms were scored on the
    same tasks in the same order, so the comparison is paired. Holm
    correction is applied across the whole family (pairs x profiles) to the
    loss-difference p-values; ``separated`` uses the adjusted value.
    """
    arm_ids = list(arms)
    strata = [t.domain for t in arms[arm_ids[0]][0]] if arm_ids else []
    comparisons = []
    for profile_id in list_cost_profiles():
        per = {a: _per_task(arms[a][0], arms[a][1], trials, profile_id) for a in arm_ids}
        for a, b in itertools.combinations(arm_ids, 2):
            stats = paired_task_bootstrap(per[a][0], per[b][0], per[a][1], per[b][1], strata)
            comparisons.append({"cost_model": profile_id, "arm_a": a, "arm_b": b, **stats})
    adjusted = holm_adjust([c["loss_diff_p"] for c in comparisons])
    for comparison, p_adj in zip(comparisons, adjusted, strict=True):
        comparison["loss_diff_p_holm"] = p_adj
        comparison["separated"] = p_adj < comparison["alpha"]
    return {
        "unit": "task (trials clustered within task; resampling stratified by domain)",
        "statistic": "arm_a minus arm_b; total severity-weighted loss and mean error rate",
        "n_resamples": DEFAULT_RESAMPLES,
        "bootstrap_seed": DEFAULT_SEED,
        "n_comparisons": len(comparisons),
        "multiplicity": "Holm step-down over all pairs x cost profiles, on loss_diff_p",
        "comparisons": comparisons,
    }


def _certificate(args, use_stub: bool) -> dict:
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
        "runner": "stub" if use_stub else "openai_compat",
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


def _honest_limits(use_stub: bool, max_steps: int) -> list[str]:
    """Limits that match the run that actually happened."""
    limits = [
        "synthetic data only; severity costs are contested, sourced inputs",
        "floor and ceiling arms (modal_constant, blind_enumerator, rule_oracle) "
        "are key-free reference points, not models; an interval between two of "
        "them shows the instrument can separate arms, it is not evidence for H1",
        "intervals resample tasks within one generated suite (one suite seed); "
        "they do not cover variation across suite seeds or across model samples",
        "the reconciliation prompt does not state every rule its verifier "
        "applies (amount tolerance, value-date rule); see docs/CLAIMS.md",
    ]
    if use_stub:
        limits.insert(
            1,
            "STUB RUN: the runner is gold-keyed by task id, so every model "
            "scores perfectly by construction. These are not model results. "
            "Set LOSSBENCH_API_KEY for real inference.",
        )
    else:
        limits.insert(1, "single run, one seed; parse failures count as misses")
    if max_steps > 1:
        limits.insert(
            1,
            f"RETRY-ASSISTED RUN (max_steps={max_steps}): each corrective retry "
            "tells the arm its previous answer failed the verifier. Pass rates "
            "here are not pass@1; compare against blind_enumerator, which reads "
            "no input and still benefits.",
        )
    return limits


def _fmt_ci(ci: list[float]) -> str:
    return f"[{ci[0]:.4f}, {ci[1]:.4f}]"


def main() -> None:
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
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("--max-steps must be >= 1")
    model_ids = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models
        else list(MODEL_IDS)
    )
    clash = sorted(set(model_ids) & set(FLOOR_ARMS))
    if clash:
        parser.error(f"model ids collide with reserved floor arm names: {clash}")
    use_stub = "LOSSBENCH_API_KEY" not in os.environ
    runner_slug = "stub" if use_stub else "openai_compat"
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
        "n_tasks": args.n_tasks,
        "cost_model": args.cost_model,
        "bootstrap": {"n_resamples": DEFAULT_RESAMPLES, "seed": DEFAULT_SEED},
        **_provenance(),
    }
    (run_dir / "runconfig.json").write_text(json.dumps(runconfig, indent=2))

    tracker = None if use_stub else BudgetTracker(args.max_cost)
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
        loss = _severity_weighted_loss(tasks, results, args.trials, args.cost_model)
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
                use_stub,
                max_steps=args.max_steps,
                tracker=tracker,
                base_url=args.base_url,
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
        loss = _severity_weighted_loss(tasks, results, args.trials, args.cost_model)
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
    intervals = _paired_intervals(arms, args.trials)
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
            f"{intervals['n_comparisons']} comparisons, Holm-adjusted)"
        ),
        "header": (
            "A", "B", "loss A-B", "95% CI", "err-rate A-B", "95% CI",
            "p (Holm)", "separated", "rank-disagreement share",
        ),
        "rows": [
            (
                c["arm_a"],
                c["arm_b"],
                f"{c['loss_diff']:.4f}",
                _fmt_ci(c["loss_diff_ci"]),
                f"{c['error_rate_diff']:.4f}",
                _fmt_ci(c["error_rate_diff_ci"]),
                f"{c['loss_diff_p_holm']:.4f}",
                "yes" if c["separated"] else "no",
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
        honest_limits=_honest_limits(use_stub, args.max_steps),
        suite="finance-v1",
        cost_model=args.cost_model,
        extra_sections=[floor_section, interval_section],
    )

    certificate = _certificate(args, use_stub)
    # partial is true for a stub run (always) OR a real run that a BudgetExceeded
    # abort cut short (model_rows has fewer entries than model_ids) -- either
    # way this is not a complete, final result and must not render as one.
    is_partial = use_stub or budget_abort_msg is not None
    leaderboard_doc: dict = {
        "generated_at": report["metadata"]["generated_at"],
        "suite": "finance-v1",
        "cost_model": args.cost_model,
        "runner": "stub" if use_stub else "openai_compat",
        "partial": is_partial,
        "seed": args.seed,
        "n_tasks": args.n_tasks,
        "trials": args.trials,
        "max_steps": args.max_steps,
        "metric_mode": metric_mode,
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
        leaderboard_doc["banner"] = "STUB PIPELINE SMOKE OUTPUT"
        leaderboard_doc["partial_note"] = "Stub pipeline smoke output, not a real run."
    elif budget_abort_msg is not None:
        leaderboard_doc["banner"] = "PARTIAL RUN — BUDGET-ABORTED"
        leaderboard_doc["partial_note"] = budget_abort_msg
    (run_dir / "leaderboard.json").write_text(json.dumps(leaderboard_doc, indent=2))
    (run_dir / "report.md").write_text(markdown)
    (run_dir / "intervals.json").write_text(json.dumps(intervals, indent=2))
    (run_dir / "contamination_certificate.json").write_text(
        json.dumps(certificate, indent=2)
    )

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
