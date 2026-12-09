"""Per-arm scoring primitives for benchmark runs."""

from typing import cast

from lossbench.costs.registry import load_cost_profile
from lossbench.metrics.calibration import ece
from lossbench.metrics.loss import severity_weighted_loss
from lossbench.run.common import METRIC_VERSION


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
    measured = ece(cast(list[float], confs), [r.success for r in results])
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

def _kind(a: str, b: str, reference_arms: set[str]) -> str:
    n_ref = (a in reference_arms) + (b in reference_arms)
    return ("model_vs_model", "model_vs_reference", "reference_vs_reference")[n_ref]
