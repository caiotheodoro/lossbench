"""P2.7 cost-sensitivity frontier + report wiring.

Assembles the canonical benchmark report: per-model severity-weighted loss,
cost-sensitivity curves, and (when available) calibration/deferral data —
the artifact that shows WHERE rankings flip as cost ratios change.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

from lossbench.metrics.sensitivity import cost_sensitivity_curves, ranking_stability
from lossbench.report.generator import build_report, render_markdown
from lossbench.schema import Severity


def frontier_report(
    model_losses: dict[str, float],
    severities: Sequence[Severity],
    model_error_patterns: dict[str, dict] | None = None,
    cost_ratios: Sequence[float] = (1.0, 2.0, 5.0, 10.0, 100.0),
    ece_results: dict[str, dict] | None = None,
    deferral_results: dict[str, float] | None = None,
    honest_limits: list[str] | None = None,
    suite: str = "finance-v1",
    cost_model: str = "reconciliation",
    extra_sections: list[dict] | None = None,
    include_ranking_stability: bool = False,
    metric_version: int = 1,
    loss_denominator: float = 1.0,
    regime_metadata: dict | None = None,
) -> tuple[dict, str]:
    """Build (report_dict, markdown) for the benchmark release.

    model_error_patterns feeds cost_sensitivity_curves (see P1.13); when
    given, the report gains a sensitivities section and the honest-limits
    note that rankings depend on the cost regime. model_losses must contain
    at least one model.
    """
    curves = (
        cost_sensitivity_curves(
            model_error_patterns,
            severities,
            cost_ratios,
            loss_denominator=loss_denominator,
        )
        if model_error_patterns
        else None
    )
    report = build_report(
        model_losses=model_losses,
        sensitivities=curves,
        ranking_stability=(
            ranking_stability(
                model_error_patterns,
                severities,
                cost_ratios,
                loss_denominator=loss_denominator,
            )
            if include_ranking_stability and model_error_patterns
            else None
        ),
        ece_results=ece_results,
        deferral_results=deferral_results,
        metadata={
            "generated_at": datetime.now(UTC).isoformat(),
            "suite": suite,
            "cost_model": cost_model,
            **(
                {
                    "metric_version": str(metric_version),
                    "loss_semantics": "mean_per_trial",
                }
                if metric_version >= 2
                else {}
            ),
            **(regime_metadata or {}),
        },
        honest_limits=honest_limits or [],
        extra_sections=extra_sections,
    )
    return report, render_markdown(report)
