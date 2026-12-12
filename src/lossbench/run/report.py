"""Human-readable run-report helpers."""

from pathlib import Path

from lossbench.run.common import _STUB_CARD_BANNER


def _write_model_card(
    path: Path,
    model_id: str,
    summary: dict,
    loss: float,
    use_stub: bool,
    seed: int,
    max_steps: int,
    real_sampling: dict | None = None,
    n_tasks: int | None = None,
    metric_version: int = 1,
    regime_metadata: dict | None = None,
) -> None:
    task_regime = (regime_metadata or {}).get("task_regime")
    if task_regime == "schema_recovery":
        pass_label = f"schema-recovery pass ({max_steps} steps; not pass@1)"
    elif task_regime == "legacy_oracle_contaminated_retry":
        pass_label = (
            f"oracle-contaminated retry-assisted pass ({max_steps} steps; not pass@1)"
        )
    elif task_regime == "legacy_single_shot":
        pass_label = (
            "legacy first-call pass (under-stamped frozen-harness evidence; "
            "not current pass@1 evidence)"
        )
    else:
        pass_label = (
            "pass@1" if max_steps == 1 else f"retry-assisted pass ({max_steps} steps)"
        )
    banner = _STUB_CARD_BANNER if use_stub else ""
    cost_reporting = (real_sampling or {}).get("cost_reporting") or {}
    model_cost_report = (cost_reporting.get("models") or {}).get(model_id, {})
    has_cost_schema = (
        real_sampling is not None and real_sampling.get("cost_reporting") is not None
    )
    cost_label = (
        "mean endpoint token cost per task (USD, all evaluated calls; not operational loss)"
        if has_cost_schema or not use_stub
        else "total cost"
    )
    unmetered_cost_na = (
        model_cost_report.get("status") == "not_applicable_unmetered_endpoint_no_token_rate"
    )
    normalized_cost = (
        summary["total_cost"] / n_tasks
        if cost_reporting and n_tasks
        else summary["total_cost"]
    )
    if unmetered_cost_na:
        cost_value = "n/a — unmetered endpoint; local compute cost not measured"
    elif model_cost_report.get("status") == "priced_from_user_supplied_rate_attestation":
        rate_source = str(model_cost_report["rate_source"]).replace("|", "\\|")
        cost_value = (
            f"{normalized_cost:.4f} (rate source: {rate_source}; "
            f"rate date: {model_cost_report['rate_date']})"
        )
    elif cost_reporting:
        cost_value = "n/a — incomplete token-rate provenance"
    elif use_stub:
        # The regenerable stub artifact is byte-compared by the artifact gate.
        # Its loud gold-keyed smoke banner is the consumer warning; this zero is
        # deterministic stub accounting, not an endpoint price or model result.
        cost_value = f"{normalized_cost:.4f}"
    else:
        cost_value = (
            "n/a — unavailable: no token-cost reporting schema or sourced rate; "
            "legacy total_cost accounting is suppressed rather than displayed as a price"
        )
    loss_label = (
        "severity-weighted loss (mean per trial; same all-trial sample as pass^k)"
        if metric_version >= 2
        else "severity-weighted loss"
    )
    pass_note = (
        "pass@1 is secondary first-trial descriptive evidence and is never the "
        "accuracy side of a divergence claim."
        if metric_version >= 2 and max_steps == 1
        else ""
    )
    pass_note_block = f"{pass_note}\n" if pass_note else ""
    sampling_block = ""
    if real_sampling is not None and "temperature" in real_sampling:
        sampling_block = f"""
Sampling requested: temperature {real_sampling['temperature']},
max_tokens {real_sampling['max_tokens']}, trial-seed base {real_sampling['seed_base']}
with trial t requesting base + t
(recorded seeds {real_sampling['requested_trial_seeds']}). Seed is a request parameter;
some gateways ignore it, so this is a requested-deterministic configuration, not a
guarantee of reproducible endpoint output.
"""
    regime_block = ""
    evaluation_text = (
        "Evaluation: LossBench finance-v1 (reconciliation / payment_repair /\n"
        "settlement), seed {seed}, max_steps {max_steps}, verifier-as-oracle."
    )
    if regime_metadata is not None:
        regime_lines = "\n".join(
            f"- `{key}`: `{regime_metadata[key]}`"
            for key in (
                "regime_schema",
                "harness_id",
                "harness_revision",
                "harness_version",
                "max_steps",
                "task_regime",
                "feedback_scope",
                "oracle_feedback",
                "pass1_eligible",
                "headline_eligible",
                "measurement_status",
            )
            if key in regime_metadata
        )
        regime_block = f"\nEvaluation regime:\n{regime_lines}\n"
        if task_regime == "single_shot":
            evaluation_text = (
                "Evaluation: LossBench finance-v1 (reconciliation / payment_repair /\n"
                "settlement), seed {seed}, max_steps {max_steps}, oracle-free "
                "single-shot harness; the domain verifier scores but returns no "
                "model-visible feedback."
            )
        elif task_regime == "schema_recovery":
            evaluation_text = (
                "Evaluation: LossBench finance-v1 (reconciliation / payment_repair /\n"
                "settlement), seed {seed}, max_steps {max_steps}, schema-recovery "
                "regime; only output-contract failures may be returned to the model."
            )
        elif task_regime == "legacy_single_shot":
            evaluation_text = (
                "Evaluation: LossBench finance-v1 (reconciliation / payment_repair /\n"
                "settlement), seed {seed}, max_steps {max_steps}, explicit legacy "
                "frozen-harness replay; under-stamped historical evidence."
            )
        else:
            evaluation_text = (
                "Evaluation: LossBench finance-v1 (reconciliation / payment_repair /\n"
                "settlement), seed {seed}, max_steps {max_steps}, explicit legacy "
                "frozen-harness replay; corrective feedback was verifier-derived "
                "and oracle-contaminated."
            )
    path.write_text(
        banner
        + f"""# {model_id} — LossBench finance-v1

| Metric | Value |
|---|---|
| {pass_label} | {summary['pass_at_1']:.3f} |
| pass^k | {summary['pass_k']:.3f} |
| false-success rate | n/a — self-verifying harness (see issue #10) |
| {loss_label} | {loss:.4f} |
| {cost_label} | {cost_value} |

{evaluation_text.format(seed=seed, max_steps=max_steps)} Severity costs are
pluggable inputs; see the severity-cost registry.
{sampling_block}{regime_block}
{pass_note_block}Run: `uv run python -m scripts.full_run`
"""
    )

def _honest_limits(
    use_stub: bool,
    max_steps: int,
    prompt_ver: int,
    regime_metadata: dict | None = None,
) -> list[str]:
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
    if regime_metadata is not None:
        task_regime = regime_metadata.get("task_regime")
        if task_regime == "single_shot":
            limits.insert(
                1,
                "oracle-free single-shot regime (max_steps=1): the domain "
                "verifier scores after the call and sends no model-visible "
                "feedback; this is the only clean/pass@1/headline regime.",
            )
        elif task_regime == "schema_recovery":
            limits.insert(
                1,
                f"SCHEMA-RECOVERY RETRY-ASSISTED RUN (max_steps={max_steps}): "
                "a retry may report only a published output-contract failure; "
                "it is not clean single-shot, pass@1, H1, or headline evidence.",
            )
        elif task_regime == "legacy_single_shot":
            limits.insert(
                1,
                "LEGACY UNDER-STAMPED REPLAY (max_steps=1): frozen-harness "
                "stored completions are re-scored for machinery validation only; "
                "the evidence predates the regime-stamp contract.",
            )
        elif task_regime == "legacy_oracle_contaminated_retry":
            limits.insert(
                1,
                f"LEGACY ORACLE-CONTAMINATED RETRY-ASSISTED RUN (max_steps={max_steps}): "
                "the frozen corrective path disclosed verifier failure; it is "
                "non-evidence for pass@1, H1, or any headline claim.",
            )
    elif max_steps > 1:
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
