"""Click commands for the lossbench CLI (P1.9 skeleton).

Every command reads or writes JSON/YAML through the pydantic contract models;
all JSON output is emitted with sorted keys for deterministic ordering.
Validation failures surface as click.BadParameter with exit code 1.
"""

from __future__ import annotations

import functools
import json
import math
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import Any

import click
from pydantic import ValidationError

from lossbench.costs.registry import (
    list_cost_profiles,
    load_cost_profile,
    load_cost_profile_file,
)
from lossbench.metrics.calibration import ece
from lossbench.metrics.loss import severity_weighted_loss
from lossbench.policy.engine import PolicyEngine
from lossbench.policy.fit import fit_escalation_threshold
from lossbench.policy.severity import lookup_event_severity
from lossbench.replay.simulator import ReplayLab
from lossbench.schema import (
    CostProfile,
    DecisionEvent,
    DecisionRequest,
    DecisionResponse,
    PolicyBundle,
    Severity,
)
from lossbench.util.strict_json import strict_json_loads
from lossbench.util.yaml_config import YamlConfigError, load_yaml_mapping, load_yaml_model

_JSONL_BLANK_CHARS = frozenset(" \t\r")


def _lf_lines(text: str) -> list[str]:
    """Split strict LF-delimited JSONL without treating U+2028/U+2029 as rows."""
    return text.split("\n")


def _blank_jsonl_line(raw: str) -> bool:
    """Whether one LF-delimited row is blank JSON whitespace outside LF itself."""
    return all(character in _JSONL_BLANK_CHARS for character in raw)


def _exit_on_error(fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except click.ClickException as exc:
            click.echo(f"Error: {exc.format_message()}", err=True)
            raise SystemExit(1) from None
        except Exception as exc:
            click.echo(f"Error: {exc}", err=True)
            raise SystemExit(1) from None

    return wrapper


@click.group(name="metrics")
def metrics() -> None:
    """Compute stream metrics over recorded decisions."""


@metrics.command(name="check")
@_exit_on_error
def metrics_check() -> None:
    """Read strict v2 metrics JSONL from stdin and print exact v2 JSON.

    Each element of an ``errors`` array is one decision case. Confidence and
    correctness are explicit paired inputs only; absent coverage is reported,
    never imputed.
    """
    rows = _read_metrics_lines()
    all_errors: list[bool] = []
    all_severities: list[Severity] = []
    confidences: list[float] = []
    correct: list[bool] = []
    confidence_cases = 0
    profile_id = rows[0][1]["profile_id"]
    try:
        profile = load_cost_profile(profile_id)
    except ValueError as exc:
        raise click.BadParameter(
            f"invalid metrics line {rows[0][0]}: unknown cost profile {profile_id!r}"
        ) from exc

    for line_no, record in rows:
        if record["profile_id"] != profile_id:
            raise click.BadParameter(
                f"invalid metrics line {line_no}: mixed profile_id values in one invocation"
            )
        errors = record["errors"]
        all_errors.extend(errors)
        all_severities.extend(record["severities"])
        if "confidences" in record:
            confidences.extend(record["confidences"])
            correct.extend(record["correct"])
            confidence_cases += len(errors)

    raw_sum = severity_weighted_loss(all_errors, all_severities, profile)
    n_cases = len(all_errors)
    if confidence_cases == 0:
        measured_ece: float | None = None
        ece_status = "not_measured_no_confidence"
    elif confidence_cases == n_cases:
        calibration = ece(confidences, correct)
        measured_ece = calibration["ece"]
        ece_status = "measured"
    else:
        measured_ece = None
        ece_status = "not_measured_incomplete_confidence_coverage"
    summary = {
        "schema": "lossbench-cli-metrics-output-v2",
        "cost_profile_id": profile.id,
        "confidence_semantics": "explicit_confidence_in_correctness",
        "n_input_lines": len(rows),
        "n_decision_cases": n_cases,
        "n_confidence_cases": confidence_cases,
        "severity_weighted_loss_raw_sum": raw_sum,
        "severity_weighted_loss_mean_per_case": raw_sum / n_cases,
        "ece": measured_ece,
        "ece_status": ece_status,
        "n_bins": 10,
    }
    click.echo(json.dumps(summary, sort_keys=True))


_METRICS_ALLOWED_KEYS = {"errors", "severities", "profile_id", "confidences", "correct"}


def _metrics_error(line_no: int, message: str) -> click.BadParameter:
    return click.BadParameter(f"invalid metrics line {line_no}: {message}")


def _json_bool_array(value: Any, *, name: str, line_no: int) -> list[bool]:
    if not isinstance(value, list) or any(type(item) is not bool for item in value):
        raise _metrics_error(line_no, f"{name} must be an array of strict JSON booleans")
    return list(value)


def _validate_metrics_record(record: Any, line_no: int) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise _metrics_error(line_no, "row must be one strict JSON object")
    unknown = set(record) - _METRICS_ALLOWED_KEYS
    if unknown:
        raise _metrics_error(line_no, f"unknown keys: {sorted(unknown)!r}")
    for key in ("errors", "severities", "profile_id"):
        if key not in record:
            raise _metrics_error(line_no, f"missing required key {key!r}")

    errors = _json_bool_array(record["errors"], name="errors", line_no=line_no)
    if not errors:
        raise _metrics_error(line_no, "errors must be a nonempty array")
    severities_raw = record["severities"]
    if not isinstance(severities_raw, list) or len(severities_raw) != len(errors):
        raise _metrics_error(line_no, "severities must be an array exactly as long as errors")
    severities: list[Severity] = []
    for severity in severities_raw:
        if not isinstance(severity, str):
            raise _metrics_error(line_no, "every severity must be a valid severity string")
        try:
            severities.append(Severity(severity))
        except ValueError as exc:
            raise _metrics_error(
                line_no, f"unknown or malformed severity {severity!r}"
            ) from exc

    profile_id = record["profile_id"]
    if not isinstance(profile_id, str):
        raise _metrics_error(line_no, "profile_id must be a string")

    has_confidences = "confidences" in record
    has_correct = "correct" in record
    if has_confidences != has_correct:
        raise _metrics_error(line_no, "confidences and correct must be both present or both absent")
    validated = {
        "errors": errors,
        "severities": severities,
        "profile_id": profile_id,
    }
    if not has_confidences:
        return validated

    confidences_raw = record["confidences"]
    correct = _json_bool_array(record["correct"], name="correct", line_no=line_no)
    if not isinstance(confidences_raw, list) or len(confidences_raw) != len(errors):
        raise _metrics_error(line_no, "confidences must be an array exactly as long as errors")
    if len(correct) != len(errors):
        raise _metrics_error(line_no, "correct must be an array exactly as long as errors")
    confidences: list[float] = []
    for confidence in confidences_raw:
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or (isinstance(confidence, float) and not math.isfinite(confidence))
            or not 0.0 <= confidence <= 1.0
        ):
            raise _metrics_error(
                line_no,
                "every confidence must be a nonboolean finite JSON number in [0.0, 1.0]",
            )
        confidences.append(float(confidence))
    validated["confidences"] = confidences
    validated["correct"] = correct
    return validated


def _read_metrics_lines() -> list[tuple[int, dict[str, Any]]]:
    records: list[tuple[int, dict[str, Any]]] = []
    for line_no, raw in enumerate(
        _lf_lines(click.get_text_stream("stdin").read()), start=1
    ):
        if _blank_jsonl_line(raw):
            continue
        try:
            parsed = strict_json_loads(raw)
        except ValueError as exc:
            raise click.BadParameter(
                f"invalid metrics line {line_no}: malformed JSON: {exc}"
            ) from exc
        records.append((line_no, _validate_metrics_record(parsed, line_no)))
    if not records:
        raise click.BadParameter("metrics input has no nonblank JSONL rows")
    return records


@click.group(name="costs")
def costs() -> None:
    """Inspect the shipped cost profiles."""


@costs.command(name="list")
@_exit_on_error
def costs_list() -> None:
    """Print available cost profile ids, one per line."""
    for profile_id in list_cost_profiles():
        click.echo(profile_id)


@click.command(name="decide")
@click.option(
    "--request",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="DecisionRequest JSON file",
)
@click.option(
    "--policy",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="PolicyBundle YAML file",
)
@click.option("--cost-model", help="Cost profile id (see 'costs list')")
@click.option(
    "--cost-model-file",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Custom CostProfile YAML file",
)
@_exit_on_error
def decide(
    request: Path, policy: Path, cost_model: str | None, cost_model_file: Path | None
) -> None:
    """Decide a single request under a policy; print the DecisionResponse as JSON."""
    request_model = _load_request(request)
    policy_model = _load_policy(policy)
    profile = _load_profile(cost_model, cost_model_file)
    response = _policy_decision(request_model, policy_model, profile)
    click.echo(json.dumps(response.model_dump(mode="json"), sort_keys=True))


def _load_request(path: Path) -> DecisionRequest:
    try:
        raw = strict_json_loads(path.read_text())
        return DecisionRequest.model_validate(raw)
    except (ValueError, OSError, ValidationError) as exc:
        raise click.BadParameter(f"invalid request JSON in {path}: {exc}") from exc


def _load_policy(path: Path) -> PolicyBundle:
    try:
        return load_yaml_model(path, PolicyBundle, label="policy bundle")
    except YamlConfigError as exc:
        raise click.BadParameter(f"invalid policy bundle in {path}: {exc}") from exc


def _load_profile(profile_id: str | None, profile_path: Path | None = None) -> CostProfile:
    if (profile_id is None) == (profile_path is None):
        raise click.BadParameter(
            "exactly one of --cost-model or --cost-model-file is required"
        )
    try:
        if profile_path is not None:
            return load_cost_profile_file(profile_path)
        return load_cost_profile(profile_id or "")
    except ValueError as exc:
        raise click.BadParameter(str(exc)) from exc


def _policy_decision(
    request: DecisionRequest, policy: PolicyBundle, profile: CostProfile
) -> DecisionResponse:
    """Delegate to the canonical PolicyEngine (never duplicate policy logic)."""
    engine = PolicyEngine(policy, profile)
    return engine.decide(request)


@click.command(name="simulate")
@click.option(
    "--trace",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="JSONL trace of decision events",
)
@click.option(
    "--policy",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="PolicyBundle YAML file",
)
@click.option("--cost-model", help="Cost profile id (see 'costs list')")
@click.option(
    "--cost-model-file",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Custom CostProfile YAML file",
)
@_exit_on_error
def simulate(
    trace: Path, policy: Path, cost_model: str | None, cost_model_file: Path | None
) -> None:
    """Replay a strict v2 trace under the fitted escalation threshold.

    Admission is atomic and full-population: every valid row is simulated,
    including rows whose calibrated probability is genuinely absent. The CLI
    delegates threshold fitting and replay arithmetic to the canonical fit and
    ReplayLab implementations.
    """
    policy_model = _load_policy(policy)
    _validate_simulate_policy_threshold(policy_model, policy)
    profile = _load_profile(cost_model, cost_model_file)
    rows = _read_trace(trace)
    admitted = [
        _trace_to_event(record, line_no=line_no, path=trace) for line_no, record in rows
    ]
    events = [item[0] for item in admitted]
    severities = [item[1] for item in admitted]
    errors = [item[2] for item in admitted]
    probabilities = [event.calibrated_probability for event in events]

    lab = ReplayLab(profile)
    guard = lab.expected_loss_guard
    best = fit_escalation_threshold(
        probabilities,
        errors,
        severities,
        profile,
        expected_loss_guard=guard,
    )
    outcome = lab.simulate(events, policy_model, best["best_threshold"])
    with_probability = sum(event.calibrated_probability is not None for event in events)
    summary = {
        "schema": "lossbench-cli-simulate-output-v2",
        "cost_profile_id": profile.id,
        "policy_id": policy_model.id,
        "policy_revision": policy_model.revision,
        "expected_loss_guard": guard,
        "perfect_review_assumption": outcome.perfect_review_assumption,
        "review_miss_rate": outcome.review_miss_rate,
        "n_input_rows": len(rows),
        "n_events_simulated": len(events),
        "n_events_with_calibrated_probability": with_probability,
        "n_events_without_calibrated_probability": len(events) - with_probability,
        "threshold_before": policy_model.escalation_threshold,
        "threshold_after": best["best_threshold"],
        "total_loss_before": outcome.before_loss,
        "total_loss_after": outcome.after_loss,
        "review_load_before": outcome.before_review_load,
        "review_load_after": outcome.after_review_load,
    }
    click.echo(json.dumps(summary, sort_keys=True))


def _validate_simulate_policy_threshold(policy_model: PolicyBundle, path: Path) -> None:
    """Reject thresholds that cannot truthfully occupy the exact v2 output field."""
    try:
        raw = load_yaml_mapping(path, label="policy bundle")
    except YamlConfigError as exc:
        raise click.BadParameter(f"invalid policy bundle in {path}: {exc}") from exc
    threshold = raw.get("escalation_threshold")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0.0 <= threshold <= 1.0
    ):
        raise click.BadParameter(
            f"invalid policy escalation_threshold in {path}: "
            "must be a finite number in [0.0, 1.0]; no replay was performed"
        )

    if policy_model.escalation_threshold != float(threshold):
        raise click.BadParameter(
            f"invalid policy escalation_threshold in {path}: "
            "changed during loading; no replay was performed"
        )


def _trace_error(path: Path, line_no: int, message: str) -> click.BadParameter:
    return click.BadParameter(
        f"invalid trace line {line_no} in {path}: {message}; no replay was performed"
    )


def _valid_probability_representation(value: Any) -> float | None:
    """Return a strict JSON probability representation, or None when invalid."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if not 0.0 <= value <= 1.0:
        return None
    return float(value)


def _fold_legacy_outcome(record: dict[str, Any]) -> dict[str, Any]:
    """Fold legacy top-level error/severity into a copy of observed_outcome."""
    outcome_raw = record.get("observed_outcome")
    if outcome_raw is None:
        outcome: Any = {}
    elif isinstance(outcome_raw, dict):
        outcome = dict(outcome_raw)
    else:
        outcome = outcome_raw
    if isinstance(outcome, dict):
        if "error" not in outcome and "error" in record:
            outcome["error"] = record["error"]
        if "severity" not in outcome and "severity" in record:
            outcome["severity"] = record["severity"]
    return {**record, "observed_outcome": outcome}


def _calibrated_probability_from_raw(
    record: dict[str, Any], *, line_no: int, path: Path
) -> float | None:
    """Apply the exact v2 calibrated-probability admission matrix."""
    top_present = (
        "calibrated_probability" in record and record["calibrated_probability"] is not None
    )
    risk_features = record.get("risk_features") or {}
    risk_present = isinstance(risk_features, dict) and "calibrated_p" in risk_features

    top_value = record.get("calibrated_probability") if top_present else None
    risk_value = risk_features.get("calibrated_p") if risk_present else None
    top_probability = _valid_probability_representation(top_value) if top_present else None
    risk_probability = _valid_probability_representation(risk_value) if risk_present else None

    if top_present and top_probability is None:
        raise _trace_error(path, line_no, "malformed calibrated-probability provenance")
    if risk_present and risk_probability is None:
        raise _trace_error(path, line_no, "malformed calibrated-probability provenance")
    if top_present and risk_present and top_probability != risk_probability:
        raise _trace_error(path, line_no, "conflicting calibrated-probability provenance")
    if top_present:
        return top_probability
    if risk_present:
        return risk_probability
    return None


def _trace_to_event(
    record: dict[str, Any], *, line_no: int, path: Path
) -> tuple[DecisionEvent, Severity, bool]:
    """Atomically admit one trace row under the v2 consumer contract."""
    folded = _fold_legacy_outcome(record)
    try:
        DecisionEvent.model_validate(folded)
    except ValidationError as exc:
        raise _trace_error(path, line_no, f"schema validation failed: {exc}") from exc

    probability = _calibrated_probability_from_raw(record, line_no=line_no, path=path)
    normalized = dict(folded)
    if probability is not None:
        normalized["calibrated_probability"] = probability
    try:
        event = DecisionEvent.model_validate(normalized)
    except ValidationError as exc:
        raise _trace_error(path, line_no, f"normalized schema validation failed: {exc}") from exc

    outcome = event.observed_outcome
    if not isinstance(outcome, dict) or type(outcome.get("error")) is not bool:
        raise _trace_error(
            path,
            line_no,
            "observed_outcome.error must be present as a strict JSON boolean",
        )
    lookup = lookup_event_severity(event.observed_outcome, event.risk_features)
    if lookup.severity is None:
        raise _trace_error(
            path,
            line_no,
            f"severity present in {lookup.source} but malformed or unknown; "
            "replay refuses to price it as LOW",
        )
    return event, lookup.severity, outcome["error"]


def _read_trace(path: Path) -> list[tuple[int, dict[str, Any]]]:
    records: list[tuple[int, dict[str, Any]]] = []
    for line_no, raw in enumerate(_lf_lines(path.read_text()), start=1):
        if _blank_jsonl_line(raw):
            continue
        try:
            parsed = strict_json_loads(raw)
        except ValueError as exc:
            raise _trace_error(path, line_no, f"malformed JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise _trace_error(path, line_no, "row must be one strict JSON object")
        records.append((line_no, parsed))
    if not records:
        raise click.BadParameter(f"empty trace in {path}: no input rows; no replay was performed")
    return records


@click.command(name="version")
@_exit_on_error
def version() -> None:
    """Print the installed lossbench version."""
    click.echo(metadata.version("lossbench"))
