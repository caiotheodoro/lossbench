"""Focused consumer CLI v2 contract tests (D080)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from lossbench.cli.main import build_group
from lossbench.metrics.calibration import ece

runner = CliRunner()
cli = build_group()

METRICS_KEYS = {
    "schema",
    "cost_profile_id",
    "confidence_semantics",
    "n_input_lines",
    "n_decision_cases",
    "n_confidence_cases",
    "severity_weighted_loss_raw_sum",
    "severity_weighted_loss_mean_per_case",
    "ece",
    "ece_status",
    "n_bins",
}

SIMULATE_KEYS = {
    "schema",
    "cost_profile_id",
    "policy_id",
    "policy_revision",
    "expected_loss_guard",
    "perfect_review_assumption",
    "review_miss_rate",
    "n_input_rows",
    "n_events_simulated",
    "n_events_with_calibrated_probability",
    "n_events_without_calibrated_probability",
    "threshold_before",
    "threshold_after",
    "total_loss_before",
    "total_loss_after",
    "review_load_before",
    "review_load_after",
}

POLICY = (
    'id: contract-policy\n'
    'revision: "v2-test"\n'
    "cost_model_id: reconciliation\n"
    "escalation_threshold: 0.95\n"
    "model_tiers: {}\n"
)


def _metrics_row(
    errors: list[bool],
    severities: list[str],
    *,
    confidences: list[float] | None = None,
    correct: list[bool] | None = None,
    profile_id: str = "reconciliation",
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "errors": errors,
        "severities": severities,
        "profile_id": profile_id,
    }
    if confidences is not None:
        row["confidences"] = confidences
    if correct is not None:
        row["correct"] = correct
    return row


def _metrics_input(rows: list[dict[str, Any]]) -> str:
    return "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n"


def _metrics(text: str):
    return runner.invoke(cli, ["metrics", "check"], input=text)


def _write_policy(tmp_path: Path, text: str = POLICY) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "policy.yaml"
    path.write_text(text)
    return path


def _event(
    index: int,
    probability: float | None,
    severity: str,
    error: bool,
    *,
    risk_feature_probability: bool = False,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "event_id": f"e{index}",
        "trace_id": "tr1",
        "trajectory_id": "tj1",
        "task_id": "tk1",
        "timestamp": "2026-08-14T00:00:00Z",
        "input_snapshot_hash": "in",
        "prompt_hash": "pr",
        "model_id": "m",
        "decision": "ALLOW",
        "policy_id": "contract-policy",
        "cost_model_id": "reconciliation",
        "severity": severity,
        "error": error,
    }
    if probability is not None:
        if risk_feature_probability:
            row["risk_features"] = {"calibrated_p": probability}
        else:
            row["calibrated_probability"] = probability
    return row


def _write_trace(tmp_path: Path, rows: list[dict[str, Any]] | str) -> Path:
    path = tmp_path / "trace.jsonl"
    if isinstance(rows, str):
        path.write_text(rows)
    else:
        path.write_text("\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n")
    return path


def _simulate(tmp_path: Path, rows: list[dict[str, Any]] | str):
    policy = _write_policy(tmp_path)
    trace = _write_trace(tmp_path, rows)
    return runner.invoke(
        cli,
        [
            "simulate",
            "--trace",
            str(trace),
            "--policy",
            str(policy),
            "--cost-model",
            "reconciliation",
        ],
    )


def _calibrated_fixture() -> list[dict[str, Any]]:
    return [_event(i, 0.9, "HIGH", True) for i in range(5)] + [
        _event(i, 0.1, "LOW", False) for i in range(5, 10)
    ]


def test_metrics_exact_shape_and_known_pooled_arithmetic():
    rows = [
        _metrics_row([True, False, True], ["HIGH", "LOW", "HIGH"]),
        _metrics_row([True], ["MEDIUM"]),
        _metrics_row([True], ["CRITICAL"]),
    ]
    result = _metrics(_metrics_input(rows))
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert set(data) == METRICS_KEYS
    assert "n_cases" not in data
    assert "severity_weighted_loss" not in data
    assert data["schema"] == "lossbench-cli-metrics-output-v2"
    assert data["n_input_lines"] == 3
    assert data["n_decision_cases"] == 5
    assert data["n_confidence_cases"] == 0
    assert data["severity_weighted_loss_raw_sum"] == 71.0
    assert data["severity_weighted_loss_mean_per_case"] == pytest.approx(14.2)
    assert data["ece"] is None
    assert data["ece_status"] == "not_measured_no_confidence"
    assert data["n_bins"] == 10


def test_metrics_packaging_invariance_with_complete_confidence():
    cases = [
        (True, "HIGH", 0.9, False),
        (False, "LOW", 0.1, True),
        (True, "MEDIUM", 0.8, False),
        (False, "CRITICAL", 0.2, True),
    ]
    one_line = _metrics_row(
        [case[0] for case in cases],
        [case[1] for case in cases],
        confidences=[case[2] for case in cases],
        correct=[case[3] for case in cases],
    )
    many_lines = [
        _metrics_row([err], [sev], confidences=[conf], correct=[correct])
        for err, sev, conf, correct in cases
    ]
    packed = _metrics(_metrics_input([one_line]))
    unpacked = _metrics(_metrics_input(many_lines))
    assert packed.exit_code == unpacked.exit_code == 0
    one = json.loads(packed.output)
    many = json.loads(unpacked.output)
    for key in METRICS_KEYS - {"n_input_lines"}:
        assert one[key] == many[key], key
    assert one["n_input_lines"] == 1
    assert many["n_input_lines"] == 4
    expected = ece([case[2] for case in cases], [case[3] for case in cases])
    assert one["ece"] == expected["ece"]
    assert one["ece_status"] == "measured"
    assert one["n_confidence_cases"] == 4


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda row: row.update({"confidences": [0.5]}), "line 2"),
        (lambda row: row.pop("correct"), "line 2"),
        (lambda row: row.update({"errors": [True, 0]}), "line 2"),
        (lambda row: row.update({"correct": [True, 0]}), "line 2"),
        (lambda row: row.update({"correct": [True]}), "line 2"),
        (lambda row: row.update({"severities": ["HIGH"]}), "line 2"),
        (
            lambda row: row.update({"confidences": ["0.5", 0.5], "correct": [True, False]}),
            "line 2",
        ),
        (lambda row: row.update({"confidences": [1.5, 0.5], "correct": [True, False]}), "line 2"),
        (lambda row: row.update({"severities": ["HIGH", "bad"]}), "line 2"),
        (lambda row: row.update({"extra": True}), "line 2"),
        (lambda row: row.update({"errors": [], "severities": []}), "line 2"),
    ],
)
def test_metrics_per_line_admission_failures_are_line_numbered(mutate, message):
    row = _metrics_row(
        [True, False],
        ["HIGH", "LOW"],
        confidences=[0.9, 0.2],
        correct=[False, True],
    )
    mutate(row)
    result = _metrics("\n" + _metrics_input([row]))
    assert result.exit_code == 1
    assert message in result.output
    assert not result.output.strip().startswith("{")


def test_metrics_cross_line_length_cancellation_is_impossible():
    first = _metrics_row([True, False], ["HIGH", "LOW"], confidences=[0.9], correct=[False])
    second = _metrics_row([True], ["HIGH"], confidences=[0.9, 0.8], correct=[False, True])
    result = _metrics(_metrics_input([first, second]))
    assert result.exit_code == 1
    assert "line 1" in result.output
    assert not result.output.strip().startswith("{")


def test_metrics_duplicate_keys_and_malformed_json_fail():
    duplicate = (
        '\n{"errors":[true],"errors":[false],"severities":["LOW"],'
        '"profile_id":"reconciliation"}\n'
    )
    result = _metrics(duplicate)
    assert result.exit_code == 1
    assert "line 2" in result.output
    assert "duplicate" in result.output
    malformed = _metrics('\n{"errors":[true\n')
    assert malformed.exit_code == 1
    assert "line 2" in malformed.output
    assert not malformed.output.strip().startswith("{")


def test_metrics_mixed_profile_ids_fail():
    rows = [
        _metrics_row([True], ["HIGH"], profile_id="reconciliation"),
        _metrics_row([True], ["HIGH"], profile_id="flat"),
    ]
    result = _metrics(_metrics_input(rows))
    assert result.exit_code == 1
    assert "line 2" in result.output
    assert "mixed profile_id" in result.output
    assert not result.output.strip().startswith("{")


def test_metrics_ece_coverage_states_and_counts():
    complete_row = _metrics_row(
        [True, False], ["HIGH", "LOW"], confidences=[0.9, 0.2], correct=[False, True]
    )
    bare_row = _metrics_row([True], ["MEDIUM"])
    partial = _metrics(_metrics_input([complete_row, bare_row]))
    assert partial.exit_code == 0
    data = json.loads(partial.output)
    assert data["ece"] is None
    assert data["ece_status"] == "not_measured_incomplete_confidence_coverage"
    assert data["n_decision_cases"] == 3
    assert data["n_confidence_cases"] == 2

    none = _metrics(_metrics_input([bare_row]))
    none_data = json.loads(none.output)
    assert none_data["ece"] is None
    assert none_data["ece_status"] == "not_measured_no_confidence"
    assert none_data["n_confidence_cases"] == 0


def test_metrics_empty_or_whitespace_input_fails_without_success_json():
    for text in ("", " \n\t\n"):
        result = _metrics(text)
        assert result.exit_code == 1
        assert "no nonblank" in result.output
        assert not result.output.strip().startswith("{")


def test_metrics_lf_framing_does_not_split_unicode_line_separators_inside_strings():
    row = _metrics_row([True], ["HIGH"], profile_id="reconciliation\u2028")
    result = _metrics(json.dumps(row, ensure_ascii=False) + "\n")
    assert result.exit_code == 1
    assert "line 1" in result.output
    assert "unknown cost profile" in result.output
    assert "malformed JSON" not in result.output



@pytest.mark.parametrize(
    "bad_threshold", ["2.0", "-0.1", ".nan", ".inf", "true", "\'0.5\'", "null"]
)
def test_simulate_invalid_policy_threshold_fails_before_replay(tmp_path: Path, bad_threshold: str):
    policy_text = POLICY.replace(
        "escalation_threshold: 0.95", f"escalation_threshold: {bad_threshold}"
    )
    policy = _write_policy(tmp_path, policy_text)
    trace = _write_trace(tmp_path, _calibrated_fixture())
    result = runner.invoke(
        cli,
        [
            "simulate",
            "--trace",
            str(trace),
            "--policy",
            str(policy),
            "--cost-model",
            "reconciliation",
        ],
    )
    assert result.exit_code == 1
    assert not result.output.strip().startswith("{")
    assert "threshold" in result.output or "policy" in result.output.lower()


@pytest.mark.parametrize("threshold", ["0.0", "-0.0", "0.5", "1.0"])
def test_simulate_valid_policy_threshold_boundaries_pass(tmp_path: Path, threshold: str):
    policy_text = POLICY.replace(
        "escalation_threshold: 0.95", f"escalation_threshold: {threshold}"
    )
    policy = _write_policy(tmp_path, policy_text)
    trace = _write_trace(tmp_path, _calibrated_fixture())
    result = runner.invoke(
        cli,
        [
            "simulate",
            "--trace",
            str(trace),
            "--policy",
            str(policy),
            "--cost-model",
            "reconciliation",
        ],
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert set(data) == SIMULATE_KEYS
    assert data["threshold_before"] == float(threshold)
    assert math.isfinite(data["threshold_before"])


def test_simulate_exact_shape_regression_counts_and_provenance(tmp_path: Path):
    result = _simulate(tmp_path, _calibrated_fixture())
    assert result.exit_code == 0, result.output
    assert len(result.output.strip().splitlines()) == 1
    data = json.loads(result.output)
    assert set(data) == SIMULATE_KEYS
    assert "before" not in data and "after" not in data
    assert data["schema"] == "lossbench-cli-simulate-output-v2"
    assert data["cost_profile_id"] == "reconciliation"
    assert data["policy_id"] == "contract-policy"
    assert data["policy_revision"] == "v2-test"
    assert data["expected_loss_guard"] is False
    assert data["perfect_review_assumption"] is True
    assert data["review_miss_rate"] == 0.0
    assert data["n_input_rows"] == 10
    assert data["n_events_simulated"] == 10
    assert data["n_events_with_calibrated_probability"] == 10
    assert data["n_events_without_calibrated_probability"] == 0
    assert data["threshold_before"] == 0.95
    assert data["threshold_after"] == 0.125
    assert data["total_loss_before"] == 50.0
    assert data["total_loss_after"] == 5.0
    assert data["review_load_before"] == 0.0
    assert data["review_load_after"] == 0.5


def test_simulate_canonical_risk_feature_copy_once_matches_top_level(tmp_path: Path):
    top_level = _calibrated_fixture()
    risk_only = [
        _event(
            i,
            0.9 if i < 5 else 0.1,
            "HIGH" if i < 5 else "LOW",
            i < 5,
            risk_feature_probability=True,
        )
        for i in range(10)
    ]
    top_result = _simulate(tmp_path / "top", top_level)
    risk_result = _simulate(tmp_path / "risk", risk_only)
    assert top_result.exit_code == risk_result.exit_code == 0
    top = json.loads(top_result.output)
    risk = json.loads(risk_result.output)
    assert risk == top
    assert risk["total_loss_before"] == 50.0
    assert risk["total_loss_after"] == 5.0


def test_simulate_equal_duplicate_probability_passes_and_conflict_fails(tmp_path: Path):
    row = _event(1, 0.9, "HIGH", True)
    row["risk_features"] = {"calibrated_p": 0.9}
    passing = _simulate(tmp_path / "equal", [row])
    assert passing.exit_code == 0, passing.output

    conflict = _event(1, 0.9, "HIGH", True)
    conflict["risk_features"] = {"calibrated_p": 0.8}
    failing = _simulate(tmp_path / "conflict", [conflict])
    assert failing.exit_code == 1
    assert "conflicting calibrated-probability provenance" in failing.output
    assert "line 1" in failing.output
    assert "no replay was performed" in failing.output
    assert not failing.output.strip().startswith("{")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("top", True),
        ("top", "0.9"),
        ("top", 1.1),
        ("top", -0.1),
        ("top", [0.9]),
        ("risk", None),
        ("risk", True),
        ("risk", "0.9"),
        ("risk", 1.1),
        ("risk", -0.1),
        ("risk", {"p": 0.9}),
    ],
)
def test_simulate_malformed_probability_representations_fail(tmp_path: Path, field, value):
    row = _event(1, None, "HIGH", True)
    if field == "top":
        row["calibrated_probability"] = value
    else:
        row["risk_features"] = {"calibrated_p": value}
    result = _simulate(tmp_path, [row])
    assert result.exit_code == 1
    assert "line 1" in result.output
    assert "no replay was performed" in result.output
    assert not result.output.strip().startswith("{")


def test_simulate_lf_framing_preserves_unicode_line_separators_inside_strings(tmp_path: Path):
    row = _event(1, 0.9, "HIGH", True)
    row["event_id"] = "line\u2028separator\u2029inside-string"
    text = json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
    result = _simulate(tmp_path, text)
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["n_input_rows"] == 1


def test_simulate_strict_json_nan_infinity_and_duplicate_keys_fail(tmp_path: Path):
    good = json.dumps(_event(1, 0.9, "HIGH", True), sort_keys=True)
    duplicate = good.replace('"event_id": "e1"', '"event_id": "e1", "event_id": "e2"')
    for text in (
        good.replace("0.9", "NaN") + "\n",
        good.replace("0.9", "Infinity") + "\n",
        duplicate + "\n",
    ):
        result = _simulate(tmp_path / str(abs(hash(text))), text)
        assert result.exit_code == 1
        assert "line 1" in result.output
        assert not result.output.strip().startswith("{")


def test_simulate_no_estimate_rows_are_included_as_none_not_zero(tmp_path: Path):
    rows = [_event(1, None, "HIGH", True), _event(2, None, "HIGH", True)]
    rows[1]["calibrated_probability"] = None
    result = _simulate(tmp_path, rows)
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["n_input_rows"] == 2
    assert data["n_events_simulated"] == 2
    assert data["n_events_with_calibrated_probability"] == 0
    assert data["n_events_without_calibrated_probability"] == 2
    # Unknown HIGH risk takes the canonical fail-safe review path. Zero injection
    # would instead leave this erroneous HIGH case unreviewed at threshold 0.95.
    assert data["total_loss_before"] == 2.0


def test_simulate_schema_invalid_row_fails_even_without_probability(tmp_path: Path):
    row = _event(1, None, "HIGH", True)
    del row["event_id"]
    result = _simulate(tmp_path, [row])
    assert result.exit_code == 1
    assert "schema validation failed" in result.output
    assert "line 1" in result.output
    assert "no replay was performed" in result.output


@pytest.mark.parametrize("bad_error", ["missing", None, "true", 1, 0])
def test_simulate_missing_null_or_nonboolean_error_label_fails(tmp_path: Path, bad_error):
    row = _event(1, 0.9, "HIGH", True)
    if bad_error == "missing":
        del row["error"]
    else:
        row["error"] = bad_error
    result = _simulate(tmp_path, [row])
    assert result.exit_code == 1
    assert "observed_outcome.error" in result.output
    assert "line 1" in result.output
    assert not result.output.strip().startswith("{")


def test_simulate_absent_severity_defaults_low_and_present_bad_severity_fails(tmp_path: Path):
    absent = _event(1, 0.1, "LOW", False)
    del absent["severity"]
    passing = _simulate(tmp_path / "absent", [absent])
    assert passing.exit_code == 0, passing.output
    assert json.loads(passing.output)["n_events_simulated"] == 1

    for bad in (None, "", "unknown", 3):
        row = _event(1, 0.1, "LOW", False)
        row["severity"] = bad
        failing = _simulate(tmp_path / f"bad-{bad}", [row])
        assert failing.exit_code == 1
        assert "severity" in failing.output
        assert "line 1" in failing.output
        assert not failing.output.strip().startswith("{")


def test_simulate_empty_or_whitespace_trace_fails_without_success_json(tmp_path: Path):
    for index, text in enumerate(("", " \n\t\n")):
        result = _simulate(tmp_path / str(index), text)
        assert result.exit_code == 1
        assert "no replay was performed" in result.output
        assert not result.output.strip().startswith("{")
