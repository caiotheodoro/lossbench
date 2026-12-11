"""Same-sample metric-contract tests (issue #14)."""

import json
from types import SimpleNamespace

import pytest

from lossbench.eval.harness import summarize_suite
from lossbench.generate import generate_suite
from lossbench.metrics.contract import (
    same_sample_metric_contract,
    validate_metric_contract_metadata,
)
from lossbench.metrics.sensitivity import cost_sensitivity_curves
from lossbench.publish.hf import _results_table, _validate_results_rows
from lossbench.run.scoring import (
    _row,
    _severity_weighted_loss,
    _severity_weighted_loss_with_raw,
)


def _trial(task_id: str, success: bool):
    return SimpleNamespace(
        task_id=task_id,
        success=success,
        events=[],
        duration_ms=1.0,
        cost=0.0,
        parse_ok=True,
        errored=False,
    )


def test_trial_one_only_failure_moves_both_headline_metrics():
    """A flaky trial-1 failure leaves pass@1 untouched but moves pass^k and loss."""
    task = generate_suite("reconciliation", seed=7, n_tasks=1)[0]
    clean = [_trial(task.id, True), _trial(task.id, True)]
    flaky = [_trial(task.id, True), _trial(task.id, False)]

    clean_summary = summarize_suite(clean)
    flaky_summary = summarize_suite(flaky)
    assert clean_summary["pass_at_1"] == flaky_summary["pass_at_1"] == 1.0
    assert clean_summary["pass_k"] == 1.0
    assert flaky_summary["pass_k"] == 0.0

    clean_loss = _severity_weighted_loss([task], clean, 2, metric_version=2)
    flaky_loss, flaky_raw = _severity_weighted_loss_with_raw(
        [task], flaky, 2, metric_version=2
    )
    assert clean_loss == 0.0
    assert flaky_loss > clean_loss
    assert flaky_raw == pytest.approx(flaky_loss * 2)


def test_mean_per_trial_loss_is_invariant_to_trial_count_for_same_behavior():
    task = generate_suite("reconciliation", seed=7, n_tasks=1)[0]
    losses = []
    raws = []
    for trials in (1, 2, 3):
        results = [_trial(task.id, False) for _ in range(trials)]
        loss, raw = _severity_weighted_loss_with_raw(
            [task], results, trials, metric_version=2
        )
        losses.append(loss)
        raws.append(raw)
    assert losses[0] == pytest.approx(losses[1]) == pytest.approx(losses[2])
    assert raws[0] < raws[1] < raws[2]


def test_v2_row_schema_names_mean_loss_and_raw_sum_provenance():
    task = generate_suite("reconciliation", seed=7, n_tasks=1)[0]
    results = [_trial(task.id, True), _trial(task.id, False)]
    summary = summarize_suite(results)
    loss, raw = _severity_weighted_loss_with_raw([task], results, 2, metric_version=2)
    row = _row(
        "model",
        summary,
        loss,
        {"ece": None},
        max_steps=1,
        metric_version=2,
        raw_loss=raw,
    )
    assert row["severity_weighted_loss"] == pytest.approx(
        row["severity_weighted_loss_mean_per_trial"]
    )
    assert row["severity_weighted_loss_raw_sum"] == pytest.approx(
        row["severity_weighted_loss_mean_per_trial"] * 2
    )


def test_v1_row_schema_is_not_given_v2_metric_metadata_retroactively():
    summary = {
        "pass_at_1": 1.0,
        "pass_at_k": 1.0,
        "pass_k": 1.0,
        "false_success_rate": None,
        "false_success_applicable": False,
        "parse_rate": 1.0,
        "error_rate": 0.0,
        "total_cost": 0.0,
        "mean_duration_ms": 1.0,
    }
    row = _row("m", summary, 1.0, {"ece": None}, 1, metric_version=1)
    assert "severity_weighted_loss_mean_per_trial" not in row
    assert "severity_weighted_loss_raw_sum" not in row


def test_sensitivity_loss_denominator_reports_mean_per_trial_without_ranking_change():
    models = {"m": {"errors": [False, True], "severities": ["LOW", "LOW"]}}
    raw = cost_sensitivity_curves(models, [], cost_ratios=(1.0,))
    mean = cost_sensitivity_curves(models, [], cost_ratios=(1.0,), loss_denominator=2)
    assert mean["m"][0]["loss"] == pytest.approx(raw["m"][0]["loss"] / 2)


def _v2_board(*, raw_loss=10.0):
    row = {
        "model_id": "m",
        "severity_weighted_loss": 5.0,
        "severity_weighted_loss_mean_per_trial": 5.0,
        "severity_weighted_loss_raw_sum": raw_loss,
        "pass_at_1": 1.0,
        "pass_k": 2 / 3,
        "false_success_rate": None,
        "false_success_applicable": False,
        "parse_rate": 1.0,
        "error_rate": 0.0,
        "ece": None,
    }
    return {
        "metric_version": 2,
        "metric_contract": same_sample_metric_contract(),
        "trials": 2,
        "n_tasks": 3,
        "max_steps": 1,
        "partial": False,
        "runner": "openai_compat",
        "cost_model": "reconciliation",
        "generated_at": "test-generated-at",
        "models": [row],
    }


def test_publication_accepts_and_renders_v2_headline_pair(tmp_path):
    board = _v2_board()
    _validate_results_rows(board)
    path = tmp_path / "leaderboard.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    markdown, _ = _results_table(path)
    assert "| Model | Mean loss/trial | pass^k | pass@1 |" in markdown
    assert "same-sample pair" in markdown.lower()
    assert "raw sum" in markdown


def test_publication_rejects_incoherent_v2_raw_sum_provenance():
    with pytest.raises(ValueError, match="divided by trials"):
        _validate_results_rows(_v2_board(raw_loss=11.0))


def test_metric_contract_metadata_is_fixed_shape_and_has_no_divergence_side_channel():
    validate_metric_contract_metadata(_v2_board())
    board = _v2_board()
    board["metric_contract"]["divergence_accuracy_metric"] = "pass_at_1"
    with pytest.raises(ValueError, match="unexpected fields.*divergence_accuracy_metric"):
        validate_metric_contract_metadata(board)
    with pytest.raises(ValueError, match="unexpected fields.*divergence_accuracy_metric"):
        _validate_results_rows(board)


def test_metric_definitions_doc_states_the_same_sample_contract():
    text = open("metrics/definitions.md", encoding="utf-8").read()
    assert "lossbench-same-sample-metrics-v1" in text
    assert "`pass_k` reliability" in text
    assert "`severity_weighted_loss_mean_per_trial`" in text
    assert "never the accuracy side of a divergence claim" in text
    assert "divided by `k`" in text
    assert "different `k`" in text
    assert "must not be relabelled or reinterpreted" in text


def test_model_card_and_frontier_report_label_v2_mean_per_trial(tmp_path):
    from lossbench.report.frontier import frontier_report
    from lossbench.run.report import _write_model_card

    summary = {
        "pass_at_1": 1.0,
        "pass_k": 0.5,
        "total_cost": 0.0,
    }
    card = tmp_path / "card.md"
    _write_model_card(card, "m", summary, 2.5, False, 7, 1, metric_version=2)
    text = card.read_text(encoding="utf-8")
    assert "severity-weighted loss (mean per trial; same all-trial sample as pass^k)" in text
    assert "never the accuracy side of a divergence claim" in text

    _report, markdown = frontier_report(
        {"m": 2.5},
        [],
        model_error_patterns={"m": {"errors": [True], "severities": ["HIGH"]}},
        metric_version=2,
        loss_denominator=2,
    )
    assert "Losses (mean per trial)" in markdown
    assert "Mean loss/trial" in markdown
    assert "mean loss/trial" in markdown


def test_divergence_note_enforces_metric_contract_when_given_a_board():
    from lossbench.publish.hf import _divergence_note

    assert "No automated divergence claim" in _divergence_note(_v2_board())
    bad = _v2_board()
    del bad["metric_contract"]
    with pytest.raises(ValueError, match="metric_contract"):
        _divergence_note(bad)
