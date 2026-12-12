"""Publication admission for the task-regime provenance contract."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lossbench.publish.hf import (  # noqa: E402
    _require_matching_provenance,
    _results_table,
    _validate_results_rows,
)
from lossbench.run.regimes import (  # noqa: E402
    legacy_frozen_run_metadata,
    oracle_free_run_metadata,
)


def _row(regime: dict | None = None) -> dict:
    row = {
        "model_id": "model-a",
        "severity_weighted_loss": 0.5,
        "pass_at_1": 0.5,
        "pass_k": 0.5,
        "pass_at_k": 0.5,
        "retry_assisted_pass": None,
        "parse_rate": 0.5,
        "error_rate": 0.0,
        "false_success_rate": None,
        "false_success_applicable": False,
        "ece": None,
        "total_cost": 0.0,
        "mean_duration_ms": 1.0,
    }
    if regime is not None:
        row.update(regime)
    return row


def _board(regime: dict | None = None) -> dict:
    board = {
        "generated_at": "2026-12-11T00:00:00+00:00",
        "suite": "finance-v1",
        "cost_model": "reconciliation",
        "runner": "openai_compat",
        "partial": False,
        "seed": 7,
        "n_tasks": 6,
        "trials": 2,
        "max_steps": 1,
        "metric_mode": "single_shot",
        "models": [_row(regime)],
    }
    if regime is not None:
        board.update(regime)
    return board


def test_oracle_free_single_shot_stamps_must_match_document_and_rows():
    regime = oracle_free_run_metadata(1)
    _validate_results_rows(_board(regime))

    doc = _board(regime)
    doc["models"][0]["harness_revision"] = "v0"
    with pytest.raises(ValueError, match="regime fields do not match"):
        _validate_results_rows(doc)

    doc = _board(regime)
    doc["floors"] = [_row(regime)]
    _validate_results_rows(doc)
    doc["floors"][0].pop("oracle_feedback")
    with pytest.raises(ValueError, match="floor row 0.*incomplete regime"):
        _validate_results_rows(doc)

    doc = _board(regime)
    doc["models"][0].pop("task_regime")
    with pytest.raises(ValueError, match="incomplete regime provenance"):
        _validate_results_rows(doc)


def test_stamped_non_clean_regimes_are_not_publishable_as_pass1():
    for index, regime in enumerate(
        (
            oracle_free_run_metadata(2),
            {**oracle_free_run_metadata(1), "oracle_feedback": True},
            {**oracle_free_run_metadata(1), "pass1_eligible": False},
            {**oracle_free_run_metadata(1), "headline_eligible": False},
            {**oracle_free_run_metadata(1), "feedback_scope": "domain_verifier"},
            legacy_frozen_run_metadata(1),
        )
    ):
        with pytest.raises(ValueError, match="regime|single-shot|legacy"):
            _validate_results_rows(_board(regime)), index


def test_partial_regime_stamps_and_type_confusion_fail_closed():
    doc = _board(oracle_free_run_metadata(1))
    doc.pop("feedback_scope")
    with pytest.raises(ValueError, match="partial regime provenance"):
        _validate_results_rows(doc)

    doc = _board(oracle_free_run_metadata(1))
    doc["max_steps"] = 1.0
    with pytest.raises(ValueError, match="integer 1"):
        _validate_results_rows(doc)

    doc = _board(oracle_free_run_metadata(1))
    doc["oracle_feedback"] = "false"
    with pytest.raises(ValueError, match="clean single-shot"):
        _validate_results_rows(doc)

    doc = _board(oracle_free_run_metadata(1))
    doc["metric_mode"] = "retry_assisted"
    with pytest.raises(ValueError, match="metric_mode"):
        _validate_results_rows(doc)


def test_understamped_legacy_is_rendered_only_as_legacy_caveat(tmp_path):
    doc = _board()
    _validate_results_rows(doc)
    path = tmp_path / "leaderboard.json"
    path.write_text(json.dumps(doc))
    table, _generated = _results_table(path)

    assert "legacy under-stamped one-step evidence" in table
    assert "Legacy regime provenance" in table
    assert "newly stamped measurement" in table


def test_regime_provenance_must_match_runconfig(tmp_path):
    run = tmp_path / "run-x"
    run.mkdir()
    doc = _board(oracle_free_run_metadata(1))
    (run / "leaderboard.json").write_text(json.dumps(doc))
    (run / "runconfig.json").write_text(
        json.dumps(
            {
                "run_id": "run-x",
                "seed": 7,
                "runner": "openai_compat",
                "model_ids": ["model-a"],
                "n_tasks": 6,
                "trials": 2,
                "max_steps": 1,
                "cost_model": "reconciliation",
                "metric_mode": "single_shot",
            }
        )
    )
    (run / "report.md").write_text(
        "- generated_at: 2026-12-11T00:00:00+00:00\n"
        "- cost_model: reconciliation\n"
    )

    with pytest.raises(ValueError, match="harness_id"):
        _require_matching_provenance(run / "leaderboard.json", doc)

    regime = oracle_free_run_metadata(1)
    runconfig = json.loads((run / "runconfig.json").read_text())
    runconfig.update(regime)
    (run / "runconfig.json").write_text(json.dumps(runconfig))
    with pytest.raises(ValueError, match="report.md does not record regime field"):
        _require_matching_provenance(run / "leaderboard.json", doc)


def test_h1_admission_accepts_only_exact_oracle_free_stamps_when_stamped():
    from lossbench.eval.h1_protocol import _regime_provenance_violations

    regime = oracle_free_run_metadata(1)
    docs = {key: dict(regime) for key in ("runconfig", "leaderboard", "intervals")}
    leaderboard = {**docs["leaderboard"], "models": [dict(regime)]}
    assert _regime_provenance_violations(
        docs["runconfig"], leaderboard, docs["intervals"]
    ) == []

    # The immutable pre-regime historical artifact is the only fully blank case.
    assert _regime_provenance_violations({}, {"models": []}, {}) == []
    violations = _regime_provenance_violations(
        {}, {"models": [{"harness_id": regime["harness_id"]}]}, {}
    )
    assert any("partial regime provenance" in item for item in violations)

    partial = dict(regime)
    partial.pop("feedback_scope")
    violations = _regime_provenance_violations(
        partial, {"models": [], **regime}, regime
    )
    assert any("partial regime provenance" in item for item in violations)

    bad_row = {**leaderboard, "models": [{**regime, "pass1_eligible": False}]}
    violations = _regime_provenance_violations(regime, bad_row, regime)
    assert any("model row 0" in item for item in violations)

    legacy = legacy_frozen_run_metadata(1)
    violations = _regime_provenance_violations(
        legacy, {"models": [], **legacy}, legacy
    )
    assert any("not exact oracle-free single-shot" in item for item in violations)
