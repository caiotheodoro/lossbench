"""Fail-loud token-cost pricing boundaries (issue #20)."""

import json

import pytest

from lossbench.run import cli
from lossbench.run.arms import _runner_for
from lossbench.run.common import RUNNER_REAL
from lossbench.run.pricing import (
    emit_token_cost_row,
    endpoint_cost_reporting,
    real_run_refusals,
    validate_token_cost_rows,
)


def test_runner_construction_raises_for_an_unknown_unpriced_model():
    with pytest.raises(ValueError, match="no token price for model 'never-priced'"):
        _runner_for("never-priced", [], RUNNER_REAL, prices={}, unmetered=False)
    with pytest.raises(ValueError, match="no token price for model 'never-priced'"):
        _runner_for(
            "never-priced",
            [],
            RUNNER_REAL,
            prices={"other-model": (1.0, 2.0)},
            unmetered=False,
        )


def test_real_run_admission_requires_source_date_for_every_numeric_price():
    refusals = real_run_refusals(
        ["m"], True, {"m": (1.0, 2.0)}, 1.0, False, "http://x/v1"
    )
    assert any("--price requires a matching --price-source" in r for r in refusals)


def test_unmetered_and_priced_basis_are_mutually_exclusive():
    refusals = real_run_refusals(
        ["m"],
        True,
        {"m": (1.0, 2.0)},
        0.0,
        True,
        "http://x/v1",
        {"m": {"date": "2026-12-10", "source": "test fixture rate card"}},
    )
    assert any("--unmetered and --price are mutually exclusive" in r for r in refusals)


def test_real_run_admission_validates_source_metadata_that_bypassed_the_parser():
    refusals = real_run_refusals(
        ["m"],
        True,
        {"m": (1.0, 2.0)},
        1.0,
        False,
        "http://x/v1",
        {"m": {"date": "not-a-date", "source": "test fixture rate card"}},
    )
    assert any("--price-source values must be ISO non-future dates" in r for r in refusals)


def test_leaderboard_emission_rejects_a_row_without_token_cost_provenance():
    reporting = endpoint_cost_reporting(
        ["priced"],
        {"priced": (1.0, 2.0)},
        {"priced": {"date": "2026-12-10", "source": "test fixture rate card"}},
        False,
    )
    rows = [
        {"model_id": "priced", "mean_token_cost_usd_per_task": 0.1},
        {"model_id": "never-priced", "mean_token_cost_usd_per_task": 0.0},
    ]
    with pytest.raises(ValueError, match="no cost-rate provenance entry"):
        validate_token_cost_rows(rows, ["priced", "never-priced"], reporting)


def test_leaderboard_emission_rejects_the_ambiguous_legacy_cost_key():
    reporting = endpoint_cost_reporting(["m"], {}, {}, True)
    with pytest.raises(ValueError, match="ambiguous total_cost"):
        validate_token_cost_rows(
            [{"model_id": "m", "total_cost": 0.0, "mean_token_cost_usd_per_task": 0.0}],
            ["m"],
            reporting,
        )


def test_leaderboard_emission_revalidates_rate_source_metadata():
    reporting = endpoint_cost_reporting(
        ["m"],
        {"m": (1.0, 2.0)},
        {"m": {"date": "not-a-date", "source": "test fixture rate card"}},
        False,
    )
    with pytest.raises(ValueError, match="valid source/date"):
        validate_token_cost_rows(
            [{"model_id": "m", "mean_token_cost_usd_per_task": 0.1}], ["m"], reporting
        )


def test_emit_token_cost_row_renames_spend_and_drops_the_ambiguous_key():
    reporting = endpoint_cost_reporting(
        ["m"],
        {"m": (1.0, 2.0)},
        {"m": {"date": "2026-12-10", "source": "test fixture rate card"}},
        False,
    )
    row = {"model_id": "m", "total_cost": 0.25, "pass_at_1": 1.0}
    assert emit_token_cost_row(row, reporting, 2) == {
        "model_id": "m",
        "mean_token_cost_usd_per_task": 0.125,
        "pass_at_1": 1.0,
    }


def test_unmetered_numeric_zero_is_not_a_publishable_token_price():
    reporting = endpoint_cost_reporting(["m"], {}, {}, True)
    with pytest.raises(ValueError, match="must be null/N-A, not numeric"):
        validate_token_cost_rows(
            [{"model_id": "m", "mean_token_cost_usd_per_task": 0.0}], ["m"], reporting
        )


def test_bare_replay_completions_without_cost_provenance_are_refused(tmp_path, capsys):
    path = tmp_path / "completions.jsonl"
    path.write_text(
        json.dumps({"arm": "m", "task_id": "t", "seed": 7, "step": 0, "prompt_sha256": "x"})
        + "\n"
    )
    with pytest.raises(SystemExit):
        cli.main([
            "--out", str(tmp_path / "out"),
            "--n-tasks", "3",
            "--trials", "1",
            "--models", "m",
            "--replay-completions", str(path), "--harness", "legacy-frozen",
        ])
    assert "no sibling runconfig.json cost provenance" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_unmetered_local_compute_is_explicitly_not_a_sourced_economic_cost():
    reporting = endpoint_cost_reporting(["local-model"], {}, {}, True)
    assert reporting["basis"] == "unmetered_endpoint"
    assert reporting["models"]["local-model"]["status"] == (
        "not_applicable_unmetered_endpoint_no_token_rate"
    )
    row = emit_token_cost_row(
        {"model_id": "local-model", "total_cost": 0.0}, reporting, 1
    )
    assert row["mean_token_cost_usd_per_task"] is None
    assert reporting["local_compute_cost_usd"] is None
    assert reporting["local_compute_cost_status"] == "not_measured_no_sourced_local_compute_rate"
    assert reporting["rates_are_live_verified"] is False


def test_legacy_model_card_marks_token_cost_unavailable_instead_of_zero(tmp_path):
    from lossbench.run.report import _write_model_card

    path = tmp_path / "legacy.md"
    _write_model_card(
        path,
        "legacy-model",
        {
            "pass_at_1": 1.0,
            "pass_k": 1.0,
            "total_cost": 0.0,
        },
        0.0,
        False,
        7,
        1,
        real_sampling=None,
        n_tasks=1,
    )
    card = path.read_text()
    assert "legacy total_cost accounting is suppressed" in card
    assert "n/a — unavailable" in card
    assert "| mean endpoint token cost per task" in card
    zero_cost_row = (
        "| mean endpoint token cost per task (USD, all evaluated calls; "
        "not operational loss) | 0.0000 |"
    )
    assert zero_cost_row not in card
