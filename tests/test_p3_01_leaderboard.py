"""P3.1 leaderboard Space tests.

Modules under spaces/ are not a package; load them via importlib like the
packaging/hf tests do.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import gradio as gr
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_LEADERBOARD_PATH = _REPO_ROOT / "spaces" / "leaderboard" / "leaderboard.py"
_APP_PATH = _REPO_ROOT / "spaces" / "leaderboard" / "app.py"
_SAMPLE_PATH = _REPO_ROOT / "spaces" / "leaderboard" / "sample_leaderboard.json"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


leaderboard = _load_module("leaderboard", _LEADERBOARD_PATH)
app = _load_module("lossbench_leaderboard_app", _APP_PATH)

LeaderboardRow = leaderboard.LeaderboardRow


def _write(path: Path, doc: dict) -> Path:
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _write_token_cost_board(tmp_path: Path, cost, *, status: str = "priced") -> Path:
    if status == "priced":
        provenance = {
            "status": "priced_from_user_supplied_rate_attestation",
            "rate_source": "test fixture rate card",
            "rate_date": "2026-12-10",
        }
    else:
        provenance = {
            "status": "not_applicable_unmetered_endpoint_no_token_rate",
            "rate_source": None,
            "rate_date": None,
        }
    return _write(
        tmp_path / "token-cost-board.json",
        {
            "cost_reporting": {
                "schema": "lossbench-token-cost-reporting-v1",
                "rates_are_live_verified": False,
                "models": {"m": provenance},
            },
            "models": [
                {
                    "model_id": "m",
                    "severity_weighted_loss": 0.7,
                    "mean_token_cost_usd_per_task": cost,
                }
            ],
        },
    )


def test_load_leaderboard_sorted(tmp_path):
    path = _write(
        tmp_path / "board.json",
        {
            "models": [
                {"model_id": "m-b", "loss": 3.0},
                {"model_id": "m-a", "loss": 1.0},
                {"model_id": "m-c", "loss": 2.0},
            ]
        },
    )
    rows = leaderboard.load_leaderboard(path)
    assert [row.model_id for row in rows] == ["m-a", "m-c", "m-b"]
    assert [row.severity_weighted_loss for row in rows] == [1.0, 2.0, 3.0]


def test_load_leaderboard_missing_optional(tmp_path):
    path = _write(tmp_path / "board.json", {"models": [{"model_id": "m", "loss": 0.5}]})
    rows = leaderboard.load_leaderboard(path)
    row = rows[0]
    assert row.pass_k is None
    assert row.ece is None
    assert row.escalated is None
    assert row.mean_token_cost_usd_per_task is None
    assert row.model_id == "m"
    assert row.severity_weighted_loss == 0.5
    table = leaderboard.render_table(rows)
    assert "Mean token cost/task" not in table
    assert "no complete schema-backed sourced rates are present" in table


def test_load_leaderboard_invalid_raises(tmp_path):
    path = _write(tmp_path / "board.json", {"models": [{"model_id": "m"}]})
    with pytest.raises(ValueError, match="loss"):
        leaderboard.load_leaderboard(path)
    path = _write(tmp_path / "board.json", {"models": [{"loss": 1.0}]})
    with pytest.raises(ValueError, match="model_id"):
        leaderboard.load_leaderboard(path)


def test_render_table_shape():
    rows = [
        LeaderboardRow(
            "model-a", 0.4219, pass_k=0.87, ece=0.0312, escalated=14,
            mean_token_cost_usd_per_task=92.5,
        ),
        LeaderboardRow("model-b", 1.6),
    ]
    out = leaderboard.render_table(rows)
    lines = out.splitlines()
    assert lines[0] == (
        "| Model | Loss | pass^k | ECE | Escalated | Regime | pass@1 status | "
        "Mean token cost/task |"
    )
    assert (
        "| model-a | 0.4219 | 0.8700 | 0.0312 | 14 | legacy under-stamped | "
        "not a newly stamped measurement | 92.5000 |" in lines
    )
    assert (
        "| model-b | 1.6000 | - | - | - | legacy under-stamped | "
        "not a newly stamped measurement | - |" in lines
    )


def test_token_cost_schema_is_accepted_and_ambiguous_duplicates_raise(tmp_path):
    path = _write(
        tmp_path / "board.json",
        {
            "cost_reporting": {
                "schema": "lossbench-token-cost-reporting-v1",
                "rates_are_live_verified": False,
                "models": {
                    "m": {
                        "status": "priced_from_user_supplied_rate_attestation",
                        "rate_source": "test fixture rate card",
                        "rate_date": "2026-12-10",
                    }
                },
            },
            "models": [{"model_id": "m", "severity_weighted_loss": 0.7,
                        "mean_token_cost_usd_per_task": 0.25}],
        },
    )
    assert leaderboard.load_leaderboard(path)[0].mean_token_cost_usd_per_task == 0.25
    both = _write(
        tmp_path / "both.json",
        {"models": [{"model_id": "m", "severity_weighted_loss": 0.7,
                     "mean_token_cost_usd_per_task": 0.25, "total_cost": 0.25}]},
    )
    with pytest.raises(ValueError, match="both mean_token_cost_usd_per_task and total_cost"):
        leaderboard.load_leaderboard(both)


def test_numeric_token_cost_without_provenance_is_rejected(tmp_path):
    path = _write(
        tmp_path / "board.json",
        {"models": [{"model_id": "m", "severity_weighted_loss": 0.7,
                    "mean_token_cost_usd_per_task": 0.25}]},
    )
    with pytest.raises(ValueError, match="without the token-cost reporting schema"):
        leaderboard.load_leaderboard(path)


def test_numeric_token_cost_with_malformed_provenance_entry_is_rejected(tmp_path):
    path = _write_token_cost_board(tmp_path, 0.25)
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["cost_reporting"]["models"]["m"] = []
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="no cost-rate provenance entry"):
        leaderboard.load_leaderboard(path)


@pytest.mark.parametrize("bad_cost", [-0.1, True, False, "0.25"])
def test_priced_token_cost_must_be_actual_finite_nonnegative_number(tmp_path, bad_cost):
    # The provenance is otherwise complete, so only the mutated value can fail.
    path = _write_token_cost_board(tmp_path, bad_cost)
    with pytest.raises(ValueError, match="finite nonnegative number"):
        leaderboard.load_leaderboard(path)


@pytest.mark.parametrize("bad_cost", [float("nan"), float("inf"), float("-inf")])
def test_python_json_nonfinite_cost_extensions_are_rejected(tmp_path, bad_cost):
    # json.dumps writes these as the non-standard JSON tokens NaN/Infinity;
    # the consumer must not use Python's default loose parse acceptance.
    path = _write_token_cost_board(tmp_path, bad_cost)
    assert "NaN" in path.read_text(encoding="utf-8") or "Infinity" in path.read_text(
        encoding="utf-8"
    )
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        leaderboard.load_leaderboard(path)


def test_valid_unmetered_null_token_cost_suppresses_priced_cost_column(tmp_path):
    path = _write_token_cost_board(tmp_path, None, status="unmetered")
    row = leaderboard.load_leaderboard(path)[0]
    assert row.mean_token_cost_usd_per_task is None
    assert row.token_cost_status == "not_applicable_unmetered_endpoint_no_token_rate"
    table = leaderboard.render_table([row])
    assert "Mean token cost/task" not in table
    assert "N/A is not zero economic compute cost" in table
    assert "0.0000" not in table


def test_render_table_documents_loader_as_sole_validation_boundary():
    render_doc = " ".join((leaderboard.render_table.__doc__ or "").split())
    assert "not the schema/provenance validation boundary" in render_doc
    assert "loader is the sole boundary" in render_doc
    assert "Directly constructed ``LeaderboardRow`` objects are unvalidated" in render_doc
    readme = " ".join(
        (_REPO_ROOT / "spaces" / "leaderboard" / "README.md")
        .read_text(encoding="utf-8")
        .split()
    )
    assert "`load_leaderboard` is the sole schema/provenance validation boundary" in readme
    assert "directly constructed rows are unvalidated renderer-test input" in readme


def test_legacy_zero_total_cost_is_never_copied_or_displayed(tmp_path):
    path = _write(
        tmp_path / "legacy-board.json",
        {"models": [{"model_id": "m", "severity_weighted_loss": 0.7, "total_cost": 0.0}]},
    )
    row = leaderboard.load_leaderboard(path)[0]
    assert row.mean_token_cost_usd_per_task is None
    assert row.token_cost_status == "unavailable_legacy_unsourced_total_cost"
    table = leaderboard.render_table([row])
    assert "Mean token cost/task" not in table
    assert "| m | 0.7000 |" in table
    assert "0.0000" not in table
    assert "suppressed rather than displayed as zero or free" in table


def test_mixed_new_schema_cost_coverage_fails_closed(tmp_path):
    reporting = {
        "schema": "lossbench-token-cost-reporting-v1",
        "rates_are_live_verified": False,
        "models": {
            "priced": {
                "status": "priced_from_user_supplied_rate_attestation",
                "rate_source": "test fixture rate card",
                "rate_date": "2026-12-10",
            }
        },
    }
    path = _write(
        tmp_path / "mixed-board.json",
        {
            "cost_reporting": reporting,
            "models": [
                {"model_id": "priced", "severity_weighted_loss": 0.7,
                 "mean_token_cost_usd_per_task": 0.25},
                {"model_id": "missing", "severity_weighted_loss": 0.8},
            ],
        },
    )
    with pytest.raises(ValueError, match="inconsistently record mean_token_cost"):
        leaderboard.load_leaderboard(path)


def test_mixed_priced_and_unmetered_cost_bases_fail_closed(tmp_path):
    path = _write(
        tmp_path / "mixed-basis-board.json",
        {
            "cost_reporting": {
                "schema": "lossbench-token-cost-reporting-v1",
                "rates_are_live_verified": False,
                "models": {
                    "priced": {
                        "status": "priced_from_user_supplied_rate_attestation",
                        "rate_source": "test fixture rate card",
                        "rate_date": "2026-12-10",
                    },
                    "unmetered": {
                        "status": "not_applicable_unmetered_endpoint_no_token_rate",
                        "rate_source": None,
                        "rate_date": None,
                    },
                },
            },
            "models": [
                {"model_id": "priced", "severity_weighted_loss": 0.7,
                 "mean_token_cost_usd_per_task": 0.25},
                {"model_id": "unmetered", "severity_weighted_loss": 0.8,
                 "mean_token_cost_usd_per_task": None},
            ],
        },
    )
    with pytest.raises(ValueError, match="mix priced and unpriced"):
        leaderboard.load_leaderboard(path)


def test_complete_sourced_token_cost_remains_reportable(tmp_path):
    path = _write(
        tmp_path / "priced-board.json",
        {
            "cost_reporting": {
                "schema": "lossbench-token-cost-reporting-v1",
                "rates_are_live_verified": False,
                "models": {
                    "m": {
                        "status": "priced_from_user_supplied_rate_attestation",
                        "rate_source": "test fixture rate card",
                        "rate_date": "2026-12-10",
                    }
                },
            },
            "models": [{"model_id": "m", "severity_weighted_loss": 0.7,
                        "mean_token_cost_usd_per_task": 0.25}],
        },
    )
    table = leaderboard.render_table(leaderboard.load_leaderboard(path))
    assert "Mean token cost/task" in table
    assert "0.2500" in table
    assert "not operational loss" in table


def test_crossover_summary_with_crossings():
    sensitivities = {
        "model_a": [{"ratio": 1.0, "loss": 0.42}, {"ratio": 10.0, "loss": 4.02}],
        "model_b": [{"ratio": 1.0, "loss": 0.9}, {"ratio": 10.0, "loss": 3.6}],
    }
    out = leaderboard.crossover_summary(sensitivities)
    assert "model_a" in out
    assert "model_b" in out
    assert "ratio 10" in out


def test_crossover_summary_flat():
    sensitivities = {
        "a": [{"ratio": 1.0, "loss": 0.5}, {"ratio": 10.0, "loss": 1.0}],
        "b": [{"ratio": 1.0, "loss": 0.6}, {"ratio": 10.0, "loss": 1.2}],
    }
    assert leaderboard.crossover_summary(sensitivities) == "no crossovers"


def test_crossover_summary_none():
    assert leaderboard.crossover_summary(None) == "no sensitivities"


def test_demo_constructs():
    blocks = app.demo()
    assert isinstance(blocks, gr.Blocks)


def test_sample_fixture_loads():
    rows = leaderboard.load_leaderboard(_SAMPLE_PATH)
    assert len(rows) == 3
    assert [row.model_id for row in rows] == ["demo-model-a", "demo-model-b", "demo-model-c"]
    assert rows[2].pass_k is None
    assert rows[2].ece is None
    assert all(row.loss_is_mean_per_trial for row in rows)
    assert leaderboard.render_table(rows).startswith("| Model | Mean loss/trial | pass^k")
    assert [row.severity_weighted_loss for row in rows] == sorted(
        row.severity_weighted_loss for row in rows
    )


def test_sample_fixture_is_obviously_synthetic():
    # No fabricated real model IDs, and a loud banner the UI renders as a warning.
    text = _SAMPLE_PATH.read_text(encoding="utf-8")
    for forbidden in ("reconforge", "qwen3-8b", "baseline-gpt-4o"):
        assert forbidden not in text
    assert leaderboard.load_banner(_SAMPLE_PATH) == "SYNTHETIC DEMO DATA"
    assert app._banner_md(str(_SAMPLE_PATH)).startswith("> ## ⚠")


def test_real_artifact_parses_end_to_end():
    # Every committed per-run artifact must load through the Space loader.
    artifacts = sorted((_REPO_ROOT / "artifacts").glob("*/leaderboard.json"))
    assert artifacts, "a per-run artifacts/<run_id>/leaderboard.json must be committed"
    for artifact in artifacts:
        rows = leaderboard.load_leaderboard(artifact)
        assert rows, f"{artifact} should yield leaderboard rows"
        sensitivities, limits = leaderboard._load_extras(artifact)
        table = leaderboard.render_table(rows)
        assert table.startswith("| Model |")
        leaderboard.crossover_summary(sensitivities)
        leaderboard._format_honest_limits(limits)


def test_full_run_leaderboard_roundtrips_through_loader(tmp_path):
    # scripts/full_run.py's emitted leaderboard.json loads as the Space schema.
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "scripts.full_run",
         "--out", str(tmp_path / "artifacts"), "--seed", "7", "--n-tasks", "90"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr
    emitted = sorted((tmp_path / "artifacts").glob("*/leaderboard.json"))
    assert len(emitted) == 1, emitted
    rows = leaderboard.load_leaderboard(emitted[0])
    assert [row.model_id for row in rows]
    assert all(row.loss_is_mean_per_trial for row in rows)
    board = json.loads(emitted[0].read_text(encoding="utf-8"))
    assert board["metric_version"] == 2
    assert board["metric_contract"]["headline_accuracy_metric"] == "pass_k"
    assert board["metric_contract"]["headline_loss_metric"] == (
        "severity_weighted_loss_mean_per_trial"
    )
    runconfig = json.loads((emitted[0].parent / "runconfig.json").read_text(encoding="utf-8"))
    assert runconfig["metric_version"] == 2
    assert runconfig["metric_contract"] == board["metric_contract"]
    assert leaderboard.render_table(rows).startswith("| Model | Mean loss/trial |")


def test_severity_weighted_loss_key_accepted(tmp_path):
    path = _write(
        tmp_path / "board.json",
        {"models": [{"model_id": "m", "severity_weighted_loss": 0.7}]},
    )
    row = leaderboard.load_leaderboard(path)[0]
    assert row.severity_weighted_loss == 0.7


def test_legacy_loss_alias_still_accepted(tmp_path):
    path = _write(tmp_path / "board.json", {"models": [{"model_id": "m", "loss": 0.3}]})
    assert leaderboard.load_leaderboard(path)[0].severity_weighted_loss == 0.3


def test_loader_rejects_unknown_metric_version_or_v1_contract(tmp_path):
    doc = json.loads(Path("spaces/leaderboard/sample_leaderboard.json").read_text())
    doc["metric_version"] = 3
    path = tmp_path / "board.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="metric_version.*not supported"):
        leaderboard.load_leaderboard(path)

    doc["metric_version"] = 1
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="must not carry metric_contract"):
        leaderboard.load_leaderboard(path)


def test_metric_v2_rows_require_explicit_mean_and_raw_provenance(tmp_path):
    path = _write(
        tmp_path / "bad-board.json",
        {
            "metric_version": 2,
            "trials": 2,
            "metric_contract": {
                "schema": "lossbench-same-sample-metrics-v1",
                "trial_set": "all_scored_trials",
                "headline_accuracy_metric": "pass_k",
                "headline_loss_metric": "severity_weighted_loss_mean_per_trial",
                "pass_at_1_use": "secondary_descriptive_only_never_divergence_claim",
                "raw_sum_field": "severity_weighted_loss_raw_sum",
                "raw_sum_use": "secondary_provenance_only_not_headline_not_cross_run_comparable",
            },
            "models": [{"model_id": "m", "severity_weighted_loss": 0.7}],
        },
    )
    with pytest.raises(ValueError, match="severity_weighted_loss_mean_per_trial"):
        leaderboard.load_leaderboard(path)


def test_space_rejects_metric_v2_raw_sum_that_does_not_reconstruct_mean(tmp_path):
    doc = json.loads(_SAMPLE_PATH.read_text(encoding="utf-8"))
    doc["models"][0]["severity_weighted_loss_raw_sum"] = (
        doc["models"][0]["severity_weighted_loss_raw_sum"] + 1.0
    )
    path = _write(tmp_path / "bad-arithmetic-board.json", doc)
    with pytest.raises(ValueError, match="divided by trials"):
        leaderboard.load_leaderboard(path)


def test_conflicting_mean_alias_is_rejected(tmp_path):
    path = _write(
        tmp_path / "conflicting-board.json",
        {
            "models": [
                {
                    "model_id": "m",
                    "severity_weighted_loss": 0.7,
                    "severity_weighted_loss_mean_per_trial": 0.8,
                }
            ]
        },
    )
    with pytest.raises(ValueError, match="conflicts"):
        leaderboard.load_leaderboard(path)


def test_oracle_free_regime_labels_and_rejection(tmp_path):
    from lossbench.run.regimes import legacy_frozen_run_metadata, oracle_free_run_metadata

    regime = oracle_free_run_metadata(1)
    row = {"model_id": "m", "severity_weighted_loss": 0.5, **regime}
    doc = {"max_steps": 1, "models": [row], **regime}
    path = _write(tmp_path / "stamped-board.json", doc)
    loaded = leaderboard.load_leaderboard(path)[0]
    assert loaded.regime_label == "oracle-free single-shot"
    assert loaded.pass1_label == "pass@1/headline eligible"
    assert "oracle-free single-shot" in leaderboard.render_table([loaded])

    bad_row = json.loads(json.dumps(doc))
    bad_row["models"][0].pop("oracle_feedback")
    path = _write(tmp_path / "bad-row.json", bad_row)
    with pytest.raises(ValueError, match="incomplete regime provenance"):
        leaderboard.load_leaderboard(path)

    for index, mutation in enumerate(
        (
            lambda d: d.update({"max_steps": True}),
            lambda d: d.update({"max_steps": 1.0}),
            lambda d: d.update({"task_regime": "schema_recovery"}),
            lambda d: d.update({"oracle_feedback": True}),
            lambda d: d.update({"metric_mode": "retry_assisted"}),
            lambda d: d.update(legacy_frozen_run_metadata(1)),
        )
    ):
        bad = json.loads(json.dumps(doc))
        mutation(bad)
        path = _write(tmp_path / f"bad-regime-{index}.json", bad)
        with pytest.raises(ValueError, match="regime|max_steps"):
            leaderboard.load_leaderboard(path)

    consistent_recovery = json.loads(json.dumps(doc))
    recovery = oracle_free_run_metadata(2)
    consistent_recovery.update(recovery)
    consistent_recovery["models"][0].update(recovery)
    path = _write(tmp_path / "schema-recovery-board.json", consistent_recovery)
    with pytest.raises(ValueError, match="exact oracle-free single-shot"):
        leaderboard.load_leaderboard(path)

    orphan_row = {"max_steps": 1, "models": [{**row, "harness_id": regime["harness_id"]}]}
    orphan_row["models"][0].pop("regime_schema")
    path = _write(tmp_path / "orphan-row-stamp.json", orphan_row)
    with pytest.raises(ValueError, match="under-stamped document"):
        leaderboard.load_leaderboard(path)

    partial = json.loads(json.dumps(doc))
    partial.pop("harness_version")
    path = _write(tmp_path / "partial-regime.json", partial)
    with pytest.raises(ValueError, match="partial regime provenance"):
        leaderboard.load_leaderboard(path)
