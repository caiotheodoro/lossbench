"""Regime provenance on newly generated run artifacts (issue #17)."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import scripts.full_run as full_run  # noqa: E402
from lossbench.ledger import AuditLedger  # noqa: E402
from lossbench.run.regimes import (  # noqa: E402
    oracle_free_run_metadata,
)


def _run_dir(root: Path) -> Path:
    dirs = [path for path in root.iterdir() if path.is_dir()]
    assert len(dirs) == 1
    return dirs[0]


def test_default_run_is_oracle_free_and_every_surface_is_stamped(tmp_path):
    full_run.main(
        [
            "--out",
            str(tmp_path),
            "--seed",
            "7",
            "--n-tasks",
            "3",
            "--trials",
            "1",
            "--models",
            "stub-model",
        ]
    )
    run = _run_dir(tmp_path)
    expected = oracle_free_run_metadata(1)

    runconfig = json.loads((run / "runconfig.json").read_text())
    leaderboard = json.loads((run / "leaderboard.json").read_text())
    intervals = json.loads((run / "intervals.json").read_text())
    certificate = json.loads((run / "contamination_certificate.json").read_text())
    for doc in (runconfig, leaderboard, intervals, certificate):
        for key, value in expected.items():
            assert doc[key] == value
    assert runconfig["metric_mode"] == "single_shot"
    assert leaderboard["metric_mode"] == "single_shot"

    for row in leaderboard["models"] + leaderboard["floors"]:
        for key, value in expected.items():
            assert row[key] == value
        assert row["pass1_eligible"] is True
        assert row["oracle_feedback"] is False

    report = (run / "report.md").read_text()
    card = (run / "model_cards" / "stub-model.md").read_text()
    assert "harness_version: lossbench.eval.oracle-free.v1" in report
    assert "task_regime: single_shot" in report
    assert "oracle-free single-shot regime (max_steps=1)" in report
    assert "`harness_version`: `lossbench.eval.oracle-free.v1`" in card
    assert "`task_regime`: `single_shot`" in card
    assert "`pass1_eligible`: `True`" in card

    events = AuditLedger(str(run / "workload.duckdb")).read_all()
    assert events
    for event in events:
        outcome = event.observed_outcome or {}
        assert event.harness_id == expected["harness_id"]
        assert event.harness_revision == expected["harness_revision"]
        assert outcome["harness_version"] == expected["harness_version"]
        assert outcome["max_steps"] == 1
        assert outcome["task_regime"] == "single_shot"
        assert outcome["oracle_feedback"] is False
        assert outcome["pass1_eligible"] is True


def test_legacy_frozen_requires_explicit_replay_or_byte_reproduction(tmp_path):
    with pytest.raises(SystemExit):
        full_run.main(
            [
                "--out",
                str(tmp_path),
                "--n-tasks",
                "3",
                "--harness",
                "legacy-frozen",
            ]
        )
    assert not list(tmp_path.iterdir())


def test_understamped_replay_requires_explicit_legacy_harness(tmp_path, capsys):
    completions = tmp_path / "completions.jsonl"
    completions.write_text(
        '{"arm":"m","task_id":"t","seed":7,"step":0,"prompt_sha256":"x"}\n'
    )
    with pytest.raises(SystemExit):
        full_run.main(
            [
                "--out", str(tmp_path / "out"),
                "--n-tasks", "3",
                "--trials", "1",
                "--models", "m",
                "--replay-completions", str(completions),
            ]
        )
    assert "explicit --harness legacy-frozen" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_replay_runconfig_partial_regime_without_harness_fails_closed(tmp_path):
    from lossbench.run.cli import _recorded_harness_selection

    (tmp_path / "runconfig.json").write_text(
        json.dumps({"max_steps": 1, "task_regime": "single_shot"})
    )
    completions = tmp_path / "completions.jsonl"
    completions.write_text("")
    with pytest.raises(ValueError, match="partial regime provenance"):
        _recorded_harness_selection(completions)


def test_replay_runconfig_regime_mismatch_fails_closed(tmp_path):
    from lossbench.run.cli import _recorded_harness_selection

    (tmp_path / "runconfig.json").write_text(
        json.dumps({**oracle_free_run_metadata(1), "pass1_eligible": False})
    )
    completions = tmp_path / "completions.jsonl"
    completions.write_text("")
    with pytest.raises(ValueError, match="missing/mismatched regime"):
        _recorded_harness_selection(completions)


def test_stamped_replay_rejects_mismatched_completion_regime_rows(tmp_path, capsys):
    regime = oracle_free_run_metadata(1)
    (tmp_path / "runconfig.json").write_text(json.dumps(regime))
    row = {
        "arm": "m",
        "task_id": "t",
        "seed": 7,
        "step": 0,
        "prompt_sha256": "x",
        **regime,
        "max_steps": True,
    }
    completions = tmp_path / "completions.jsonl"
    completions.write_text(json.dumps(row) + "\n")
    with pytest.raises(SystemExit):
        full_run.main(
            [
                "--out", str(tmp_path / "out"),
                "--n-tasks", "3",
                "--trials", "1",
                "--models", "m",
                "--replay-completions", str(completions),
                "--unmetered",
            ]
        )
    assert "missing/mismatched regime provenance" in capsys.readouterr().err


def test_partial_completion_regime_rows_without_runconfig_fail_closed(tmp_path, capsys):
    row = {
        "arm": "m",
        "task_id": "t",
        "seed": 7,
        "step": 0,
        "prompt_sha256": "x",
        "task_regime": "single_shot",
    }
    completions = tmp_path / "completions.jsonl"
    completions.write_text(json.dumps(row) + "\n")
    with pytest.raises(SystemExit):
        full_run.main(
            [
                "--out", str(tmp_path / "out"),
                "--n-tasks", "3",
                "--trials", "1",
                "--models", "m",
                "--replay-completions", str(completions),
                "--harness", "legacy-frozen",
                "--unmetered",
            ]
        )
    assert "refusing to guess a consistent regime" in capsys.readouterr().err


def test_orphaned_completion_regime_rows_without_runconfig_fail_closed(tmp_path, capsys):
    row = {
        "arm": "m",
        "task_id": "t",
        "seed": 7,
        "step": 0,
        "prompt_sha256": "x",
        **oracle_free_run_metadata(1),
    }
    completions = tmp_path / "completions.jsonl"
    completions.write_text(json.dumps(row) + "\n")
    with pytest.raises(SystemExit):
        full_run.main(
            [
                "--out", str(tmp_path / "out"),
                "--n-tasks", "3",
                "--trials", "1",
                "--models", "m",
                "--replay-completions", str(completions),
                "--harness", "legacy-frozen",
                "--unmetered",
            ]
        )
    assert "refusing to guess a consistent regime" in capsys.readouterr().err



@pytest.mark.parametrize("bad_steps", [True, 1.0])
def test_replay_runconfig_boolean_or_float_max_steps_fails_closed(
    tmp_path, capsys, bad_steps
):
    (tmp_path / "runconfig.json").write_text(json.dumps({"max_steps": bad_steps}))
    completions = tmp_path / "completions.jsonl"
    completions.write_text(
        '{"arm":"m","task_id":"t","seed":7,"step":0,"prompt_sha256":"x"}\n'
    )
    with pytest.raises(SystemExit):
        full_run.main(
            [
                "--out", str(tmp_path / "out"),
                "--n-tasks", "3",
                "--trials", "1",
                "--models", "m",
                "--replay-completions", str(completions),
                "--harness", "legacy-frozen",
                "--unmetered",
            ]
        )
    assert "integer max_steps" in capsys.readouterr().err



def test_present_malformed_runconfig_beside_completions_fails_closed(tmp_path, capsys):
    (tmp_path / "runconfig.json").write_text("not-json")
    completions = tmp_path / "completions.jsonl"
    completions.write_text(
        '{"arm":"m","task_id":"t","seed":7,"step":0,"prompt_sha256":"x"}\n'
    )
    with pytest.raises(SystemExit):
        full_run.main(
            [
                "--out", str(tmp_path / "out"),
                "--n-tasks", "3",
                "--trials", "1",
                "--models", "m",
                "--replay-completions", str(completions),
                "--harness", "legacy-frozen",
                "--unmetered",
            ]
        )
    assert "unreadable or malformed" in capsys.readouterr().err
