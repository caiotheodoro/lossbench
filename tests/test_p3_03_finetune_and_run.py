"""P3.3 fine-tune scaffolding + P3.6 full-run tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_export_training_data_contamination_free(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.finetune.export_training_data",
            "--out",
            str(tmp_path / "train.jsonl"),
            "--eval-out",
            str(tmp_path / "eval.jsonl"),
            "--train-n",
            "120",
            "--eval-n",
            "60",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    cert = json.loads(result.stdout)
    assert cert["contamination"]["overlap"] == 0.0
    assert cert["train_tasks"] == 120
    assert cert["eval_tasks"] == 60
    assert (tmp_path / "train.jsonl").exists()
    assert (tmp_path / "eval.jsonl").exists()


def test_train_mlx_dry_run(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.finetune.export_training_data",
            "--out",
            str(tmp_path / "train.jsonl"),
            "--eval-out",
            str(tmp_path / "eval.jsonl"),
            "--train-n",
            "60",
            "--eval-n",
            "30",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0
    plan = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.finetune.train_mlx",
            "--data",
            str(tmp_path / "train.jsonl"),
            "--dry-run",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert plan.returncode == 0, plan.stderr
    plan_line = next(line for line in plan.stdout.splitlines() if line.startswith("{"))
    parsed = json.loads(plan_line)
    assert parsed["config"]["steps"] == 740
    assert parsed["n_examples"] == 60


def test_train_mlx_missing_data(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.finetune.train_mlx",
            "--data",
            str(tmp_path / "nope.jsonl"),
            "--dry-run",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 1
    assert "training data not found" in result.stderr


def test_full_run_produces_artifacts(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.full_run",
            "--out",
            str(tmp_path / "artifacts"),
            "--seed",
            "7",
            "--n-tasks",
            "90",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr

    run_dirs = [p for p in (tmp_path / "artifacts").iterdir() if p.is_dir()]
    assert len(run_dirs) == 1, run_dirs
    run_dir = run_dirs[0]
    assert run_dir.name.startswith("2")
    # single-shot is the scored default; the run id says so
    assert run_dir.name.endswith("-stub-seed7-steps1-of")

    leaderboard = json.loads((run_dir / "leaderboard.json").read_text())
    assert leaderboard["runner"] == "stub"
    assert len(leaderboard["models"]) == 4
    for row in leaderboard["models"]:
        assert row["pass_at_1"] == 1.0
        assert row["severity_weighted_loss"] == 0.0
        assert "ece" in row

    # The stub models stated no confidence, so their ECE is "not measured",
    # never the constant 0.1 the old correctness-derived fallback produced.
    assert all(row["ece"] is None for row in leaderboard["models"])
    # The run shape is recorded in the leaderboard itself.
    assert leaderboard["seed"] == 7
    assert leaderboard["n_tasks"] == 90
    assert leaderboard["trials"] == 3
    assert leaderboard["max_steps"] == 1
    assert leaderboard["metric_mode"] == "single_shot"
    assert leaderboard["metric_version"] == 2
    assert leaderboard["metric_contract"]["headline_accuracy_metric"] == "pass_k"
    assert all(
        row["severity_weighted_loss"] == row["severity_weighted_loss_mean_per_trial"]
        and "severity_weighted_loss_raw_sum" in row
        for row in leaderboard["models"] + leaderboard["floors"]
    )
    # Floors and ceiling ride along in every run and are real measurements.
    floors = {row["model_id"]: row for row in leaderboard["floors"]}
    assert set(floors) == {"modal_constant", "blind_enumerator", "rule_oracle"}
    assert floors["rule_oracle"]["pass_at_1"] == 1.0
    assert floors["rule_oracle"]["severity_weighted_loss"] == 0.0
    assert 0.1 < floors["modal_constant"]["pass_at_1"] < 0.45
    assert floors["blind_enumerator"]["pass_at_1"] == floors["modal_constant"]["pass_at_1"]
    assert floors["modal_constant"]["severity_weighted_loss"] > 0.0
    assert floors["modal_constant"]["ece"] is not None

    report = (run_dir / "report.md").read_text()
    assert "| Model | Mean loss/trial |" in report
    assert "## Floors and ceiling" in report
    assert "## Paired intervals" in report
    assert "synthetic per-model error patterns" not in report

    # Sensitivity curves come from each arm's real errors: arms with
    # different error vectors must not share a table.
    def curve(arm: str) -> str:
        return report.split(f"## Cost Sensitivity: {arm}\n")[1].split("\n## ")[0]

    assert curve("modal_constant") != curve("rule_oracle")
    assert curve("modal_constant") == curve("blind_enumerator")  # same errors at 1 step

    intervals = json.loads((run_dir / "intervals.json").read_text())
    # 7 arms -> 21 pairs, under each of the 4 cost profiles
    assert intervals["n_comparisons"] == 84 == len(intervals["comparisons"])
    by_pair = {
        (c["cost_model"], c["arm_a"], c["arm_b"]): c for c in intervals["comparisons"]
    }
    floor_vs_ceiling = by_pair[("reconciliation", "modal_constant", "rule_oracle")]
    assert floor_vs_ceiling["loss_diff_ci"][0] > 0
    assert floor_vs_ceiling["separated"] is True
    null = by_pair[("reconciliation", "modal_constant", "blind_enumerator")]
    assert null["loss_diff"] == 0.0 and null["loss_diff_ci"] == [0.0, 0.0]
    assert null["separated"] is False

    cert = json.loads((run_dir / "contamination_certificate.json").read_text())
    assert cert["valid"] is True
    assert cert["runner"] == "stub"
    assert cert["clean"] == 1.0
    assert cert["content_overlap"] == 0.0
    assert 0.0 <= cert["template_twin_rate"] <= 1.0
    assert cert["train_tasks_per_domain"] == 200
    assert cert["eval_tasks_per_domain"] == 30
    assert cert["method"]["near_duplicate"] == "lossbench-input-state-minhash-v1"
    assert cert["minhash_parameters"] == {
        "shingle_width": 5,
        "permutations": 128,
        "threshold": 0.8,
        "seed": 11,
        "document": (
            "canonical sorted compact JSON of domain plus whitespace-normalised "
            "initial_state; prompt, gold and metadata excluded"
        ),
    }
    assert cert["minhash_near_duplicate"]["train_rows"] == cert["train_tasks"]
    assert cert["minhash_near_duplicate"]["eval_rows"] == cert["eval_tasks"]
    assert sum(
        row["count"] for row in cert["minhash_near_duplicate"]["nearest_similarity_histogram"]
    ) == cert["eval_tasks"]

    runconfig = json.loads((run_dir / "runconfig.json").read_text())
    # The certificate is about the suite this run scored, not a fixed seed.
    assert cert["eval_seed"] == runconfig["seed"] == 7
    assert cert["eval_tasks"] == runconfig["n_tasks"] == 90
    assert len(runconfig["git_revision"]) == 40 or runconfig["git_revision"] == "unknown"
    assert "git_dirty" in runconfig and "uv_lock_sha256" in runconfig
    assert "note" not in runconfig  # no reference to a tag that does not exist
    assert runconfig["runner"] == "stub"
    assert runconfig["seed"] == 7
    assert runconfig["model_ids"] == leaderboard_model_ids(leaderboard)
    assert runconfig["git_revision"]

    cards = sorted((run_dir / "model_cards").glob("*.md"))
    assert len(cards) == 4
    for card in cards:
        assert card.read_text().startswith("## ⚠️ STUB PIPELINE SMOKE OUTPUT")
    assert (run_dir / "workload.duckdb").exists()


def leaderboard_model_ids(leaderboard: dict) -> list[str]:
    return [row["model_id"] for row in leaderboard["models"]]


def test_full_run_retry_mode_and_train_seed_are_flagged(tmp_path):
    """Two negative controls in one run.

    --max-steps 4: rows carry retry_assisted_pass and NO pass@1, and the
    input-blind enumerator visibly out-scores the modal constant (the leak).
    --seed 101: the scored suite IS the train seed, so the certificate must
    come back invalid. (It used to compare 101 vs 777 whatever was scored,
    so it could not fail.)
    """
    result = subprocess.run(
        [
            sys.executable, "-m", "scripts.full_run",
            "--out", str(tmp_path / "artifacts"),
            "--seed", "101",
            "--n-tasks", "60",
            "--trials", "1",
            "--max-steps", "4",
            "--models", "only-model",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr
    (run_dir,) = [p for p in (tmp_path / "artifacts").iterdir() if p.is_dir()]
    assert run_dir.name.endswith("-stub-seed101-steps4-of")

    leaderboard = json.loads((run_dir / "leaderboard.json").read_text())
    assert leaderboard["metric_mode"] == "retry_assisted"
    assert leaderboard["task_regime"] == "schema_recovery"
    assert leaderboard["pass1_eligible"] is False
    assert leaderboard["oracle_feedback"] is False
    assert leaderboard["max_steps"] == 4
    for row in leaderboard["models"] + leaderboard["floors"]:
        assert row["pass_at_1"] is None
        assert row["retry_assisted_pass"] is not None
    floors = {row["model_id"]: row for row in leaderboard["floors"]}
    # Oracle-free recovery stops after a contract-valid semantic miss, so the
    # input-blind enumerator cannot convert retries into answer-key search.
    assert (
        floors["blind_enumerator"]["retry_assisted_pass"]
        == floors["modal_constant"]["retry_assisted_pass"]
    )
    report = (run_dir / "report.md").read_text()
    assert "SCHEMA-RECOVERY RETRY-ASSISTED RUN (max_steps=4)" in report
    assert "schema-recovery pass" in report
    card = (run_dir / "model_cards" / "only-model.md").read_text()
    assert "| pass@1 |" not in card
    assert "seed 101" in card

    cert = json.loads((run_dir / "contamination_certificate.json").read_text())
    assert cert["eval_seed"] == cert["train_seed"] == 101
    assert cert["valid"] is False
    assert cert["clean"] == 0.0
    assert cert["content_overlap"] == 1.0
