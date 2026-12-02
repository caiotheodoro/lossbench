"""The committed local-model smoke is what its completions say, and no more."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))  # scripts/ is not installed

from lossbench.eval.h1_protocol import declared_models_at_revision  # noqa: E402
from scripts import check_artifact  # noqa: E402

SMOKE = REPO / "experiments/local_llm/results/smoke-seed101-2026-12-02"
ARMS = ["qwen2.5-1.5b-instruct-q4_k_m", "qwen2.5-3b-instruct-q4_k_m"]


def _runconfig() -> dict:
    return json.loads((SMOKE / "runconfig.json").read_text())


def test_the_smoke_ran_the_declared_arms_from_the_declaring_commit():
    config = _runconfig()
    assert config["model_ids"] == ARMS
    # The arms the smoke ran are the ones declared at the commit it ran from
    # (D009). D011 later replaced one of them, so the working tree's last
    # declaration is no longer this pair.
    declared, problem = declared_models_at_revision(REPO, config["git_revision"])
    if problem is None:  # the commit is unreadable in a shallow or exported tree
        assert declared == ARMS
    assert config.get("prompt_version", 1) == 1  # recorded before D011
    assert config["git_dirty"] is False
    assert config["seed"] == 101 and config["n_tasks"] == 120 and config["trials"] == 1
    endpoint = config["endpoint"]
    assert endpoint["temperature"] == 0.0 and endpoint["max_tokens"] == 96
    assert endpoint["completions"]["status"] == "complete"
    assert endpoint["completions"]["n_calls"] == 240
    assert endpoint["spend_usd"] == 0.0


def test_the_stored_completions_reproduce_the_stored_scores(tmp_path):
    assert check_artifact.check_real_artifact(SMOKE, _runconfig(), tmp_path)


def test_the_smoke_is_not_h1_evidence_and_the_gate_outcome_is_as_recorded():
    config = _runconfig()
    assert config["seed"] == config["floor_train_seed"]  # the train seed
    assert json.loads((SMOKE / "contamination_certificate.json").read_text())["valid"] is False
    board = json.loads((SMOKE / "leaderboard.json").read_text())
    rows = {row["model_id"]: row for row in board["models"]}
    floor = {row["model_id"]: row for row in board["floors"]}["modal_constant"]["pass_at_1"]
    small, large = (rows[arm] for arm in ARMS)
    assert small["parse_rate"] >= 0.95 and small["pass_at_1"] > floor
    assert large["parse_rate"] < 0.95  # fails the D005 gate
    claims = (REPO / "docs/CLAIMS.md").read_text()
    h1 = next(line for line in claims.splitlines() if line.startswith("| H1 |"))
    assert "| unmeasured |" in h1
    assert "smoke-seed101" not in h1
