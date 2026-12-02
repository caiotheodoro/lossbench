"""The committed local-model smoke is what its completions say, and no more."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))  # scripts/ is not installed

from lossbench.eval.h1_protocol import (  # noqa: E402
    declared_models,
    declared_models_at_revision,
)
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


# --- the D011 smoke under prompt version 2 (outcome: D012) -------------------

SMOKE_V2 = REPO / "experiments/local_llm/results/smoke-seed101-v2-2026-12-02"
ARMS_V2 = ["qwen2.5-1.5b-instruct-q4_k_m", "llama-3.2-3b-instruct-q4_k_m"]


def _runconfig_v2() -> dict:
    return json.loads((SMOKE_V2 / "runconfig.json").read_text())


def test_the_v2_smoke_ran_the_d011_arms_from_a_clean_declaring_commit():
    config = _runconfig_v2()
    assert config["model_ids"] == ARMS_V2
    assert declared_models((REPO / "docs/DECISIONS.md").read_text()) == ARMS_V2
    declared, problem = declared_models_at_revision(REPO, config["git_revision"])
    if problem is None:
        assert declared == ARMS_V2
    assert config["prompt_version"] == 2 and config["git_dirty"] is False
    assert config["seed"] == 101 and config["n_tasks"] == 120 and config["trials"] == 1
    endpoint = config["endpoint"]
    assert endpoint["temperature"] == 0.0 and endpoint["max_tokens"] == 96
    assert endpoint["completions"]["status"] == "complete"
    assert endpoint["completions"]["n_calls"] == 240
    assert endpoint["completions"]["n_provider_errors"] == 0
    assert endpoint["spend_usd"] == 0.0


def test_the_v2_completions_reproduce_the_stored_scores(tmp_path):
    assert check_artifact.check_real_artifact(SMOKE_V2, _runconfig_v2(), tmp_path)


def test_both_v2_arms_fail_the_gate_and_h1_stays_unmeasured():
    config = _runconfig_v2()
    assert config["seed"] == config["floor_train_seed"]
    certificate = json.loads((SMOKE_V2 / "contamination_certificate.json").read_text())
    assert certificate["valid"] is False
    board = json.loads((SMOKE_V2 / "leaderboard.json").read_text())
    rows = {row["model_id"]: row for row in board["models"]}
    floor = {row["model_id"]: row for row in board["floors"]}["modal_constant"]["pass_at_1"]
    small, replacement = (rows[arm] for arm in ARMS_V2)
    assert small["parse_rate"] == 1.0 and small["pass_at_1"] < floor  # 19/120 < 25/120
    assert round(small["pass_at_1"] * 120) == 19
    assert replacement["parse_rate"] < 0.95 and round(replacement["parse_rate"] * 120) == 109
    assert round(replacement["pass_at_1"] * 120) == 38
    claims = (REPO / "docs/CLAIMS.md").read_text()
    h1 = next(line for line in claims.splitlines() if line.startswith("| H1 |"))
    assert "| unmeasured |" in h1
    c16 = next(line for line in claims.splitlines() if line.startswith("| C16 |"))
    assert "0.158" in c16 and "0.908" in c16 and "0.317" in c16 and "0.625" in c16


def test_the_v2_annex_matches_the_run_and_shows_no_format_confound():
    annex = json.loads((SMOKE_V2 / "h1_validity.json").read_text())
    assert annex["prompt_version"] == 2
    assert annex["format_only_rescued"] == dict.fromkeys(ARMS_V2, 0)
    board = json.loads((SMOKE_V2 / "leaderboard.json").read_text())
    for row in board["models"]:
        strict = annex["strict"]["arms"][row["model_id"]]
        assert abs(strict["pass_rate"] - row["pass_at_1"]) < 1e-12
    assert annex["comparator"]["cheap_lookup"]["pass_rate"] == 75 / 120
    assert annex["strict"]["h1"]["verdict"] == "ineligible"


def test_no_seed_7_call_is_in_the_server_log():
    """Every generated call in the log answers a seed-101 smoke prompt."""
    from experiments.local_llm.prefetch import request_body, suite_prompts
    from experiments.local_llm.serve import cache_key

    digests = {
        ARMS_V2[0]: "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
        ARMS_V2[1]: "6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff",
    }
    smoke_keys = {
        cache_key(digests[arm], request_body(arm, prompt, 96))
        for arm in ARMS_V2
        for _, prompt in suite_prompts(101, 120)
    }
    calls = [
        json.loads(line)
        for line in (SMOKE_V2 / "server_calls.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert {call["key"] for call in calls} == smoke_keys
    generated = [call for call in calls if call["cache"] == "miss"]
    assert len(generated) == 248  # 8 generated twice across a server restart
    assert sum(call["cache"] == "hit" for call in calls) >= 240
