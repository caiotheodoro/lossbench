"""Regression tests for generation, endpoint, and per-trial seed plumbing.

The endpoint here is a scripted test probe, not a model. These runs pin wiring
and artifact wording only; they are not inference evidence.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from lossbench.generate import DOMAINS, generate_suite
from lossbench.run.arms import _evaluate_arm
from lossbench.run.cli import _recorded_trial_seed_base
from lossbench.run.cli import main as full_run_main
from lossbench.run.regimes import REGIME_STAMP_KEYS, oracle_free_run_metadata
from lossbench.runners import openai_compat
from lossbench.runners.base import RunnerResult
from lossbench.runners.recording import COMPLETIONS_FILE, ReplaySource


class _SeedRecorder:
    name = "seed-recorder"

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def decide(self, prompt: str, **params) -> RunnerResult:
        del prompt
        self.calls.append(dict(params))
        return RunnerResult(text="{}", model_id=self.name, latency_ms=0.0)


def test_evaluate_arm_distinguishes_generation_seed_and_trial_seed_roles():
    recorder = _SeedRecorder()
    generation_seed = 37
    tasks, _results, _summary = _evaluate_arm(
        lambda _domain, _tasks: recorder,
        seed=generation_seed,
        n_tasks=len(DOMAINS),
        trials=3,
        max_steps=1,
    )

    expected_task_ids = [
        task.id
        for domain in DOMAINS
        for task in generate_suite(domain, seed=generation_seed, n_tasks=1)
    ]
    assert [task.id for task in tasks] == expected_task_ids
    assert all(f":{generation_seed}:" in task_id for task_id in expected_task_ids)
    assert [call["seed"] for call in recorder.calls] == [37, 38, 39] * len(DOMAINS)

    legacy_recorder = _SeedRecorder()
    legacy_tasks, _results, _summary = _evaluate_arm(
        lambda _domain, _tasks: legacy_recorder,
        seed=generation_seed,
        n_tasks=len(DOMAINS),
        trials=3,
        max_steps=1,
        trial_seed_base=1,
    )
    assert [task.id for task in legacy_tasks] == expected_task_ids
    assert [call["seed"] for call in legacy_recorder.calls] == [1, 2, 3] * len(DOMAINS)


class _ProbeClient:
    """OpenAI-client test double. It records requests; it is not a model."""

    calls: list[dict] = []

    def __init__(self, **kwargs):
        del kwargs
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, *, model, messages, timeout, **params):
        del messages, timeout
        type(self).calls.append({"model": model, "params": dict(params)})
        content = json.dumps({"verdict": "MATCH"})
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            model_dump=lambda: {
                "model": model + "-provider",
                "choices": [{"finish_reason": "stop", "message": {"content": content}}],
            },
        )


def _one_run_dir(root: Path) -> Path:
    (run_dir,) = [path for path in root.iterdir() if path.is_dir()]
    return run_dir


def test_real_run_pins_temperature_records_requested_seeds_and_replays_legacy_base(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("LOSSBENCH_API_KEY", "sk-test-not-a-real-key")
    monkeypatch.delenv("LOSSBENCH_BASE_URL", raising=False)
    monkeypatch.setattr(openai_compat.openai, "OpenAI", _ProbeClient)
    _ProbeClient.calls = []

    real_out = tmp_path / "real"
    full_run_main(
        [
            "--out", str(real_out),
            "--seed", "7",
            "--n-tasks", str(len(DOMAINS)),
            "--trials", "2",
            "--models", "probe-seed",
            "--base-url", "http://127.0.0.1:9/v1",
            "--unmetered",
            "--max-tokens", "64",
        ]
    )
    real_dir = _one_run_dir(real_out)
    runconfig = json.loads((real_dir / "runconfig.json").read_text())
    endpoint = runconfig["endpoint"]
    assert endpoint["temperature"] == 0.0
    assert endpoint["seed_base"] == 7
    assert endpoint["trial_seed_rule"] == "trial t requests seed_base + t"
    assert endpoint["requested_trial_seeds"] == [7, 8]
    assert "requested-deterministic" in endpoint["seed_note"]
    assert "not guaranteed" in endpoint["seed_note"]

    assert len(_ProbeClient.calls) == len(DOMAINS) * 2
    assert sorted(call["params"]["seed"] for call in _ProbeClient.calls) == [7, 7, 7, 8, 8, 8]
    assert {call["params"]["temperature"] for call in _ProbeClient.calls} == {0.0}
    assert {call["params"]["max_tokens"] for call in _ProbeClient.calls} == {64}

    completion_rows = [
        json.loads(line) for line in (real_dir / COMPLETIONS_FILE).read_text().splitlines()
    ]
    assert sorted(row["seed"] for row in completion_rows) == [7, 7, 7, 8, 8, 8]
    assert {row["task_id"] for row in completion_rows} == {
        task.id for domain in DOMAINS for task in generate_suite(domain, seed=7, n_tasks=1)
    }
    expected_regime = oracle_free_run_metadata(1)
    for row in completion_rows:
        assert {key: row.get(key) for key in REGIME_STAMP_KEYS} == expected_regime

    leaderboard = json.loads((real_dir / "leaderboard.json").read_text())
    (probe_row,) = leaderboard["models"]
    assert probe_row["mean_token_cost_usd_per_task"] is None
    assert "total_cost" not in probe_row
    assert leaderboard["cost_reporting"]["local_compute_cost_status"] == (
        "not_measured_no_sourced_local_compute_rate"
    )

    card = (real_dir / "model_cards" / "probe-seed.md").read_text()
    assert "n/a — unmetered endpoint; local compute cost not measured" in card
    assert "seed 7" in card
    assert "temperature 0.0" in card
    assert "trial-seed base 7" in card
    assert "recorded seeds [7, 8]" in card
    assert "requested-deterministic" in card
    assert "guarantee" in card

    # A synthetic legacy analog of the pre-fix artifact format: same prompts,
    # but trial-seed keys 1 and 2 rather than 7 and 8. Only the tmp copy is
    # rewritten; committed completions are evidence and are never edited.
    legacy_file = tmp_path / "legacy-seed-completions.jsonl"
    legacy_rows = []
    for row in completion_rows:
        legacy = {
            key: value for key, value in row.items() if key not in REGIME_STAMP_KEYS
        }
        legacy["seed"] = row["seed"] - 6
        legacy_rows.append(json.dumps(legacy, sort_keys=True))
    legacy_file.write_text("\n".join(legacy_rows) + "\n")
    # Correction-1 direct replays require exact sibling prompt provenance;
    # this synthetic legacy analog stamps the prompt version the rows used
    # without acquiring the newer completion-row regime stamps.
    (tmp_path / "runconfig.json").write_text(
        json.dumps({"max_steps": 1, "prompt_version": 3})
    )

    _ProbeClient.calls = []
    replay_out = tmp_path / "replay"
    full_run_main(
        [
            "--out", str(replay_out),
            "--seed", "7",
            "--n-tasks", str(len(DOMAINS)),
            "--trials", "2",
            "--models", "probe-seed",
            "--replay-completions", str(legacy_file), "--unmetered",
            "--harness", "legacy-frozen",
        ]
    )
    replay_dir = _one_run_dir(replay_out)
    replay_config = json.loads((replay_dir / "runconfig.json").read_text())
    assert replay_config["replay"]["recorded_trial_seed_base"] == 1
    assert replay_config["replay"]["recorded_trial_seeds"] == [1, 2]
    assert "does not retroactively change" in replay_config["replay"]["legacy_seed_note"]
    assert replay_config["harness_id"] == "lossbench.eval.harness"
    assert replay_config["task_regime"] == "legacy_single_shot"
    assert replay_config["feedback_scope"] == "none_executed_legacy_understamped"
    assert replay_config["oracle_feedback"] is False
    assert replay_config["pass1_eligible"] is False
    assert replay_config["headline_eligible"] is False
    assert replay_config["replay"]["regime_note"] == (
        "under-stamped frozen-harness evidence replayed in explicit legacy mode"
    )
    replay_board = json.loads((replay_dir / "leaderboard.json").read_text())
    assert replay_board["measurement_status"] == "legacy_understamped_replay"
    assert replay_board["banner"] == "REPLAY OF STORED COMPLETIONS — NOT A NEW RUN"
    assert _ProbeClient.calls == []


def test_recorded_trial_seed_base_rejects_nonconsecutive_seed_keys(tmp_path):
    path = tmp_path / "bad-completions.jsonl"
    rows = [
        {"arm": "m", "task_id": f"t{seed}", "seed": seed, "step": 0, "prompt_sha256": "x"}
        for seed in (1, 3)
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    source = ReplaySource(path)
    assert source.trial_seeds() == [1, 3]
    with pytest.raises(ValueError, match="non-consecutive"):
        _recorded_trial_seed_base(source, trials=2)
