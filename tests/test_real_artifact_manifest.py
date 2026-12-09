"""Real-inference artifact manifest mutation regression tests."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lossbench.artifact_manifest import MANIFEST_FILE, verify_manifest, write_manifest  # noqa: E402
from scripts import check_artifact  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
REAL = REPO / "artifacts" / "2026-12-05T003713-openai_compat-seed7-steps1"


def _copy_real(tmp_path: Path) -> Path:
    target = tmp_path / REAL.name
    shutil.copytree(REAL, target)
    return target


def _errors_text(errors: list[str]) -> str:
    return "\n".join(errors)


@pytest.mark.parametrize(
    "run_dir",
    [
        REAL,
        REPO / "experiments/local_llm/results/h1-seed7-attempt2-2026-12-05",
        REPO / "experiments/local_llm/results/smoke-seed101-2026-12-02",
        REPO / "experiments/local_llm/results/smoke-seed101-attempt2-2026-12-03",
        REPO / "experiments/local_llm/results/smoke-seed101-v2-2026-12-02",
    ],
)
def test_every_committed_real_inference_artifact_has_a_valid_manifest(run_dir):
    errors, _warnings = verify_manifest(run_dir)
    assert errors == []


def test_the_real_artifact_manifest_covers_the_complete_committed_annex_set():
    doc = json.loads((REAL / MANIFEST_FILE).read_text())
    paths = {entry["path"] for entry in doc["files"]}
    assert paths == {
        "completions.jsonl",
        "contamination_certificate.json",
        "format_audit.json",
        "full_run.log",
        "h1_validity.json",
        "intervals.json",
        "leaderboard.json",
        "model_cards/phi-4-mini-instruct-q4_k_m.md",
        "model_cards/qwen2.5-7b-instruct-q4_k_m.md",
        "report.md",
        "runconfig.json",
        "server_calls.jsonl",
    }
    errors, _warnings = verify_manifest(REAL)
    assert errors == []


@pytest.mark.parametrize(
    "relative",
    [
        "server_calls.jsonl",
        "model_cards/qwen2.5-7b-instruct-q4_k_m.md",
        "report.md",
        "contamination_certificate.json",
        "full_run.log",
        "format_audit.json",
        "h1_validity.json",
        "leaderboard.json",
        "intervals.json",
        "runconfig.json",
    ],
)
def test_mutating_any_manifested_real_artifact_file_fails_closed(tmp_path, relative):
    run = _copy_real(tmp_path)
    target = run / relative
    mutated = bytearray(target.read_bytes())
    mutated[0] ^= 0x01  # same length, different bytes: exercise the hash check itself
    target.write_bytes(bytes(mutated))
    errors, _warnings = verify_manifest(run)
    assert f"{relative} sha256 differs from the manifest" in _errors_text(errors)


def test_omitting_server_calls_fails_closed(tmp_path):
    run = _copy_real(tmp_path)
    (run / "server_calls.jsonl").unlink()
    errors, _warnings = verify_manifest(run)
    assert "manifested files are missing: ['server_calls.jsonl']" in _errors_text(errors)


def test_an_extra_unmanifested_file_fails_closed(tmp_path):
    run = _copy_real(tmp_path)
    (run / "operator-notes.txt").write_text("edited after the fact\n")
    errors, _warnings = verify_manifest(run)
    assert "unmanifested files are present: ['operator-notes.txt']" in _errors_text(errors)


def test_a_missing_manifest_fails_closed(tmp_path):
    run = _copy_real(tmp_path)
    (run / MANIFEST_FILE).unlink()
    errors, _warnings = verify_manifest(run)
    assert errors == [f"real-inference artifact has no {MANIFEST_FILE}"]


def test_the_gate_fails_before_replay_when_a_real_annex_is_missing(tmp_path, monkeypatch, capsys):
    run = _copy_real(tmp_path)
    (run / "server_calls.jsonl").unlink()
    runconfig = json.loads((run / "runconfig.json").read_text())

    def no_replay(*args, **kwargs):
        raise AssertionError("replay started despite the manifest violation")

    monkeypatch.setattr(check_artifact.subprocess, "run", no_replay)
    assert check_artifact.check_real_artifact(run, runconfig, tmp_path / "replay") is False
    out = capsys.readouterr().out
    assert "artifact manifest violation" in out
    assert "server_calls.jsonl" in out


def test_a_consistently_rewritten_manifest_is_caught_by_the_git_head_anchor(tmp_path):
    """Internal hashes alone cannot bind the manifest's own fixed point.

    In a checkout, HEAD is the external anchor: mutating a payload and then
    rebuilding a self-consistent manifest still fails closed.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    run = repo / REAL.name
    shutil.copytree(REAL, run)
    for command in (
        ["git", "init", "-q"],
        ["git", "config", "user.email", "artifact-test@example.invalid"],
        ["git", "config", "user.name", "Artifact Test"],
    ):
        subprocess.run(command, cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", "fixture"], cwd=repo, check=True, capture_output=True
    )

    server_calls = run / "server_calls.jsonl"
    server_calls.write_bytes(server_calls.read_bytes() + b"\n")
    write_manifest(run)

    internal_errors, _warnings = verify_manifest(run)
    assert internal_errors == []
    anchored_errors, _warnings = verify_manifest(run, git_repo=repo)
    assert f"{MANIFEST_FILE} differs from its HEAD bytes" in _errors_text(anchored_errors)
