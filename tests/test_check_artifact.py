"""The committed-artifact gate's revision logic."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts import check_artifact  # noqa: E402
from scripts.check_artifact import committed_run_dir, revision_status  # noqa: E402


def test_committed_artifact_records_a_clean_full_revision():
    runconfig = json.loads((committed_run_dir() / "runconfig.json").read_text())
    assert len(runconfig["git_revision"]) == 40
    assert runconfig["git_dirty"] is False
    assert runconfig["max_steps"] == 1
    status, _ = revision_status(runconfig)
    assert status in {"ok", "unresolved"}  # never "bad"


def test_missing_or_dirty_revision_is_rejected():
    assert revision_status({})[0] == "bad"
    assert revision_status({"git_revision": "unknown"})[0] == "bad"
    assert revision_status({"git_revision": "a" * 40, "git_dirty": True})[0] == "bad"


def test_a_revision_that_does_not_exist_is_reported_unresolved():
    """The previous committed artifact named b9f01b5, which resolves nowhere."""
    in_git = (
        subprocess.run(
            ["git", "-C", str(check_artifact.REPO), "rev-parse", "--git-dir"],
            capture_output=True,
        ).returncode
        == 0
    )
    status, message = revision_status({"git_revision": "0" * 40, "git_dirty": False})
    assert status == ("unresolved" if in_git else "ok"), message


def _fake_run(root: Path, name: str, runner: str) -> Path:
    run = root / "artifacts" / name
    run.mkdir(parents=True)
    (run / "runconfig.json").write_text(json.dumps({"runner": runner}))
    return run


def test_a_paid_run_next_to_the_stub_run_does_not_break_the_gate(tmp_path, monkeypatch):
    """D007. `--out artifacts` puts a paid run beside the stub run. The gate
    required exactly one directory and raised; now it checks each."""
    stub = _fake_run(tmp_path, "2026-01-01T000000-stub-seed7-steps1", "stub")
    paid = _fake_run(tmp_path, "2026-01-02T000000-openai_compat-seed7-steps1", "openai_compat")
    monkeypatch.setattr(check_artifact, "REPO", tmp_path)
    assert check_artifact.committed_run_dirs() == [stub, paid]
    assert check_artifact.committed_run_dir() == stub

    checked = []

    def fake_check(committed: Path, into: Path) -> int:
        assert into.is_dir() and not list(into.iterdir())  # one empty directory each
        checked.append((committed, into))
        return 1 if committed == paid else 0

    monkeypatch.setattr(check_artifact, "check_one", fake_check)
    monkeypatch.setattr(
        sys, "argv", ["check_artifact", "--regenerate-into", str(tmp_path / "regen")]
    )
    assert check_artifact.main() == 1  # one failing directory fails the gate
    assert [c for c, _ in checked] == [stub, paid]
    assert len({into for _, into in checked}) == 2


def test_no_run_directory_is_an_error(tmp_path, monkeypatch):
    (tmp_path / "artifacts").mkdir()
    monkeypatch.setattr(check_artifact, "REPO", tmp_path)
    with pytest.raises(RuntimeError, match="no run directory"):
        check_artifact.committed_run_dirs()
