"""The committed-artifact gate's revision logic."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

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
