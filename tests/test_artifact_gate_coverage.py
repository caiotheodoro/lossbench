"""The artifact gate reads every file of a run directory.

Round-0 audit: `make artifact-check` exited 0 after a committed model card
was edited, and the recorded lock hash was never compared with uv.lock.
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts import check_artifact  # noqa: E402
from scripts.check_determinism import compare  # noqa: E402

COMMITTED = check_artifact.committed_run_dir()


@pytest.fixture()
def pair(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    shutil.copytree(COMMITTED, a)
    shutil.copytree(COMMITTED, b)
    return a, b


def test_identical_copies_pass(pair):
    assert compare(*pair) is True


def test_an_edited_model_card_fails(pair):
    a, _ = pair
    card = sorted((a / "model_cards").glob("*.md"))[0]
    text = card.read_text()
    assert "1.000" in text
    card.write_text(text.replace("1.000", "0.123", 1))
    assert compare(*pair) is False


def test_a_missing_or_extra_file_fails(pair):
    a, b = pair
    sorted((a / "model_cards").glob("*.md"))[0].unlink()
    assert compare(a, b) is False
    shutil.rmtree(a)
    shutil.copytree(b, a)
    (b / "notes.txt").write_text("x")
    assert compare(a, b) is False


def test_a_changed_runconfig_setting_fails_but_runtime_keys_do_not(pair):
    a, b = pair
    doc = json.loads((a / "runconfig.json").read_text())
    doc["run_id"] = "other"
    doc["git_revision"] = "0" * 40
    (a / "runconfig.json").write_text(json.dumps(doc))
    assert compare(a, b) is True
    doc["trials"] = doc["trials"] + 1
    (a / "runconfig.json").write_text(json.dumps(doc))
    assert compare(a, b) is False


def test_a_stale_lock_hash_fails_before_any_regeneration(tmp_path, monkeypatch, capsys):
    run = tmp_path / "run"
    shutil.copytree(COMMITTED, run)
    doc = json.loads((run / "runconfig.json").read_text())
    doc["uv_lock_sha256"] = "0" * 64
    (run / "runconfig.json").write_text(json.dumps(doc))

    def no_run(*args, **kwargs):  # the gate must stop before regenerating
        raise AssertionError("regeneration started despite a stale lock hash")

    monkeypatch.setattr(check_artifact.subprocess, "run", no_run)
    monkeypatch.setattr(check_artifact, "revision_status", lambda rc: ("ok", "revision ok"))
    assert check_artifact.check_one(run, tmp_path / "into") == 1
    assert "uv_lock_sha256" in capsys.readouterr().out


def test_the_committed_artifact_records_the_current_lock():
    doc = json.loads((COMMITTED / "runconfig.json").read_text())
    lock = hashlib.sha256((check_artifact.REPO / "uv.lock").read_bytes()).hexdigest()
    assert doc["uv_lock_sha256"] == lock
