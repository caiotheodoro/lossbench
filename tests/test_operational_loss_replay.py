"""Operational-loss replay audit: metadata coverage without fabrication."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import scripts.operational_loss_replay as operational_loss_replay  # noqa: E402
from lossbench.replay.completion_metadata import completion_metadata_audit  # noqa: E402


def test_committed_audit_regenerates_byte_identically():
    assert operational_loss_replay.OUT.read_text() == operational_loss_replay.render()


def test_audit_reports_the_honest_coverage_boundary():
    audit = completion_metadata_audit(operational_loss_replay.RUN)
    coverage = audit["coverage"]
    assert coverage["records"] == 6000
    assert coverage["latency"]["coverage"] == "absent_100pct"
    assert coverage["latency"]["present"] == 0
    assert coverage["cost"]["coverage"] == "zero_unsourced"
    assert coverage["cost"]["zero"] == coverage["records"]
    assert coverage["cost"]["nonzero"] == 0
    assert coverage["token_usage"]["coverage"] == "present"
    assert audit["provenance"]["replay_not_inference"] is True
    assert audit["model_calls"] == 0

    replay = audit["operational_loss_replay"]
    assert replay["status"] == "unknown_blocked_audit_only"
    assert replay["loss_values"] is None
    assert replay["replay_simulator_used"] is False
    assert "latency_absent_from_completions" in replay["unknown_blocked"]
    assert "priced_cost_absent_for_unmetered_local_endpoint" in replay["unknown_blocked"]


def test_empty_completions_fail_closed(tmp_path):
    (tmp_path / "runconfig.json").write_text(json.dumps({"run_id": "empty"}))
    (tmp_path / "completions.jsonl").write_text("")
    with pytest.raises(ValueError, match="no completion rows"):
        completion_metadata_audit(tmp_path)


def test_check_fails_when_committed_audit_is_missing_or_stale(monkeypatch, tmp_path):
    out = tmp_path / "operational_loss_replay.json"
    monkeypatch.setattr(operational_loss_replay, "OUT", out)
    monkeypatch.setattr(sys, "argv", ["operational_loss_replay.py", "--check"])
    assert operational_loss_replay.main() == 1
    out.write_text('{"stale": true}\n')
    assert operational_loss_replay.main() == 1
    out.write_text(operational_loss_replay.render())
    assert operational_loss_replay.main() == 0
