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


def _synthetic_run(tmp_path: Path, rows: list[dict], endpoint: dict | None = None) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "runconfig.json").write_text(
        json.dumps({"run_id": "synthetic", "endpoint": endpoint or {"unmetered": True}})
    )
    (tmp_path / "completions.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    return tmp_path


def _cost_coverage(tmp_path: Path, rows: list[dict], endpoint: dict | None = None) -> dict:
    return completion_metadata_audit(_synthetic_run(tmp_path, rows, endpoint))["coverage"]["cost"]


@pytest.mark.parametrize("priced", [False, True])
def test_absent_cost_is_absent_for_unpriced_and_priced_endpoints(tmp_path, priced):
    endpoint = (
        {"prices_usd_per_1m_tokens": {"probe": {"prompt": 1.0, "completion": 2.0}}}
        if priced
        else {"unmetered": True}
    )
    cost = _cost_coverage(tmp_path, [{"arm": "a", "token_usage": {}}], endpoint)
    assert cost["coverage"] == "absent_100pct"
    assert cost["present"] == 0
    assert cost["absent"] == 1
    assert cost["zero"] == 0
    assert cost["nonzero"] == 0
    assert cost["priced_run"] is priced


def test_zero_cost_rows_are_zero_unsourced_even_on_a_priced_endpoint(tmp_path):
    cost = _cost_coverage(
        tmp_path,
        [{"arm": "a", "cost": 0.0}, {"arm": "a", "cost": 0}],
        {
            "prices_usd_per_1m_tokens": {
                "probe": {"prompt": 1.0, "completion": 2.0}
            }
        },
    )
    assert cost["coverage"] == "zero_unsourced"
    assert cost["present"] == 2
    assert cost["zero"] == 2
    assert cost["nonzero"] == 0
    assert cost["priced_run"] is True


def test_nonzero_cost_rows_require_pricing_before_present_priced(tmp_path):
    rows = [{"arm": "a", "cost": 2.5}, {"arm": "a", "cost": 0.0}]
    unpriced = _cost_coverage(tmp_path / "unpriced", rows, {"unmetered": True})
    priced = _cost_coverage(
        tmp_path / "priced",
        rows,
        {"prices_usd_per_1m_tokens": {"probe": {"prompt": 1.0, "completion": 2.0}}},
    )
    assert unpriced["coverage"] == "nonzero_unsourced"
    assert priced["coverage"] == "present_priced"
    for cost in (unpriced, priced):
        assert cost["present"] == 2
        assert cost["zero"] == 1
        assert cost["nonzero"] == 1


def test_mixed_present_and_absent_cost_rows_are_partial_not_value_classed(tmp_path):
    cost = _cost_coverage(
        tmp_path,
        [{"arm": "a", "cost": 0.0}, {"arm": "a"}, {"arm": "a", "cost": 3.5}],
        {"prices_usd_per_1m_tokens": {"probe": {"prompt": 1.0, "completion": 2.0}}},
    )
    assert cost["coverage"] == "partial"
    assert cost["present"] == 2
    assert cost["absent"] == 1
    assert cost["zero"] == 1
    assert cost["nonzero"] == 1


def test_nonnumeric_cost_is_not_mistaken_for_numeric_zero(tmp_path):
    cost = _cost_coverage(tmp_path, [{"arm": "a", "cost": False}], {"unmetered": True})
    assert cost["coverage"] == "absent_100pct"
    assert cost["present"] == 0
    assert cost["zero"] == 0
    assert cost["nonzero"] == 0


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
