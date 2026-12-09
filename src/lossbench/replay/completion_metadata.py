"""Metadata-coverage audit for frozen benchmark completions.

This is deliberately audit-only. It does not reconstruct latency, does not
turn a free local endpoint into a priced one, and does not fabricate the
operational policy context that ReplayLab's counterfactual loss semantics
require.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any


def completion_metadata_audit(run_dir: str | Path) -> dict[str, Any]:
    """Audit field coverage in a frozen run's ``completions.jsonl``.

    The audit is a re-read of stored evidence, never inference. Its negative
    result is explicit: operational loss remains blocked when latency and
    priced cost are absent by construction.
    """
    path = Path(run_dir)
    completions_path = path / "completions.jsonl"
    config = json.loads((path / "runconfig.json").read_text())
    raw = completions_path.read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{completions_path} has no completion rows")
    endpoint = config.get("endpoint", {})
    priced = bool(endpoint.get("prices_usd_per_1m_tokens")) and not endpoint.get(
        "unmetered", False
    )
    arms = sorted({str(row.get("arm", "")) for row in rows})
    return {
        "schema": "lossbench.operational-loss-replay-audit.v1",
        "measurement_kind": "metadata_coverage_audit_replay_not_inference",
        "model_calls": 0,
        "provenance": {
            "source_run_dir_name": path.name,
            "source_run_id": config.get("run_id", path.name),
            "completions_file": "completions.jsonl",
            "completions_sha256": hashlib.sha256(raw).hexdigest(),
            "replay_not_inference": True,
        },
        "coverage": {
            "records": len(rows),
            "arms": {
                arm: sum(row.get("arm") == arm for row in rows) for arm in arms
            },
            "latency": _coverage(
                rows,
                lambda row: isinstance(row.get("latency_ms"), (int, float)),
                absent_label="absent_100pct",
            ),
            "cost": {
                **_coverage(
                    rows,
                    lambda row: isinstance(row.get("cost"), (int, float)),
                    absent_label="absent_100pct",
                ),
                "zero": sum(row.get("cost") == 0.0 for row in rows),
                "nonzero": sum(
                    isinstance(row.get("cost"), (int, float)) and row.get("cost") != 0.0
                    for row in rows
                ),
                "coverage": "zero_unsourced" if not priced else "present_priced",
                "priced_run": priced,
                "unmetered": bool(endpoint.get("unmetered", False)),
            },
            "token_usage": _coverage(
                rows,
                lambda row: bool(row.get("token_usage")),
                absent_label="absent_100pct",
            ),
            "usage_reported": _coverage(
                rows,
                lambda row: row.get("usage_reported") is True,
                absent_label="absent_100pct",
            ),
        },
        "operational_loss_replay": {
            "status": "unknown_blocked_audit_only",
            "replay_simulator_used": False,
            "loss_values": None,
            "unknown_blocked": [
                "latency_absent_from_completions",
                "priced_cost_absent_for_unmetered_local_endpoint",
                "operational_policy_context_absent_from_benchmark_completions",
            ],
            "reason": (
                "ReplayLab consumes DecisionEvents with operational policy context. "
                "The frozen benchmark completion rows are model-call records, not that "
                "ledger; adapting them would require policy semantics not present in "
                "the frozen evidence. No latency or priced cost is reconstructed."
            ),
        },
    }


def _coverage(
    rows: list[dict[str, Any]],
    present: Callable[[dict[str, Any]], bool],
    *,
    absent_label: str,
) -> dict[str, Any]:
    count = sum(1 for row in rows if present(row))
    total = len(rows)
    if count == total:
        coverage = "present"
    elif count == 0:
        coverage = absent_label
    else:
        coverage = "partial"
    return {
        "present": count,
        "absent": total - count,
        "fraction_present": round(count / total, 6),
        "coverage": coverage,
    }
