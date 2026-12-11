"""Metadata-coverage audit for frozen benchmark completions.

This is deliberately audit-only. It does not reconstruct latency, does not
turn a free local endpoint into a priced one, and does not fabricate the
operational policy context that ReplayLab's counterfactual loss semantics
require.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from lossbench.util.strict_json import strict_json_loads


def completion_metadata_audit(run_dir: str | Path) -> dict[str, Any]:
    """Audit field coverage in a frozen run's ``completions.jsonl``.

    The audit is a re-read of stored evidence, never inference. Its negative
    result is explicit: operational loss remains blocked when latency and
    priced cost are absent by construction.
    """
    path = Path(run_dir)
    completions_path = path / "completions.jsonl"
    config = strict_json_loads((path / "runconfig.json").read_text())
    raw = completions_path.read_bytes()
    rows = [strict_json_loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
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
            "cost": _cost_coverage(rows, priced=priced, endpoint=endpoint),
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


def _cost_coverage(
    rows: list[dict[str, Any]], *, priced: bool, endpoint: dict[str, Any]
) -> dict[str, Any]:
    """Cost-field coverage derived from the rows, never from the endpoint alone.

    The label vocabulary is deliberately narrow because the audit has no
    per-row cost provenance: ``zero_unsourced`` means every row carries a
    numeric zero and therefore provides no nonzero priced-cost evidence;
    ``present_priced`` requires both a nonzero numeric cost and endpoint
    pricing; a nonzero numeric cost without endpoint pricing is
    ``nonzero_unsourced``. Missing values dominate either endpoint metadata
    (``absent_100pct``) or value classes (``partial``).
    """
    base = _coverage(rows, _has_numeric_cost, absent_label="absent_100pct")
    zero = sum(_has_numeric_cost(row) and row["cost"] == 0.0 for row in rows)
    nonzero = sum(_has_numeric_cost(row) and row["cost"] != 0.0 for row in rows)
    if base["present"] == 0:
        coverage = "absent_100pct"
    elif base["absent"]:
        coverage = "partial"
    elif nonzero:
        coverage = "present_priced" if priced else "nonzero_unsourced"
    else:
        coverage = "zero_unsourced"
    return {
        **base,
        "zero": zero,
        "nonzero": nonzero,
        "coverage": coverage,
        "priced_run": priced,
        "unmetered": bool(endpoint.get("unmetered", False)),
    }


def _has_numeric_cost(row: dict[str, Any]) -> bool:
    # bool is an int subclass, but a JSON true/false is not cost metadata.
    return type(row.get("cost")) in (int, float)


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
