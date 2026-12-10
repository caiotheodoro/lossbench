"""Artifact-aware alignment gates for public truth/status documentation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts/2026-12-05T003713-openai_compat-seed7-steps1"


def _text(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def _keys(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {key for child in value.values() for key in _keys(child)}
    if isinstance(value, list):
        return {key for child in value for key in _keys(child)}
    return set()


def test_architecture_deployment_surface_matches_the_real_cli_and_capture_library():
    from lossbench.cli.main import build_group

    assert set(build_group().commands) == {"metrics", "costs", "decide", "simulate", "version"}
    architecture = _text("docs/ARCHITECTURE.md")
    assert "| CLI | `lossbench costs/decide/metrics/simulate/version`" in architecture
    assert "`lossbench record/decide/simulate/evaluate/report`" not in architecture
    assert "`lossbench proxy` / `run_proxy`" not in architecture
    assert "no `lossbench record`, `evaluate`, `report`, or `proxy` command exists" in architecture
    assert "`run_proxy` (OpenAI-compatible library function)" in architecture
    assert "not a zero-code CLI proxy" in architecture


def test_verifier_language_matches_the_input_blind_internal_implementation_boundary():
    reconciliation_source = _text("src/lossbench/generate/reconciliation.py")
    settlement_source = _text("src/lossbench/generate/settlement.py")
    payment_source = _text("src/lossbench/generate/payment_repair.py")
    assert "expected = compute_verdict_from_state(task.initial_state)" in reconciliation_source
    assert "gold=compute_verdict_from_state(state)" in settlement_source
    assert "compute_repair_decision_from_state" in payment_source

    documents = {
        "README": _squash(_text("README.md")),
        "architecture": _squash(_text("docs/ARCHITECTURE.md")),
        "paper": _squash(_text("docs/paper/lossbench-draft.md")),
        "launch blog": _squash(_text("docs/blog/lossbench-launch.md")),
        "significance blog": _squash(_text("docs/blog/why-lossbench-significant.md")),
    }
    for name, text in documents.items():
        lowered = text.lower()
        assert "independent verifier" not in lowered, name
        assert "input-blind" in text, name
        assert "internal deterministic self-verification" in text or (
            "internal deterministic implementation" in text
        ), name
        assert (
            "external label source" in text
            or "external ground truth" in text
            or "externally supplied labels" in text
        ), name


def test_flagship_metric_boundary_follows_the_committed_artifact():
    leaderboard = json.loads((RUN / "leaderboard.json").read_text())
    rows = leaderboard["models"] + leaderboard["floors"]
    assert rows
    assert all(row["false_success_rate"] is None for row in rows)
    assert all(row["false_success_applicable"] is False for row in rows)
    keys = _keys(leaderboard)
    assert not any(key.lower() == "tps" or key.lower().startswith("tps_") for key in keys)
    report = (RUN / "report.md").read_text(encoding="utf-8")
    assert "TPS" not in report
    assert "false-success" not in report.lower()

    readme = _squash(_text("README.md"))
    assert "implemented control-plane/adapter components, not measurements" in readme
    assert "false success is structurally not applicable" in readme
    architecture = _squash(_text("docs/ARCHITECTURE.md"))
    assert "carries no TPS measurement and marks false success" in architecture
    paper = _squash(_text("docs/paper/lossbench-draft.md"))
    assert "does not carry a TPS measurement" in paper
    assert "structurally not applicable to the self-verifying flagship harness" in paper
    launch = _squash(_text("docs/blog/lossbench-launch.md"))
    assert "does not carry it as a measurement" in launch
    assert "does not carry a TPS measurement" in launch


def test_hsr_micro_validation_failure_is_surfaced_as_governance_fact_only():
    result_dir = ROOT / "experiments/hsr_micro_v1/results/model_hsr_micro_v1_qwen15_r45_corrective"
    validation_path = (
        ROOT
        / "experiments/hsr_micro_v1/validation/model_hsr_micro_v1_qwen15_r45_corrective"
        / "validation_report.json"
    )
    summary = json.loads((result_dir / "summary.json").read_text())
    run_status = json.loads((result_dir / "run_status.json").read_text())
    validation = json.loads(validation_path.read_text())
    decisions = _text("docs/DECISIONS.md")

    assert run_status["outcome_label"] == "ALL_GENERATIONS_COMPLETE_BLINDED"
    assert summary["accuracy_scored"] is True
    assert (
        "Validation failure maps to exactly `VALIDATION_FAILED_NO_CONFIRMATIONAL_RESULT`"
        in decisions
    )
    assert validation["pass"] is False
    failures = [name for name, check in validation["checks"].items() if not check["pass"]]
    assert failures == ["wire_response_hash_and_session_crosscheck"]
    detail = validation["checks"]["wire_response_hash_and_session_crosscheck"]["detail"]
    assert detail
    assert all(row["phase"] == "repeat" and row["field"] == "cache" for row in detail)
    assert summary["counts"]["strict_parse"] == 0
    assert summary["counts"]["strict_schema_valid"] == 0
    assert summary["counts"]["strict_contract_correct"] == 0

    claims = _text("docs/CLAIMS.md")
    assert "| C26 |" not in claims
    assert "The HSR-micro corrective artifacts are a validation boundary" in claims
    assert "wire_response_hash_and_session_crosscheck" in claims
    assert "cannot be upgraded into confirmatory evidence" in claims
    assert "summary.json" in claims and "run_status.json" in claims
    assert "validation_report.json" in claims

    readme = _squash(_text("README.md"))
    assert "VALIDATION_FAILED_NO_CONFIRMATIONAL_RESULT" in readme
    assert "repeat-phase cache-field" in readme
    assert "not a repair, resumption, capability or" in readme
    assert "incapacity result" in readme


def test_launch_blog_cli_example_uses_existing_simulate_contract():
    launch = _text("docs/blog/lossbench-launch.md")
    assert "traces.parquet" not in launch
    assert (
        "lossbench simulate --trace traces.jsonl --policy policy-v2.yaml "
        "--cost-model reconciliation"
    ) in launch
    assert "no zero-code `lossbench proxy` command" in launch
