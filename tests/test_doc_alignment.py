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


def test_control_plane_auth_docs_match_fail_closed_reference_boundary():
    readme = _squash(_text("README.md"))
    security = _squash(_text("SECURITY.md"))
    architecture = _squash(_text("docs/ARCHITECTURE.md"))
    assert "Tenant HTTP surfaces now fail closed unless" in readme
    assert "constructor-injected bearer authentication" in readme
    assert "health is public by default unless configured" in readme
    assert "only a local reference" in readme
    assert "boundary correction" in readme
    assert "development reference only" in readme
    assert security.count("fixed as a local code boundary") >= 2
    assert "not production-security, deployment, or external validation evidence" in security
    assert "does not solve redaction, ledger anchoring, secret management" in security
    assert "constructor-injected bearer authentication and tenant authorization" in architecture
    assert "local reference boundary only" in architecture
    assert "POST /v1/decide (development only: no authentication)" not in readme


def test_cost_provenance_docs_do_not_launder_assumptions_into_extractions():
    from lossbench.costs.provenance import provenance_summary

    assert provenance_summary() == {
        "direct_source_field": 1,
        "documented_transformation": 0,
        "context_only_analogy": 9,
        "owner_order_of_magnitude_assumption": 20,
    }
    architecture = _squash(_text("docs/ARCHITECTURE.md"))
    paper = _squash(_text("docs/paper/lossbench-draft.md"))
    launch = _squash(_text("docs/blog/lossbench-launch.md"))
    significance = _squash(_text("docs/blog/why-lossbench-significant.md"))
    for text in (architecture, paper, launch, significance):
        assert "context-only" in text
        assert "assumption" in text
    assert (
        "context-only sources and owner assumptions are not direct numeric extraction"
        in architecture
    )
    assert "Most registry cost fields are currently assumptions or context" in paper
    assert "the only current direct source-field extraction" in launch
    assert "not direct numeric support from the opened Fedwire page" in significance
    assert "## The empirical anchors" not in launch
    assert "ten sourced anchors" not in significance
    assert "registry of empirical anchors with citations" not in significance


def test_replay_docs_state_severity_and_review_miss_truth_boundary():
    readme = _squash(_text("README.md"))
    architecture = _squash(_text("docs/ARCHITECTURE.md"))
    launch = _squash(_text("docs/blog/lossbench-launch.md"))

    assert "present malformed or explicit-null severity fails" in readme
    assert "perfect review assumption" in readme
    assert "not measured human-review effectiveness" in readme
    assert (
        "present malformed, empty, non-string, explicit-null, or unknown severity"
        in architecture
    )
    assert "zero missed-review default is a scenario assumption" in architecture
    assert "fail-closed malformed-severity handling" in architecture
    assert "finite nonnegative money/loss scalar validation" in architecture
    assert "explicit-null severity fails closed" in launch
    assert "sensitivity input rather than measured human-review effectiveness" in launch
    assert (
        "perfect-review scenario accounting, not evidence about reviewer performance" in launch
    )

    decisions = _text("docs/DECISIONS.md")
    assert (
        "db7d85f09e9f0d25cb71b02b8e20881099a1c431` was independently rejected" in decisions
    )
    assert "53b0182f6fb6932f112f86400afe00dfedb0129f" in decisions
    assert "not accepted as a standalone lane result" in decisions


def test_artifact_check_reproduces_committed_input_contamination_audit():
    makefile = _text("Makefile")
    artifact_check = makefile.split("artifact-check:", 1)[1].split("\n\nreproduce:", 1)[0]
    assert "scripts/contamination_input_only_audit.py --check" in artifact_check
