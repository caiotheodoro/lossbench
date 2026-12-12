"""Cost/risk correctness replay and review-cost semantics tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from lossbench.costs.registry import load_cost_profile
from lossbench.costs.review import (
    c_human,
    is_reconciliation_false_positive,
    outcome_error_cost,
)
from lossbench.generate.prompt import PROMPT_VERSION_ENV
from lossbench.metrics.cost_risk_replay import build_cost_risk_replay
from lossbench.schema import Severity, Task

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "derived-artifacts/cost-risk-replay-seed7/cost_risk_replay.json"
RENDERED = ROOT / "derived-artifacts/cost-risk-replay-seed7/cost_risk_replay.md"


def _clean_reconciliation_task() -> Task:
    record = {
        "reference": "REF1",
        "amount": "10.00",
        "currency": "USD",
        "counterparty": "DEUTDEFF",
        "beneficiary": "ACME INDUSTRIES GMBH",
        "value_date": "2026-08-02",
        "booking_date": "2026-08-01",
    }
    return Task(
        id="reconciliation:test:0",
        domain="reconciliation",
        prompt="probe",
        initial_state={"ledger": dict(record), "statement": dict(record)},
        policy_id="p0",
        gold={"verdict": "MATCH", "exception_type": None},
        severity=Severity.LOW,
        verifier="verifier_reconciliation",
        cost_model_ref="reconciliation",
        seed=1,
    )


def test_c_human_is_the_single_escalate_cost_semantics():
    profile = load_cost_profile("reconciliation")
    assert c_human(profile) == pytest.approx(profile.escalate_cost)
    assert c_human(profile) == pytest.approx(1.0)
    assert c_human(load_cost_profile("review_heavy")) == pytest.approx(25.0)


def test_clean_match_false_positive_is_priced_as_review_not_low_band():
    task = _clean_reconciliation_task()
    outcome = {"verdict": "EXCEPTION", "exception_type": "AMOUNT_MISMATCH"}
    profile = load_cost_profile("reconciliation")
    assert is_reconciliation_false_positive(task, outcome)
    assert outcome_error_cost(task, outcome, profile) == pytest.approx(1.0)
    assert outcome_error_cost(task, outcome, profile) > profile.cost(Severity.LOW)


def test_non_answer_on_clean_match_is_not_invented_as_a_review():
    task = _clean_reconciliation_task()
    profile = load_cost_profile("reconciliation")
    assert not is_reconciliation_false_positive(task, None)
    assert outcome_error_cost(task, None, profile) == pytest.approx(profile.cost(Severity.LOW))


def test_cost_risk_artifact_exact_claims_and_provenance():
    doc = json.loads(ARTIFACT.read_text())
    assert doc["schema"] == "lossbench.cost-risk-replay.v1"
    assert "zero inference" in doc["status"]
    assert "not a new measurement outcome" in doc["status"]
    assert doc["provenance"]["completion_rows"] == 6000
    assert doc["review_cost_semantics"]["c_human_yaml_field"] == "escalate_cost"
    phi = doc["models"]["phi-4-mini-instruct-q4_k_m"]
    qwen = doc["models"]["qwen2.5-7b-instruct-q4_k_m"]
    assert phi["outcome_classes"] == {
        "correct": 2067,
        "false_positive_review": 153,
        "other_error": 780,
    }
    assert qwen["outcome_classes"] == {
        "correct": 1940,
        "false_positive_review": 64,
        "other_error": 996,
    }
    assert phi["error_counts_by_severity"]["CRITICAL"] == 0
    assert qwen["error_counts_by_severity"]["CRITICAL"] == 0
    assert phi["profiles"]["reconciliation"]["review_semantics_loss"] == pytest.approx(3013.2)
    assert qwen["profiles"]["reconciliation"]["review_semantics_loss"] == pytest.approx(3516.6)
    phi_recon = phi["profiles"]["reconciliation"]
    qwen_recon = qwen["profiles"]["reconciliation"]
    assert phi_recon["loss_delta_review_minus_frozen"] == pytest.approx(122.4)
    assert qwen_recon["loss_delta_review_minus_frozen"] == pytest.approx(51.2)
    for arm in (phi, qwen):
        for profile in arm["profiles"].values():
            curve = profile["coverage_curve"]
            assert curve is not None
            assert all(
                point["review_cost"] == pytest.approx(point["escalated"] * point["c_human"])
                for point in curve
            )
            assert all(
                point["loss"] == pytest.approx(point["business_loss"] + point["review_cost"])
                for point in curve
            )
            zero_escalation = curve[-1]
            assert zero_escalation["threshold"] == pytest.approx(1.0)
            assert zero_escalation["escalated"] == 0.0
            assert zero_escalation["review_cost"] == 0.0
            assert zero_escalation["business_loss"] == pytest.approx(
                profile["review_semantics_loss"], abs=1e-4
            )
            assert zero_escalation["loss"] == pytest.approx(
                profile["review_semantics_loss"], abs=1e-4
            )


def test_cost_risk_artifact_regenerates_byte_exactly(tmp_path: Path):
    out = tmp_path / "cost-risk"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/cost_risk_replay.py"), "--out", str(out)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, PROMPT_VERSION_ENV: "2"},
    )
    assert (out / "cost_risk_replay.json").read_bytes() == ARTIFACT.read_bytes()
    assert (out / "cost_risk_replay.md").read_bytes() == RENDERED.read_bytes()


def test_replay_refuses_to_impute_missing_stated_p_error():
    task = _clean_reconciliation_task()
    rows = [
        {
            "arm": "probe",
            "task_id": task.id,
            "text": json.dumps({"verdict": "MATCH", "exception_type": None}),
            "seed": 1,
            "step": 0,
        }
    ]
    doc = build_cost_risk_replay(
        [task], rows,
        completions_sha256="probe",
        source_runconfig_sha256="probe",
        module_sha256="probe",
    )
    cell = doc["models"]["probe"]["profiles"]["reconciliation"]
    assert cell["coverage_curve"] is None
    assert "not measurable" in cell["coverage_note"]


def test_shipped_cost_model_files_state_the_single_c_human_semantics():
    from lossbench.costs.registry import list_cost_profiles
    from lossbench.costs.usd import list_usd_profiles, load_usd_profile

    for profile_id in list_cost_profiles():
        assert "c_human" in load_cost_profile(profile_id).description
    for profile_id in list_usd_profiles():
        assert "c_human" in load_usd_profile(profile_id).description


def test_script_refuses_substituted_completion_hash(monkeypatch):
    import scripts.cost_risk_replay as replay_script

    monkeypatch.setattr(replay_script, "CANONICAL_COMPLETIONS_SHA256", "0" * 64)
    with pytest.raises(SystemExit, match="refusing to build cost/risk evidence"):
        replay_script.build_document(ROOT)
