import pytest

from lossbench.costs.registry import (
    cost_provenance_summary,
    list_cost_profiles,
    load_cost_profile,
    validate_shipped_cost_source_provenance,
    wholly_unsourced_cost_profile_refusal,
)
from lossbench.run import cli as run_cli
from lossbench.schema import CostProfile, Severity

EXPECTED = {"flat", "reconciliation", "principal_risk", "review_heavy"}


def test_list_cost_profiles_contains_canonical_four():
    assert EXPECTED <= set(list_cost_profiles())


def test_load_flat_profile():
    flat = load_cost_profile("flat")
    assert flat.id == "flat"
    assert {s.value for s in Severity} == set(flat.severity_costs)
    assert len(set(flat.severity_costs.values())) == 1


def test_load_reconciliation_profile_ordering():
    rec = load_cost_profile("reconciliation")
    assert (
        rec.severity_costs["LOW"]
        < rec.severity_costs["MEDIUM"]
        < rec.severity_costs["HIGH"]
        < rec.severity_costs["CRITICAL"]
    )
    assert rec.severity_costs["HIGH"] == 10.0


def test_load_principal_risk_has_fat_tail():
    pr = load_cost_profile("principal_risk")
    assert pr.severity_costs["CRITICAL"] >= 100 * pr.severity_costs["HIGH"]


def test_load_review_heavy_expensive_review():
    rh = load_cost_profile("review_heavy")
    assert rh.escalate_cost >= 10.0


def test_unknown_profile_raises():
    with pytest.raises(ValueError, match="unknown cost profile"):
        load_cost_profile("does-not-exist")


def test_profiles_roundtrip_through_schema():
    for pid in list_cost_profiles():
        profile = load_cost_profile(pid)
        restored = type(profile).model_validate(profile.model_dump())
        assert restored == profile


def test_all_profiles_have_all_severities():
    for pid in list_cost_profiles():
        profile = load_cost_profile(pid)
        assert set(profile.severity_costs) == {"LOW", "MEDIUM", "HIGH", "CRITICAL"}


def test_shipped_cost_source_extraction_sidecar_is_valid_through_registry_api():
    validate_shipped_cost_source_provenance()
    summary = cost_provenance_summary()
    assert sum(summary.values()) == 30
    assert summary["direct_source_field"] == 1
    assert summary["context_only_analogy"] > 0
    assert summary["owner_order_of_magnitude_assumption"] > 0


def test_wholly_unsourced_non_control_profile_is_refused():
    profile = CostProfile(
        id="unsourced_probe",
        description="probe",
        severity_costs={"LOW": 1.0, "MEDIUM": 2.0, "HIGH": 4.0, "CRITICAL": 8.0},
    )
    refusal = wholly_unsourced_cost_profile_refusal(profile)
    assert refusal is not None
    assert "unknown_blocked" in refusal
    assert "no CostSource entries" in refusal


def test_flat_theorem_control_and_sourced_profiles_pass_the_narrow_gate():
    unsourced_flat = CostProfile(
        id="flat",
        description="theorem control",
        severity_costs={"LOW": 1.0, "MEDIUM": 1.0, "HIGH": 1.0, "CRITICAL": 1.0},
    )
    assert wholly_unsourced_cost_profile_refusal(unsourced_flat, theorem_control=True) is None
    for profile_id in ("reconciliation", "principal_risk", "review_heavy"):
        assert wholly_unsourced_cost_profile_refusal(load_cost_profile(profile_id)) is None


def test_full_run_refuses_an_unsourced_custom_cost_profile_before_scoring(tmp_path, capsys):
    profile_path = tmp_path / "unsourced.yaml"
    profile_path.write_text(
        "id: unsourced_probe\n"
        "description: probe\n"
        "severity_costs:\n"
        "  LOW: 1.0\n"
        "  MEDIUM: 2.0\n"
        "  HIGH: 4.0\n"
        "  CRITICAL: 8.0\n"
    )
    out = tmp_path / "artifacts"
    with pytest.raises(SystemExit):
        run_cli.main(
            [
                "--out", str(out),
                "--seed", "7",
                "--n-tasks", "3",
                "--cost-model", str(profile_path),
            ]
        )
    assert not out.exists()
    err = capsys.readouterr().err
    assert "unknown_blocked" in err
    assert "no CostSource entries" in err


def test_flat_theorem_control_still_scores_a_tiny_offline_run(tmp_path):
    out = tmp_path / "artifacts"
    run_cli.main(
        [
            "--out", str(out),
            "--seed", "7",
            "--n-tasks", "3",
            "--trials", "1",
            "--cost-model", "flat",
        ]
    )
    leaderboard = next(out.glob("*/leaderboard.json"))
    assert '"cost_model": "flat"' in leaderboard.read_text()
