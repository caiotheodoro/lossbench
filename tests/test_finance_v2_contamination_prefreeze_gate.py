"""Regression tests for the finance-v2 contamination prefreeze design gate.

These are zero-inference machinery tests. They inspect no finance-v2 outcomes;
none exist. The synthetic future-evidence fixture exercises structural/hash
linkage only and is not a suite, registration, freeze, or measurement.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.finance_v2.contamination_prefreeze_gate import main as gate_main
from lossbench.contamination.finance_v2_audit import (
    AUDIT_SCHEMA_ID,
)
from lossbench.contamination.finance_v2_audit import (
    REPORT_SCHEMA_ID as NEAREST_NEIGHBOUR_REPORT_SCHEMA_ID,
)
from lossbench.contamination.finance_v2_prefreeze_design import (
    BOUND_ACCEPTANCE,
    DESIGN_ARTIFACT_RELATIVE_PATH,
    DESIGN_SCHEMA_ID,
    OWNER_EXTERNAL_INPUT_FIELDS,
    prefreeze_design_artifact,
    render_design_artifact,
    validate_design_artifact,
)
from lossbench.contamination.finance_v2_prefreeze_gate import (
    EVIDENCE_INPUTS_SCHEMA_ID,
    GATE_REPORT_SCHEMA_ID,
    STATUS_EVIDENCE_INTERFACE_SATISFIED,
    STATUS_FAIL_CLOSED,
    evaluate_prefreeze_gate,
    gate_exit_code,
)
from lossbench.contamination.minhash import (
    MINHASH_METHOD,
    MINHASH_PERMUTATIONS,
    MINHASH_SEED,
    MINHASH_SHINGLE_WIDTH,
    MINHASH_THRESHOLD,
)
from lossbench.generate import DOMAINS
from lossbench.generate.finance_v2_disjoint import ENTITY_TYPES_BY_DOMAIN

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / DESIGN_ARTIFACT_RELATIVE_PATH
DRAFT = ROOT / "docs" / "FINANCE-V2-CONTAMINATION-PREFREEZE-REGISTRATION-DRAFT.md"
DECISIONS = ROOT / "docs" / "DECISIONS.md"
FINANCE_V1_AUDIT = (
    ROOT
    / "derived-artifacts"
    / "contamination-minhash-shipped-seed7"
    / "contamination_minhash.json"
)


def _write_json(path: Path, value: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(value, indent=2, sort_keys=True) + "\n"
    path.write_text(rendered, encoding="utf-8")
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def _load_design() -> dict:
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


def test_committed_design_artifact_reproduces_byte_for_byte() -> None:
    assert ARTIFACT.read_text(encoding="utf-8") == render_design_artifact(ROOT)
    assert validate_design_artifact(_load_design(), repo_root=ROOT) == []


def test_owner_external_inputs_are_present_and_blank() -> None:
    design = _load_design()
    assert design["schema"] == DESIGN_SCHEMA_ID
    assert design["status"] == "prefreeze_design_not_registered_not_measured"
    assert design["registration_status"] == "not_registered"
    assert design["finance_v2_freeze_status"] == "not_frozen"
    assert design["finance_v2_outcome_rows_inspected"] is False
    assert design["finance_v2_evaluation_rows_exist"] is False
    assert sorted(design["owner_external_inputs"]) == sorted(OWNER_EXTERNAL_INPUT_FIELDS)
    assert all(value is None for value in design["owner_external_inputs"].values())


def test_contamination_bound_inputs_are_exact_and_instrument_is_unchanged() -> None:
    bound_inputs = _load_design()["contamination_bound_inputs"]
    assert bound_inputs["bounds"] == BOUND_ACCEPTANCE
    assert bound_inputs["instrument"] == {
        "name": MINHASH_METHOD,
        "shingle_width": MINHASH_SHINGLE_WIDTH,
        "permutations": MINHASH_PERMUTATIONS,
        "coefficient_seed": MINHASH_SEED,
        "threshold": MINHASH_THRESHOLD,
        "document": (
            "canonical sorted compact JSON of domain plus whitespace-normalised "
            "initial_state; prompt, gold and metadata excluded"
        ),
    }
    assert bound_inputs["instrument_requirements"]["I2"] == {
        "numeric_jitter_detection_minimum": 0.9,
        "below_minimum_verdict": "INCONCLUSIVE",
    }
    assert bound_inputs["verdict_taxonomy"] == ["PASS", "FAIL", "INCONCLUSIVE"]


def test_design_artifact_entity_and_template_partitions_are_directly_disjoint() -> None:
    domains = _load_design()["entity_template_disjointness"]["domains"]
    for domain in DOMAINS:
        for entity_type in ENTITY_TYPES_BY_DOMAIN[domain]:
            row = domains[domain]["entity_types"][entity_type]
            assert row["candidate_count"] == 80
            assert row["train_count"] == row["eval_count"] == 40
            assert row["canonical_shared_surface_count"] == 0
            assert set(row["train_surface_forms"]).isdisjoint(row["eval_surface_forms"])
        templates = domains[domain]["template_family"]
        assert templates["candidate_count"] == 8
        assert templates["train_count"] == templates["eval_count"] == 4
        assert templates["canonical_shared_surface_count"] == 0
        assert set(templates["train_surface_forms"]).isdisjoint(templates["eval_surface_forms"])


def test_finance_v1_motivating_evidence_is_extracted_not_transcribed() -> None:
    source = json.loads(FINANCE_V1_AUDIT.read_text(encoding="utf-8"))
    measurement = source["canonical_pair"]["measurement"]
    evidence = _load_design()["motivating_finance_v1_evidence"]
    assert evidence["artifact_sha256"] == hashlib.sha256(FINANCE_V1_AUDIT.read_bytes()).hexdigest()
    assert evidence["scope"] == "finance-v1 synthetic train/eval structural boundary only"
    assert evidence["near_duplicate_eval_rows"] == measurement["near_duplicate_eval_rows"]
    assert evidence["near_duplicate_eval_rate"] == measurement["near_duplicate_eval_rate"]
    assert evidence["max_nearest_similarity"] == measurement["max_nearest_similarity"]
    assert evidence["perturbed_detection_rates"]["partial_paraphrase"] == 0.0
    assert evidence["finance_v2_outcome_rows_inspected"] is False


def test_design_artifact_mutation_fails_validation() -> None:
    design = prefreeze_design_artifact(ROOT)
    mutated = copy.deepcopy(design)
    mutated["owner_external_inputs"]["registered_freeze_artifact_path"] = "invented.json"
    errors = validate_design_artifact(mutated, repo_root=ROOT)
    assert any("must remain blank" in error for error in errors)
    assert any("does not reproduce exactly" in error for error in errors)

    mutated_bounds = copy.deepcopy(design)
    mutated_bounds["contamination_bound_inputs"]["bounds"]["B3"]["aggregate_ceiling"] = 0.02
    errors = validate_design_artifact(mutated_bounds, repo_root=ROOT)
    assert any("bound inputs differ" in error for error in errors)

    mutated_entities = copy.deepcopy(design)
    entity_row = mutated_entities["entity_template_disjointness"]["domains"]["reconciliation"][
        "entity_types"
    ]["bank_identifier"]
    entity_row["eval_surface_forms"][0] = entity_row["train_surface_forms"][0].lower() + " "
    errors = validate_design_artifact(mutated_entities, repo_root=ROOT)
    assert any("shared entity surfaces" in error for error in errors)

    duplicated_entities = copy.deepcopy(design)
    entity_row = duplicated_entities["entity_template_disjointness"]["domains"]["reconciliation"][
        "entity_types"
    ]["bank_identifier"]
    entity_row["train_surface_forms"][1] = entity_row["train_surface_forms"][0]
    errors = validate_design_artifact(duplicated_entities, repo_root=ROOT)
    assert any("duplicate canonical forms" in error for error in errors)

    mutated_namespaces = copy.deepcopy(design)
    mutated_namespaces["entity_template_disjointness"]["reference_namespaces"]["eval"]["prefix"] = (
        mutated_namespaces["entity_template_disjointness"]["reference_namespaces"]["train"][
            "prefix"
        ]
    )
    errors = validate_design_artifact(mutated_namespaces, repo_root=ROOT)
    assert any("reference namespaces" in error for error in errors)


def test_draft_registration_is_explicitly_not_registered_or_measured() -> None:
    text = DRAFT.read_text(encoding="utf-8")
    assert "DRAFT ONLY — NOT REGISTERED, NOT FROZEN, NOT MEASURED" in text
    assert "No finance-v2 evaluation rows exist" in text
    assert "[BLANK — owner/registered input]" in text
    assert "fail_closed_not_registered_not_measured" in text
    assert "does not measure base-model pretraining contamination" in text
    assert "authorizes none of the following" in text


def test_d062_decision_records_prefreeze_gate_boundary() -> None:
    text = DECISIONS.read_text(encoding="utf-8")
    assert "D062 (2026-12-11)" in text
    assert "fail_closed_not_registered_not_measured" in text
    assert "never parses leaderboard rows or model outputs" in text
    assert "No HSR v1.3 work is revived" in text
    assert "remains blank (`null`)" in text


def test_gate_fails_closed_without_future_registered_freeze_and_run_evidence() -> None:
    report = evaluate_prefreeze_gate(_load_design(), repo_root=ROOT)
    assert report["schema"] == GATE_REPORT_SCHEMA_ID
    assert report["status"] == STATUS_FAIL_CLOSED
    assert report["contamination_precondition_satisfied"] is False
    assert report["measurement_readiness"] == "not_ready"
    assert report["required_evidence_artifacts_present"] == {
        "registered_freeze_artifact": False,
        "run_artifact_directory": False,
    }
    assert report["finance_v2_outcome_rows_inspected"] is False
    assert report["leaderboard_or_model_output_parsed"] is False
    assert any("registered_freeze_artifact_path" in blocker for blocker in report["blockers"])
    assert gate_exit_code(report) == 2


def _future_evidence_fixture(tmp_path: Path) -> dict[str, str]:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    manifest_hash = _write_json(tmp_path / "suite_manifest.json", {"suite": "synthetic-fixture"})
    audit_hash = _write_json(
        tmp_path / "audit.json", {"schema": AUDIT_SCHEMA_ID, "verdict": "PASS"}
    )
    nearest_hash = _write_json(
        tmp_path / "nearest.json", {"schema": NEAREST_NEIGHBOUR_REPORT_SCHEMA_ID, "rows": []}
    )
    certificate_path = run_dir / "contamination_certificate.json"
    certificate_hash = _write_json(
        certificate_path,
        {
            "contamination_evidence": {
                "method": {
                    "name": MINHASH_METHOD,
                    "shingle_width": MINHASH_SHINGLE_WIDTH,
                    "permutations": MINHASH_PERMUTATIONS,
                    "coefficient_seed": MINHASH_SEED,
                    "threshold": MINHASH_THRESHOLD,
                },
                "split_sizes": {"train_rows": 2, "eval_rows": 2},
                "input_signature_overlap_eval_rows": 0,
                "answer_inclusive_signature_overlap_eval_rows": 0,
                "build_contamination_audit_sha256": audit_hash,
                "nearest_neighbour_report_sha256": nearest_hash,
            }
        },
    )
    summary_path = run_dir / "run_summary.json"
    _write_json(
        summary_path,
        {
            "finance_v2_contamination_evidence": {
                "suite_manifest_sha256": manifest_hash,
                "contamination_audit_sha256": audit_hash,
                "run_contamination_certificate_sha256": certificate_hash,
            }
        },
    )
    leaderboard_path = run_dir / "leaderboard.json"
    _write_json(leaderboard_path, {"models": [{"this_row_is_never_parsed": True}]})
    freeze_path = tmp_path / "registered_freeze.json"
    _write_json(
        freeze_path,
        {
            "finance_v2_contamination_evidence": {
                "contamination_design_schema": DESIGN_SCHEMA_ID,
                "suite_manifest_sha256": manifest_hash,
                "contamination_audit_sha256": audit_hash,
                "nearest_neighbour_report_sha256": nearest_hash,
            }
        },
    )
    return {
        "schema": EVIDENCE_INPUTS_SCHEMA_ID,
        "registered_freeze_decision": "fixture-only-not-a-registration-decision",
        "signed_preregistration_tag": "fixture-only-not-a-signed-tag",
        "owner_freeze_approval": "fixture-only-not-owner-approval",
        "registered_freeze_artifact_path": str(freeze_path),
        "frozen_suite_manifest_path": str(tmp_path / "suite_manifest.json"),
        "build_contamination_audit_path": str(tmp_path / "audit.json"),
        "nearest_neighbour_report_path": str(tmp_path / "nearest.json"),
        "run_artifact_directory": str(run_dir),
        "run_contamination_certificate_path": str(certificate_path),
        "run_summary_path": str(summary_path),
        "leaderboard_path": str(leaderboard_path),
    }


def test_future_structural_evidence_interface_is_hash_checked(tmp_path: Path) -> None:
    evidence = _future_evidence_fixture(tmp_path)
    report = evaluate_prefreeze_gate(_load_design(), repo_root=ROOT, evidence_inputs=evidence)
    assert report["status"] == STATUS_EVIDENCE_INTERFACE_SATISFIED
    assert report["contamination_precondition_satisfied"] is True
    assert report["measurement_readiness"] == "not_assessed_by_this_contamination_gate"
    assert report["required_evidence_artifacts_present"] == {
        "registered_freeze_artifact": True,
        "run_artifact_directory": True,
    }
    assert report["leaderboard_or_model_output_parsed"] is False
    assert report["evidence_inputs"]["leaderboard_parsed"] is False
    assert gate_exit_code(report) == 0


def test_future_evidence_fails_closed_on_hash_or_verdict_mutation(tmp_path: Path) -> None:
    evidence = _future_evidence_fixture(tmp_path)
    audit_path = Path(evidence["build_contamination_audit_path"])
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    audit["verdict"] = "FAIL"
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = evaluate_prefreeze_gate(_load_design(), repo_root=ROOT, evidence_inputs=evidence)
    assert report["status"] == STATUS_FAIL_CLOSED
    assert report["contamination_precondition_satisfied"] is False
    assert any("does not bind expected contamination_audit_sha256" in b for b in report["blockers"])
    assert any("verdict is not PASS" in b for b in report["blockers"])
    assert gate_exit_code(report) == 2


def test_future_evidence_fails_closed_when_run_file_is_missing(tmp_path: Path) -> None:
    evidence = _future_evidence_fixture(tmp_path)
    Path(evidence["leaderboard_path"]).unlink()
    report = evaluate_prefreeze_gate(_load_design(), repo_root=ROOT, evidence_inputs=evidence)
    assert report["status"] == STATUS_FAIL_CLOSED
    assert report["required_evidence_artifacts_present"]["run_artifact_directory"] is True
    assert any("leaderboard_path" in blocker for blocker in report["blockers"])
    assert gate_exit_code(report) == 2


def test_cli_expect_fail_closed_validation_mode_exits_zero(tmp_path: Path) -> None:
    report_path = tmp_path / "prefreeze_gate_report.json"
    assert gate_main(["--expect-fail-closed", "--report", str(report_path)]) == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == STATUS_FAIL_CLOSED
    assert report["contamination_precondition_satisfied"] is False
    assert report["leaderboard_or_model_output_parsed"] is False
