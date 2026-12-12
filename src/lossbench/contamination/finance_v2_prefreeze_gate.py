"""Fail-closed finance-v2 contamination prefreeze evidence gate.

This module validates the machine-readable design artifact and, when a future
evidence-input binding is supplied, checks only structural/hash linkage to a
registered freeze and run. It never parses leaderboard rows or model outcome
fields. In the current prefreeze tree the required evidence slots are blank,
so the required result is fail-closed and not measured.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from lossbench.contamination.finance_v2_audit import (
    AUDIT_SCHEMA_ID,
)
from lossbench.contamination.finance_v2_audit import (
    REPORT_SCHEMA_ID as NEAREST_NEIGHBOUR_REPORT_SCHEMA_ID,
)
from lossbench.contamination.finance_v2_prefreeze_design import (
    DESIGN_SCHEMA_ID,
    validate_design_artifact,
)
from lossbench.contamination.minhash import (
    MINHASH_METHOD,
    MINHASH_PERMUTATIONS,
    MINHASH_SEED,
    MINHASH_SHINGLE_WIDTH,
    MINHASH_THRESHOLD,
)
from lossbench.util.strict_json import strict_json_loads

GATE_REPORT_SCHEMA_ID = "lossbench.finance-v2-contamination-prefreeze-gate-report.v1"
EVIDENCE_INPUTS_SCHEMA_ID = "lossbench.finance-v2-contamination-evidence-inputs.v1"
STATUS_FAIL_CLOSED = "fail_closed_not_registered_not_measured"
STATUS_INVALID_DESIGN = "invalid_design_fail_closed"
STATUS_EVIDENCE_INTERFACE_SATISFIED = "evidence_interface_satisfied_contamination_only"

EVIDENCE_OPAQUE_FIELDS = (
    "registered_freeze_decision",
    "signed_preregistration_tag",
    "owner_freeze_approval",
)
EVIDENCE_FILE_FIELDS = (
    "registered_freeze_artifact_path",
    "frozen_suite_manifest_path",
    "build_contamination_audit_path",
    "nearest_neighbour_report_path",
    "run_contamination_certificate_path",
    "run_summary_path",
    "leaderboard_path",
)
EVIDENCE_DIRECTORY_FIELDS = ("run_artifact_directory",)
EVIDENCE_REQUIRED_FIELDS = (
    *EVIDENCE_OPAQUE_FIELDS,
    *EVIDENCE_FILE_FIELDS,
    *EVIDENCE_DIRECTORY_FIELDS,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve_path(raw: object, *, repo_root: Path) -> Path | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = repo_root / path
    return path


def _load_json_object(path: Path, label: str, errors: list[str]) -> dict[str, Any] | None:
    try:
        value = strict_json_loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        errors.append(f"{label}: unreadable or malformed JSON: {exc}")
        return None
    if not isinstance(value, dict):
        errors.append(f"{label}: top-level JSON value is not an object")
        return None
    return value


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _validate_future_evidence_binding(
    evidence: Mapping[str, Any],
    *,
    repo_root: Path,
) -> tuple[list[str], dict[str, Any]]:
    """Validate structural/hash linkage of future freeze/run evidence.

    The minimal linkage keys are a prefreeze interface contract. They are
    deliberately structural and exclude every model-output or score field.
    """

    errors: list[str] = []
    details: dict[str, Any] = {"paths": {}, "sha256": {}, "binding_checks": {}}
    if evidence.get("schema") != EVIDENCE_INPUTS_SCHEMA_ID:
        errors.append(f"evidence input schema must be {EVIDENCE_INPUTS_SCHEMA_ID}")
    for field in EVIDENCE_OPAQUE_FIELDS:
        if not isinstance(evidence.get(field), str) or not str(evidence.get(field)).strip():
            errors.append(f"evidence input {field} is blank or malformed")
    paths: dict[str, Path] = {}
    for field in EVIDENCE_FILE_FIELDS:
        path = _resolve_path(evidence.get(field), repo_root=repo_root)
        if path is None:
            errors.append(f"evidence input {field} is blank")
            continue
        paths[field] = path
        details["paths"][field] = str(path)
        if not path.is_file():
            errors.append(f"evidence input {field} does not name an existing regular file")
            continue
        details["sha256"][field] = _sha256_file(path)
    for field in EVIDENCE_DIRECTORY_FIELDS:
        path = _resolve_path(evidence.get(field), repo_root=repo_root)
        if path is None:
            errors.append(f"evidence input {field} is blank")
            continue
        paths[field] = path
        details["paths"][field] = str(path)
        if not path.is_dir():
            errors.append(f"evidence input {field} does not name an existing directory")
    if errors:
        return errors, details

    run_dir = paths["run_artifact_directory"].resolve()
    for field in (
        "run_contamination_certificate_path",
        "run_summary_path",
        "leaderboard_path",
    ):
        try:
            paths[field].resolve().relative_to(run_dir)
        except ValueError:
            errors.append(f"{field} is not inside the supplied run artifact directory")
    details["binding_checks"]["run_outputs_inside_run_directory"] = not any(
        "inside the supplied run artifact directory" in error for error in errors
    )

    freeze = _load_json_object(
        paths["registered_freeze_artifact_path"], "registered freeze artifact", errors
    )
    audit = _load_json_object(
        paths["build_contamination_audit_path"], "build contamination audit", errors
    )
    nearest = _load_json_object(
        paths["nearest_neighbour_report_path"], "nearest-neighbour report", errors
    )
    certificate = _load_json_object(
        paths["run_contamination_certificate_path"], "run contamination certificate", errors
    )
    run_summary = _load_json_object(paths["run_summary_path"], "run summary", errors)
    if (
        freeze is None
        or audit is None
        or nearest is None
        or certificate is None
        or run_summary is None
    ):
        return errors, details

    freeze_binding = _mapping(freeze.get("finance_v2_contamination_evidence"))
    manifest_hash = details["sha256"]["frozen_suite_manifest_path"]
    audit_hash = details["sha256"]["build_contamination_audit_path"]
    nearest_hash = details["sha256"]["nearest_neighbour_report_path"]
    certificate_hash = details["sha256"]["run_contamination_certificate_path"]
    expected_freeze_values = {
        "contamination_design_schema": DESIGN_SCHEMA_ID,
        "suite_manifest_sha256": manifest_hash,
        "contamination_audit_sha256": audit_hash,
        "nearest_neighbour_report_sha256": nearest_hash,
    }
    for key, expected in expected_freeze_values.items():
        actual = freeze_binding.get(key)
        details["binding_checks"][f"freeze_{key}"] = actual == expected
        if actual != expected:
            errors.append(f"registered freeze artifact does not bind expected {key}")

    details["binding_checks"]["audit_schema"] = audit.get("schema") == AUDIT_SCHEMA_ID
    if audit.get("schema") != AUDIT_SCHEMA_ID:
        errors.append("build contamination audit schema mismatch")
    details["binding_checks"]["audit_verdict_pass"] = audit.get("verdict") == "PASS"
    if audit.get("verdict") != "PASS":
        errors.append("build contamination audit verdict is not PASS")
    details["binding_checks"]["nearest_report_schema"] = (
        nearest.get("schema") == NEAREST_NEIGHBOUR_REPORT_SCHEMA_ID
    )
    if nearest.get("schema") != NEAREST_NEIGHBOUR_REPORT_SCHEMA_ID:
        errors.append("nearest-neighbour report schema mismatch")

    summary_binding = _mapping(run_summary.get("finance_v2_contamination_evidence"))
    expected_summary_values = {
        "suite_manifest_sha256": manifest_hash,
        "contamination_audit_sha256": audit_hash,
        "run_contamination_certificate_sha256": certificate_hash,
    }
    for key, expected in expected_summary_values.items():
        actual = summary_binding.get(key)
        details["binding_checks"][f"run_summary_{key}"] = actual == expected
        if actual != expected:
            errors.append(f"run summary does not bind expected {key}")

    certificate_binding = _mapping(certificate.get("contamination_evidence"))
    method = _mapping(certificate_binding.get("method"))
    expected_method = {
        "name": MINHASH_METHOD,
        "shingle_width": MINHASH_SHINGLE_WIDTH,
        "permutations": MINHASH_PERMUTATIONS,
        "coefficient_seed": MINHASH_SEED,
        "threshold": MINHASH_THRESHOLD,
    }
    for key, expected in expected_method.items():
        actual = method.get(key)
        details["binding_checks"][f"certificate_method_{key}"] = actual == expected
        if actual != expected:
            errors.append(f"run contamination certificate method does not bind {key}")
    expected_certificate_values = {
        "input_signature_overlap_eval_rows": 0,
        "answer_inclusive_signature_overlap_eval_rows": 0,
        "build_contamination_audit_sha256": audit_hash,
        "nearest_neighbour_report_sha256": nearest_hash,
    }
    for key, expected in expected_certificate_values.items():
        actual = certificate_binding.get(key)
        details["binding_checks"][f"certificate_{key}"] = actual == expected
        if actual != expected:
            errors.append(f"run contamination certificate does not bind expected {key}")
    split_sizes = _mapping(certificate_binding.get("split_sizes"))
    train_rows = split_sizes.get("train_rows")
    eval_rows = split_sizes.get("eval_rows")
    positive_split_sizes = (
        isinstance(train_rows, int)
        and isinstance(eval_rows, int)
        and train_rows > 0
        and eval_rows > 0
    )
    details["binding_checks"]["certificate_positive_split_sizes"] = positive_split_sizes
    if not positive_split_sizes:
        errors.append("run contamination certificate lacks positive train/eval split sizes")

    # leaderboard_path is required and hash-recorded above but deliberately not
    # parsed: this gate must not inspect model outcome rows.
    details["leaderboard_parsed"] = False
    return errors, details


def evaluate_prefreeze_gate(
    design_document: dict[str, Any],
    *,
    repo_root: Path,
    evidence_inputs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate the contamination prefreeze gate without reading outcomes."""

    design_errors = validate_design_artifact(design_document, repo_root=repo_root)
    blockers: list[str] = []
    evidence_details: dict[str, Any] = {"supplied": evidence_inputs is not None}
    if design_errors:
        status = STATUS_INVALID_DESIGN
        blockers.extend(design_errors)
    elif evidence_inputs is None:
        status = STATUS_FAIL_CLOSED
        blockers.extend(
            f"missing required registered evidence input: {field}"
            for field in EVIDENCE_REQUIRED_FIELDS
        )
    else:
        evidence_errors, evidence_details = _validate_future_evidence_binding(
            evidence_inputs, repo_root=repo_root
        )
        evidence_details["supplied"] = True
        blockers.extend(evidence_errors)
        status = STATUS_EVIDENCE_INTERFACE_SATISFIED if not evidence_errors else STATUS_FAIL_CLOSED
        if evidence_errors:
            blockers.insert(
                0,
                "registered freeze/run evidence is absent, malformed, or inconsistent",
            )

    evidence_artifact_presence = {
        "registered_freeze_artifact": False,
        "run_artifact_directory": False,
    }
    if evidence_inputs is not None:
        freeze_path = _resolve_path(
            evidence_inputs.get("registered_freeze_artifact_path"), repo_root=repo_root
        )
        run_path = _resolve_path(
            evidence_inputs.get("run_artifact_directory"), repo_root=repo_root
        )
        evidence_artifact_presence = {
            "registered_freeze_artifact": bool(freeze_path and freeze_path.is_file()),
            "run_artifact_directory": bool(run_path and run_path.is_dir()),
        }

    satisfied = status == STATUS_EVIDENCE_INTERFACE_SATISFIED
    return {
        "schema": GATE_REPORT_SCHEMA_ID,
        "analysis_type": (
            "finance-v2 contamination prefreeze validation report; structural/hash "
            "evidence only, zero inference, zero network, no outcome rows parsed"
        ),
        "status": status,
        "design_schema": DESIGN_SCHEMA_ID,
        "design_validation_errors": design_errors,
        "contamination_precondition_satisfied": satisfied,
        "measurement_readiness": (
            "not_assessed_by_this_contamination_gate" if satisfied else "not_ready"
        ),
        "required_evidence_artifacts_present": evidence_artifact_presence,
        "finance_v2_outcome_rows_inspected": False,
        "leaderboard_or_model_output_parsed": False,
        "evidence_inputs": evidence_details,
        "blockers": blockers,
        "boundary": (
            "Even when the structural interface is satisfied, this report covers only "
            "contamination evidence linkage. It is not suite registration, measurement "
            "readiness, semantic decontamination, base-model pretraining evidence, or a "
            "model outcome claim."
        ),
    }


def write_gate_report(report: Mapping[str, Any], output: Path, *, overwrite: bool = False) -> Path:
    """Write a deterministic gate report, refusing accidental overwrite."""

    if output.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing gate report {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output


def gate_exit_code(report: Mapping[str, Any]) -> int:
    """0 only for a satisfied structural interface; malformed design is 1."""

    if report.get("status") == STATUS_EVIDENCE_INTERFACE_SATISFIED:
        return 0
    if report.get("status") == STATUS_INVALID_DESIGN:
        return 1
    return 2
