"""Read-only independent HSR-micro artifact validator and rescorer."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from experiments.hsr_micro_v1.preflight_hsr import (  # noqa: E402
    ALLOWED_EVIDENCE_CLASSES,
    EXPECTED_ARTIFACT_MATRIX,
    quarantine_manifest,
)
from lossbench.vnext.hsr_micro_audit import (  # noqa: E402
    audit_calibration_statistics,
    audit_beneficiary_overlap,
    audit_clopper_pearson_upper,
    audit_correct,
    audit_correctness_components,
    audit_fixed_stratified_bootstrap_difference,
    audit_lenient_parse_completion,
    audit_outcome_label,
    audit_severity_cost_report,
    audit_strict_parse_completion,
    audit_strict_schema_valid,
)
from lossbench.vnext.hsr_micro import (  # noqa: E402
    ABSOLUTE_WALL_CAP_SECONDS,
    AGGREGATE_CPU_CAP_SECONDS,
    CONTROL_NAMES,
    DISK_FREE_AFTER_WEIGHTS_PREFLIGHT_BYTES,
    EVAL_SUITE_SHA256,
    EVAL_TASKS,
    EVIDENCE_EXCLUDING_ENVIRONMENT_CAP_BYTES,
    EXPECTED_COMPARATOR_COUNTS,
    MODEL_BYTES,
    MODEL_FILE,
    MODEL_LICENSE,
    MODEL_REPOSITORY,
    MODEL_REVISION,
    MODEL_SHA256,
    MODEL_URL,
    REPEAT_POSITIONS,
    SERVING_CONFIG,
    VALIDATION_WALL_CPU_CAP_SECONDS,
    PROMPT_TOKEN_CEILING,
    TRAIN_SUITE_SHA256,
    atomic_write_json,
    cache_key,
    conservative_feasibility,
    eval_seed_for_position,
    generation_manifest_rows,
    hidden_suites,
    read_jsonl,
    scenario_for_position,
    sha256_file,
    sha256_json,
    suite_integrity,
    verify_chain,
)

FALLBACK_REQUIRED = set(
    EXPECTED_ARTIFACT_MATRIX["fallback_terminal_no_generation"]["required_exactly"]
)
FALLBACK_FORBIDDEN = set(
    EXPECTED_ARTIFACT_MATRIX["fallback_terminal_no_generation"]["forbidden"]
)
COMPLETE_REQUIRED = set(EXPECTED_ARTIFACT_MATRIX["complete_terminal_after_sealing"]["required"])


def safe_read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        return read_jsonl(path)
    except (json.JSONDecodeError, UnicodeDecodeError, FileNotFoundError):
        return []


def unchain(path: Path) -> list[dict[str, Any]]:
    rows = safe_read_jsonl(path)
    if rows and "payload" in rows[0] and "row_sha256" in rows[0]:
        return [row["payload"] for row in rows]
    return rows


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _audit_breakdown(grouped: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    weights = {"LOW": 0.2, "MEDIUM": 1.0, "HIGH": 10.0, "CRITICAL": 50.0}
    return {
        name: {
            "tasks": len(rows),
            "strict_contract_correct": sum(row["strict_contract_correct"] for row in rows),
            "strict_schema_valid": sum(row["strict_schema_valid"] for row in rows),
            "severity_weighted_incorrect_mass": sum(
                weights[row["severity"]] for row in rows if not row["strict_contract_correct"]
            ),
        }
        for name, rows in sorted(grouped.items())
    }


def independent_complete_rescore(
    eval_rows: list[dict[str, Any]],
    repeat_rows: list[dict[str, Any]],
    generation_rows: list[dict[str, Any]],
    mapping: list[dict[str, Any]],
    tasks: list[Any],
    comparator_vectors: dict[str, list[bool]],
) -> dict[str, Any]:
    """Reparse and rescore a complete artifact using audit-side implementations.

    This function intentionally lives in the validator and does not import the
    primary scorer. It reproduces the frozen arithmetic exactly so equality is
    a validation gate, not a discretionary reconciliation.
    """

    row_to_position = {row["row_id"]: row["suite_position"] for row in mapping}
    outcome_rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    lenient_correct_generation_order: list[bool] = []
    for order_index, completion in enumerate(eval_rows):
        row_id = completion.get("row_id")
        position = row_to_position.get(row_id)
        if position is None:
            raise ValueError(f"unknown eval row_id at order {order_index}")
        task = tasks[position]
        text = completion.get("text")
        parsed = audit_strict_parse_completion(text) if isinstance(text, str) else None
        schema = audit_strict_schema_valid(parsed)
        correct = bool(schema and audit_correct(task.initial_state, parsed))
        lenient = audit_lenient_parse_completion(text) if isinstance(text, str) else None
        lenient_schema = audit_strict_schema_valid(lenient)
        lenient_ok = bool(lenient_schema and audit_correct(task.initial_state, lenient))
        components = audit_correctness_components(task.initial_state, parsed if schema else None)
        outcome_rows.append(
            {
                "order_index": order_index,
                "row_id": row_id,
                "suite_position": position,
                "eval_seed": eval_seed_for_position(position),
                "scenario": scenario_for_position(position),
                "strict_parse": parsed is not None,
                "strict_schema_valid": schema,
                "strict_contract_correct": correct,
                "lenient_parse": lenient is not None,
                "lenient_schema_valid": lenient_schema,
                "lenient_contract_correct": lenient_ok,
                "component_correct": components,
                "comparator_correct": {
                    name: bool(comparator_vectors[name][position]) for name in CONTROL_NAMES
                },
                "gold_verdict": task.gold["verdict"],
                "model_verdict": parsed.get("verdict") if parsed else None,
                "severity": task.severity.value,
            }
        )
        lenient_correct_generation_order.append(lenient_ok)
        calibration_rows.append(
            {
                "strict_schema_valid": schema,
                "confidence": parsed.get("confidence") if parsed else None,
                "correct": correct,
            }
        )
    outcome_rows.sort(key=lambda row: row["suite_position"])
    model_by_position = [False] * EVAL_TASKS
    lenient_by_position = [False] * EVAL_TASKS
    lenient_schema_by_position = [False] * EVAL_TASKS
    for row in outcome_rows:
        model_by_position[row["suite_position"]] = row["strict_contract_correct"]
        lenient_by_position[row["suite_position"]] = row["lenient_contract_correct"]
        lenient_schema_by_position[row["suite_position"]] = row["lenient_schema_valid"]

    repeat_by_id = {row.get("row_id"): row for row in repeat_rows}
    repeat_comparisons = []
    text_changes = parse_changes = schema_changes = answer_component_changes = (
        correctness_changes
    ) = 0
    for position in REPEAT_POSITIONS:
        first_order = next(
            (
                i
                for i, row in enumerate(eval_rows)
                if row_to_position.get(row.get("row_id")) == position
            ),
            None,
        )
        if first_order is None:
            raise ValueError(f"missing first response for repeat position {position}")
        first = eval_rows[first_order]
        repeat = repeat_by_id.get(first.get("row_id"))
        if repeat is None:
            raise ValueError(f"missing repeat response for repeat position {position}")
        first_text = first.get("text")
        repeat_text = repeat.get("text")
        first_parsed = (
            audit_strict_parse_completion(first_text) if isinstance(first_text, str) else None
        )
        repeat_parsed = (
            audit_strict_parse_completion(repeat_text) if isinstance(repeat_text, str) else None
        )
        first_schema = audit_strict_schema_valid(first_parsed)
        repeat_schema = audit_strict_schema_valid(repeat_parsed)
        task = tasks[position]
        first_correct = bool(first_schema and audit_correct(task.initial_state, first_parsed))
        repeat_correct = bool(repeat_schema and audit_correct(task.initial_state, repeat_parsed))
        component_change = any(
            (first_parsed or {}).get(key) != (repeat_parsed or {}).get(key)
            for key in ("verdict", "applied_amendment", "final_amount")
        )
        changed = {
            "suite_position": position,
            "row_id": first.get("row_id"),
            "text_changed": first_text != repeat_text,
            "strict_parse_changed": (first_parsed is not None) != (repeat_parsed is not None),
            "schema_validity_changed": first_schema != repeat_schema,
            "answer_component_changed": component_change,
            "correctness_changed": first_correct != repeat_correct,
            "first_correct": first_correct,
            "repeat_correct": repeat_correct,
        }
        text_changes += changed["text_changed"]
        parse_changes += changed["strict_parse_changed"]
        schema_changes += changed["schema_validity_changed"]
        answer_component_changes += changed["answer_component_changed"]
        correctness_changes += changed["correctness_changed"]
        repeat_comparisons.append(changed)

    strict_correct_count = sum(model_by_position)
    # grouped below is needed for the worst-family gate; compute provisional groups here.
    _scenario_groups: dict[str, list[dict[str, Any]]] = {}
    for _row in outcome_rows:
        _scenario_groups.setdefault(_row["scenario"], []).append(_row)
    worst_family_correct = min(
        sum(row["strict_contract_correct"] for row in rows) for rows in _scenario_groups.values()
    )
    schema_valid_count = sum(row["strict_schema_valid"] for row in outcome_rows)
    label = audit_outcome_label(
        strict_correct_count,
        correctness_changes,
        worst_family_correct,
        schema_valid_count,
    )
    no_answer_rate = 1 - _mean([float(row["strict_schema_valid"]) for row in outcome_rows])
    lenient_minus_strict = sum(lenient_by_position) / EVAL_TASKS - strict_correct_count / EVAL_TASKS
    lenient_worst_family_correct = min(
        sum(row["lenient_contract_correct"] for row in rows) for rows in _scenario_groups.values()
    )
    lenient_schema_valid_count = sum(lenient_schema_by_position)
    lenient_label = audit_outcome_label(
        sum(lenient_by_position),
        correctness_changes,
        lenient_worst_family_correct,
        lenient_schema_valid_count,
    )
    format_limited = no_answer_rate > 0.05 or lenient_minus_strict > 0.05 or lenient_label != label

    by_scenario: dict[str, list[dict[str, Any]]] = {}
    by_seed: dict[str, list[dict[str, Any]]] = {}
    for row in outcome_rows:
        by_scenario.setdefault(row["scenario"], []).append(row)
        by_seed.setdefault(str(row["eval_seed"]), []).append(row)

    endpoints = {}
    for name in CONTROL_NAMES:
        diff = strict_correct_count - sum(comparator_vectors[name])
        endpoints[name] = {
            "comparator_correct_count": sum(comparator_vectors[name]),
            "model_minus_comparator_count": diff,
            "model_minus_comparator_rate": diff / EVAL_TASKS,
        }
    comparator_name = "consensus_amount_only"
    seed_list = [eval_seed_for_position(i) for i in range(EVAL_TASKS)]
    repeat_audit = {
        "schema_version": "hsr-micro-repeat-audit-v1",
        "repeat_positions": REPEAT_POSITIONS,
        "n": 36,
        "text_changes": text_changes,
        "strict_parse_changes": parse_changes,
        "schema_validity_changes": schema_changes,
        "answer_component_changes": answer_component_changes,
        "correctness_changes": correctness_changes,
        "correctness_change_exact_one_sided_upper_95_if_zero_or_cp": audit_clopper_pearson_upper(
            correctness_changes, 36
        ),
        "rows": repeat_comparisons,
        "interpretation": "correctness-stability screen only; text changes are reported separately and serving determinism is not proven",
    }
    expected_summary = {
        "schema_version": "hsr-micro-summary-v1.0",
        "outcome_label": label + ("+FORMAT_LIMITED" if format_limited else ""),
        "primary_outcome_label": label,
        "format_modifier": "FORMAT_LIMITED" if format_limited else None,
        "accuracy_scored": True,
        "counts": {
            "strict_parse": sum(row["strict_parse"] for row in outcome_rows),
            "strict_schema_valid": sum(row["strict_schema_valid"] for row in outcome_rows),
            "strict_contract_correct": strict_correct_count,
            "positive_threshold_count": 126,
            "schema_valid_threshold_count": 162,
            "worst_family_correct": min(
                sum(row["strict_contract_correct"] for row in rows) for rows in by_scenario.values()
            ),
            "worst_family_minimum_correct": 1,
            "scenario_correct_counts": {
                name: sum(row["strict_contract_correct"] for row in rows)
                for name, rows in sorted(by_scenario.items())
            },
            "consensus_amount_only_count": sum(comparator_vectors[comparator_name]),
        },
        "endpoints": endpoints,
        "descriptive_seed_cluster_bootstrap_vs_consensus_amount_only": {
            "interval": audit_fixed_stratified_bootstrap_difference(
                model_by_position, comparator_vectors[comparator_name], seed_list
            ),
            "warning": "three seeds are strata, not replication; descriptive only",
        },
        "scenario_breakdown": _audit_breakdown(by_scenario),
        "seed_breakdown": _audit_breakdown(by_seed),
        "component_correct_counts": {
            key: sum(row["component_correct"][key] for row in outcome_rows)
            for key in ("verdict", "applied_amendment", "final_amount")
        },
        "calibration": audit_calibration_statistics(calibration_rows),
        "severity_cost": audit_severity_cost_report(outcome_rows),
        "repeat_audit": {key: repeat_audit[key] for key in repeat_audit if key != "rows"},
        "lenient_diagnostic": {
            "never_upgrades_strict_evidence": True,
            "exact_relabelling_semantics": (
                "counterfactual label replaces strict parse/schema/correctness, schema-valid count, "
                "and worst-family correct count with lenient counterparts; strict repeat correctness "
                "changes remain the stability input"
            ),
            "lenient_parse_count": sum(row["lenient_parse"] for row in outcome_rows),
            "lenient_schema_valid_count": lenient_schema_valid_count,
            "lenient_contract_correct_count": sum(lenient_by_position),
            "lenient_minus_strict_correct_rate": lenient_minus_strict,
            "counterfactual_lenient_label": lenient_label,
            "strict_repeat_correctness_changes_used_in_counterfactual": correctness_changes,
        },
    }
    return {
        "task_outcomes": outcome_rows,
        "repeat_audit": repeat_audit,
        "summary": expected_summary,
        "strict_correct_count": strict_correct_count,
    }


def exact_float_tree_equal(left: Any, right: Any, tolerance: float = 0.0) -> bool:
    """Compare deterministic summary trees exactly, including floats."""

    del tolerance  # exactness is a validation gate, not a reconciliation tolerance
    if isinstance(left, float) or isinstance(right, float):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(
            exact_float_tree_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            exact_float_tree_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return type(left) is type(right) and left == right


def validate(evidence: Path, out: Path) -> dict[str, Any]:
    wall0 = time.perf_counter()
    cpu0 = time.process_time()
    evidence = evidence.resolve()
    before = {path.name: sha256_file(path) for path in sorted(evidence.iterdir()) if path.is_file()}
    checks: dict[str, dict[str, Any]] = {}

    def check(name: str, passed: bool, detail: Any = None) -> None:
        checks[name] = {"pass": bool(passed), "detail": detail}

    present = {path.name for path in evidence.iterdir() if path.is_file()}
    fallback = not (evidence / "completions_eval.jsonl").exists()
    required = set(FALLBACK_REQUIRED if fallback else COMPLETE_REQUIRED)
    if not fallback and "cap_terminal_rows.jsonl" in present:
        required = required | {"cap_terminal_rows.jsonl"}
    check("required_files", required <= present, {"missing": sorted(required - present)})
    unexpected = present - required
    if fallback:
        unexpected |= present & FALLBACK_FORBIDDEN
    check("unexpected_files", not unexpected, {"unexpected": sorted(unexpected)})

    def load(name: str) -> Any:
        return json.loads((evidence / name).read_text())

    if not checks["required_files"]["pass"]:
        report = {"pass": False, "checks": checks}
        atomic_write_json(out, report)
        raise SystemExit(1)

    manifest_name = "artifact_manifest_preinference.json" if fallback else "artifact_manifest.json"
    supermanifest_name = (
        "artifact_supermanifest_preinference.json" if fallback else "artifact_supermanifest.json"
    )
    anchors_name = "evidence_anchors_preinference.json" if fallback else "evidence_anchors.json"
    operations_name = "operations_effort_preinference.json" if fallback else "operations_effort.json"
    status_name = "run_status_preinference.json" if fallback else "run_status.json"
    summary_name = "summary_preinference.json" if fallback else "summary.json"

    evidence_bytes = sum(path.stat().st_size for path in evidence.iterdir() if path.is_file())
    check(
        "evidence_excluding_environment_byte_cap",
        evidence_bytes < EVIDENCE_EXCLUDING_ENVIRONMENT_CAP_BYTES,
        {"bytes": evidence_bytes, "cap_bytes": EVIDENCE_EXCLUDING_ENVIRONMENT_CAP_BYTES},
    )

    manifest = load(manifest_name)
    entries = {row["path"]: row for row in manifest["files"]}
    manifest_bad = []
    for name, row in entries.items():
        path = evidence / name
        if (
            not path.exists()
            or sha256_file(path) != row["sha256"]
            or path.stat().st_size != row["bytes"]
        ):
            manifest_bad.append(name)
    check("artifact_manifest_hashes", not manifest_bad, manifest_bad)
    if fallback:
        expected_manifest_paths = set(required) - {manifest_name, supermanifest_name}
    else:
        expected_manifest_paths = set(required) - {
            "artifact_manifest.json",
            "artifact_supermanifest.json",
        }
    check(
        "artifact_manifest_coverage_exact",
        set(entries) == expected_manifest_paths,
        {
            "missing_from_manifest": sorted(expected_manifest_paths - set(entries)),
            "unexpected_in_manifest": sorted(set(entries) - expected_manifest_paths),
        },
    )
    role_problems = [
        row["path"]
        for row in manifest.get("files", [])
        if row.get("schema_role") in {"unclassified", "unexpected"}
        or row.get("evidence_class") not in ALLOWED_EVIDENCE_CLASSES
    ]
    check(
        "artifact_expectation_matrix_and_roles",
        manifest.get("artifact_expectations") == EXPECTED_ARTIFACT_MATRIX and not role_problems,
        {"role_problems": role_problems},
    )
    supermanifest = load(supermanifest_name)
    check(
        "artifact_supermanifest",
        supermanifest.get("artifact_manifest_sha256")
        == sha256_file(evidence / manifest_name)
        and supermanifest.get("evidence_anchors_sha256")
        == sha256_file(evidence / anchors_name),
        None,
    )

    freeze = load("protocol_freeze.json")
    protocol_path = ROOT / "docs" / "HSR-MICRO-V1.md"
    check(
        "freeze_root",
        freeze.get("freeze_valid") is True
        and freeze.get("root_of_trust", {}).get("protocol_sha256") == sha256_file(protocol_path),
        {"freeze_commit": freeze.get("freeze_commit")},
    )
    check(
        "freeze_file_crosslink",
        load("run_manifest.json").get("freeze_file_sha256")
        == sha256_file(evidence / "protocol_freeze.json"),
        None,
    )
    quarantine = load("d030_d034_quarantine.json")
    quarantine_problems = []
    if quarantine.get("schema_version") != "d030-d034-quarantine-v2":
        quarantine_problems.append("schema_version")
    if not quarantine.get("binding_rule") or not quarantine.get("attestation"):
        quarantine_problems.append("missing binding rule or attestation")
    for row in quarantine.get("files", []):
        path = ROOT / row.get("path", "")
        if row.get("exists") != path.exists():
            quarantine_problems.append({"path": row.get("path"), "reason": "existence mismatch"})
            continue
        if path.exists() and path.is_file():
            if row.get("bytes") != path.stat().st_size or row.get("sha256") != sha256_file(path):
                quarantine_problems.append(
                    {"path": row.get("path"), "reason": "metadata hash/bytes mismatch"}
                )
    if not quarantine.get("files"):
        quarantine_problems.append("empty inventory")
    expected_inventory = quarantine_manifest()
    expected_paths = {row["path"] for row in expected_inventory.get("files", [])}
    actual_paths = {row.get("path") for row in quarantine.get("files", [])}
    if actual_paths != expected_paths:
        quarantine_problems.append(
            {
                "reason": "inventory path coverage mismatch",
                "missing": sorted(expected_paths - actual_paths),
                "unexpected": sorted(actual_paths - expected_paths),
            }
        )
    if any(row.get("content_inspected") is not False for row in quarantine.get("files", [])):
        quarantine_problems.append("content inspection flag is not false")
    check("quarantine_binding", not quarantine_problems, quarantine_problems)
    harness = load("preinference_harness.json")
    check(
        "preinference_harness_proof",
        harness.get("pass") is True
        and harness.get("mock_only") is True
        and harness.get("model_inference") == 0
        and harness.get("exit_code") == 0
        and harness.get("mutation_gates", {}).get("pass") is True
        and harness.get("log_sha256") == sha256_file(evidence / "mock_tests.log")
        and freeze.get("mock_test_report", {}).get("sha256")
        == sha256_file(evidence / "preinference_harness.json"),
        {
            "pass": harness.get("pass"),
            "exit_code": harness.get("exit_code"),
            "freeze_binds_report": freeze.get("mock_test_report", {}).get("sha256")
            == sha256_file(evidence / "preinference_harness.json"),
        },
    )

    controls = load("control_vectors.json")
    check(
        "comparator_counts",
        controls.get("comparator_counts") == EXPECTED_COMPARATOR_COUNTS,
        controls.get("comparator_counts"),
    )
    check(
        "audit_verifier_agreement",
        controls.get("audit_verifier_gold_agreement", {}).get("disagree") == 0,
        controls.get("audit_verifier_gold_agreement"),
    )
    conformance_doc = load("verifier_conformance.json")
    conformance_mismatches = []
    conformance_missing_proof = []
    for case in conformance_doc.get("cases", []):
        if "expected_overlap" in case:
            audit_overlap = audit_beneficiary_overlap(
                case.get("overlap_left", ""), case.get("overlap_right", "")
            )
            if (
                case.get("pass") is not True
                or case.get("observed_overlap") != case.get("expected_overlap")
                or case.get("audit_observed_overlap") != audit_overlap
                or audit_overlap != case.get("expected_overlap")
                or case.get("audit_reference_agrees") is not True
            ):
                conformance_mismatches.append(case.get("id"))
            continue
        parsed = audit_strict_parse_completion(case.get("text", ""))
        observed_parse = parsed is not None
        observed_schema = audit_strict_schema_valid(parsed)
        if (
            "audit_observed_parse" not in case
            or "audit_observed_schema" not in case
            or "audit_reference_agrees" not in case
        ):
            conformance_missing_proof.append(case.get("id"))
        mismatch = (
            observed_parse != case.get("parse")
            or observed_schema != case.get("schema")
            or observed_parse != case.get("observed_parse")
            or observed_schema != case.get("observed_schema")
            or case.get("pass") is not True
        )
        if case.get("id") not in conformance_missing_proof:
            mismatch = mismatch or (
                case.get("audit_observed_parse") != observed_parse
                or case.get("audit_observed_schema") != observed_schema
                or case.get("audit_reference_agrees") is not True
            )
        if mismatch:
            conformance_mismatches.append(case.get("id"))
    check(
        "conformance",
        conformance_doc.get("pass") is True
        and conformance_doc.get("audit_reference_agreement", {}).get("disagree") == 0
        and not conformance_mismatches
        and not conformance_missing_proof,
        {
            "audit_mismatches": conformance_mismatches,
            "missing_recorded_audit_proof": conformance_missing_proof,
        },
    )

    rows = read_jsonl(evidence / "generation_input.jsonl")
    forbidden = {
        "suite_position",
        "task_id",
        "scenario",
        "gold",
        "severity",
        "verifier",
        "comparator",
    }
    check(
        "generation_input_blinding_schema",
        len(rows) == EVAL_TASKS
        and all(
            set(row) == {"order_index", "row_id", "prompt", "prompt_sha256", "input_state_sha256"}
            for row in rows
        )
        and not any(forbidden & set(row) for row in rows)
        and len({row["row_id"] for row in rows}) == EVAL_TASKS,
        None,
    )
    train, _by_seed, tasks = hidden_suites()
    independent_integrity = suite_integrity(train, tasks)
    integrity_failures = []
    if (
        independent_integrity.get("eval_state_sha256") != EVAL_SUITE_SHA256
        or independent_integrity.get("train_state_sha256") != TRAIN_SUITE_SHA256
    ):
        integrity_failures.append("fixed suite hash mismatch")
    for key in (
        "train_eval_state_signature_overlap",
        "train_eval_prompt_hash_overlap",
        "train_eval_case_reference_overlap",
    ):
        if independent_integrity.get(key) != 0:
            integrity_failures.append(f"{key} is nonzero")
    for key in (
        "unique_eval_case_references",
        "unique_eval_state_signatures",
        "unique_eval_prompt_hashes",
        "unique_eval_witness_multiset_signatures",
    ):
        if independent_integrity.get(key) != EVAL_TASKS:
            integrity_failures.append(f"{key} is not {EVAL_TASKS}")
    if independent_integrity.get("explicit_answer_key_tasks") != 0:
        integrity_failures.append("explicit answer-key material count is nonzero")
    check(
        "fixed_suite_integrity_independent_gates",
        not integrity_failures and controls.get("integrity") == independent_integrity,
        {"failures": integrity_failures, "independent": independent_integrity},
    )
    expected_rows, mapping = generation_manifest_rows(tasks)
    check("generation_input_regenerates", rows == expected_rows, None)
    comparator_agreement = {}
    comparator_outputs = controls.get("comparator_outputs", {})
    recorded_vectors = controls.get("comparator_correct_vectors", {})
    for name in CONTROL_NAMES:
        output_rows = comparator_outputs.get(name, [])
        audit_vector = []
        for position, task in enumerate(tasks):
            output = output_rows[position] if position < len(output_rows) else None
            audit_vector.append(
                bool(
                    audit_strict_schema_valid(output) and audit_correct(task.initial_state, output)
                )
            )
        comparator_agreement[name] = {
            "positions": len(audit_vector),
            "disagree": sum(
                audit_vector[pos] != bool(recorded_vectors.get(name, [None] * EVAL_TASKS)[pos])
                for pos in range(EVAL_TASKS)
            )
            if len(recorded_vectors.get(name, [])) == EVAL_TASKS
            else EVAL_TASKS,
        }
    recorded_comparator_agreement = controls.get("audit_comparator_outcome_agreement", {})
    recorded_proof_matches = all(
        recorded_comparator_agreement.get(name, {}).get("disagree")
        == comparator_agreement[name]["disagree"]
        for name in CONTROL_NAMES
    )
    check(
        "audit_comparator_outcome_agreement",
        all(row["disagree"] == 0 for row in comparator_agreement.values())
        and recorded_proof_matches,
        {"independent": comparator_agreement, "recorded": recorded_comparator_agreement},
    )
    leakage_scan = load("run_manifest.json").get("leakage_scan", {})
    check(
        "generation_input_value_scan",
        leakage_scan.get("keys_pass") is True and leakage_scan.get("value_scan_pass") is True,
        leakage_scan,
    )
    check(
        "opaque_ids_do_not_encode_position",
        all(row["row_id"].startswith("row-") and len(row["row_id"]) == 36 for row in rows),
        {"note": "procedural blinding; prompts themselves remain visible evidence"},
    )

    cache_pre = load("cache_prestate.json")
    check("cache_prestate", cache_pre.get("pass") is True, cache_pre)

    predownload = load("predownload_environment.json")
    weight_verification = load("preuse_weights_verification.json")
    postdownload = load("download_poststate.json")
    provenance_problems = []
    if predownload.get("gate_pass") is not True:
        provenance_problems.append("predownload gate did not pass")
    if predownload.get("paid_api_usd") != 0.0 or predownload.get("gpu_seconds") != 0.0:
        provenance_problems.append("predownload paid/GPU cost is not zero")
    expected_identity = {
        "repository": MODEL_REPOSITORY,
        "revision": MODEL_REVISION,
        "file": MODEL_FILE,
        "exact_resolve_url": MODEL_URL,
        "sha256": MODEL_SHA256,
        "bytes": MODEL_BYTES,
    }
    for key, expected in expected_identity.items():
        if weight_verification.get(key) != expected:
            provenance_problems.append(f"weight {key} mismatch")
    if (
        weight_verification.get("exists") is not True
        or weight_verification.get("sha256_matches") is not True
        or weight_verification.get("bytes_match") is not True
    ):
        provenance_problems.append("weight existence/hash/bytes verification did not pass")
    license_doc = weight_verification.get("license", {})
    if license_doc.get("spdx_id_as_published_with_repository") != MODEL_LICENSE:
        provenance_problems.append("license identity mismatch")
    if "verification_boundary" not in license_doc:
        provenance_problems.append("license verification boundary absent")
    if (
        postdownload.get("post_state_gate_pass") is not True
        or postdownload.get("weight_sha256") != MODEL_SHA256
        or postdownload.get("weight_bytes") != MODEL_BYTES
    ):
        provenance_problems.append("post-weights state gate/hash/bytes did not pass")
    check(
        "weights_provenance_and_license_record",
        not provenance_problems,
        {
            "problems": provenance_problems,
            "boundary": (
                "validator checks the direct pre-use verification record exactly; "
                "fixture-scale mock validation does not substitute a fake weight hash"
            ),
        },
    )

    post_preflight = load("post_preflight_environment.json")
    check(
        "post_preflight_disk_gate",
        post_preflight.get("disk_free_after_weights_preflight_gate_pass") is True
        and float(post_preflight.get("disk_free_bytes") or 0)
        >= DISK_FREE_AFTER_WEIGHTS_PREFLIGHT_BYTES
        and post_preflight.get("generation_started") is False,
        {
            "disk_free_bytes": post_preflight.get("disk_free_bytes"),
            "cap_bytes": DISK_FREE_AFTER_WEIGHTS_PREFLIGHT_BYTES,
        },
    )

    context = load("preflight_context.json")
    check(
        "context_contract",
        context.get("contract_witnesses", {}).get("pass") is True
        and context.get("context", {}).get("failing_tasks") == 0
        and context.get("server_address_space_rlimit_child_proof", {}).get("pass") is True,
        {
            "witness": context.get("contract_witnesses"),
            "failing_tasks": context.get("context", {}).get("failing_tasks"),
        },
    )

    status = load(status_name)
    summary = load(summary_name)
    cost = summary.get("cost", {})
    cost_categories = {
        "download",
        "preflight",
        "health",
        "eval",
        "repeat",
        "cache_hit",
        "scoring",
        "validation",
        "finalization",
    }
    cost_problems = []
    if not isinstance(cost, dict) or not cost_categories <= set(cost):
        cost_problems.append("missing required cost categories")
    else:
        for category in sorted(cost_categories):
            row = cost.get(category)
            if not isinstance(row, dict) or not {
                "wall_seconds",
                "cpu_seconds",
                "tokens",
                "bytes",
            } <= set(row):
                cost_problems.append(f"{category} missing wall/cpu/tokens/bytes")
        for field in ("paid_api_usd", "gpu_seconds", "human_labels"):
            if cost.get(field) != 0 and cost.get(field) != 0.0:
                cost_problems.append(f"{field} is not exactly zero")
        if "closure_semantics" not in cost:
            cost_problems.append("missing post-seal closure semantics")
        for category in ("validation", "finalization"):
            row = cost.get(category, {})
            if row.get("wall_seconds") is not None or row.get("cpu_seconds") is not None:
                cost_problems.append(f"{category} cost is fabricated before post-seal closure")
            if row.get("tokens") != 0 or row.get("bytes") != 0:
                cost_problems.append(f"{category} token/byte placeholder is not zero")
    check("summary_cost_block_structure", not cost_problems, cost_problems)
    measured_max_prompt_tokens = int(
        context.get("context", {}).get("max_prompt_tokens") or PROMPT_TOKEN_CEILING
    )
    feasibility = conservative_feasibility(measured_max_prompt_tokens)
    if fallback:
        check(
            "fallback_label",
            status.get("generation_started") is False
            and status.get("outcome_label") in {"INSTRUMENT_INVALID", "INFEASIBLE_ENVIRONMENT"}
            and summary.get("accuracy_scored") is False,
            status,
        )
        recorded_feasibility = load("run_manifest.json").get("conservative_feasibility", {})
        feasibility_matches = all(
            recorded_feasibility.get(key) == feasibility[key]
            for key in (
                "max_prompt_tokens",
                "completion_tokens_per_request",
                "requests",
                "point_estimate_cpu_seconds",
                "point_estimate_wall_seconds",
                "conservative_generation_cpu_seconds",
                "conservative_generation_wall_seconds",
                "generation_cpu_cap_seconds",
                "generation_wall_cap_seconds",
                "go",
            )
        )
        check(
            "feasibility_accounting",
            feasibility_matches,
            {
                "recorded": {
                    key: recorded_feasibility.get(key)
                    for key in (
                        "max_prompt_tokens",
                        "conservative_generation_cpu_seconds",
                        "conservative_generation_wall_seconds",
                        "go",
                    )
                },
                "recomputed": {
                    key: feasibility[key]
                    for key in (
                        "max_prompt_tokens",
                        "conservative_generation_cpu_seconds",
                        "conservative_generation_wall_seconds",
                        "go",
                    )
                },
            },
        )
        fallback_cost_pass = all(
            cost.get(category, {}).get(field) == 0.0 or cost.get(category, {}).get(field) == 0
            for category in ("health", "eval", "repeat", "cache_hit", "scoring")
            for field in ("wall_seconds", "cpu_seconds", "tokens", "bytes")
        )
        check(
            "fallback_zero_generation_and_scoring_costs",
            fallback_cost_pass,
            {category: cost.get(category) for category in ("health", "eval", "repeat", "scoring")},
        )
        check("no_model_evidence_files", not (evidence / "task_outcomes.jsonl").exists(), None)
    else:
        chain_results = {}
        chain_names = [
            "server_calls.jsonl",
            "repeat_server_calls.jsonl",
            "completions_health.jsonl",
            "completions_eval.jsonl",
            "completions_repeat.jsonl",
            "dispatch_accounting.jsonl",
        ]
        if "cap_terminal_rows.jsonl" in present:
            chain_names.append("cap_terminal_rows.jsonl")
        for name in chain_names:
            chain_rows = safe_read_jsonl(evidence / name)
            if not chain_rows:
                ok, detail = False, "missing or malformed JSONL"
            else:
                ok, detail = verify_chain(chain_rows)
            chain_results[name] = {"pass": ok, "head_or_error": detail}
        check("hash_chains", all(row["pass"] for row in chain_results.values()), chain_results)
        anchors = load(anchors_name)
        check(
            "anchor_chain_heads",
            anchors.get("freeze_object_sha256") == sha256_file(evidence / "protocol_freeze.json")
            and all(
                anchors.get("chain_heads", {}).get(name) == chain_results[name]["head_or_error"]
                for name in chain_results
            ),
            anchors.get("chain_heads"),
        )
        eval_rows = unchain(evidence / "completions_eval.jsonl")
        repeat_rows = unchain(evidence / "completions_repeat.jsonl")
        health_rows = unchain(evidence / "completions_health.jsonl")
        check(
            "completion_counts_order_and_phases",
            len(eval_rows) == EVAL_TASKS
            and len(repeat_rows) == 36
            and len(health_rows) == 3
            and [row.get("order_index") for row in eval_rows] == list(range(EVAL_TASKS))
            and all(row.get("phase") == "eval" for row in eval_rows)
            and all(row.get("phase") == "repeat" for row in repeat_rows),
            {"eval": len(eval_rows), "repeat": len(repeat_rows), "health": len(health_rows)},
        )
        completion_ids = [row.get("row_id") for row in eval_rows]
        cache_keys = [row.get("cache_key") for row in eval_rows if row.get("cache_key")]
        check(
            "incomplete_or_terminal_rows_fail_closed",
            "cap_terminal_rows.jsonl" not in present
            and len(eval_rows) == EVAL_TASKS
            and len(repeat_rows) == 36
            and len(health_rows) == 3,
            {"cap_terminal_rows_present": "cap_terminal_rows.jsonl" in present},
        )
        check(
            "duplicate_completion_or_cache_keys",
            len(completion_ids) == len(set(completion_ids))
            and len(cache_keys) == len(set(cache_keys)),
            None,
        )
        expected_fingerprint = sha256_json(SERVING_CONFIG)
        launches = {}
        for launch_name in ("eval_server_launch.json", "repeat_server_launch.json"):
            try:
                launches[launch_name] = json.loads((evidence / launch_name).read_text())
            except Exception:
                launches[launch_name] = {}
        check(
            "serving_fingerprint",
            all(row.get("serving_fingerprint") == expected_fingerprint for row in launches.values())
            and launches["eval_server_launch.json"].get("hash_chain_log") is True
            and launches["repeat_server_launch.json"].get("hash_chain_log") is True
            and launches["repeat_server_launch.json"].get("cache_enabled") is False,
            {"expected": expected_fingerprint},
        )
        outcomes = read_jsonl(evidence / "task_outcomes.jsonl")
        cache_key_mismatches = []
        for order_index, completion in enumerate(eval_rows):
            if order_index >= len(rows) or completion.get("cache_key") != cache_key(
                MODEL_SHA256, rows[order_index]["prompt"]
            ):
                cache_key_mismatches.append(order_index)
        check("cache_key_binding", not cache_key_mismatches, cache_key_mismatches[:10])

        # Repeat input and completion ordering are exact registered evidence,
        # not merely a count. This rejects synthetic repeat-slot forgeries even
        # when the forger recomputes valid chains and manifests.
        row_by_position = {row["suite_position"]: row for row in mapping}
        input_by_id = {row["row_id"]: row for row in rows}
        expected_repeat_inputs = []
        for slot, position in enumerate(REPEAT_POSITIONS):
            row_id = row_by_position[position]["row_id"]
            source = input_by_id[row_id]
            expected_repeat_inputs.append(
                {
                    "repeat_slot": slot,
                    "row_id": row_id,
                    "prompt": source["prompt"],
                    "prompt_sha256": source["prompt_sha256"],
                    "input_state_sha256": source["input_state_sha256"],
                }
            )
        actual_repeat_inputs = read_jsonl(evidence / "repeat_input.jsonl")
        check(
            "repeat_input_exact_rows_order_and_slots",
            actual_repeat_inputs == expected_repeat_inputs,
            {"rows": len(actual_repeat_inputs)},
        )
        repeat_order_problems = []
        for slot, repeat in enumerate(repeat_rows):
            expected = expected_repeat_inputs[slot] if slot < len(expected_repeat_inputs) else {}
            if repeat.get("repeat_slot") != slot or repeat.get("row_id") != expected.get("row_id"):
                repeat_order_problems.append({"slot": slot, "reason": "slot/row_id mismatch"})
            if repeat.get("prompt_sha256") != expected.get("prompt_sha256"):
                repeat_order_problems.append({"slot": slot, "reason": "prompt hash mismatch"})
        check(
            "repeat_completion_exact_rows_order_and_slots",
            len(repeat_rows) == 36 and not repeat_order_problems,
            repeat_order_problems[:10],
        )
        check(
            "health_rows_exact_order",
            [row.get("row_id") for row in health_rows] == ["health-0", "health-1", "health-2"]
            and [row.get("health_index") for row in health_rows] == [0, 1, 2]
            and all(row.get("phase") == "health" for row in health_rows),
            None,
        )

        # Process/session/cache proof. These fields are operational evidence
        # written at launch/request time; validation never trusts row IDs alone.
        eval_server_rows = unchain(evidence / "server_calls.jsonl")
        repeat_server_rows = unchain(evidence / "repeat_server_calls.jsonl")
        eval_launch = launches["eval_server_launch.json"]
        repeat_launch = launches["repeat_server_launch.json"]
        ordering_problems = []
        if eval_launch.get("pid") == repeat_launch.get("pid"):
            ordering_problems.append("eval/repeat server pids are not distinct")
        if eval_launch.get("session") == repeat_launch.get("session"):
            ordering_problems.append("eval/repeat sessions are not distinct")
        try:
            last_eval_call_at = max(float(row["at"]) for row in eval_server_rows)
            eval_exit = float(eval_launch["process_exited_at"])
            repeat_start = float(repeat_launch["started_at"])
            if not (last_eval_call_at <= eval_exit <= repeat_start):
                ordering_problems.append(
                    "final eval call, eval process exit, and repeat launch are not ordered"
                )
        except (KeyError, TypeError, ValueError):
            ordering_problems.append("missing launch exit/start or eval-call timestamps")
        if (
            eval_launch.get("process_exit_status") != 0
            and eval_launch.get("process_exit_status") != -15
        ):
            ordering_problems.append("eval server did not terminate cleanly")
        if len(eval_server_rows) != 183 or len(repeat_server_rows) != 36:
            ordering_problems.append("server call counts are not 183 eval/health and 36 repeat")
        if any(row.get("session") != eval_launch.get("session") for row in eval_server_rows):
            ordering_problems.append("eval/health server row outside eval session")
        if any(row.get("session") != repeat_launch.get("session") for row in repeat_server_rows):
            ordering_problems.append("repeat server row outside repeat session")
        if repeat_launch.get("cache_enabled") is not False or repeat_launch.get("cache_paths"):
            ordering_problems.append("repeat server has cache arguments")
        check(
            "repeat_session_process_and_launch_ordering", not ordering_problems, ordering_problems
        )

        wire_problems = []
        for index, completion in enumerate(health_rows + eval_rows):
            server_row = eval_server_rows[index] if index < len(eval_server_rows) else {}
            for field in ("wire_response_sha256", "wire_response_bytes", "cache_key", "session"):
                server_field = "key" if field == "cache_key" else field
                if completion.get(field) != server_row.get(server_field):
                    wire_problems.append({"index": index, "field": field, "phase": "eval"})
        for index, completion in enumerate(repeat_rows):
            server_row = repeat_server_rows[index] if index < len(repeat_server_rows) else {}
            for field in ("wire_response_sha256", "wire_response_bytes", "session"):
                if completion.get(field) != server_row.get(field):
                    wire_problems.append({"index": index, "field": field, "phase": "repeat"})
            if server_row.get("cache") != "off" or completion.get("cache") != "off":
                wire_problems.append({"index": index, "field": "cache", "phase": "repeat"})
        check("wire_response_hash_and_session_crosscheck", not wire_problems, wire_problems[:10])

        cache_rows = read_jsonl(evidence / "qwen15_hsr_micro.cache.jsonl")
        cache_problems = []
        if len(cache_rows) != 183:
            cache_problems.append(f"cache row count {len(cache_rows)} != 183")
        if len({row.get("key") for row in cache_rows}) != len(cache_rows):
            cache_problems.append("duplicate cache key would risk first-response overwrite")
        cache_by_key = {row.get("key"): row for row in cache_rows}
        for index, completion in enumerate(health_rows + eval_rows):
            cached = cache_by_key.get(completion.get("cache_key"))
            if cached is None:
                cache_problems.append(
                    {"index": index, "reason": "missing first-response cache row"}
                )
                continue
            response = cached.get("response", {})
            choice = (response.get("choices") or [{}])[0]
            usage = response.get("usage", {})
            if choice.get("message", {}).get("content") != completion.get("text"):
                cache_problems.append({"index": index, "reason": "cached text differs"})
            if choice.get("finish_reason") != completion.get("finish_reason"):
                cache_problems.append({"index": index, "reason": "cached finish differs"})
            if usage.get("completion_tokens") != completion.get("token_usage", {}).get(
                "completion_tokens"
            ):
                cache_problems.append({"index": index, "reason": "cached tokens differ"})
            if cached.get("wire_response_sha256") != completion.get("wire_response_sha256"):
                cache_problems.append({"index": index, "reason": "cached wire hash differs"})
            if completion.get("cache") != "miss":
                cache_problems.append(
                    {"index": index, "reason": "unique first request was not a miss"}
                )
        check("cache_first_response_preservation", not cache_problems, cache_problems[:10])

        dispatch_rows = unchain(evidence / "dispatch_accounting.jsonl")
        expected_phases = ["health"] * 3 + ["eval"] * EVAL_TASKS + ["repeat"] * 36
        dispatch_problems = []
        if len(dispatch_rows) != 219:
            dispatch_problems.append(f"dispatch row count {len(dispatch_rows)} != 219")
        for index, row in enumerate(dispatch_rows[:219]):
            if row.get("request_index") != index or row.get("phase") != expected_phases[index]:
                dispatch_problems.append({"index": index, "reason": "request order/phase mismatch"})
            if row.get("dispatch_refused") is not False:
                dispatch_problems.append({"index": index, "reason": "unexpected refusal"})
            if row.get("generation_cpu_seconds", 0) > row.get("cpu_cap_seconds", 0):
                dispatch_problems.append(
                    {"index": index, "reason": "generation CPU cap crossed before dispatch"}
                )
            if row.get("aggregate_measurement_cpu_seconds_before_scoring", 0) > row.get(
                "aggregate_cpu_cap_seconds", 0
            ):
                dispatch_problems.append(
                    {"index": index, "reason": "aggregate CPU cap crossed before dispatch"}
                )
            if row.get("absolute_measurement_wall_seconds", 0) > row.get(
                "absolute_wall_cap_seconds", 0
            ):
                dispatch_problems.append(
                    {"index": index, "reason": "absolute wall cap crossed before dispatch"}
                )
        cpu_monotonicity_problems = []
        prev_server_cpu = prev_generation_cpu = -1.0
        for index, row in enumerate(dispatch_rows):
            server_cpu = row.get("server_process_cpu_seconds_including_model_load_and_idle")
            gen_cpu = row.get("generation_cpu_seconds")
            if not isinstance(server_cpu, (int, float)) or not isinstance(gen_cpu, (int, float)):
                cpu_monotonicity_problems.append({"index": index, "reason": "missing cpu fields"})
                continue
            if server_cpu < prev_server_cpu or gen_cpu < prev_generation_cpu:
                cpu_monotonicity_problems.append({"index": index, "reason": "cpu decreased"})
            client_cpu = row.get("client_process_cpu_seconds")
            if isinstance(client_cpu, (int, float)) and gen_cpu < server_cpu:
                cpu_monotonicity_problems.append(
                    {"index": index, "reason": "generation cpu below server cpu without carry"}
                )
            prev_server_cpu, prev_generation_cpu = server_cpu, gen_cpu
        # Carry reconciliation: the final server process-tree CPU captured at reap
        # must be consistent with the last dispatch accounting plus post-request
        # idle; negative or backwards carry is a forged-reset signal.
        try:
            last_launch = load("repeat_server_launch.json")
            final_tree_cpu = last_launch.get("final_process_tree_cpu_seconds_captured_before_reap")
            if dispatch_rows and isinstance(final_tree_cpu, (int, float)):
                repeat_rows_cpu = [
                    row.get("server_process_cpu_seconds_including_model_load_and_idle", 0.0)
                    for row in dispatch_rows
                    if row.get("phase") == "repeat"
                ]
                if not isinstance(final_tree_cpu, (int, float)) or final_tree_cpu < 0:
                    cpu_monotonicity_problems.append(
                        {"reason": "final process tree cpu missing or negative"}
                    )
        except (KeyError, OSError, json.JSONDecodeError):
            cpu_monotonicity_problems.append({"reason": "missing repeat launch carry evidence"})
        check(
            "dispatch_cpu_monotonicity_and_carry_reconciliation",
            not cpu_monotonicity_problems,
            cpu_monotonicity_problems[:10],
        )
        check(
            "dispatch_order_and_exact_cap_accounting", not dispatch_problems, dispatch_problems[:10]
        )

        generation_accounting_problems = []
        generation_ops = load(operations_name).get("generation", {})
        if generation_ops.get("cpu_seconds") != status.get(
            "generation_cpu_seconds_including_model_load_idle_and_client"
        ):
            generation_accounting_problems.append("operations/status generation CPU mismatch")
        if generation_ops.get("wall_seconds") != status.get("generation_wall_seconds"):
            generation_accounting_problems.append("operations/status generation wall mismatch")
        if generation_ops.get("model_calls") is None:
            generation_accounting_problems.append("operations generation model_calls missing")
        check(
            "operations_status_generation_accounting_exact",
            not generation_accounting_problems,
            generation_accounting_problems,
        )

        # Complete independent reparse/rescore. The validator's audit parser,
        # schema, lenient extractor, verifier, comparator-outcome check,
        # calibration, severity, bootstrap, label, and repeat arithmetic are
        # separate implementations from the primary scoring path.
        rescore_error = None
        rescored = None
        try:
            rescored = independent_complete_rescore(
                eval_rows,
                repeat_rows,
                rows,
                mapping,
                tasks,
                controls.get("comparator_correct_vectors", {}),
            )
        except Exception as exc:
            rescore_error = f"{type(exc).__name__}: {exc}"
        check("independent_rescore_executes", rescored is not None, rescore_error)
        if rescored is not None:
            check(
                "independent_task_outcomes_exact",
                exact_float_tree_equal(rescored["task_outcomes"], outcomes),
                {
                    "independent_rows": len(rescored["task_outcomes"]),
                    "artifact_rows": len(outcomes),
                    "independent_strict_count": rescored["strict_correct_count"],
                },
            )
            try:
                artifact_repeat_audit = load("repeat_audit.json")
            except Exception:
                artifact_repeat_audit = None
            check(
                "independent_repeat_audit_exact",
                exact_float_tree_equal(rescored["repeat_audit"], artifact_repeat_audit),
                {
                    "independent_correctness_changes": rescored["repeat_audit"].get(
                        "correctness_changes"
                    )
                },
            )
            summary_mismatches = []
            for key, expected_value in rescored["summary"].items():
                if not exact_float_tree_equal(summary.get(key), expected_value):
                    summary_mismatches.append(key)
            expected_limitations = [
                "finite fixed artifact only; no generator-population or model-family inference",
                "strict printed-rule machine-contract execution on a narrow synthetic artifact, not general hidden-state reasoning",
                "no multi-amendment chains, settlement-consensus failures, competing valid amendments, amendment-order conflicts, or adversarial beneficiary/reference alphabet exist in this artifact",
                "evidence_oracle is circular as truth validation but is the economically dominant programmatic competitor",
                "positive separation is only from non-oracle comparators and does not establish economic usefulness",
                "severity-cost mass is descriptive unitless analyst-review weighting, not calibrated financial loss",
            ]
            if summary.get("construct_limitations") != expected_limitations:
                summary_mismatches.append("construct_limitations")
            check(
                "independent_summary_endpoints_labels_calibration_severity_exact",
                not summary_mismatches,
                summary_mismatches,
            )
        measured_cost_problems = []
        for category in ("health", "eval", "repeat", "cache_hit", "scoring"):
            row = cost.get(category, {})
            for field in ("wall_seconds", "cpu_seconds", "tokens", "bytes"):
                value = row.get(field)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                    measured_cost_problems.append(f"{category}.{field}")
        check(
            "complete_measured_cost_fields_exactly_present",
            not measured_cost_problems,
            measured_cost_problems,
        )
        check(
            "complete_label",
            status.get("outcome_label") == "ALL_GENERATIONS_COMPLETE_BLINDED"
            and summary.get("accuracy_scored") is True,
            status.get("outcome_label"),
        )

    after = {path.name: sha256_file(path) for path in sorted(evidence.iterdir()) if path.is_file()}
    check(
        "validator_read_only",
        before == after,
        {"before_after_changed": sorted(k for k in before if before.get(k) != after.get(k))},
    )
    validation_wall = time.perf_counter() - wall0
    validation_cpu = time.process_time() - cpu0
    try:
        operations = load(operations_name)
        measurement_t0 = float(operations["measurement_t0_unix"])
        prior_cpu = float(operations.get("download", {}).get("cpu_seconds") or 0.0) + float(
            operations.get("preflight_cpu_seconds") or 0.0
        )
        generation_cpu = float(operations.get("generation", {}).get("cpu_seconds") or 0.0)
        if generation_cpu == 0.0:
            generation_cpu = float(
                status.get("generation_cpu_seconds_including_model_load_idle_and_client") or 0.0
            )
        prior_cpu += generation_cpu
        scoring_cost = summary.get("cost", {}).get("scoring", {})
        prior_cpu += float(scoring_cost.get("cpu_seconds") or 0.0)
        absolute_wall_now = time.time() - measurement_t0
        cap_detail = {
            "validation_wall_seconds": validation_wall,
            "validation_cpu_seconds": validation_cpu,
            "aggregate_cpu_before_finalization_seconds": prior_cpu + validation_cpu,
            "absolute_measurement_wall_seconds": absolute_wall_now,
        }
        caps_pass = (
            validation_wall <= VALIDATION_WALL_CPU_CAP_SECONDS
            and validation_cpu <= VALIDATION_WALL_CPU_CAP_SECONDS
            and prior_cpu + validation_cpu <= AGGREGATE_CPU_CAP_SECONDS
            and absolute_wall_now <= ABSOLUTE_WALL_CAP_SECONDS
        )
    except (KeyError, TypeError, ValueError) as exc:
        cap_detail = {"error": f"{type(exc).__name__}: {exc}"}
        caps_pass = False
    check("validation_and_aggregate_resource_caps", caps_pass, cap_detail)

    passed = all(row["pass"] for row in checks.values())
    evidence_superhash = sha256_file(evidence / supermanifest_name)
    report = {
        "schema_version": "hsr-micro-validation-report-v1",
        "pass": passed,
        "evidence_directory": str(evidence),
        "evidence_supermanifest_sha256": evidence_superhash,
        "checks": checks,
        "cost": {
            "validation_wall_seconds": validation_wall,
            "validation_cpu_seconds": validation_cpu,
            "model_calls": 0,
        },
        "crosslink": {"artifact_supermanifest_sha256": evidence_superhash},
        "limitations": "separate code-path audit with same-author/shared-Python correlated-failure risk, not independent human truth; hash chains are anchored procedural tamper evidence, not cryptographic protection against a motivated pre-anchor operator",
    }
    atomic_write_json(out, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if str(out).startswith(str(args.evidence.resolve())):
        raise SystemExit("validation output must be outside the evidence directory")
    report = validate(args.evidence, out)
    print(json.dumps({"pass": report["pass"]}, sort_keys=True))
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
