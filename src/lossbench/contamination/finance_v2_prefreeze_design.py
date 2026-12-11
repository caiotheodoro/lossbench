"""Machine-readable finance-v2 contamination prefreeze design inputs.

The artifact built here is design machinery only: it binds the D058/D059/D060
construction inputs, the unchanged MinHash instrument parameters, and the
owner/external evidence slots that are still blank. It is not a suite freeze,
not a registration, and not measurement evidence.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from lossbench.contamination.finance_v2_audit import (
    B3_RATE_CEILING,
    B4_MAXIMUM_EXCLUSIVE,
    I2_NUMERIC_JITTER_MINIMUM,
)
from lossbench.contamination.minhash import (
    MINHASH_METHOD,
    MINHASH_PERMUTATIONS,
    MINHASH_SEED,
    MINHASH_SHINGLE_WIDTH,
    MINHASH_THRESHOLD,
)
from lossbench.generate import DOMAINS
from lossbench.generate.finance_v2_disjoint import (
    ENTITY_TYPES_BY_DOMAIN,
    REFERENCE_NAMESPACES,
    finance_v2_construction,
)
from lossbench.generate.finance_v2_partition import (
    PARTITION_ALGORITHM,
    PARTITION_KEY_TEXT,
    canonicalize_surface_form,
)
from lossbench.util.canonical import canonical_json
from lossbench.util.strict_json import strict_json_loads

DESIGN_SCHEMA_ID = "lossbench.finance-v2-contamination-prefreeze-design.v1"
DESIGN_ARTIFACT_RELATIVE_PATH = Path(
    "experiments/finance_v2/contamination_prefreeze_design.json"
)
FINANCE_V1_MINHASH_RELATIVE_PATH = Path(
    "derived-artifacts/contamination-minhash-shipped-seed7/contamination_minhash.json"
)

# These are inputs only a future owner-approved registration/run can supply.
# They must stay null in the committed design artifact; filling any of them
# now would invent evidence that does not exist.
OWNER_EXTERNAL_INPUT_FIELDS = (
    "model_roster",
    "model_revisions",
    "quantisation",
    "engine",
    "thinking_mode",
    "sampling",
    "endpoint",
    "provider_prices",
    "budget_cap",
    "smoke_sigma",
    "smoke_token_budget",
    "registered_freeze_decision",
    "registered_freeze_artifact_path",
    "signed_preregistration_tag",
    "owner_freeze_approval",
    "frozen_suite_manifest_path",
    "build_contamination_audit_path",
    "nearest_neighbour_report_path",
    "run_artifact_directory",
    "run_contamination_certificate_path",
    "run_summary_path",
    "leaderboard_path",
)

BOUND_ACCEPTANCE = {
    "B1": {
        "name": "exact input-signature overlap train/eval",
        "acceptance": "zero",
        "value": 0,
    },
    "B2": {
        "name": "answer-inclusive signature overlap train/eval",
        "acceptance": "zero",
        "value": 0,
    },
    "B3": {
        "name": "MinHash near-duplicate eval rate",
        "acceptance": "<= 0.01 aggregate and <= 0.01 in every domain at threshold 0.8",
        "aggregate_ceiling": B3_RATE_CEILING,
        "per_domain_ceiling": B3_RATE_CEILING,
        "threshold": MINHASH_THRESHOLD,
    },
    "B4": {
        "name": "maximum eval-row nearest-neighbour similarity",
        "acceptance": "< 0.9",
        "exclusive_maximum": B4_MAXIMUM_EXCLUSIVE,
    },
    "B5": {
        "name": "entity-vocabulary disjointness by construction",
        "acceptance": "zero shared entity surface forms across train/eval, per domain",
        "shared_surface_count": 0,
    },
    "B6": {
        "name": "template-family disjointness by construction",
        "acceptance": "zero shared template families across train/eval, per domain",
        "shared_family_count": 0,
    },
    "B7": {
        "name": "reference-namespace disjointness by construction",
        "acceptance": "zero shared reference prefixes across train/eval",
        "shared_prefix_count": 0,
    },
}


def repo_root_from_module() -> Path:
    """Repository checkout root when running from the source tree."""

    return Path(__file__).resolve().parents[3]


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _canonical_set(values: list[str] | tuple[str, ...]) -> set[str]:
    return {canonicalize_surface_form(value) for value in values}


def _partition_evidence(train: tuple[str, ...], eval_: tuple[str, ...]) -> dict[str, Any]:
    shared = sorted(_canonical_set(train) & _canonical_set(eval_))
    return {
        "train_count": len(train),
        "eval_count": len(eval_),
        "train_surface_forms": list(train),
        "eval_surface_forms": list(eval_),
        "train_partition_sha256": _sha256_json(list(train)),
        "eval_partition_sha256": _sha256_json(list(eval_)),
        "canonical_shared_surface_forms": shared,
        "canonical_shared_surface_count": len(shared),
    }


def construction_design_evidence() -> dict[str, Any]:
    """Recomputable disjointness inputs for every finance-v2 domain."""

    domains: dict[str, Any] = {}
    for domain in DOMAINS:
        construction = finance_v2_construction(domain)
        entity_rows: dict[str, Any] = {}
        for entity_type in ENTITY_TYPES_BY_DOMAIN[domain]:
            partition = construction.entity_partitions[entity_type]
            row = _partition_evidence(partition.train, partition.eval)
            row.update(
                {
                    "candidate_count": len(construction.entity_pools[entity_type]),
                    "candidate_pool_sha256": _sha256_json(
                        list(construction.entity_pools[entity_type])
                    ),
                    "minimum_candidate_count": 80,
                    "minimum_surface_forms_per_partition": 40,
                }
            )
            entity_rows[entity_type] = row
        template_row = _partition_evidence(
            construction.template_partition.train,
            construction.template_partition.eval,
        )
        template_row.update(
            {
                "candidate_count": len(construction.template_families),
                "candidate_pool_sha256": _sha256_json(list(construction.template_families)),
                "families": list(construction.template_families),
            }
        )
        domains[domain] = {
            "entity_types": entity_rows,
            "template_family": template_row,
            "construction_schema": construction.metadata["schema"],
            "construction_metadata_sha256": _sha256_json(construction.metadata),
        }
    return {
        "algorithm": PARTITION_ALGORITHM,
        "key_ascii": PARTITION_KEY_TEXT,
        "role_in_digest_input": False,
        "canonicalization": (
            "Unicode NFC, casefold, whitespace sequences to one ASCII space, strip"
        ),
        "pairing": "canonical UTF-8 byte sort, consecutive unordered pairs",
        "orientation": "lower keyed digest train; higher keyed digest eval",
        "reference_namespaces": REFERENCE_NAMESPACES,
        "domains": domains,
    }


def finance_v1_near_duplication_evidence(repo_root: Path) -> dict[str, Any]:
    """Extract only the motivating finance-v1 structural measurements.

    This function reads a committed contamination artifact. It does not read or
    infer any finance-v2 outcome row; no such row exists.
    """

    path = repo_root / FINANCE_V1_MINHASH_RELATIVE_PATH
    document = strict_json_loads(path.read_text(encoding="utf-8"))
    measurement = document["canonical_pair"]["measurement"]
    controls = document["controls"]
    detection = {
        row["name"]: row["measured_detection"]["rate"]
        for row in controls["perturbed_leak_detection"]
    }
    return {
        "artifact_path": str(FINANCE_V1_MINHASH_RELATIVE_PATH),
        "artifact_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "scope": "finance-v1 synthetic train/eval structural boundary only",
        "schema_version": document["schema_version"],
        "method": document["method"]["name"],
        "train_rows": measurement["train_rows"],
        "eval_rows": measurement["eval_rows"],
        "near_duplicate_eval_rows": measurement["near_duplicate_eval_rows"],
        "near_duplicate_eval_rate": measurement["near_duplicate_eval_rate"],
        "max_nearest_similarity": measurement["max_nearest_similarity"],
        "clean_probe_false_fire_rate": controls["false_fire"]["rate"],
        "perturbed_detection_rates": detection,
        "paraphrase_boundary": (
            "partial paraphrase and combined perturbation controls are not detected; "
            "no robust paraphrase or semantic-decontamination claim is made"
        ),
        "finance_v2_outcome_rows_inspected": False,
    }


def prefreeze_design_artifact(repo_root: Path | None = None) -> dict[str, Any]:
    """Build the deterministic machine-readable prefreeze design artifact."""

    root = repo_root or repo_root_from_module()
    unknowns = {field: None for field in OWNER_EXTERNAL_INPUT_FIELDS}
    return {
        "schema": DESIGN_SCHEMA_ID,
        "artifact_type": "machine_checkable_prefreeze_design_inputs",
        "status": "prefreeze_design_not_registered_not_measured",
        "created_date": "2026-12-11",
        "decision_refs": ["D058", "D059", "D060", "D062"],
        "measurement_readiness": "not_ready",
        "registration_status": "not_registered",
        "finance_v2_freeze_status": "not_frozen",
        "finance_v2_outcome_rows_inspected": False,
        "finance_v2_evaluation_rows_exist": False,
        "owner_external_inputs": unknowns,
        "motivating_finance_v1_evidence": finance_v1_near_duplication_evidence(root),
        "contamination_bound_inputs": {
            "instrument": {
                "name": MINHASH_METHOD,
                "shingle_width": MINHASH_SHINGLE_WIDTH,
                "permutations": MINHASH_PERMUTATIONS,
                "coefficient_seed": MINHASH_SEED,
                "threshold": MINHASH_THRESHOLD,
                "document": (
                    "canonical sorted compact JSON of domain plus whitespace-normalised "
                    "initial_state; prompt, gold and metadata excluded"
                ),
            },
            "bounds": BOUND_ACCEPTANCE,
            "instrument_requirements": {
                "I1": "clean false-fire and perturbed-leak controls reported as raw rates",
                "I2": {
                    "numeric_jitter_detection_minimum": I2_NUMERIC_JITTER_MINIMUM,
                    "below_minimum_verdict": "INCONCLUSIVE",
                },
                "I3": "row-level nearest-neighbour report recomputed from pinned build inputs",
            },
            "verdict_taxonomy": ["PASS", "FAIL", "INCONCLUSIVE"],
        },
        "entity_template_disjointness": construction_design_evidence(),
        "evidence_gate_contract": {
            "report_schema": "lossbench.finance-v2-contamination-prefreeze-gate-report.v1",
            "design_artifact_check": (
                "python experiments/finance_v2/contamination_prefreeze_design.py --check"
            ),
            "prefreeze_fail_closed_check": (
                "python experiments/finance_v2/contamination_prefreeze_gate.py "
                "--expect-fail-closed"
            ),
            "current_expected_status": "fail_closed_not_registered_not_measured",
            "clearance_requires_at_minimum": [
                "exact committed design artifact reproduction",
                "independent recomputation of zero cross-partition entity/template sharing",
                "a real registered freeze artifact binding the frozen suite manifest and "
                "PASSing build audit",
                "a real run artifact bound to the same frozen suite identity",
                "run contamination certificate, run summary, and leaderboard artifacts "
                "present and hash-bound",
                "nonblank owner approval, registration decision, and signed "
                "pre-registration tag inputs",
            ],
            "not_sufficient_for_measurement_readiness": (
                "this gate covers only contamination evidence linkage; roster, pricing, smoke, "
                "power, protocol, endpoint, and owner approval gates remain separate"
            ),
        },
        "interpretation_boundary": (
            "Even a future PASS means only that the synthetic train/eval boundary satisfies "
            "the registered bounds under the registered instrument. It is not semantic "
            "decontamination, base-model pretraining evidence, or a model outcome claim."
        ),
    }


def render_design_artifact(repo_root: Path | None = None) -> str:
    """Deterministic pretty JSON representation of the design artifact."""

    return json.dumps(prefreeze_design_artifact(repo_root), indent=2, sort_keys=True) + "\n"


def validate_design_artifact(
    document: dict[str, Any], *, repo_root: Path | None = None
) -> list[str]:
    """Validate exact design inputs and independently recompute disjointness."""

    errors: list[str] = []
    expected = prefreeze_design_artifact(repo_root)
    if document != expected:
        errors.append("design artifact does not reproduce exactly from pinned code and inputs")

    if document.get("schema") != DESIGN_SCHEMA_ID:
        errors.append("design artifact schema mismatch")
    if document.get("status") != "prefreeze_design_not_registered_not_measured":
        errors.append("design artifact status is not the required not-registered boundary")
    unknowns = document.get("owner_external_inputs")
    if not isinstance(unknowns, dict):
        errors.append("owner/external input block is missing or malformed")
    else:
        missing_fields = sorted(set(OWNER_EXTERNAL_INPUT_FIELDS) - set(unknowns))
        if missing_fields:
            errors.append(f"owner/external input fields omitted: {missing_fields}")
        filled = sorted(
            field for field in OWNER_EXTERNAL_INPUT_FIELDS if unknowns.get(field) is not None
        )
        if filled:
            errors.append(f"owner/external inputs must remain blank prefreeze: {filled}")

    disjointness = document.get("entity_template_disjointness", {})
    if not isinstance(disjointness, dict):
        errors.append("entity/template disjointness block is missing or malformed")
        disjointness = {}
    if disjointness.get("role_in_digest_input") is not False:
        errors.append("partition construction does not pin role_in_digest_input to false")
    namespaces = disjointness.get("reference_namespaces", {})
    if not isinstance(namespaces, dict):
        errors.append("reference namespace block is missing or malformed")
        namespaces = {}
    train_namespace = namespaces.get("train", {})
    eval_namespace = namespaces.get("eval", {})
    train_prefix = train_namespace.get("prefix") if isinstance(train_namespace, dict) else None
    eval_prefix = eval_namespace.get("prefix") if isinstance(eval_namespace, dict) else None
    if not train_prefix or not eval_prefix or train_prefix == eval_prefix:
        errors.append("train/eval reference namespaces are missing or not disjoint")
    expected_train_prefix = REFERENCE_NAMESPACES["train"]["prefix"]
    expected_eval_prefix = REFERENCE_NAMESPACES["eval"]["prefix"]
    if train_prefix != expected_train_prefix or eval_prefix != expected_eval_prefix:
        errors.append("reference namespace prefixes differ from the pinned construction")
    domains = disjointness.get("domains", {}) if isinstance(disjointness, dict) else {}
    for domain in DOMAINS:
        row = domains.get(domain, {}) if isinstance(domains, dict) else {}
        entity_rows = row.get("entity_types", {}) if isinstance(row, dict) else {}
        for entity_type in ENTITY_TYPES_BY_DOMAIN[domain]:
            evidence = entity_rows.get(entity_type, {}) if isinstance(entity_rows, dict) else {}
            train = evidence.get("train_surface_forms", [])
            eval_ = evidence.get("eval_surface_forms", [])
            if not isinstance(train, list) or not isinstance(eval_, list):
                errors.append(f"{domain}/{entity_type}: partition surface lists malformed")
                continue
            train_canonical = _canonical_set(train)
            eval_canonical = _canonical_set(eval_)
            shared = train_canonical & eval_canonical
            if shared:
                errors.append(f"{domain}/{entity_type}: shared entity surfaces {sorted(shared)}")
            if len(train_canonical) != len(train) or len(eval_canonical) != len(eval_):
                errors.append(f"{domain}/{entity_type}: duplicate canonical forms in a partition")
            if len(train_canonical) < 40 or len(eval_canonical) < 40:
                errors.append(
                    f"{domain}/{entity_type}: fewer than 40 distinct forms in a partition"
                )
        template = row.get("template_family", {}) if isinstance(row, dict) else {}
        train_templates = template.get("train_surface_forms", [])
        eval_templates = template.get("eval_surface_forms", [])
        if not isinstance(train_templates, list) or not isinstance(eval_templates, list):
            errors.append(f"{domain}: template-family partition surface lists malformed")
        else:
            train_template_canonical = _canonical_set(train_templates)
            eval_template_canonical = _canonical_set(eval_templates)
            if train_template_canonical & eval_template_canonical:
                errors.append(f"{domain}: shared template families across train/eval")
            if len(train_template_canonical) != len(train_templates) or len(
                eval_template_canonical
            ) != len(eval_templates):
                errors.append(f"{domain}: duplicate canonical template families in a partition")

    bounds = document.get("contamination_bound_inputs", {})
    if bounds.get("bounds") != BOUND_ACCEPTANCE:
        errors.append("registered contamination bound inputs differ from the pinned values")
    return errors
