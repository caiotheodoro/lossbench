"""Finance-v2 build-time contamination audit machinery (zero inference).

The audit evaluates only the pre-registered B1-B7 construction/residual bounds
and I1-I3 instrument requirements. It never calls a model, network, or paid
endpoint and it never inspects an outcome row. Its verdict taxonomy is exactly
PASS, FAIL, or INCONCLUSIVE.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lossbench.contamination.minhash import (
    MINHASH_METHOD,
    MINHASH_PERMUTATIONS,
    MINHASH_SEED,
    MINHASH_SHINGLE_WIDTH,
    MINHASH_THRESHOLD,
    audit_summary_only,
    audit_task_inputs,
    canonical_input_text,
)
from lossbench.contamination.monitor import answer_inclusive_signature, input_signature
from lossbench.generate.finance_v2_disjoint import ENTITY_PATHS
from lossbench.generate.finance_v2_partition import canonicalize_surface_form
from lossbench.generate.taxonomy import task_signature
from lossbench.schema import Severity, Task
from lossbench.util.canonical import canonical_json

AUDIT_SCHEMA_ID = "lossbench.finance-v2-contamination-audit.v0-prefreeze"
REPORT_SCHEMA_ID = "lossbench.finance-v2-nearest-neighbour-report.v0-prefreeze"
VERDICTS = ("PASS", "FAIL", "INCONCLUSIVE")
B3_RATE_CEILING = 0.01
B4_MAXIMUM_EXCLUSIVE = 0.9
I2_NUMERIC_JITTER_MINIMUM = 0.9
CONTROL_TRAIN_ROWS = 72
CONTROL_PROBES = 36

_NUMERIC_STRING = re.compile(r"[+-]?\d+(?:\.\d+)?")
_FINANCE_V2_REFERENCE_RE = re.compile(r"\bFV[TE][79][XZ]-[A-Z0-9]+\b")
_ROLE_REFERENCE_RE = {
    "train": re.compile(r"FVT7X-A\d{6}"),
    "eval": re.compile(r"FVE9Z-ZZ\d{6}Q"),
}
_LEGACY_REFERENCE_RE = re.compile(r"\b(?:REF|PMT|TRD)\d{6}\b")
_SYNONYM_PAIRS = (
    ("ledger", "journal"),
    ("payment", "transfer"),
    ("statement", "message"),
    ("counterparty", "bank"),
    ("amount", "value"),
    ("currency", "money"),
    ("reference", "token"),
    ("booking", "posting"),
    ("value", "worth"),
    ("date", "day"),
    ("match", "agreement"),
    ("exception", "mismatch"),
    ("review", "inspection"),
    ("repair", "correction"),
    ("settlement", "clearing"),
    ("exposure", "risk"),
)
_SYNONYM_MAP = dict(_SYNONYM_PAIRS)


class FinanceV2BuildAuditError(ValueError):
    """Fail-closed malformed build-audit input."""


@dataclass(frozen=True)
class FinanceV2AuditResult:
    """The audit artifact and its separate row-level inspection report."""

    audit: dict[str, Any]
    nearest_neighbor_report: dict[str, Any]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _ordered_task_digest(tasks: Sequence[Task]) -> str:
    return _sha256_text("".join(_sha256_text(canonical_input_text(task)) + "\n" for task in tasks))


def _control_narrative(rng: random.Random, words: int = 24) -> str:
    return " ".join(rng.choice(_SYNONYM_PAIRS)[0] for _ in range(words))


def _control_task(index: int, split: str) -> Task:
    rng = random.Random(970_031 + index * 131 + (0 if split == "train" else 10_000))
    amount = 900.0 + rng.random() * 85_000.0
    state = {
        "case": {
            "amount": f"{amount:.2f}",
            "currency": rng.choice(("USD", "EUR", "GBP", "BRL")),
            "reference": f"CTL-{rng.randrange(100_000, 999_999)}",
            "narrative": _control_narrative(rng),
        },
        "message": {
            "channel": rng.choice(("ISO20022", "MT", "INTERNAL")),
            "detail": _control_narrative(rng, words=12),
        },
    }
    return Task(
        id=f"finance-v2-contamination-control-{split}-{index:03d}",
        domain="contamination_control",
        prompt=(
            "Synthetic contamination-control probe; prompt text is outside the input-state audit."
        ),
        initial_state=state,
        available_tools=[],
        policy_id="contamination-control",
        gold={"control": True},
        severity=Severity.LOW,
        verifier="contamination-control",
        cost_model_ref="flat",
        difficulty=0.0,
        seed=970_031 + index,
    )


def _jitter_numeric_string(text: str, index: int) -> str:
    if not _NUMERIC_STRING.fullmatch(text):
        return text
    if "." in text:
        digits = len(text.rsplit(".", 1)[1])
        factor = 1.0 + (0.003 + (index % 5) * 0.001)
        return f"{float(text) * factor:.{digits}f}"
    return str(int(text) + 1 + (index % 3))


def _numeric_jitter(value: Any, index: int = 0) -> Any:
    if isinstance(value, dict):
        return {
            key: _numeric_jitter(item, index + offset)
            for offset, (key, item) in enumerate(value.items())
        }
    if isinstance(value, list):
        return [_numeric_jitter(item, index + offset) for offset, item in enumerate(value)]
    if isinstance(value, str):
        return _jitter_numeric_string(value, index)
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return value + 1 + (index % 3)
    if isinstance(value, float):
        return value * 1.004
    return value


def _partial_paraphrase_text(text: str) -> str:
    return " ".join(
        _SYNONYM_MAP.get(word, word) if position % 3 == 0 else word
        for position, word in enumerate(text.split(" "))
    )


def _partial_paraphrase(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _partial_paraphrase(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_partial_paraphrase(item) for item in value]
    if isinstance(value, str) and not _NUMERIC_STRING.fullmatch(value):
        return _partial_paraphrase_text(value)
    return value


def _mutated_copy(task: Task, name: str, mutation: str) -> Task:
    if mutation == "exact":
        state = task.initial_state
    elif mutation == "numeric_jitter":
        state = _numeric_jitter(task.initial_state)
    elif mutation == "partial_paraphrase":
        state = _partial_paraphrase(task.initial_state)
    elif mutation == "combined":
        state = _partial_paraphrase(_numeric_jitter(task.initial_state))
    else:
        raise ValueError(f"unknown mutation {mutation}")
    return task.model_copy(
        update={"id": f"{task.id}-{name}", "seed": task.seed + 50_000, "initial_state": state}
    )


def _control_rate(train: list[Task], probes: list[Task]) -> dict[str, Any]:
    measured = audit_task_inputs(train, probes, workers=1)
    return {
        "near_duplicate_probe_rows": measured["near_duplicate_eval_rows"],
        "rate": measured["near_duplicate_eval_rate"],
        "max_nearest_similarity": measured["max_nearest_similarity"],
        "nearest_similarity_histogram": measured["nearest_similarity_histogram"],
    }


def instrument_controls() -> dict[str, Any]:
    """I1 clean false-fire and perturbation-detection controls, zero inference."""

    train = [_control_task(index, "train") for index in range(CONTROL_TRAIN_ROWS)]
    probes = [_control_task(index, "probe") for index in range(CONTROL_PROBES)]
    false_fire = _control_rate(train, probes)
    rows: list[dict[str, Any]] = []
    for name, mutation, description in (
        ("exact_input_copy", "exact", "training rows copy the input state exactly"),
        ("numeric_jitter", "numeric_jitter", "numeric scalar values are shifted deterministically"),
        (
            "partial_paraphrase",
            "partial_paraphrase",
            "every third synonym-mapped narrative token is replaced",
        ),
        (
            "combined_paraphrase_numeric_jitter",
            "combined",
            "numeric jitter and partial synonym replacement are both applied",
        ),
    ):
        copies = [_mutated_copy(task, name, mutation) for task in probes]
        rows.append(
            {
                "name": name,
                "mutation": description,
                "n_injected_training_rows": len(copies),
                "measured_detection": _control_rate(train + copies, probes),
                "injected_rows_digest": _ordered_task_digest(copies),
            }
        )
    numeric = next(row for row in rows if row["name"] == "numeric_jitter")
    return {
        "design": (
            "Clean probes are independently generated and measure false fire. Detection "
            "controls copy every probe into training under the named input-state "
            "perturbation; raw rates are reported side by side and are not netted."
        ),
        "n_clean_training_rows": len(train),
        "n_probes": len(probes),
        "false_fire": false_fire,
        "perturbed_leak_detection": rows,
        "numeric_jitter_detection_rate": numeric["measured_detection"]["rate"],
        "i2_minimum_numeric_jitter_detection_rate": I2_NUMERIC_JITTER_MINIMUM,
        "i2_inconclusive": numeric["measured_detection"]["rate"] < I2_NUMERIC_JITTER_MINIMUM,
    }


def _iter_strings(value: Any) -> Iterable[str]:
    if isinstance(value, dict):
        for item in value.values():
            yield from _iter_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _iter_strings(item)
    elif isinstance(value, str):
        yield value


def _canonical_surface_set(values: Iterable[str]) -> set[str]:
    return {canonicalize_surface_form(value) for value in values}


def _state_entity_surfaces(domain: str, task: Task) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {entity_type: set() for entity_type in ENTITY_PATHS[domain]}
    for entity_type, paths in ENTITY_PATHS[domain].items():
        for path in paths:
            current: Any = task.initial_state
            for part in path:
                if not isinstance(current, dict) or part not in current:
                    current = None
                    break
                current = current[part]
            if isinstance(current, str) and current.strip():
                if entity_type == "legal_name" and current == "X":
                    continue
                found[entity_type].add(current)
    return found


def _validate_side(
    *,
    domain: str,
    role: str,
    tasks: Sequence[Task],
    metadata: Sequence[Mapping[str, Any]],
    construction: Any,
    errors: list[str],
) -> None:
    if len(tasks) != len(metadata):
        errors.append(f"{domain}/{role}: task and generation metadata lengths differ")
        return
    if not tasks:
        errors.append(f"{domain}/{role}: empty partition side")
        return
    for index, (task, row) in enumerate(zip(tasks, metadata, strict=True)):
        if not isinstance(row, Mapping):
            errors.append(f"{domain}/{role}/{index}: generation metadata row is not a mapping")
            continue
        required = {
            "schema",
            "task_id",
            "domain",
            "suite_seed",
            "role",
            "task_index",
            "entity_surfaces",
            "entity_assignments",
            "entity_surface_provenance",
            "template_family",
            "reference_namespace",
            "construction_schema",
            "severity_annotation",
        }
        missing = sorted(required - set(row))
        if missing:
            errors.append(f"{domain}/{role}/{index}: generation metadata omissions {missing}")
            continue
        if task.domain != domain:
            errors.append(f"{domain}/{role}/{index}: task domain does not match build domain")
        if row["task_id"] != task.id or row["domain"] != domain or row["role"] != role:
            errors.append(f"{domain}/{role}/{index}: generation metadata identity mismatch")
        expected_id = f"finance-v2:{domain}:{row['suite_seed']}:{role}:{index}"
        if task.id != expected_id or row["task_index"] != index:
            errors.append(
                f"{domain}/{role}/{index}: task id or index is not pinned generation identity"
            )
        if task.signature != task_signature(task):
            errors.append(f"{domain}/{role}/{index}: task signature does not recompute")
        severity_annotation = row["severity_annotation"]
        if not isinstance(severity_annotation, Mapping):
            errors.append(f"{domain}/{role}/{index}: severity annotation is not a mapping")
        elif severity_annotation.get("loss_severity") != task.severity.value:
            errors.append(f"{domain}/{role}/{index}: severity annotation does not match task")
        if row["template_family"] not in getattr(construction.template_partition, role):
            errors.append(f"{domain}/{role}/{index}: template family outside assigned partition")
        narrative = task.initial_state.get("finance_v2_narrative", {})
        state_family = narrative.get("template_family") if isinstance(narrative, Mapping) else None
        if state_family != row["template_family"]:
            errors.append(f"{domain}/{role}/{index}: template metadata does not match task state")
        namespace = row["reference_namespace"]
        if not isinstance(namespace, Mapping):
            errors.append(f"{domain}/{role}/{index}: reference namespace metadata is not a mapping")
            namespace = {}
        if namespace.get("prefix") not in ("FVT7X-", "FVE9Z-"):
            errors.append(f"{domain}/{role}/{index}: unknown reference namespace")
        expected_prefix = "FVT7X-" if role == "train" else "FVE9Z-"
        if namespace.get("prefix") != expected_prefix:
            errors.append(f"{domain}/{role}/{index}: reference namespace does not match role")
        text = "\n".join(_iter_strings(task.initial_state))
        if _LEGACY_REFERENCE_RE.search(text):
            errors.append(f"{domain}/{role}/{index}: legacy reference namespace remains")
        references = _FINANCE_V2_REFERENCE_RE.findall(text)
        if not references:
            errors.append(f"{domain}/{role}/{index}: no partitioned reference found in state")
        for match in references:
            if not match.startswith(expected_prefix):
                errors.append(f"{domain}/{role}/{index}: cross-role reference namespace in state")
            elif not _ROLE_REFERENCE_RE[role].fullmatch(match):
                errors.append(f"{domain}/{role}/{index}: reference shape does not match namespace")
        entity_metadata = row["entity_surfaces"]
        if not isinstance(entity_metadata, Mapping):
            errors.append(f"{domain}/{role}/{index}: entity surfaces metadata is not a mapping")
        else:
            for entity_type, surfaces in entity_metadata.items():
                partition = construction.entity_partitions.get(entity_type)
                if partition is None:
                    errors.append(f"{domain}/{role}/{index}: undeclared entity type {entity_type}")
                    continue
                if not isinstance(surfaces, list) or not all(
                    isinstance(surface, str) for surface in surfaces
                ):
                    errors.append(
                        f"{domain}/{role}/{index}: entity surfaces must be a list of strings"
                    )
                    continue
                pool = getattr(partition, role)
                assignment_rows = row["entity_assignments"]
                provenance_rows = row["entity_surface_provenance"]
                assignments = (
                    assignment_rows.get(entity_type)
                    if isinstance(assignment_rows, Mapping)
                    else None
                )
                provenance = (
                    provenance_rows.get(entity_type)
                    if isinstance(provenance_rows, Mapping)
                    else None
                )
                if not isinstance(assignments, Mapping):
                    errors.append(f"{domain}/{role}/{index}: entity assignments malformed")
                    continue
                if not isinstance(provenance, Mapping):
                    errors.append(f"{domain}/{role}/{index}: entity surface provenance malformed")
                    continue
                if not all(
                    isinstance(target, str) and target in pool for target in assignments.values()
                ):
                    errors.append(
                        f"{domain}/{role}/{index}: entity assignment target outside partition"
                    )
                if not all(
                    isinstance(target, str) and target in pool for target in provenance.values()
                ):
                    errors.append(
                        f"{domain}/{role}/{index}: entity surface provenance target outside "
                        "partition"
                    )
                if _canonical_surface_set(str(key) for key in provenance) != _canonical_surface_set(
                    surfaces
                ):
                    errors.append(
                        f"{domain}/{role}/{index}: entity surface provenance does not cover "
                        "metadata"
                    )
                actual = _state_entity_surfaces(domain, task).get(entity_type, set())
                if _canonical_surface_set(actual) != _canonical_surface_set(surfaces):
                    errors.append(
                        f"{domain}/{role}/{index}: entity metadata does not match task state"
                    )


def _overlap_count(train: Sequence[Task], eval_set: Sequence[Task], signature_fn: Any) -> int:
    train_signatures = {signature_fn(task) for task in train}
    return sum(1 for task in eval_set if signature_fn(task) in train_signatures)


def _controls_complete(controls: Mapping[str, Any]) -> bool:
    """Whether I1 control evidence has the required raw-rate structure."""

    false_fire = controls.get("false_fire")
    if not isinstance(false_fire, Mapping) or not isinstance(false_fire.get("rate"), int | float):
        return False
    rows = controls.get("perturbed_leak_detection")
    if not isinstance(rows, list):
        return False
    required = {
        "exact_input_copy",
        "numeric_jitter",
        "partial_paraphrase",
        "combined_paraphrase_numeric_jitter",
    }
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            return False
        measured = row.get("measured_detection")
        if not isinstance(measured, Mapping) or not isinstance(measured.get("rate"), int | float):
            return False
        if isinstance(row.get("name"), str):
            seen.add(row["name"])
    return required <= seen


def evaluate_finance_v2_bounds(
    *,
    exact_input_overlap: int,
    answer_inclusive_overlap: int,
    aggregate_near_duplicate_rate: float,
    domain_near_duplicate_rates: Mapping[str, float],
    max_nearest_similarity: float,
    construction_failures: Sequence[str],
    instrument_inconclusive: bool,
) -> dict[str, Any]:
    """Pure registered-bound evaluation, exposed for boundary regression tests."""

    b3_domain_failures = {
        domain: rate
        for domain, rate in domain_near_duplicate_rates.items()
        if rate > B3_RATE_CEILING
    }
    hard_failures = list(construction_failures)
    if exact_input_overlap:
        hard_failures.append("B1 exact input-signature overlap is nonzero")
    if answer_inclusive_overlap:
        hard_failures.append("B2 answer-inclusive signature overlap is nonzero")
    residual_failures = []
    if aggregate_near_duplicate_rate > B3_RATE_CEILING or b3_domain_failures:
        residual_failures.append("B3 near-duplicate eval rate exceeds the registered ceiling")
    if not max_nearest_similarity < B4_MAXIMUM_EXCLUSIVE:
        residual_failures.append("B4 maximum nearest-neighbour similarity is not below 0.9")

    if hard_failures:
        verdict = "FAIL"
    elif instrument_inconclusive:
        verdict = "INCONCLUSIVE"
    elif residual_failures:
        verdict = "FAIL"
    else:
        verdict = "PASS"
    bounds = {
        "B1": {
            "pass": exact_input_overlap == 0,
            "value": exact_input_overlap,
            "acceptance": "zero",
        },
        "B2": {
            "pass": answer_inclusive_overlap == 0,
            "value": answer_inclusive_overlap,
            "acceptance": "zero",
        },
        "B3": {
            "pass": aggregate_near_duplicate_rate <= B3_RATE_CEILING and not b3_domain_failures,
            "aggregate_rate": aggregate_near_duplicate_rate,
            "domain_rates": dict(domain_near_duplicate_rates),
            "acceptance": "<= 0.01 aggregate and in every domain at threshold 0.8",
        },
        "B4": {
            "pass": max_nearest_similarity < B4_MAXIMUM_EXCLUSIVE,
            "value": max_nearest_similarity,
            "acceptance": "< 0.9",
        },
        "B5_B6_B7_construction": {
            "pass": not construction_failures,
            "failures": list(construction_failures),
            "acceptance": "zero cross-partition entity/template/reference sharing",
        },
    }
    return {
        "verdict": verdict,
        "verdict_taxonomy": list(VERDICTS),
        "bounds": bounds,
        "hard_failures": hard_failures,
        "residual_failures": residual_failures,
        "instrument_inconclusive": instrument_inconclusive,
        "measurement_registration_permitted_by_this_audit": verdict == "PASS",
        "measurement_registration": (
            "not_registered_by_this_build; only a PASSing separately frozen suite may later "
            "be considered for measurement registration"
            if verdict == "PASS"
            else (
                "forbidden: FAIL/INCONCLUSIVE finance-v2 build audit cannot be "
                "registered for measurement"
            )
        ),
    }


def audit_finance_v2_builds(
    builds: Sequence[Mapping[str, Any]],
    *,
    controls: Mapping[str, Any] | None = None,
) -> FinanceV2AuditResult:
    """Build the B1-B7/I1-I3 audit and separate row-level report.

    ``builds`` are the pinned generator outputs from
    ``generate_finance_v2_train_eval_pair``. Malformed or omitted generation
    metadata is a construction failure and therefore can never produce PASS.
    """

    if not builds:
        raise FinanceV2BuildAuditError("at least one finance-v2 domain build is required")
    all_train: list[Task] = []
    all_eval: list[Task] = []
    construction_failures: list[str] = []
    domain_rates: dict[str, float] = {}
    domain_summaries: dict[str, Any] = {}
    report_rows: list[dict[str, Any]] = []
    pinned_inputs: dict[str, Any] = {}

    for build in builds:
        domain = str(build.get("domain", ""))
        construction = build.get("construction")
        sides = build.get("sides", {})
        if construction is None or not isinstance(sides, Mapping):
            raise FinanceV2BuildAuditError(f"{domain}: build lacks construction or sides")
        pinned_inputs[domain] = {
            "pinned_inputs_sha256": build.get("pinned_inputs_sha256"),
            "suite_seed": build.get("suite_seed"),
            "n_tasks_per_role": build.get("n_tasks_per_role"),
            "source_seeds": build.get("pinned_inputs", {}).get("source_seeds"),
        }
        claimed_pin = build.get("pinned_inputs_sha256")
        pinned_payload = build.get("pinned_inputs")
        recomputed_pin = (
            hashlib.sha256(canonical_json(pinned_payload).encode("utf-8")).hexdigest()
            if pinned_payload is not None
            else None
        )
        if not claimed_pin or claimed_pin != recomputed_pin:
            construction_failures.append(f"{domain}: pinned input digest missing or mismatched")
        if pinned_payload is None or pinned_payload.get("domain") != domain:
            construction_failures.append(f"{domain}: pinned inputs do not bind the build domain")
        side_data: dict[str, tuple[list[Task], list[Mapping[str, Any]]]] = {}
        for role in ("train", "eval"):
            side = sides.get(role, {})
            tasks = list(side.get("tasks", ()))
            metadata = list(side.get("generation_metadata", ()))
            side_data[role] = (tasks, metadata)
            _validate_side(
                domain=domain,
                role=role,
                tasks=tasks,
                metadata=metadata,
                construction=construction,
                errors=construction_failures,
            )
            expected_count = build.get("n_tasks_per_role")
            if isinstance(expected_count, int) and len(tasks) != expected_count:
                construction_failures.append(
                    f"{domain}/{role}: row count does not match pinned n_tasks_per_role"
                )
            expected_seed = build.get("suite_seed")
            metadata_seeds = {row.get("suite_seed") for row in metadata if isinstance(row, Mapping)}
            if metadata_seeds != {expected_seed}:
                construction_failures.append(
                    f"{domain}/{role}: metadata suite seeds do not match pinned suite seed"
                )
        train, train_meta = side_data["train"]
        eval_set, eval_meta = side_data["eval"]

        def metadata_entities(rows: list[Mapping[str, Any]]) -> set[str]:
            surfaces: set[str] = set()
            for row in rows:
                entity_metadata = row.get("entity_surfaces", {})
                if not isinstance(entity_metadata, Mapping):
                    continue
                for values in entity_metadata.values():
                    if not isinstance(values, list):
                        continue
                    for surface in values:
                        if isinstance(surface, str):
                            surfaces.add(canonicalize_surface_form(surface))
            return surfaces

        train_entities = metadata_entities(train_meta)
        eval_entities = metadata_entities(eval_meta)
        shared_entities = sorted(train_entities & eval_entities)
        if shared_entities:
            construction_failures.append(
                f"{domain}: B5 shared entity surfaces {shared_entities[:5]}"
            )
        train_templates = {
            canonicalize_surface_form(row["template_family"])
            for row in train_meta
            if isinstance(row.get("template_family"), str)
        }
        eval_templates = {
            canonicalize_surface_form(row["template_family"])
            for row in eval_meta
            if isinstance(row.get("template_family"), str)
        }
        shared_templates = sorted(
            value for value in train_templates & eval_templates if isinstance(value, str)
        )
        if shared_templates:
            construction_failures.append(
                f"{domain}: B6 shared template families {shared_templates}"
            )
        train_prefixes = {row.get("reference_namespace", {}).get("prefix") for row in train_meta}
        eval_prefixes = {row.get("reference_namespace", {}).get("prefix") for row in eval_meta}
        shared_prefixes = sorted(
            value for value in train_prefixes & eval_prefixes if isinstance(value, str)
        )
        if shared_prefixes:
            construction_failures.append(
                f"{domain}: B7 shared reference prefixes {shared_prefixes}"
            )

        measured_domain = audit_task_inputs(train, eval_set, workers=1)
        domain_rates[domain] = measured_domain["near_duplicate_eval_rate"]
        domain_summaries[domain] = audit_summary_only(measured_domain)
        for row in measured_domain["nearest"]:
            train_task = train[row.train_index] if row.train_index is not None else None
            eval_task = eval_set[row.eval_index]
            report_rows.append(
                {
                    "domain": domain,
                    "eval_index": row.eval_index,
                    "eval_task_id": eval_task.id,
                    "eval_input_sha256": _sha256_text(canonical_input_text(eval_task)),
                    "train_index": row.train_index,
                    "train_task_id": train_task.id if train_task is not None else None,
                    "train_input_sha256": (
                        _sha256_text(canonical_input_text(train_task))
                        if train_task is not None
                        else None
                    ),
                    "equal_permutations": row.equal_permutations,
                    "similarity": row.similarity,
                    "at_or_above_threshold": row.similarity >= MINHASH_THRESHOLD,
                }
            )
        all_train.extend(train)
        all_eval.extend(eval_set)

    measured_all = audit_task_inputs(all_train, all_eval, workers=1)
    exact_input_overlap = _overlap_count(all_train, all_eval, input_signature)
    answer_overlap = _overlap_count(all_train, all_eval, answer_inclusive_signature)
    control_data = dict(controls) if controls is not None else instrument_controls()
    try:
        numeric_rate = float(control_data["numeric_jitter_detection_rate"])
        instrument_inconclusive = bool(
            control_data.get("i2_inconclusive", numeric_rate < I2_NUMERIC_JITTER_MINIMUM)
        )
    except (KeyError, TypeError, ValueError):
        numeric_rate = -1.0
        instrument_inconclusive = True
        control_data["numeric_jitter_detection_rate"] = None
        control_data["i2_inconclusive"] = True
    if not _controls_complete(control_data):
        instrument_inconclusive = True
        control_data["i2_inconclusive"] = True
        control_data["instrument_completeness_error"] = (
            "I1 control evidence is incomplete; audit cannot PASS"
        )

    evaluation = evaluate_finance_v2_bounds(
        exact_input_overlap=exact_input_overlap,
        answer_inclusive_overlap=answer_overlap,
        aggregate_near_duplicate_rate=measured_all["near_duplicate_eval_rate"],
        domain_near_duplicate_rates=domain_rates,
        max_nearest_similarity=measured_all["max_nearest_similarity"],
        construction_failures=construction_failures,
        instrument_inconclusive=instrument_inconclusive,
    )
    aggregate_summary = audit_summary_only(measured_all)
    audit = {
        "schema": AUDIT_SCHEMA_ID,
        "analysis_type": (
            "prefreeze build-time finance-v2 contamination audit; zero inference, zero network, "
            "no evaluation rows or outcomes"
        ),
        "method": {
            "name": MINHASH_METHOD,
            "shingle_width": MINHASH_SHINGLE_WIDTH,
            "permutations": MINHASH_PERMUTATIONS,
            "threshold": MINHASH_THRESHOLD,
            "seed": MINHASH_SEED,
            "document": aggregate_summary["parameters"]["document"],
        },
        "registered_acceptance": {
            "B1": "zero",
            "B2": "zero",
            "B3": "<= 0.01 aggregate and <= 0.01 in every domain",
            "B4": "< 0.9",
            "B5": "zero shared entity surface forms per domain",
            "B6": "zero shared template families per domain",
            "B7": "zero shared reference prefixes",
        },
        "pinned_inputs": pinned_inputs,
        "input_hashes": {
            "train_ordered_rows_sha256": _ordered_task_digest(all_train),
            "eval_ordered_rows_sha256": _ordered_task_digest(all_eval),
        },
        "exact_overlap": {
            "input_signature_overlap_eval_rows": exact_input_overlap,
            "answer_inclusive_signature_overlap_eval_rows": answer_overlap,
        },
        "aggregate_measurement": aggregate_summary,
        "domain_measurements": domain_summaries,
        "construction_failures": construction_failures,
        "controls": control_data,
        "verdict": evaluation["verdict"],
        "verdict_taxonomy": list(VERDICTS),
        "bound_evaluation": evaluation,
        "interpretation": {
            "what_pass_means": (
                "this synthetic train/eval boundary satisfies the registered bounds under "
                "the registered instrument; it is not semantic decontamination or base-model "
                "pretraining evidence"
            ),
            "non_pass_boundary": (
                "FAIL and INCONCLUSIVE builds cannot be registered for measurement and are "
                "never reworded as decontamination"
            ),
        },
    }
    report = {
        "schema": REPORT_SCHEMA_ID,
        "analysis_type": (
            "row-level nearest-neighbour inspection report recomputed at build time from "
            "pinned generator inputs; zero inference"
        ),
        "pinned_inputs": pinned_inputs,
        "method": MINHASH_METHOD,
        "row_count": len(report_rows),
        "rows": report_rows,
    }
    report["rows_sha256"] = hashlib.sha256(
        json.dumps(report_rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return FinanceV2AuditResult(audit=audit, nearest_neighbor_report=report)


def write_finance_v2_audit(result: FinanceV2AuditResult, output_dir: Path) -> tuple[Path, Path]:
    """Write audit and separate nearest-neighbour report deterministically."""

    output_dir.mkdir(parents=True, exist_ok=True)
    audit_path = output_dir / "finance_v2_contamination_audit.json"
    report_path = output_dir / "finance_v2_nearest_neighbour_report.json"
    audit_path.write_text(
        json.dumps(result.audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report_path.write_text(
        json.dumps(result.nearest_neighbor_report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return audit_path, report_path
