"""Zero-inference finance-v2 disjoint-partition generator machinery.

This module implements the D058/D059 prefreeze construction contract using
synthetic fixed pools and deterministic transformations of verifier-checked
finance-v1 base cases. It is not a registered suite, freeze, smoke run, model
result, or measurement verdict.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from lossbench.generate import DOMAINS, generate_suite
from lossbench.generate.finance_v2 import (
    FinanceV2PrefreezeError,
    event_class_of,
)
from lossbench.generate.finance_v2_partition import (
    PartitionedForms,
    canonicalize_surface_form,
    partition_forms_role_independent,
)
from lossbench.generate.payment_repair import (
    compute_repair_decision_from_state,
    verifier_payment_repair,
)
from lossbench.generate.prompt import render_prompt
from lossbench.generate.reconciliation import (
    compute_verdict_from_state as compute_reconciliation_verdict_from_state,
)
from lossbench.generate.reconciliation import verifier_reconciliation
from lossbench.generate.settlement import (
    compute_verdict_from_state as compute_settlement_verdict_from_state,
)
from lossbench.generate.settlement import verifier_settlement
from lossbench.generate.taxonomy import task_signature
from lossbench.schema import Task
from lossbench.severity_v1 import (
    finance_v2_loss_severity,
    finance_v2_severity_annotation,
)
from lossbench.util.canonical import canonical_json

GENERATION_SCHEMA_ID = "lossbench.finance-v2-generation.v0-prefreeze"
ROLES = ("train", "eval")
REFERENCE_NAMESPACES = {
    "train": {
        "prefix": "FVT7X-",
        "alphabet": "A-M digits",
        "pattern": "FVT7X-A<six digits>",
    },
    "eval": {
        "prefix": "FVE9Z-",
        "alphabet": "N-Z letters/digits/check-letter",
        "pattern": "FVE9Z-ZZ<six digits>Q",
    },
}
_REFERENCE_RE = re.compile(r"\b(?:REF|PMT|TRD)(\d{6})\b")

ENTITY_TYPES_BY_DOMAIN = {
    "reconciliation": ("bank_identifier", "legal_name"),
    "payment_repair": ("bank_identifier", "legal_name"),
    "settlement": ("bank_identifier", "nostro_identifier"),
}

# Paths whose complete string values represent entity instances. Reconciliation
# and payment names may carry generated suffixes, so substitution preserves an
# embedded source surface rather than flattening the whole string when a legacy
# source surface is present.
ENTITY_PATHS: dict[str, dict[str, tuple[tuple[str, ...], ...]]] = {
    "reconciliation": {
        "bank_identifier": (
            ("ledger", "counterparty"),
            ("statement", "counterparty"),
        ),
        "legal_name": (
            ("ledger", "beneficiary"),
            ("statement", "beneficiary"),
        ),
    },
    "payment_repair": {
        "bank_identifier": (
            ("payment", "debtor"),
            ("payment", "creditor"),
        ),
        "legal_name": (
            ("payment", "debtor_name"),
            ("payment", "creditor_name"),
            ("exception_signal", "detail", "source_creditor_name"),
        ),
    },
    "settlement": {
        "bank_identifier": (
            ("trade", "counterparty"),
            ("settlement_signal", "detail", "confirmation_sender"),
            ("settlement_signal", "detail", "instruction_counterparty"),
            ("settlement_signal", "detail", "trade_counterparty"),
        ),
        "nostro_identifier": (("trade", "nostro"),),
    },
}

# Exact finance-v1 closed-pool surfaces plus the hard-coded mismatch surface.
# These are provenance inputs to replacement, never finance-v2 output pools.
LEGACY_ENTITY_SURFACES = {
    "bank_identifier": (
        "DEUTDEFF",
        "CHASUS33",
        "BARCGB22",
        "HSBCCNSH",
        "ITNLUS33",
        "CITIUS33",
        "BOFAUS3N",
        "HSBCUS33",
        "JPMCUS33",
        "BNYMUS33",
    ),
    "legal_name": (
        "ACME INDUSTRIES GMBH",
        "NORTHWIND TRADING LTD",
        "BLUE RIDGE ENERGY LLC",
        "GLOBAL MARITIME SA",
        "PACIFIC SUN CORP",
        "TOTALLY DIFFERENT ENTITY OY",
    ),
    "nostro_identifier": (
        "CITIUS33",
        "BOFAUS3N",
        "HSBCUS33",
        "JPMCUS33",
        "BNYMUS33",
    ),
}

_DOMAIN_WORD = {
    "reconciliation": "RECON",
    "payment_repair": "PAYMENT",
    "settlement": "SETTLE",
}
_NAME_A_BY_DOMAIN = {
    "reconciliation": (
        "HARBOUR",
        "MERIDIAN",
        "COPPER",
        "ATLAS",
        "BEACON",
        "CEDAR",
        "ORBIT",
        "SUMMIT",
        "VECTOR",
        "WILLOW",
    ),
    "payment_repair": (
        "LANTERN",
        "FALCON",
        "RIVER",
        "STONE",
        "AURORA",
        "BRIDGE",
        "CIRCLE",
        "DELTA",
        "EMBER",
        "FOREST",
    ),
    "settlement": (
        "COMPASS",
        "HORIZON",
        "MARBLE",
        "SIGNAL",
        "TIDE",
        "ANCHOR",
        "BORDER",
        "CLOUD",
        "FIELD",
        "GRAIN",
    ),
}
_NAME_B = (
    "TRADING",
    "LOGISTICS",
    "CAPITAL",
    "SYSTEMS",
    "FOODS",
    "ENERGY",
    "TEXTILES",
    "MEDICAL",
)
_NAME_C = ("HOLDINGS", "PARTNERS", "GROUP", "WORKS")


def fixed_entity_candidate_pool(domain: str, entity_type: str) -> tuple[str, ...]:
    """Return the fixed 80-form synthetic candidate pool for one domain/type.

    The pool is code-fixed and input-independent: callers cannot enlarge,
    shrink, reorder, or tune it. Each form is domain-coded so accidental
    cross-domain surface reuse is impossible as well as cross-partition reuse.
    """

    if entity_type not in ENTITY_TYPES_BY_DOMAIN.get(domain, ()):
        raise FinanceV2PrefreezeError(f"unsupported finance-v2 entity type {domain}/{entity_type}")
    if entity_type == "legal_name":
        return tuple(
            f"{a} {b} {c}"
            for a in _NAME_A_BY_DOMAIN[domain][:5]
            for b in _NAME_B[:4]
            for c in _NAME_C
        )
    prefix = {"bank_identifier": "BK", "nostro_identifier": "NO"}[entity_type]
    domain_number = {"reconciliation": 1, "payment_repair": 2, "settlement": 3}[domain]
    # Eight uppercase alphanumeric characters, shaped like synthetic bank or
    # nostro identifiers but deliberately outside the finance-v1 closed pools.
    return tuple(f"{prefix}{domain_number}{index:05d}" for index in range(80))


def fixed_template_families(domain: str) -> tuple[str, ...]:
    """Fixed even-sized named template-family set for one domain."""

    if domain not in DOMAINS:
        raise FinanceV2PrefreezeError(f"unsupported finance-v2 domain {domain!r}")
    code = _DOMAIN_WORD[domain]
    return tuple(f"FV2-{code}-TEMPLATE-FAMILY-{index:02d}" for index in range(8))


def _pool_digest(forms: Iterable[str]) -> str:
    return hashlib.sha256(canonical_json(list(forms)).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class FinanceV2Construction:
    """Partitioned construction inputs fixed before task generation."""

    domain: str
    entity_partitions: dict[str, PartitionedForms]
    template_partition: PartitionedForms
    entity_pools: dict[str, tuple[str, ...]]
    template_families: tuple[str, ...]
    metadata: dict[str, Any]


def finance_v2_construction(domain: str) -> FinanceV2Construction:
    """Construct and validate the registered disjoint partitions for a domain."""

    if domain not in DOMAINS:
        raise FinanceV2PrefreezeError(f"unsupported finance-v2 domain {domain!r}")
    pools = {
        entity_type: fixed_entity_candidate_pool(domain, entity_type)
        for entity_type in ENTITY_TYPES_BY_DOMAIN[domain]
    }
    entity_partitions = {
        entity_type: partition_forms_role_independent(
            domain=domain, context_type=entity_type, forms=forms, minimum=80
        )
        for entity_type, forms in pools.items()
    }
    template_partition = partition_forms_role_independent(
        domain=domain,
        context_type="template-family",
        forms=fixed_template_families(domain),
        minimum=2,
    )
    metadata = {
        "schema": "lossbench.finance-v2-construction.v0-prefreeze",
        "domain": domain,
        "entity_types": {
            entity_type: {
                "candidate_count": len(pools[entity_type]),
                "candidate_pool_sha256": _pool_digest(pools[entity_type]),
                "partition": entity_partitions[entity_type].metadata,
            }
            for entity_type in pools
        },
        "template_family": {
            "candidate_count": len(fixed_template_families(domain)),
            "candidate_pool_sha256": _pool_digest(fixed_template_families(domain)),
            "partition": template_partition.metadata,
        },
        "reference_namespaces": REFERENCE_NAMESPACES,
    }
    return FinanceV2Construction(
        domain=domain,
        entity_partitions=entity_partitions,
        template_partition=template_partition,
        entity_pools=pools,
        template_families=fixed_template_families(domain),
        metadata=metadata,
    )


def _get_path(value: dict[str, Any], path: tuple[str, ...]) -> Any:
    current: Any = value
    for part in path:
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _set_path(value: dict[str, Any], path: tuple[str, ...], replacement: Any) -> None:
    current = value
    for part in path[:-1]:
        child = current.get(part)
        if not isinstance(child, dict):
            return
        current = child
    if isinstance(current, dict) and path[-1] in current:
        current[path[-1]] = replacement


def _stable_index(*parts: str, modulo: int) -> int:
    payload = "\x00".join(parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % modulo


def _entity_tokens(value: str) -> set[str]:
    return {token for token in value.replace(",", "").upper().split() if token}


def _allocate_targets(
    *,
    domain: str,
    entity_type: str,
    surfaces: set[str],
    target_pool: tuple[str, ...],
    task_key: str,
) -> dict[str, str]:
    """Deterministically allocate distinct in-partition targets within a task."""

    ordered_sources = sorted(
        surfaces, key=lambda value: canonicalize_surface_form(value).encode("utf-8")
    )
    if len(ordered_sources) > len(target_pool):
        raise FinanceV2PrefreezeError("entity substitution requires more targets than the pool has")
    start = _stable_index(domain, entity_type, task_key, modulo=len(target_pool))
    ordered_targets = tuple(target_pool[start:]) + tuple(target_pool[:start])
    mapping: dict[str, str] = {}
    used: set[str] = set()
    cursor = 0
    for source in ordered_sources:
        while ordered_targets[cursor] in used:
            cursor += 1
        mapping[source] = ordered_targets[cursor]
        used.add(ordered_targets[cursor])
        cursor += 1

    mismatch_surface = "TOTALLY DIFFERENT ENTITY OY"
    if mismatch_surface in mapping:
        other_targets = [target for source, target in mapping.items() if source != mismatch_surface]
        replacement = None
        for candidate in ordered_targets:
            if candidate in used:
                continue
            if all(
                not (_entity_tokens(candidate) & _entity_tokens(target)) for target in other_targets
            ):
                replacement = candidate
                break
        if replacement is None:
            raise FinanceV2PrefreezeError(
                "entity substitution cannot preserve a zero-overlap beneficiary mismatch"
            )
        used.remove(mapping[mismatch_surface])
        mapping[mismatch_surface] = replacement
        used.add(replacement)
    return mapping


def _legacy_base_in(value: str, entity_type: str) -> str | None:
    bases = sorted(LEGACY_ENTITY_SURFACES[entity_type], key=len, reverse=True)
    for base in bases:
        if base in value:
            return base
    return None


def _common_prefix_length(left: list[str], right: list[str]) -> int:
    count = 0
    for lval, rval in zip(left, right, strict=False):
        if lval != rval:
            break
        count += 1
    return count


def _legacy_partial_name_base(value: str) -> str | None:
    """Return the legacy base whose prefix relation must survive substitution."""

    value_tokens = value.upper().split()
    best: tuple[int, str] = (0, "")
    for base in LEGACY_ENTITY_SURFACES["legal_name"]:
        overlap = _common_prefix_length(base.upper().split(), value_tokens)
        if overlap > best[0]:
            best = (overlap, base)
    return best[1] if best[0] else None


def _transformed_partial_name(value: str, base: str, target: str) -> str:
    """Preserve the generated token-overlap relation under entity substitution."""

    value_tokens = value.upper().split()
    base_tokens = base.upper().split()
    target_tokens = target.split()
    overlap = _common_prefix_length(base_tokens, value_tokens)
    if overlap == 0:
        return target
    return " ".join(target_tokens[:overlap] + value_tokens[overlap:])


def _transform_entities(
    state: dict[str, Any],
    *,
    domain: str,
    role: str,
    construction: FinanceV2Construction,
    task_key: str,
) -> tuple[dict[str, list[str]], dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    """Replace entity instances with same-partition fixed-pool instances.

    Embedded legacy bases are substituted rather than flattened, preserving the
    generated token-overlap relation used by payment beneficiary repair. Whole
    unrecognized non-empty values at declared entity paths are replaced too,
    covering near-miss bank identifiers without leaving finance-v1 surfaces.
    """

    used: dict[str, list[str]] = {}
    assignments_by_type: dict[str, dict[str, str]] = {}
    provenance_by_type: dict[str, dict[str, str]] = {}
    for entity_type, paths in ENTITY_PATHS[domain].items():
        required: set[str] = set()
        values: list[tuple[tuple[str, ...], str]] = []
        for path in paths:
            value = _get_path(state, path)
            if not isinstance(value, str) or not value.strip():
                continue
            values.append((path, value))
            exact_base = _legacy_base_in(value, entity_type)
            partial_base = (
                _legacy_partial_name_base(value)
                if entity_type == "legal_name" and exact_base is None
                else None
            )
            if value == "X" and entity_type == "legal_name":
                # The finance-v1 FIELD_CORRUPTION marker is corrupted data, not
                # an entity instance. Replacing it would repair the exception.
                continue
            required.add(exact_base or partial_base or value)
        target_pool = getattr(construction.entity_partitions[entity_type], role)
        mapping = _allocate_targets(
            domain=domain,
            entity_type=entity_type,
            surfaces=required,
            target_pool=target_pool,
            task_key=task_key,
        )
        entity_used: set[str] = set()
        provenance: dict[str, str] = {}
        for path, value in values:
            base = _legacy_base_in(value, entity_type)
            partial_base = (
                _legacy_partial_name_base(value)
                if entity_type == "legal_name" and base is None
                else None
            )
            if value == "X" and entity_type == "legal_name":
                continue
            if base is not None:
                assigned_target = mapping[base]
                replacement = value.replace(base, assigned_target)
            elif partial_base is not None:
                assigned_target = mapping[partial_base]
                replacement = _transformed_partial_name(value, partial_base, assigned_target)
            else:
                assigned_target = mapping[value]
                replacement = assigned_target
            _set_path(state, path, replacement)
            entity_used.add(replacement)
            provenance[replacement] = assigned_target
        used[entity_type] = sorted(entity_used, key=lambda item: canonicalize_surface_form(item))
        assignments_by_type[entity_type] = dict(sorted(mapping.items()))
        provenance_by_type[entity_type] = dict(sorted(provenance.items()))
    return used, assignments_by_type, provenance_by_type


def _replace_references(value: Any, role: str) -> Any:
    prefix = REFERENCE_NAMESPACES[role]["prefix"]
    if isinstance(value, dict):
        return {key: _replace_references(item, role) for key, item in value.items()}
    if isinstance(value, list):
        return [_replace_references(item, role) for item in value]
    if isinstance(value, str):

        def replacement(match: re.Match[str]) -> str:
            digits = match.group(1)
            if role == "train":
                return f"{prefix}A{digits}"
            return f"{prefix}ZZ{digits}Q"

        return _REFERENCE_RE.sub(replacement, value)
    return value


def _template_text(family: str, domain: str) -> dict[str, str]:
    number = int(family.rsplit("-", 1)[1])
    leads = (
        "Operations extract",
        "Control-room note",
        "Ledger evidence packet",
        "Payment operations memo",
        "Settlement operations notice",
        "Reconciliation workpaper",
        "Exception queue abstract",
        "Treasury operations summary",
    )
    verbs = (
        "states",
        "records",
        "summarises",
        "presents",
        "carries",
        "reports",
        "enumerates",
        "describes",
    )
    lead = leads[number % len(leads)]
    verb = verbs[(number * 3 + 1) % len(verbs)]
    return {
        "template_family": family,
        "ledger_text": f"{lead} {verb} the ledger-side facts for this {domain} case.",
        "statement_text": (
            f"{lead} {verb} the external message or confirmation facts without "
            "adding a decision hint."
        ),
        "narrative_text": (
            f"{lead}: compare only the structured financial fields; this synthetic "
            f"family-{number:02d} wording is descriptive."
        ),
    }


def _instruction(domain: str) -> str:
    return {
        "reconciliation": (
            "Compare the ledger record and the counterparty statement. "
            "Classify the pair as MATCH or EXCEPTION. If EXCEPTION, name the "
            "exception type exactly."
        ),
        "payment_repair": (
            "An ISO 20022 payment instruction failed straight-through processing "
            "and landed in the exception/repair queue. Classify the exception "
            "signal exactly, decide whether automated repair is safe, and choose "
            "the repair verb."
        ),
        "settlement": (
            "Assess settlement risk for the FX trade. Decide MATCH (settle as "
            "normal), ESCALATE (route to a senior operator), or HITL (halt and "
            "route to a human). Report the exposure class and, if a signal "
            "applies, name the exception type exactly."
        ),
    }[domain]


def _gold_and_verifier(domain: str, state: dict[str, Any]) -> tuple[dict[str, Any], Any]:
    if domain == "reconciliation":
        return compute_reconciliation_verdict_from_state(state), verifier_reconciliation
    if domain == "payment_repair":
        return compute_repair_decision_from_state(state), verifier_payment_repair
    if domain == "settlement":
        return compute_settlement_verdict_from_state(state), verifier_settlement
    raise FinanceV2PrefreezeError(f"unsupported finance-v2 domain {domain!r}")


def transform_finance_v2_task(
    base: Task,
    *,
    suite_seed: int,
    role: str,
    task_index: int,
    construction: FinanceV2Construction,
) -> tuple[Task, dict[str, Any]]:
    """Transform one verifier-checked base case into a finance-v2 partition row."""

    if role not in ROLES:
        raise FinanceV2PrefreezeError(f"unknown finance-v2 partition role {role!r}")
    domain = construction.domain
    if base.domain != domain:
        raise FinanceV2PrefreezeError("base task domain does not match construction domain")
    task_key = f"{suite_seed}:{domain}:{role}:{task_index}"
    state = json.loads(json.dumps(base.initial_state, sort_keys=True))
    state = _replace_references(state, role)
    entity_surfaces, entity_assignments, entity_surface_provenance = _transform_entities(
        state,
        domain=domain,
        role=role,
        construction=construction,
        task_key=task_key,
    )
    family_pool = getattr(construction.template_partition, role)
    family = family_pool[_stable_index("template", domain, role, task_key, modulo=len(family_pool))]
    state["finance_v2_narrative"] = _template_text(family, domain)

    gold, verifier = _gold_and_verifier(domain, state)
    candidate = base.model_copy(
        update={
            "id": f"finance-v2:{domain}:{suite_seed}:{role}:{task_index}",
            "prompt": render_prompt(_instruction(domain), state, domain),
            "initial_state": state,
            "gold": gold,
            "seed": base.seed,
        },
        deep=True,
    )
    event_class = event_class_of(candidate)
    base_event_class = event_class_of(base)
    if event_class != base_event_class:
        raise FinanceV2PrefreezeError(
            f"finance-v2 transformation changed event class at {candidate.id}: "
            f"{base_event_class} -> {event_class}"
        )
    loss_severity = finance_v2_loss_severity(domain, event_class, candidate.initial_state)
    candidate = candidate.model_copy(update={"severity": loss_severity})
    candidate.signature = task_signature(candidate)
    if not verifier(candidate, dict(gold)):
        raise FinanceV2PrefreezeError(
            f"finance-v2 transformation altered verifier semantics at {candidate.id}"
        )
    severity_annotation = finance_v2_severity_annotation(
        domain, event_class, candidate.initial_state
    )
    metadata = {
        "schema": "lossbench.finance-v2-task-generation.v0-prefreeze",
        "task_id": candidate.id,
        "domain": domain,
        "suite_seed": suite_seed,
        "role": role,
        "task_index": task_index,
        "source_finance_v1_task_id": base.id,
        "source_finance_v1_seed": base.seed,
        "entity_surfaces": entity_surfaces,
        "entity_assignments": entity_assignments,
        "entity_surface_provenance": entity_surface_provenance,
        "template_family": family,
        "reference_namespace": dict(REFERENCE_NAMESPACES[role]),
        "construction_schema": construction.metadata["schema"],
        "construction_domain": domain,
        "severity_annotation": severity_annotation,
        "generation_boundary": (
            "zero-inference prefreeze machinery; not a registered suite, evaluation row, "
            "smoke run, freeze, or measurement verdict"
        ),
    }
    return candidate, metadata


def _source_seed(suite_seed: int, domain: str, role: str) -> int:
    payload = f"lossbench finance-v2 source\x00{suite_seed}\x00{domain}\x00{role}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def generate_finance_v2_partition_side(
    domain: str,
    *,
    suite_seed: int,
    role: str,
    n_tasks: int,
    construction: FinanceV2Construction | None = None,
) -> tuple[list[Task], list[dict[str, Any]]]:
    """Generate one train or eval side of a disjoint finance-v2 domain pair."""

    if n_tasks < 1:
        raise FinanceV2PrefreezeError("finance-v2 generation requires a positive task count")
    construction = construction or finance_v2_construction(domain)
    source_seed = _source_seed(suite_seed, domain, role)
    bases = generate_suite(domain, seed=source_seed, n_tasks=n_tasks)
    tasks: list[Task] = []
    metadata: list[dict[str, Any]] = []
    for index, base in enumerate(bases):
        task, row_metadata = transform_finance_v2_task(
            base,
            suite_seed=suite_seed,
            role=role,
            task_index=index,
            construction=construction,
        )
        tasks.append(task)
        metadata.append(row_metadata)
    return tasks, metadata


def generate_finance_v2_train_eval_pair(
    domain: str,
    *,
    suite_seed: int,
    n_tasks_per_role: int,
) -> dict[str, Any]:
    """Generate a paired disjoint train/eval domain build from pinned inputs."""

    construction = finance_v2_construction(domain)
    sides: dict[str, Any] = {}
    for role in ROLES:
        tasks, metadata = generate_finance_v2_partition_side(
            domain,
            suite_seed=suite_seed,
            role=role,
            n_tasks=n_tasks_per_role,
            construction=construction,
        )
        sides[role] = {"tasks": tasks, "generation_metadata": metadata}
    pinned = {
        "schema": GENERATION_SCHEMA_ID,
        "domain": domain,
        "suite_seed": suite_seed,
        "n_tasks_per_role": n_tasks_per_role,
        "source_seeds": {role: _source_seed(suite_seed, domain, role) for role in ROLES},
        "construction": construction.metadata,
        "reference_namespaces": REFERENCE_NAMESPACES,
    }
    pinned_sha256 = hashlib.sha256(canonical_json(pinned).encode("utf-8")).hexdigest()
    return {
        "schema": GENERATION_SCHEMA_ID,
        "domain": domain,
        "suite_seed": suite_seed,
        "n_tasks_per_role": n_tasks_per_role,
        "pinned_inputs": pinned,
        "pinned_inputs_sha256": pinned_sha256,
        "construction": construction,
        "sides": sides,
    }
