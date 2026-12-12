"""Immutable canonical Hugging Face row-provenance artifact machinery.

This module has two deliberately separate halves:

* strict loading/validation of the committed immutable digest artifact used by
  runtime consumer admission; and
* pristine generation machinery used only by development-time reproducibility
  checks.

Runtime admission in :mod:`lossbench.hf_rows` uses only the first half.  The
generation half imports generator implementations lazily and is never called by
runtime admission.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from hashlib import sha256
from importlib import resources
from typing import Any

CANONICAL_TRAIN_SEED = 101
CANONICAL_EVAL_SEED = 7
CANONICAL_TRAIN_PER_DOMAIN = 500
CANONICAL_EVAL_PER_DOMAIN = 1000
CANONICAL_DOMAIN_ORDER = ("reconciliation", "payment_repair", "settlement")
CANONICAL_SPLIT_ORDER = ("train", "eval")
# The immutable committed digest artifact was generated under prompt version 2.
# That artifact is historical provenance and is not rewritten when a newer
# default prompt version exists. Pristine reproduction therefore pins version 2
# explicitly instead of rediscovering it from mutable process state.
CANONICAL_HF_PROMPT_VERSION = 2

ARTIFACT_SCHEMA_VERSION = "lossbench-canonical-hf-digest-artifact-v1"
ARTIFACT_SUITE = "finance-v1"
ARTIFACT_RESOURCE = "canonical_finance_v1_digests.json"
_OBJECT_DIGEST_ALGORITHM = (
    "sha256 of json.dumps(decoded row, sort_keys=True, separators=(',', ':'), "
    "ensure_ascii=False, allow_nan=False)"
)
_RAW_DIGEST_ALGORITHM = "sha256 of the exact exported row bytes including LF"
_HEX64 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class CanonicalRowProof:
    """One immutable canonical-row proof entry."""

    position: int
    task_id: str
    domain: str
    canonical_object_sha256: str
    raw_jsonl_sha256: str


@dataclass(frozen=True)
class CanonicalSplitProof:
    """The immutable proof entries for one complete canonical split."""

    split: str
    seed: int
    tasks_per_domain: int
    row_count: int
    rows: tuple[CanonicalRowProof, ...]


@dataclass(frozen=True)
class CanonicalArtifact:
    """A fully validated immutable canonical-provenance artifact."""

    schema_version: str
    suite: str
    domain_order: tuple[str, ...]
    canonical_object_digest_algorithm: str
    raw_jsonl_digest_algorithm: str
    splits: tuple[CanonicalSplitProof, ...]


def canonical_object_sha256(row: dict[str, Any]) -> str:
    """Digest a decoded canonical JSON object with deterministic encoding."""
    encoded = json.dumps(
        row,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def split_parameters(split: str) -> tuple[int, int]:
    """Return the governed seed/per-domain count for an exact split name."""
    if split == "eval":
        return CANONICAL_EVAL_SEED, CANONICAL_EVAL_PER_DOMAIN
    if split == "train":
        return CANONICAL_TRAIN_SEED, CANONICAL_TRAIN_PER_DOMAIN
    raise ValueError("split must be exactly 'eval' or 'train' for canonical finance-v1 admission")


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-JSON constant in canonical artifact: {value}")


def _object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON object key in canonical artifact: {key!r}")
        out[key] = value
    return out


def strict_json_object(data: bytes) -> dict[str, Any]:
    """Parse a JSON object byte string while rejecting duplicate keys.

    Python's default JSON parser silently keeps the last duplicate object key.
    That lossy behavior is outside this artifact contract, so duplicates fail
    closed at every nesting level before any schema validation occurs.
    """
    try:
        parsed = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_object_without_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"canonical artifact is not strict JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("canonical artifact root must be a JSON object")
    return parsed


def _exact_keys(mapping: dict[str, Any], expected: set[str], label: str) -> None:
    if set(mapping) != expected:
        missing = sorted(expected - set(mapping))
        extra = sorted(set(mapping) - expected)
        raise ValueError(f"{label} keys differ from canonical artifact schema: {missing=} {extra=}")


def _type_is(value: Any, expected: type) -> bool:
    return type(value) is expected


def _require_string(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string in canonical artifact")
    return value


def _require_exact_string(value: Any, expected: str, label: str) -> None:
    if value != expected or not isinstance(value, str):
        raise ValueError(f"{label} must be exactly {expected!r} in canonical artifact")


def _require_int(value: Any, label: str) -> int:
    if not _type_is(value, int) or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer in canonical artifact")
    return value


def _require_hex64(value: Any, label: str) -> str:
    if not isinstance(value, str) or _HEX64.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256 hex digest")
    return value


def _parse_split(value: Any, expected_split: str) -> CanonicalSplitProof:
    label = f"canonical artifact {expected_split} split"
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    _exact_keys(
        value,
        {"split", "seed", "tasks_per_domain", "row_count", "rows"},
        label,
    )
    _require_exact_string(value["split"], expected_split, f"{label}.split")
    expected_seed, expected_per_domain = split_parameters(expected_split)
    seed = _require_int(value["seed"], f"{label}.seed")
    per_domain = _require_int(value["tasks_per_domain"], f"{label}.tasks_per_domain")
    row_count = _require_int(value["row_count"], f"{label}.row_count")
    if seed != expected_seed:
        raise ValueError(f"{label}.seed differs from the governed canonical seed")
    if per_domain != expected_per_domain:
        raise ValueError(f"{label}.tasks_per_domain differs from the governed count")
    expected_count = per_domain * len(CANONICAL_DOMAIN_ORDER)
    if row_count != expected_count:
        raise ValueError(f"{label}.row_count differs from domains times per-domain count")

    rows_value = value["rows"]
    if not isinstance(rows_value, list):
        raise ValueError(f"{label}.rows must be a list")
    if len(rows_value) != row_count:
        raise ValueError(f"{label}.rows length differs from row_count")

    rows: list[CanonicalRowProof] = []
    ids: set[str] = set()
    object_digests: set[str] = set()
    raw_digests: set[str] = set()
    for position, row_value in enumerate(rows_value):
        row_label = f"{label}.rows[{position}]"
        if not isinstance(row_value, dict):
            raise ValueError(f"{row_label} must be an object")
        _exact_keys(
            row_value,
            {
                "position",
                "id",
                "domain",
                "canonical_object_sha256",
                "raw_jsonl_sha256",
            },
            row_label,
        )
        row_position = _require_int(row_value["position"], f"{row_label}.position")
        if row_position != position:
            raise ValueError(f"{row_label}.position is not the exact deterministic row position")
        task_id = _require_string(row_value["id"], f"{row_label}.id")
        if not task_id:
            raise ValueError(f"{row_label}.id must be nonempty")
        domain = _require_string(row_value["domain"], f"{row_label}.domain")
        expected_domain = CANONICAL_DOMAIN_ORDER[position // per_domain]
        if domain != expected_domain:
            raise ValueError(
                f"{row_label}.domain is {domain!r}, not ordered domain {expected_domain!r}"
            )
        object_digest = _require_hex64(
            row_value["canonical_object_sha256"], f"{row_label}.canonical_object_sha256"
        )
        raw_digest = _require_hex64(row_value["raw_jsonl_sha256"], f"{row_label}.raw_jsonl_sha256")
        if task_id in ids:
            raise ValueError(f"duplicate task id in canonical artifact: {task_id!r}")
        if object_digest in object_digests:
            raise ValueError("duplicate canonical object digest in canonical artifact")
        if raw_digest in raw_digests:
            raise ValueError("duplicate raw JSONL digest in canonical artifact")
        ids.add(task_id)
        object_digests.add(object_digest)
        raw_digests.add(raw_digest)
        rows.append(
            CanonicalRowProof(
                position=position,
                task_id=task_id,
                domain=domain,
                canonical_object_sha256=object_digest,
                raw_jsonl_sha256=raw_digest,
            )
        )
    return CanonicalSplitProof(
        split=expected_split,
        seed=seed,
        tasks_per_domain=per_domain,
        row_count=row_count,
        rows=tuple(rows),
    )


def parse_canonical_artifact_bytes(data: bytes) -> CanonicalArtifact:
    """Strictly parse and validate immutable canonical artifact bytes.

    This validator is schema machinery.  It does not accept a caller-selected
    path or hash and does not mutate global state; runtime admission supplies
    only the bytes of the package's governed immutable resource.
    """
    if not isinstance(data, bytes):
        raise TypeError("canonical artifact bytes must be bytes")
    doc = strict_json_object(data)
    _exact_keys(
        doc,
        {
            "schema_version",
            "suite",
            "domain_order",
            "canonical_object_digest_algorithm",
            "raw_jsonl_digest_algorithm",
            "splits",
        },
        "canonical artifact root",
    )
    _require_exact_string(doc["schema_version"], ARTIFACT_SCHEMA_VERSION, "schema_version")
    _require_exact_string(doc["suite"], ARTIFACT_SUITE, "suite")
    _require_exact_string(
        doc["canonical_object_digest_algorithm"],
        _OBJECT_DIGEST_ALGORITHM,
        "canonical_object_digest_algorithm",
    )
    _require_exact_string(
        doc["raw_jsonl_digest_algorithm"], _RAW_DIGEST_ALGORITHM, "raw_jsonl_digest_algorithm"
    )

    domain_order = doc["domain_order"]
    if not isinstance(domain_order, list) or not all(
        isinstance(item, str) for item in domain_order
    ):
        raise ValueError("canonical artifact domain_order must be a list of strings")
    if tuple(domain_order) != CANONICAL_DOMAIN_ORDER:
        raise ValueError("canonical artifact domain_order differs from the governed order")

    splits_value = doc["splits"]
    if not isinstance(splits_value, list):
        raise ValueError("canonical artifact splits must be a list")
    if len(splits_value) != len(CANONICAL_SPLIT_ORDER):
        raise ValueError("canonical artifact must contain exactly the train and eval split objects")
    splits = tuple(
        _parse_split(split_value, expected)
        for split_value, expected in zip(splits_value, CANONICAL_SPLIT_ORDER, strict=True)
    )
    return CanonicalArtifact(
        schema_version=ARTIFACT_SCHEMA_VERSION,
        suite=ARTIFACT_SUITE,
        domain_order=CANONICAL_DOMAIN_ORDER,
        canonical_object_digest_algorithm=_OBJECT_DIGEST_ALGORITHM,
        raw_jsonl_digest_algorithm=_RAW_DIGEST_ALGORITHM,
        splits=splits,
    )


def immutable_artifact_bytes() -> bytes:
    """Read the package's one governed immutable canonical artifact resource."""
    return resources.files("lossbench").joinpath("data").joinpath(ARTIFACT_RESOURCE).read_bytes()


def load_immutable_canonical_artifact() -> CanonicalArtifact:
    """Load and validate the package's immutable canonical artifact.

    There is intentionally no path, bytes, manifest, or hash parameter.  The
    artifact resource is part of the shipped package and is the only runtime
    provenance input.
    """
    return parse_canonical_artifact_bytes(immutable_artifact_bytes())


def split_proof(artifact: CanonicalArtifact, split: str) -> CanonicalSplitProof:
    """Return one validated split proof after exact split-name admission."""
    split_parameters(split)
    for candidate in artifact.splits:
        if candidate.split == split:
            return candidate
    raise ValueError(f"canonical artifact does not contain required split {split!r}")


def _pristine_domain_tasks_at_pinned_prompt(domain: str, *, seed: int, n_tasks: int):
    """Generate one domain through shipped implementation modules, not the registry.

    This function is validation machinery only.  Runtime admission never calls
    it.  Direct implementation imports make an in-process replacement of the
    public extension registry irrelevant even inside pristine proof generation.
    """
    if domain == "reconciliation":
        from lossbench.generate.reconciliation import (
            generate_suite_internal,
            verifier_reconciliation,
        )

        return generate_suite_internal(
            seed=seed,
            n_tasks=n_tasks,
            severity_mix=None,
            difficulty=(0.0, 1.0),
            verifier=verifier_reconciliation,
        )
    if domain == "payment_repair":
        from lossbench.generate.payment_repair import (
            generate_payment_repair_suite_internal,
            verifier_payment_repair,
        )

        return generate_payment_repair_suite_internal(
            seed=seed,
            n_tasks=n_tasks,
            severity_mix=None,
            difficulty=(0.0, 1.0),
            verifier=verifier_payment_repair,
        )
    if domain == "settlement":
        from lossbench.generate.settlement import (
            generate_settlement_suite_internal,
            verifier_settlement,
        )

        return generate_settlement_suite_internal(
            seed=seed,
            n_tasks=n_tasks,
            severity_mix=None,
            difficulty=(0.0, 1.0),
            verifier=verifier_settlement,
        )
    raise ValueError(f"unknown canonical finance-v1 domain {domain!r}")


def _pristine_domain_tasks(domain: str, *, seed: int, n_tasks: int):
    """Generate canonical-artifact rows under the artifact's pinned prompt version."""
    from lossbench.generate.prompt import pinned_prompt_version

    with pinned_prompt_version(CANONICAL_HF_PROMPT_VERSION):
        return _pristine_domain_tasks_at_pinned_prompt(domain, seed=seed, n_tasks=n_tasks)


def generate_canonical_artifact_document() -> dict[str, Any]:
    """Generate the canonical artifact document from pristine shipped source.

    This is reproducibility validation machinery only.  It does not contact an
    endpoint, publish anything, or measure a model.  The output deliberately
    contains no source-commit field: the artifact cannot self-reference the
    hash of the commit that contains it.
    """
    splits: list[dict[str, Any]] = []
    for split in CANONICAL_SPLIT_ORDER:
        seed, per_domain = split_parameters(split)
        rows: list[dict[str, Any]] = []
        object_digests: set[str] = set()
        raw_digests: set[str] = set()
        ids: set[str] = set()
        position = 0
        for domain in CANONICAL_DOMAIN_ORDER:
            for task in _pristine_domain_tasks(domain, seed=seed, n_tasks=per_domain):
                raw_line = task.model_dump_json(exclude={"signature"})
                decoded = json.loads(raw_line)
                if not isinstance(decoded, dict):
                    raise ValueError("pristine canonical generation produced a non-object row")
                object_digest = canonical_object_sha256(decoded)
                raw_digest = sha256((raw_line + "\n").encode("utf-8")).hexdigest()
                task_id = decoded.get("id")
                if not isinstance(task_id, str) or not task_id:
                    raise ValueError("pristine canonical generation produced a malformed task id")
                if decoded.get("domain") != domain:
                    raise ValueError("pristine canonical generation produced a domain mismatch")
                if task_id in ids or object_digest in object_digests or raw_digest in raw_digests:
                    raise ValueError("pristine canonical generation produced a duplicate row proof")
                ids.add(task_id)
                object_digests.add(object_digest)
                raw_digests.add(raw_digest)
                rows.append(
                    {
                        "position": position,
                        "id": task_id,
                        "domain": domain,
                        "canonical_object_sha256": object_digest,
                        "raw_jsonl_sha256": raw_digest,
                    }
                )
                position += 1
        splits.append(
            {
                "split": split,
                "seed": seed,
                "tasks_per_domain": per_domain,
                "row_count": len(rows),
                "rows": rows,
            }
        )
    return {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "suite": ARTIFACT_SUITE,
        "domain_order": list(CANONICAL_DOMAIN_ORDER),
        "canonical_object_digest_algorithm": _OBJECT_DIGEST_ALGORITHM,
        "raw_jsonl_digest_algorithm": _RAW_DIGEST_ALGORITHM,
        "splits": splits,
    }


def canonical_artifact_bytes() -> bytes:
    """Return deterministic pristine artifact bytes after strict self-validation."""
    encoded = (
        json.dumps(
            generate_canonical_artifact_document(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    parse_canonical_artifact_bytes(encoded)
    return encoded
