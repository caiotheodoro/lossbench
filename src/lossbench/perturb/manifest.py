"""Deterministic pre-inference manifest for the perturbation harness."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from lossbench.perturb.transforms import (
    PRESSURE_CLASSES,
    PRESSURE_OPTIONAL_FIELDS,
    PRESSURE_UNICODE,
    PRESSURE_WHITESPACE,
    TRANSFORM_IDS,
)

MANIFEST_SCHEMA = "lossbench.perturb-manifest.v1"


def transform_manifest() -> dict[str, Any]:
    """The transform inventory that must exist before perturbed inference.

    This manifest is code, not a measurement artifact. Pinning its hash in
    tests makes any post-freeze transform edit visible as a test failure;
    a deliberate change requires a new manifest version rather than silent
    mutation.
    """
    transforms = []
    for pressure_class in PRESSURE_CLASSES:
        transforms.append(
            {
                "pressure_class": pressure_class,
                "transform_id": TRANSFORM_IDS[pressure_class],
                "scope": _scope(pressure_class),
                "oracle_invariance_contract": _contract(pressure_class),
            }
        )
    return {
        "schema": MANIFEST_SCHEMA,
        "status": "frozen_before_any_perturbed_inference",
        "inference_included": False,
        "measurement_claim": "none; harness and exact oracle-invariance audit only",
        "transform_count": len(transforms),
        "transform_implementation_file": "src/lossbench/perturb/transforms.py",
        "transform_implementation_sha256": _transform_implementation_sha256(),
        "transforms": transforms,
    }


def canonical_manifest_json() -> str:
    """Canonical serialization used for the manifest hash."""
    return json.dumps(
        transform_manifest(), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )


def manifest_sha256() -> str:
    """SHA-256 of the canonical transform manifest."""
    return hashlib.sha256(canonical_manifest_json().encode("utf-8")).hexdigest()


def _transform_implementation_sha256() -> str:
    """Hash the transform implementation bytes the manifest freezes."""
    source = Path(__file__).with_name("transforms.py").read_bytes()
    return hashlib.sha256(source).hexdigest()


def _scope(pressure_class: str) -> str:
    if pressure_class == PRESSURE_WHITESPACE:
        return "prompt bytes only; input state and answer schema unchanged"
    if pressure_class == PRESSURE_UNICODE:
        return (
            "natural-language prompt prefix only; INPUT JSON and answer/schema "
            "suffix byte-preserved"
        )
    if pressure_class == PRESSURE_OPTIONAL_FIELDS:
        return (
            "omit one allowlisted nested input field per domain and re-render "
            "the exact same prompt version"
        )
    raise AssertionError(f"unregistered pressure class {pressure_class}")


def _contract(pressure_class: str) -> str:
    if pressure_class in (PRESSURE_WHITESPACE, PRESSURE_UNICODE):
        return "initial_state is unchanged, so every domain oracle computes on identical bytes"
    if pressure_class == PRESSURE_OPTIONAL_FIELDS:
        return (
            "the omitted field is absent from the verifier program for its domain; "
            "the audit nevertheless requires the unchanged gold object to verify exactly"
        )
    raise AssertionError(f"unregistered pressure class {pressure_class}")
