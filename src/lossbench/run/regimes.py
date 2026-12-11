"""Run task-regime and harness provenance stamps.

The frozen eval harness cannot carry these stamps. New runs therefore stamp
this module's metadata at every artifact boundary; immutable historical
artifacts remain under-stamped legacy evidence and are never rewritten.
"""

from __future__ import annotations

from typing import Any, Literal

from lossbench.eval.oracle_free_harness import (
    HARNESS_ID as ORACLE_FREE_HARNESS_ID,
)
from lossbench.eval.oracle_free_harness import (
    REGIME_SCHEMA_RECOVERY,
    REGIME_SINGLE_SHOT,
    harness_metadata,
)

RUN_REGIME_SCHEMA = "lossbench-run-regime-v1"

HARNESS_ORACLE_FREE: Literal["oracle-free"] = "oracle-free"
HARNESS_LEGACY_FROZEN: Literal["legacy-frozen"] = "legacy-frozen"
HarnessSelection = Literal["oracle-free", "legacy-frozen"]

LEGACY_HARNESS_ID = "lossbench.eval.harness"
LEGACY_HARNESS_REVISION = "frozen-hsr-r45"
LEGACY_HARNESS_VERSION = f"{LEGACY_HARNESS_ID}.{LEGACY_HARNESS_REVISION}"

REGIME_LEGACY_SINGLE_SHOT = "legacy_single_shot"
REGIME_LEGACY_ORACLE_CONTAMINATED_RETRY = "legacy_oracle_contaminated_retry"

REGIME_STAMP_KEYS = (
    "regime_schema",
    "harness_id",
    "harness_revision",
    "harness_version",
    "max_steps",
    "task_regime",
    "feedback_scope",
    "oracle_feedback",
    "pass1_eligible",
    "headline_eligible",
    "measurement_status",
)


def _require_exact_max_steps(max_steps: int) -> int:
    if isinstance(max_steps, bool) or not isinstance(max_steps, int):
        raise TypeError("max_steps must be an exact integer")
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")
    return max_steps


def oracle_free_run_metadata(max_steps: int) -> dict[str, Any]:
    """Stamp for a new measurement run under ``lossbench.eval.oracle-free.v1``."""

    _require_exact_max_steps(max_steps)
    meta = harness_metadata(max_steps)
    single_shot = meta["task_regime"] == REGIME_SINGLE_SHOT
    return {
        "regime_schema": RUN_REGIME_SCHEMA,
        **meta,
        "pass1_eligible": single_shot,
        "headline_eligible": single_shot,
        "measurement_status": "current",
    }


def legacy_frozen_run_metadata(max_steps: int) -> dict[str, Any]:
    """Stamp for an explicit re-score/replay of frozen-harness completions.

    A one-call frozen run had no retry feedback, but it still predates the
    regime-stamp contract and is not eligible for a current pass@1 or headline
    claim. A multi-step frozen run was additionally oracle-contaminated.
    """

    _require_exact_max_steps(max_steps)
    single_step = max_steps == 1
    return {
        "regime_schema": RUN_REGIME_SCHEMA,
        "harness_id": LEGACY_HARNESS_ID,
        "harness_revision": LEGACY_HARNESS_REVISION,
        "harness_version": LEGACY_HARNESS_VERSION,
        "max_steps": max_steps,
        "task_regime": (
            REGIME_LEGACY_SINGLE_SHOT
            if single_step
            else REGIME_LEGACY_ORACLE_CONTAMINATED_RETRY
        ),
        "feedback_scope": (
            "none_executed_legacy_understamped"
            if single_step
            else "domain_verifier_verdict"
        ),
        "oracle_feedback": not single_step,
        "pass1_eligible": False,
        "headline_eligible": False,
        "measurement_status": "legacy_understamped_replay",
    }


def regime_values_match(
    actual: dict[str, Any], expected: dict[str, Any]
) -> bool:
    """Exact JSON type-plus-value equality for every regime stamp key."""

    return all(
        key in actual
        and type(actual[key]) is type(expected[key])
        and actual[key] == expected[key]
        for key in REGIME_STAMP_KEYS
    )


def nested_regime_key_paths(value: Any, path: tuple[str, ...] = ()) -> list[str]:
    """Return dotted paths of regime-looking keys below an object's top level.

    The stamp schema is deliberately flat. A nested occurrence is not a valid
    extension and must be rejected rather than interpreted as corroborating or
    conflicting provenance.
    """

    paths: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = (*path, str(key))
            if path and key in REGIME_STAMP_KEYS:
                paths.append(".".join(child_path))
            paths.extend(nested_regime_key_paths(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            child_path = (*path, str(index))
            paths.extend(nested_regime_key_paths(child, child_path))
    return paths


def reject_nested_regime_keys(obj: dict[str, Any], label: str) -> None:
    """Fail closed when a flat provenance object carries nested stamp keys."""

    paths = nested_regime_key_paths(obj)
    if paths:
        raise ValueError(
            f"{label} carries nested regime provenance keys outside the flat "
            f"schema: {', '.join(paths)}"
        )


def run_metadata_for_selection(
    selection: HarnessSelection, max_steps: int
) -> dict[str, Any]:
    if selection == HARNESS_ORACLE_FREE:
        return oracle_free_run_metadata(max_steps)
    if selection == HARNESS_LEGACY_FROZEN:
        return legacy_frozen_run_metadata(max_steps)
    raise ValueError(f"unknown harness selection {selection!r}")


def selection_for_harness_id(harness_id: Any) -> HarnessSelection | None:
    if harness_id == ORACLE_FREE_HARNESS_ID:
        return HARNESS_ORACLE_FREE
    if harness_id == LEGACY_HARNESS_ID:
        return HARNESS_LEGACY_FROZEN
    return None


__all__ = [
    "HARNESS_LEGACY_FROZEN",
    "HARNESS_ORACLE_FREE",
    "LEGACY_HARNESS_ID",
    "LEGACY_HARNESS_REVISION",
    "LEGACY_HARNESS_VERSION",
    "REGIME_LEGACY_ORACLE_CONTAMINATED_RETRY",
    "REGIME_LEGACY_SINGLE_SHOT",
    "REGIME_SCHEMA_RECOVERY",
    "REGIME_SINGLE_SHOT",
    "REGIME_STAMP_KEYS",
    "RUN_REGIME_SCHEMA",
    "HarnessSelection",
    "legacy_frozen_run_metadata",
    "nested_regime_key_paths",
    "oracle_free_run_metadata",
    "regime_values_match",
    "reject_nested_regime_keys",
    "run_metadata_for_selection",
    "selection_for_harness_id",
]
