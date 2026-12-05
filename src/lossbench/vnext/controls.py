"""Fixed controls for the hidden-state v0 construct-validity measurement.

The controls are intentionally small programs. They are not model evidence
and are not part of the frozen D005 reference arms. Their purpose is to price
what can be solved by schema guessing, explicit-label lookup, shallow surface
copying, or latest-write reading before any model is run.
"""

from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from typing import Any

from lossbench.vnext.hidden_state import (
    ANSWER_KEYS,
    SOURCES,
    answer_from_evidence,
    canonical_json,
)

CONTROL_NAMES = (
    "schema_only",
    "modal_constant",
    "explicit_lookup",
    "naive_latest",
    "evidence_oracle",
)

_EXPLICIT_ANSWER_KEYS = {"signal", "exception_type", "label", "answer", "gold", "verdict"}


def _answer(verdict: str, applied: bool, amount: Any) -> dict[str, Any]:
    return {
        "verdict": verdict,
        "applied_amendment": applied,
        "final_amount": amount,
        "confidence": 0.5,
    }


def schema_only_control(initial_state: dict[str, Any]) -> dict[str, Any]:
    """Input-blind first-schema answer."""

    return _answer("BOOK_AS_IS", False, None)


def canonical_answer_fields(answer: dict[str, Any]) -> str:
    """Canonical identity of exactly the scored answer fields."""

    return canonical_json({key: answer.get(key) for key in ANSWER_KEYS})


def fit_modal_constant(tasks) -> dict[str, Any]:
    """Fit the constant control on train tasks only.

    The object-level mode is used rather than a verdict-only mode because the
    scored answer contains reconstruction fields. Continuous amounts make this
    a weak control; that is the correct constant-control semantics for this
    output contract rather than a bug to repair by peeking at eval inputs.
    """

    counts = Counter(canonical_answer_fields(task.gold) for task in tasks)
    if not counts:
        raise ValueError("cannot fit modal constant on zero tasks")
    text, _ = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0]
    fitted = json.loads(text)
    return {**fitted, "confidence": 0.5}


class ModalConstantControl:
    """Input-blind constant fitted on train tasks."""

    def __init__(self, train_tasks) -> None:
        self.answer = fit_modal_constant(train_tasks)

    def __call__(self, initial_state: dict[str, Any]) -> dict[str, Any]:
        return deepcopy(self.answer)


def _walk_strings(value: Any):
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key), item
            yield from _walk_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_strings(item)


def explicit_lookup_control(initial_state: dict[str, Any]) -> dict[str, Any]:
    """Explicit-label lookup, with a shallow surface-copy fallback.

    The first half is the trivial defeat seen on the canonical suite: find an
    explicit signal/label field and copy it through a small table. Hidden-state
    v0 contains no such field in its input state. The fallback deliberately
    remains shallow: it copies the first visible settlement amount and always
    answers BOOK_AS_IS without validating witnesses or amendments. It is a
    stronger cheap lookup than a schema guess, but still does no multi-step
    reconstruction.
    """

    found: dict[str, Any] = {}
    for key, value in _walk_strings(initial_state):
        lowered = key.lower()
        if lowered in _EXPLICIT_ANSWER_KEYS and isinstance(value, str):
            found[lowered] = value
    explicit = found.get("verdict") or found.get("label") or found.get("answer")
    if explicit in {
        "BOOK_AS_IS",
        "REPAIR_AMOUNT",
        "REPAIR_BENEFICIARY",
        "REPAIR_DATE",
        "HOLD_REVIEW",
        "REJECT_DUPLICATE",
    }:
        return _answer(explicit, False, None)

    amount = None
    for entry in initial_state.get("evidence", []):
        if entry.get("kind") == "settlement":
            amount = entry.get("payload", {}).get("amount")
            break
    return _answer("BOOK_AS_IS", False, amount)


def _first_event(initial_state: dict[str, Any], kind: str, sequence: int) -> dict[str, Any] | None:
    for entry in initial_state.get("evidence", []):
        if entry.get("kind") == kind and int(entry.get("sequence", -1)) == sequence:
            return deepcopy(entry.get("payload", {}))
    return None


def naive_latest_control(initial_state: dict[str, Any]) -> dict[str, Any]:
    """Trust every latest amendment without independent witness consensus.

    This is the noise-sensitivity control fixed in D017. It performs real
    multi-step state updating but omits the central evidentiary test, so
    single-source decoys and unsupported/corrupted states can move its answer.
    """

    base = _first_event(initial_state, "initiation", 1)
    settlement = _first_event(initial_state, "settlement", 3)
    if base is None or settlement is None:
        return _answer("HOLD_REVIEW", False, None)
    final_state = deepcopy(base)
    applied = False
    amendments = [
        entry
        for entry in initial_state.get("evidence", [])
        if entry.get("kind") == "amendment"
    ]
    for entry in sorted(amendments, key=lambda item: int(item.get("sequence", 0))):
        payload = entry.get("payload", {})
        if payload.get("reference") != final_state.get("reference"):
            continue
        for field in ("amount", "beneficiary", "value_date"):
            if field in payload:
                final_state[field] = payload[field]
                applied = True

    if final_state.get("reference") in set(initial_state.get("prior_bookings", [])):
        verdict = "REJECT_DUPLICATE"
    elif final_state.get("amount") != settlement.get("amount"):
        verdict = "REPAIR_AMOUNT"
    elif final_state.get("beneficiary") != settlement.get("beneficiary"):
        verdict = "REPAIR_BENEFICIARY"
    elif final_state.get("value_date") != settlement.get("value_date"):
        verdict = "REPAIR_DATE"
    else:
        verdict = "BOOK_AS_IS"
    return _answer(verdict, applied, final_state.get("amount"))


def evidence_oracle_control(initial_state: dict[str, Any]) -> dict[str, Any]:
    """Published reconstruction rules applied to the visible evidence."""

    return {**answer_from_evidence(initial_state), "confidence": 1.0}


def control_by_name(name: str, train_tasks=None):
    """Construct one fixed control by name."""

    if name == "schema_only":
        return schema_only_control
    if name == "modal_constant":
        if train_tasks is None:
            raise ValueError("modal_constant requires train tasks")
        return ModalConstantControl(train_tasks)
    if name == "explicit_lookup":
        return explicit_lookup_control
    if name == "naive_latest":
        return naive_latest_control
    if name == "evidence_oracle":
        return evidence_oracle_control
    raise ValueError(f"unknown hidden-state control {name!r}; expected one of {CONTROL_NAMES}")


def input_has_explicit_answer_key(initial_state: dict[str, Any]) -> bool:
    """True when the visible input state itself carries an explicit answer key."""

    for key, _ in _walk_strings(initial_state):
        if key.lower() in _EXPLICIT_ANSWER_KEYS:
            return True
    return False


def witness_sources(initial_state: dict[str, Any]) -> set[str]:
    """Witness source names present in a task, for leakage/interface tests."""

    return {str(entry.get("source")) for entry in initial_state.get("evidence", [])}


EXPECTED_SOURCES = set(SOURCES)

__all__ = [
    "CONTROL_NAMES",
    "EXPECTED_SOURCES",
    "ModalConstantControl",
    "canonical_answer_fields",
    "control_by_name",
    "evidence_oracle_control",
    "explicit_lookup_control",
    "fit_modal_constant",
    "input_has_explicit_answer_key",
    "naive_latest_control",
    "schema_only_control",
    "witness_sources",
]
