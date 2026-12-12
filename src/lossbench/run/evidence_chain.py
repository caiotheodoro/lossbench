"""Control-only hash-chained evidence primitives for synthetic fixtures.

This module implements byte-deterministic, append-only evidence-chain machinery
only. It does not attest endpoint execution, define run configuration, admit a
measurement artifact, or make any model/evidence-readiness claim.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any, cast

from lossbench.run.sharding import (
    SchemaValidationError,
    canonical_json_bytes,
    parse_strict_json_object,
    require_exact_int,
    require_safe_id,
    validate_json_value,
)
from lossbench.util.canonical import canonical_json
from lossbench.util.determinism import sha256_hex

CONTROL_ONLY_CHAIN_SCHEMA = "lossbench.run-evidence-chain-fixture.v0-control-only"
GENESIS_HASH = "0" * 64
_HASH_RE = re.compile(r"[0-9a-f]{64}\Z")
_EVENT_KEYS = frozenset({"index", "kind", "subject_id", "payload", "previous_hash"})
_CHAIN_KEYS = frozenset({"schema", "control_only", "head_hash", "event_count", "events"})
_SHARD_LINK_KEYS = frozenset({"artifact_sha256", "byte_length", "shard_id"})


class EvidenceChainError(ValueError):
    """A control-only evidence chain is malformed, incomplete, or contradictory."""


def _exact_int(value: Any, field: str, *, minimum: int | None = None) -> int:
    try:
        return require_exact_int(value, field, minimum=minimum)
    except SchemaValidationError as exc:
        raise EvidenceChainError(str(exc)) from exc


def _safe_id(value: Any, field: str) -> str:
    try:
        return require_safe_id(value, field)
    except SchemaValidationError as exc:
        raise EvidenceChainError(str(exc)) from exc


def _validated_json_object(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise EvidenceChainError(f"{field} must be a JSON object")
    try:
        validated = validate_json_value(value, path=field)
    except SchemaValidationError as exc:
        raise EvidenceChainError(str(exc)) from exc
    return cast(dict[str, Any], validated)


def _require_hash(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _HASH_RE.fullmatch(value):
        raise EvidenceChainError(f"{field} must be a lowercase SHA-256 hex string")
    return value


def _require_chain_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 128:
        raise EvidenceChainError(f"{field} must be nonempty text of at most 128 characters")
    if any(ord(character) < 32 or ord(character) == 127 for character in value):
        raise EvidenceChainError(f"{field} must not contain control characters")
    return value


def validate_event(raw: Any) -> dict[str, Any]:
    """Validate one exact control-only chain event object."""

    if not isinstance(raw, dict):
        raise EvidenceChainError("chain event must be a JSON object")
    keys = set(raw.keys())
    if keys != _EVENT_KEYS:
        missing = sorted(_EVENT_KEYS - keys)
        extra = sorted(keys - _EVENT_KEYS)
        raise EvidenceChainError(f"chain event keys mismatch: missing={missing}, extra={extra}")
    index = _exact_int(raw["index"], "event.index", minimum=0)
    kind = _require_chain_text(raw["kind"], "event.kind")
    subject_id = _safe_id(raw["subject_id"], "event.subject_id")
    previous_hash = _require_hash(raw["previous_hash"], "event.previous_hash")
    validated_payload = _validated_json_object(raw["payload"], "event.payload")
    return {
        "index": index,
        "kind": kind,
        "subject_id": subject_id,
        "payload": validated_payload,
        "previous_hash": previous_hash,
    }


def event_hash(event: Mapping[str, Any]) -> str:
    """Hash the exact canonical bytes of one validated event."""

    validated = validate_event(dict(event))
    return sha256_hex(canonical_json(validated).encode("utf-8"))


def empty_chain() -> dict[str, Any]:
    """Return the canonical empty control-only chain object."""

    return {
        "schema": CONTROL_ONLY_CHAIN_SCHEMA,
        "control_only": True,
        "head_hash": GENESIS_HASH,
        "event_count": 0,
        "events": [],
    }


def validate_chain(raw: Any) -> dict[str, Any]:
    """Validate the exact schema and every hash/link invariant of a chain."""

    if not isinstance(raw, dict):
        raise EvidenceChainError("evidence chain must be a JSON object")
    keys = set(raw.keys())
    if keys != _CHAIN_KEYS:
        missing = sorted(_CHAIN_KEYS - keys)
        extra = sorted(keys - _CHAIN_KEYS)
        raise EvidenceChainError(f"evidence chain keys mismatch: missing={missing}, extra={extra}")
    if raw["schema"] != CONTROL_ONLY_CHAIN_SCHEMA:
        raise EvidenceChainError("evidence chain schema mismatch")
    if raw["control_only"] is not True:
        raise EvidenceChainError("evidence chain control_only must be exactly true")
    event_count = _exact_int(raw["event_count"], "chain.event_count", minimum=0)
    events_raw = raw["events"]
    if not isinstance(events_raw, list):
        raise EvidenceChainError("chain.events must be a JSON array")
    if len(events_raw) != event_count:
        raise EvidenceChainError("chain.event_count does not equal len(events)")

    events: list[dict[str, Any]] = []
    previous = GENESIS_HASH
    for position, event_raw in enumerate(events_raw):
        event = validate_event(event_raw)
        if event["index"] != position:
            raise EvidenceChainError(
                f"chain event index {event['index']} does not equal position {position}"
            )
        if event["previous_hash"] != previous:
            raise EvidenceChainError(f"chain event {position} previous_hash link mismatch")
        events.append(event)
        previous = event_hash(event)
    head_hash = _require_hash(raw["head_hash"], "chain.head_hash")
    if head_hash != previous:
        raise EvidenceChainError("chain head_hash does not match the final event hash")
    normalized = {
        "schema": CONTROL_ONLY_CHAIN_SCHEMA,
        "control_only": True,
        "head_hash": head_hash,
        "event_count": event_count,
        "events": events,
    }
    try:
        validate_json_value(normalized, path="$")
    except SchemaValidationError as exc:
        raise EvidenceChainError(str(exc)) from exc
    return normalized


def _chain_object(events: list[dict[str, Any]]) -> dict[str, Any]:
    head = GENESIS_HASH if not events else event_hash(events[-1])
    return {
        "schema": CONTROL_ONLY_CHAIN_SCHEMA,
        "control_only": True,
        "head_hash": head,
        "event_count": len(events),
        "events": events,
    }


def append_event(
    chain: Mapping[str, Any], kind: str, subject_id: str, payload: Mapping[str, Any]
) -> dict[str, Any]:
    """Return a new chain with one event appended; the input is never mutated."""

    validated = validate_chain(dict(chain))
    events = [dict(event) for event in cast(list[dict[str, Any]], validated["events"])]
    event = validate_event(
        {
            "index": len(events),
            "kind": kind,
            "subject_id": subject_id,
            "payload": dict(payload),
            "previous_hash": cast(str, validated["head_hash"]),
        }
    )
    events.append(event)
    return validate_chain(_chain_object(events))


def build_chain(entries: Iterable[tuple[str, str, Mapping[str, Any]]]) -> dict[str, Any]:
    """Build a validated append-only chain from ordered synthetic entries."""

    chain = empty_chain()
    for entry in entries:
        if not isinstance(entry, tuple) or len(entry) != 3:
            raise EvidenceChainError(
                "chain entries must be exact (kind, subject_id, payload) tuples"
            )
        kind, subject_id, payload = entry
        chain = append_event(chain, kind, subject_id, payload)
    return chain


def verify_chain(chain: Mapping[str, Any]) -> None:
    """Fail closed unless every chain schema, index, and hash invariant holds."""

    validate_chain(dict(chain))


def chain_bytes(chain: Mapping[str, Any]) -> bytes:
    """Serialize a validated chain with deterministic byte reproduction."""

    return canonical_json_bytes(validate_chain(dict(chain)))


def parse_chain_bytes(data: bytes | str) -> dict[str, Any]:
    """Parse strict bounded bytes as a control-only evidence chain."""

    try:
        parsed = parse_strict_json_object(data, label="evidence chain")
    except SchemaValidationError as exc:
        raise EvidenceChainError(str(exc)) from exc
    return validate_chain(parsed)


def audit_fact_consistency(chain: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    """Detect exact duplicate and contradictory ``(kind, subject_id)`` facts.

    The audit is generic machinery: it does not decide which event kinds are
    semantically repeatable in any future run contract. It only exposes exact
    duplicates and mutually contradictory payloads for the same fact key.
    """

    validated = validate_chain(dict(chain))
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for event in cast(list[dict[str, Any]], validated["events"]):
        fact_key = (cast(str, event["kind"]), cast(str, event["subject_id"]))
        groups.setdefault(fact_key, []).append(event)
    defects: list[dict[str, Any]] = []
    for fact_key in sorted(groups):
        occurrences = groups[fact_key]
        if len(occurrences) <= 1:
            continue
        payloads = [canonical_json(event["payload"]) for event in occurrences]
        distinct = sorted(set(payloads))
        if len(distinct) < len(payloads):
            defects.append(
                {
                    "kind": "duplicate_fact",
                    "event_kind": fact_key[0],
                    "subject_id": fact_key[1],
                    "occurrences": len(payloads),
                    "detail": "identical payload repeated for the same fact key",
                }
            )
        if len(distinct) > 1:
            defects.append(
                {
                    "kind": "contradictory_fact",
                    "event_kind": fact_key[0],
                    "subject_id": fact_key[1],
                    "occurrences": len(payloads),
                    "detail": "different payloads occur for the same fact key",
                }
            )
    return tuple(defects)


def link_shard_artifact(
    chain: Mapping[str, Any], shard_id: str, artifact_bytes: bytes
) -> dict[str, Any]:
    """Append a control-only immutable shard byte hash link.

    This records hash linkage to local bytes only. It is not endpoint execution
    evidence and does not cryptographically attest an external system.
    """

    if type(artifact_bytes) is not bytes:
        raise EvidenceChainError("artifact_bytes must be exact bytes")
    shard = _safe_id(shard_id, "shard_id")
    payload = {
        "artifact_sha256": sha256_hex(artifact_bytes),
        "byte_length": len(artifact_bytes),
        "shard_id": shard,
    }
    return append_event(chain, "shard_written", shard, payload)


def verify_shard_artifact_link(
    chain: Mapping[str, Any], shard_id: str, artifact_bytes: bytes
) -> None:
    """Fail closed unless exactly one shard link matches the supplied bytes."""

    if type(artifact_bytes) is not bytes:
        raise EvidenceChainError("artifact_bytes must be exact bytes")
    shard = _safe_id(shard_id, "shard_id")
    validated = validate_chain(dict(chain))
    matches = [
        event
        for event in cast(list[dict[str, Any]], validated["events"])
        if event["kind"] == "shard_written" and event["subject_id"] == shard
    ]
    if len(matches) != 1:
        raise EvidenceChainError(
            f"expected exactly one shard_written link for {shard}, found {len(matches)}"
        )
    payload = matches[0]["payload"]
    if not isinstance(payload, dict) or set(payload) != _SHARD_LINK_KEYS:
        raise EvidenceChainError("shard_written payload does not have the exact control-only keys")
    if payload["shard_id"] != shard:
        raise EvidenceChainError("shard_written payload shard_id does not match its subject")
    if payload["artifact_sha256"] != sha256_hex(artifact_bytes):
        raise EvidenceChainError("shard artifact hash mismatch")
    byte_length = _exact_int(payload["byte_length"], "shard link byte_length", minimum=0)
    if byte_length != len(artifact_bytes):
        raise EvidenceChainError("shard artifact byte length mismatch")


__all__ = [
    "CONTROL_ONLY_CHAIN_SCHEMA",
    "GENESIS_HASH",
    "EvidenceChainError",
    "append_event",
    "audit_fact_consistency",
    "build_chain",
    "chain_bytes",
    "empty_chain",
    "event_hash",
    "link_shard_artifact",
    "parse_chain_bytes",
    "validate_chain",
    "validate_event",
    "verify_chain",
    "verify_shard_artifact_link",
]
