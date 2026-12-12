"""Strict JSON decoding for machine-read measurement evidence."""

from __future__ import annotations

import json
from typing import Any, NoReturn


class DuplicateKeyError(ValueError):
    """A JSON object repeated a key; provenance must not collapse ambiguously."""


def reject_json_constant(value: str) -> NoReturn:
    """Reject Python-json NaN/Infinity extensions as malformed JSON input."""

    raise ValueError(f"non-finite JSON constant {value} is not valid JSON")


def _object_without_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise DuplicateKeyError(f"duplicate JSON object key {key!r}")
        out[key] = value
    return out


def strict_json_loads(text: str) -> Any:
    """Parse JSON while rejecting duplicate object keys and non-JSON constants.

    Python's default parser silently keeps the last duplicate key. That is a
    provenance-laundering differential on measurement artifacts, so admission
    surfaces use this parser instead.
    """

    return json.loads(
        text,
        object_pairs_hook=_object_without_duplicates,
        parse_constant=reject_json_constant,
    )


def strict_json_object(text: str, *, label: str = "JSON document") -> dict[str, Any]:
    """Parse a strict JSON document that must be an object."""

    value = strict_json_loads(text)
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return value


__all__ = [
    "DuplicateKeyError",
    "reject_json_constant",
    "strict_json_loads",
    "strict_json_object",
]
