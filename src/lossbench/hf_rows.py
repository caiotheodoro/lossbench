"""Input-shape adapter for rows materialized by Hugging Face ``datasets``.

The canonical export is raw JSONL.  The Hugging Face JSON loader stores rows in
Arrow, whose schema unification can materialize absent optional or cross-domain
keys as null and whose timestamp inference can materialize date-looking strings
as date/datetime objects.  This module converts that documented consumer shape
back to the shape produced by one JSON decode of the raw export.

It is deliberately not a general repair or validation layer: non-mapping input
fails closed, malformed non-null values are left for ``Task`` validation and the
domain verifier contract, and semantic nulls exported by the generator are
preserved.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime
from typing import Any


def _is_semantic_null(path: tuple[str, ...]) -> bool:
    """True for nulls that occur in genuine raw exported rows."""
    if path == ("initial_state", "statement"):
        return True
    return len(path) == 2 and path[0] == "gold" and path[1] == "exception_type"


def _normalize_scalar(value: Any) -> Any:
    # datetime must be tested first because datetime is a date subclass.  The
    # exported finance-v1 fields are calendar dates; Arrow timestamp inference
    # materializes them at midnight.  Keep the exact date part rather than
    # introducing a datetime string that differs from the raw JSONL value.
    if isinstance(value, datetime):
        if (value.hour, value.minute, value.second, value.microsecond) == (0, 0, 0, 0):
            return value.date().isoformat()
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return value


def _normalize_value(value: Any, path: tuple[str, ...]) -> Any:
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, child in value.items():
            if not isinstance(key, str):
                raise TypeError(f"HF row object key at {path or ('<root>',)} is not a string")
            child_path = (*path, key)
            if child is None and not _is_semantic_null(child_path):
                continue
            out[key] = _normalize_value(child, child_path)
        return out
    if isinstance(value, list):
        return [_normalize_value(child, path) for child in value]
    if isinstance(value, tuple):
        return [_normalize_value(child, path) for child in value]
    return _normalize_scalar(value)


def normalize_hf_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Return a raw-JSON-shaped copy of one HF/Arrow-materialized task row.

    Null-valued mapping keys are schema-unification artifacts and are removed
    recursively, except the two nulls that are meaningful in raw exported rows:
    reconciliation ``initial_state.statement`` and nullable ``gold.exception_type``.
    Date and midnight timestamp values are converted back to ISO calendar-date
    strings.  The input row is not mutated.

    Raises:
        TypeError: if ``row`` is not a mapping or an object key is not a string.
    """
    if not isinstance(row, Mapping):
        raise TypeError("HF row must be a mapping object")
    normalized = _normalize_value(row, ())
    if not isinstance(normalized, dict):
        raise TypeError("HF row must normalize to a dictionary")
    # ``statement`` is semantically nullable only for reconciliation.  In a
    # cross-domain Arrow schema it is also a unioned null key on payment and
    # settlement rows, where it is representation noise rather than input data.
    initial_state = normalized.get("initial_state")
    if (
        normalized.get("domain") != "reconciliation"
        and isinstance(initial_state, dict)
        and initial_state.get("statement") is None
    ):
        initial_state.pop("statement", None)
    return normalized
