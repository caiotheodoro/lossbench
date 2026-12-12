"""Canonical-row admission for rows materialized by Hugging Face ``datasets``.

The canonical export is raw JSONL.  The Hugging Face JSON loader stores rows in
Arrow, whose schema unification can materialize absent optional, cross-domain,
or cross-variant keys as null and whose timestamp inference can materialize
calendar-date strings as date/datetime objects.  This module reverses exactly
those documented representation artifacts and then admits a row only when it is
identical to one canonical finance-v1 row regenerated from the publication
seed/domain-order/count contract.

This is deliberately not a general repair layer for arbitrary rows.  Provenance
is mandatory: callers must name the canonical split.  Row-level admission is
exact canonical-row membership, and :func:`validate_hf_rows` additionally
validates the complete ordered split sequence so missing, duplicate, reordered,
or extra rows fail closed.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, time
from functools import lru_cache
from hashlib import sha256
from typing import Any

CANONICAL_TRAIN_SEED = 101
CANONICAL_EVAL_SEED = 7
CANONICAL_TRAIN_PER_DOMAIN = 500
CANONICAL_EVAL_PER_DOMAIN = 1000
CANONICAL_DOMAIN_ORDER = ("reconciliation", "payment_repair", "settlement")

_TOP_KEYS = {
    "id",
    "domain",
    "prompt",
    "initial_state",
    "available_tools",
    "policy_id",
    "gold",
    "severity",
    "verifier",
    "cost_model_ref",
    "difficulty",
    "seed",
}
_SEVERITIES = {"LOW", "MEDIUM", "HIGH", "CRITICAL"}

_STATE_KEYS = {
    "reconciliation": {"ledger", "statement"},
    "payment_repair": {"payment", "exception_signal"},
    "settlement": {"trade", "settlement_signal"},
}
_OPTIONAL_STATE_KEYS = {"reconciliation": {"prior_bookings"}}
_ALL_STATE_KEYS = set.union(*_STATE_KEYS.values(), *_OPTIONAL_STATE_KEYS.values())

_GOLD_KEYS = {
    "reconciliation": {"verdict", "exception_type"},
    "payment_repair": {"verdict", "exception_type", "repair", "repair_safe"},
    "settlement": {"verdict", "exception_type", "exposure_class"},
}
_ALL_GOLD_KEYS = set.union(*_GOLD_KEYS.values())

_RECONCILIATION_ACCOUNT_KEYS = {
    "reference",
    "amount",
    "currency",
    "counterparty",
    "beneficiary",
    "value_date",
    "booking_date",
}
_PAYMENT_KEYS = {
    "reference",
    "amount",
    "currency",
    "debtor",
    "creditor",
    "debtor_name",
    "creditor_name",
    "value_date",
    "instruction_type",
}
_TRADE_KEYS = {
    "trade_id",
    "notional",
    "currency_pair",
    "value_date",
    "counterparty",
    "nostro",
    "booking_date",
    "counterparty_limit",
    "counterparty_exposure",
}

_PAYMENT_DETAIL_REQUIRED = {
    "RETURNED": {"reason"},
    "REJECTED": {"reason"},
    "DUPLICATE_ALERT": {"prior_reference", "match_score"},
    "AMOUNT_MISMATCH": {"source_amount"},
    "MISSING_FIELD": {"missing_field"},
    "BENEFICIARY_MISMATCH": {"source_creditor_name"},
    "VALUE_DATE": {"source_value_date"},
    "FRAUD_HOLD": {"watchlist_hit", "risk_score"},
}
_PAYMENT_DETAIL_OPTIONAL = {"MISSING_FIELD": {"source_creditor_name"}}
_ALL_PAYMENT_DETAIL_KEYS = set.union(*_PAYMENT_DETAIL_REQUIRED.values()) | {
    "source_creditor_name"
}

_SETTLEMENT_DETAIL_REQUIRED = {
    "ON_TIME": {"status", "confirmation_received", "expected_settlement"},
    "DELAYED": {"delay_days", "expected_settlement"},
    "MISSING_CONFIRMATION": {"days_missing", "confirmation_sender"},
    "LIMIT_BREACH": {"breach_amount", "limit", "exposure"},
    "COUNTERPARTY_MISMATCH": {"instruction_counterparty", "trade_counterparty"},
    "HERSTATT_EXPOSURE": {"pvp", "principal_legs", "window"},
}
_ALL_SETTLEMENT_DETAIL_KEYS = set.union(*_SETTLEMENT_DETAIL_REQUIRED.values())

_DATE_PATHS = {
    ("initial_state", "ledger", "value_date"),
    ("initial_state", "ledger", "booking_date"),
    ("initial_state", "statement", "value_date"),
    ("initial_state", "statement", "booking_date"),
    ("initial_state", "payment", "value_date"),
    ("initial_state", "exception_signal", "detail", "source_value_date"),
    ("initial_state", "trade", "value_date"),
    ("initial_state", "trade", "booking_date"),
    ("initial_state", "settlement_signal", "detail", "expected_settlement"),
}


@dataclass(frozen=True)
class _CanonicalEntry:
    task_id: str
    canonical_object_sha256: str
    raw_jsonl_sha256: str


def _canonical_object_digest(row: Mapping[str, Any]) -> str:
    """Digest a decoded JSON object with type-distinct deterministic encoding."""
    encoded = json.dumps(
        row,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def _split_parameters(split: str) -> tuple[int, int]:
    if split == "eval":
        return CANONICAL_EVAL_SEED, CANONICAL_EVAL_PER_DOMAIN
    if split == "train":
        return CANONICAL_TRAIN_SEED, CANONICAL_TRAIN_PER_DOMAIN
    raise ValueError("split must be exactly 'eval' or 'train' for canonical finance-v1 admission")


@lru_cache(maxsize=2)
def _canonical_entries(split: str) -> tuple[_CanonicalEntry, ...]:
    """Regenerate canonical raw JSONL row provenance for one published split."""
    seed, per_domain = _split_parameters(split)
    from lossbench.generate import generate_suite

    entries: list[_CanonicalEntry] = []
    object_digests: set[str] = set()
    for domain in CANONICAL_DOMAIN_ORDER:
        for task in generate_suite(domain, seed=seed, n_tasks=per_domain):
            raw_line = task.model_dump_json(exclude={"signature"})
            decoded = json.loads(raw_line)
            object_digest = _canonical_object_digest(decoded)
            if object_digest in object_digests:
                raise ValueError("canonical finance-v1 generation produced a duplicate row object")
            object_digests.add(object_digest)
            # The LF terminator is part of the byte serialization of every row
            # in the canonical JSONL export, including the final row.
            raw_digest = sha256((raw_line + "\n").encode("utf-8")).hexdigest()
            entries.append(
                _CanonicalEntry(
                    task_id=decoded["id"],
                    canonical_object_sha256=object_digest,
                    raw_jsonl_sha256=raw_digest,
                )
            )
    return tuple(entries)


@lru_cache(maxsize=2)
def _canonical_object_digest_set(split: str) -> frozenset[str]:
    _split_parameters(split)
    return frozenset(entry.canonical_object_sha256 for entry in _canonical_entries(split))


def canonical_hf_manifest(split: str) -> dict[str, Any]:
    """Return canonical row provenance for one full-size finance-v1 split.

    The manifest is regenerated, not transcribed: each entry links a digest of
    the decoded canonical object to the SHA-256 of the exact canonical JSONL row
    bytes (including the row's LF terminator).  It contains no task payload text.
    """
    seed, per_domain = _split_parameters(split)
    entries = _canonical_entries(split)
    return {
        "schema_version": "lossbench-canonical-hf-row-manifest-v1",
        "split": split,
        "seed": seed,
        "tasks_per_domain": per_domain,
        "domain_order": list(CANONICAL_DOMAIN_ORDER),
        "row_count": len(entries),
        "canonical_object_digest": (
            "sha256 of json.dumps(decoded row, sort_keys=True, separators=(',', ':'), "
            "ensure_ascii=False, allow_nan=False)"
        ),
        "raw_jsonl_digest": "sha256 of the exact exported row bytes including LF",
        "rows": [
            {
                "id": entry.task_id,
                "canonical_object_sha256": entry.canonical_object_sha256,
                "raw_jsonl_sha256": entry.raw_jsonl_sha256,
            }
            for entry in entries
        ],
    }


def _detail_path(domain: str, key: str) -> tuple[str, ...]:
    signal_key = "exception_signal" if domain == "payment_repair" else "settlement_signal"
    return ("initial_state", signal_key, "detail", key)


def _signal(row: Mapping[str, Any], domain: str) -> str | None:
    initial_state = row.get("initial_state")
    if not isinstance(initial_state, Mapping):
        return None
    signal_key = "exception_signal" if domain == "payment_repair" else "settlement_signal"
    signal_state = initial_state.get(signal_key)
    if not isinstance(signal_state, Mapping):
        return None
    signal = signal_state.get("signal")
    return signal if isinstance(signal, str) else None


def _null_artifact_paths(row: Mapping[str, Any], domain: str) -> set[tuple[str, ...]]:
    """Exact paths whose nulls are documented Arrow representation artifacts."""
    paths: set[tuple[str, ...]] = {
        ("initial_state", key)
        for key in _ALL_STATE_KEYS - _STATE_KEYS[domain] - _OPTIONAL_STATE_KEYS.get(domain, set())
    }
    paths.update(
        ("gold", key) for key in _ALL_GOLD_KEYS - _GOLD_KEYS[domain]
    )

    if domain == "reconciliation":
        # Schema unification materializes an absent optional list as null.  Raw
        # explicit null is indistinguishable after Arrow, a limitation stated in
        # D072; exact canonical admission is the boundary that makes this safe
        # for supported canonical rows.
        paths.add(("initial_state", "prior_bookings"))
        return paths

    if domain == "payment_repair":
        signal = _signal(row, domain)
        required = set(_PAYMENT_DETAIL_REQUIRED.get(signal or "", set()))
        optional = set(_PAYMENT_DETAIL_OPTIONAL.get(signal or "", set()))
        if signal == "MISSING_FIELD":
            initial_state = row.get("initial_state")
            exception = (
                initial_state.get("exception_signal")
                if isinstance(initial_state, Mapping)
                else None
            )
            detail = exception.get("detail") if isinstance(exception, Mapping) else None
            if isinstance(detail, Mapping) and detail.get("missing_field") == "creditor_name":
                # For this variant instance source_creditor_name is required,
                # not merely optional: nulling it is corruption, not an Arrow
                # absent-key artifact.
                required.add("source_creditor_name")
                optional.discard("source_creditor_name")
        allowed = required | optional
        paths.update(
            _detail_path(domain, key) for key in _ALL_PAYMENT_DETAIL_KEYS - allowed
        )
        paths.update(_detail_path(domain, key) for key in optional)
        return paths

    signal = _signal(row, domain)
    required = _SETTLEMENT_DETAIL_REQUIRED.get(signal or "", set())
    paths.update(
        _detail_path(domain, key) for key in _ALL_SETTLEMENT_DETAIL_KEYS - required
    )
    return paths


def _date_scalar(value: Any, path: tuple[str, ...]) -> Any:
    if path not in _DATE_PATHS:
        return value
    if isinstance(value, datetime):
        midnight = time(0, 0, 0, 0)
        if value.tzinfo is None and value.time() == midnight:
            return value.date().isoformat()
        raise TypeError(f"non-midnight or timezone-aware timestamp at canonical date path {path}")
    if isinstance(value, date):
        return value.isoformat()
    return value


def _normalize_value(
    value: Any,
    path: tuple[str, ...],
    null_artifacts: set[tuple[str, ...]],
) -> Any:
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, child in value.items():
            if not isinstance(key, str):
                raise TypeError(f"HF row object key at {path or ('<root>',)} is not a string")
            child_path = (*path, key)
            if child is None and child_path in null_artifacts:
                continue
            out[key] = _normalize_value(child, child_path, null_artifacts)
        return out
    if isinstance(value, list):
        return [_normalize_value(child, path, null_artifacts) for child in value]
    if isinstance(value, tuple):
        raise TypeError(
            f"tuple input at {path or ('<root>',)} is outside the JSON/Arrow row contract"
        )
    return _date_scalar(value, path)


def _type_is(value: Any, expected: type) -> bool:
    # isinstance(True, int) is true in Python, but bool is never the documented
    # integer or float type in the canonical row contract.
    return type(value) is expected


def _require_keys(mapping: Mapping[str, Any], expected: set[str], label: str) -> None:
    if set(mapping) != expected:
        missing = sorted(expected - set(mapping))
        extra = sorted(set(mapping) - expected)
        raise ValueError(f"{label} keys differ from the canonical contract: {missing=} {extra=}")


def _require_string(value: Any, label: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string in a canonical row")


def _require_int(value: Any, label: str) -> None:
    if not _type_is(value, int):
        raise TypeError(f"{label} must be an integer in a canonical row")


def _require_float(value: Any, label: str) -> None:
    if not _type_is(value, float) or not math.isfinite(value):
        raise TypeError(f"{label} must be a finite float in a canonical row")


def _require_bool(value: Any, label: str) -> None:
    if not _type_is(value, bool):
        raise TypeError(f"{label} must be a boolean in a canonical row")


def _validate_reconciliation_state(state: Mapping[str, Any]) -> None:
    expected = _STATE_KEYS["reconciliation"] | (
        {"prior_bookings"} if "prior_bookings" in state else set()
    )
    _require_keys(state, expected, "reconciliation initial_state")
    ledger = state.get("ledger")
    if not isinstance(ledger, Mapping):
        raise TypeError("reconciliation ledger must be an object")
    _require_keys(ledger, _RECONCILIATION_ACCOUNT_KEYS, "reconciliation ledger")
    for key, value in ledger.items():
        _require_string(value, f"reconciliation ledger.{key}")

    statement = state.get("statement")
    if statement is not None:
        if not isinstance(statement, Mapping):
            raise TypeError("reconciliation statement must be an object or null")
        _require_keys(statement, _RECONCILIATION_ACCOUNT_KEYS, "reconciliation statement")
        for key, value in statement.items():
            _require_string(value, f"reconciliation statement.{key}")

    if "prior_bookings" in state:
        prior = state["prior_bookings"]
        if not isinstance(prior, list) or not all(isinstance(item, str) for item in prior):
            raise TypeError("reconciliation prior_bookings must be a list of strings when present")


def _validate_payment_state(state: Mapping[str, Any]) -> None:
    _require_keys(state, _STATE_KEYS["payment_repair"], "payment initial_state")
    payment = state.get("payment")
    if not isinstance(payment, Mapping):
        raise TypeError("payment must be an object")
    _require_keys(payment, _PAYMENT_KEYS, "payment")
    for key, value in payment.items():
        _require_string(value, f"payment.{key}")

    exception = state.get("exception_signal")
    if not isinstance(exception, Mapping):
        raise TypeError("exception_signal must be an object")
    _require_keys(exception, {"signal", "detail"}, "exception_signal")
    signal = exception["signal"]
    _require_string(signal, "exception_signal.signal")
    required = _PAYMENT_DETAIL_REQUIRED.get(signal)
    if required is None:
        raise ValueError("exception_signal.signal is not a canonical payment variant")
    detail = exception["detail"]
    if not isinstance(detail, Mapping):
        raise TypeError("exception_signal.detail must be an object")
    required = set(required)
    optional = set(_PAYMENT_DETAIL_OPTIONAL.get(signal, set()))
    if signal == "MISSING_FIELD":
        missing_field = detail.get("missing_field")
        if missing_field == "creditor_name":
            required.add("source_creditor_name")
            optional.discard("source_creditor_name")
        elif missing_field == "instruction_type":
            optional.discard("source_creditor_name")
    expected = required | optional
    _require_keys(detail, expected, "payment detail")
    for key in required | optional:
        if key not in detail:
            continue
        value = detail[key]
        if key == "match_score":
            _require_float(value, f"payment detail.{key}")
        elif key == "risk_score":
            _require_int(value, f"payment detail.{key}")
        else:
            _require_string(value, f"payment detail.{key}")


def _validate_settlement_state(state: Mapping[str, Any]) -> None:
    _require_keys(state, _STATE_KEYS["settlement"], "settlement initial_state")
    trade = state.get("trade")
    if not isinstance(trade, Mapping):
        raise TypeError("trade must be an object")
    _require_keys(trade, _TRADE_KEYS, "trade")
    for key, value in trade.items():
        _require_string(value, f"trade.{key}")

    signal_state = state.get("settlement_signal")
    if not isinstance(signal_state, Mapping):
        raise TypeError("settlement_signal must be an object")
    _require_keys(signal_state, {"signal", "detail"}, "settlement_signal")
    signal = signal_state["signal"]
    _require_string(signal, "settlement_signal.signal")
    required = _SETTLEMENT_DETAIL_REQUIRED.get(signal)
    if required is None:
        raise ValueError("settlement_signal.signal is not a canonical settlement variant")
    detail = signal_state["detail"]
    if not isinstance(detail, Mapping):
        raise TypeError("settlement_signal.detail must be an object")
    _require_keys(detail, required, "settlement detail")
    for key, value in detail.items():
        if key in {"confirmation_received", "pvp"}:
            _require_bool(value, f"settlement detail.{key}")
        elif key in {"delay_days", "days_missing", "principal_legs"}:
            _require_int(value, f"settlement detail.{key}")
        else:
            _require_string(value, f"settlement detail.{key}")


def _validate_normalized_shape(row: Mapping[str, Any]) -> None:
    _require_keys(row, _TOP_KEYS, "top-level row")
    domain = row.get("domain")
    if domain not in _STATE_KEYS:
        raise ValueError("domain is not one of the canonical finance-v1 domains")

    for key in ("id", "domain", "prompt", "policy_id", "verifier", "cost_model_ref"):
        _require_string(row[key], key)
    severity = row["severity"]
    if severity not in _SEVERITIES:
        raise ValueError("severity is not a canonical severity string")
    tools = row["available_tools"]
    if not isinstance(tools, list) or not all(isinstance(item, str) for item in tools):
        raise TypeError("available_tools must be a list of strings")
    _require_float(row["difficulty"], "difficulty")
    _require_int(row["seed"], "seed")

    state = row.get("initial_state")
    if not isinstance(state, Mapping):
        raise TypeError("initial_state must be an object")
    gold = row.get("gold")
    if not isinstance(gold, Mapping):
        raise TypeError("gold must be an object")
    _require_keys(gold, _GOLD_KEYS[domain], "gold")
    _require_string(gold["verdict"], "gold.verdict")
    exception_type = gold.get("exception_type")
    if exception_type is not None:
        _require_string(exception_type, "gold.exception_type")
    if domain == "payment_repair":
        if exception_type is None:
            raise TypeError("payment gold.exception_type must be a string")
        _require_string(gold["repair"], "gold.repair")
        _require_bool(gold["repair_safe"], "gold.repair_safe")
    if domain == "settlement":
        _require_string(gold["exposure_class"], "gold.exposure_class")

    if domain == "reconciliation":
        _validate_reconciliation_state(state)
    elif domain == "payment_repair":
        _validate_payment_state(state)
    else:
        _validate_settlement_state(state)

    if domain in {"reconciliation", "settlement"}:
        # Null exception_type is semantic, not generic schema noise: it is
        # canonically tied to MATCH.  Preserve it exactly there and reject
        # nulling/invention elsewhere before digest admission.
        if (exception_type is None) != (gold["verdict"] == "MATCH"):
            raise ValueError(
                "gold exception_type nullness disagrees with canonical verdict semantics"
            )
    if domain == "reconciliation":
        # A null statement is the representation of exactly MISSING_MESSAGE in
        # canonical reconciliation rows.  It is not a nullable field that may
        # be stripped or introduced independently of that variant.
        if (state.get("statement") is None) != (exception_type == "MISSING_MESSAGE"):
            raise ValueError(
                "reconciliation statement nullness disagrees with its signal variant"
            )


def normalize_hf_row(row: Mapping[str, Any], *, split: str) -> dict[str, Any]:
    """Normalize and admit one canonical finance-v1 HF/Arrow row.

    ``split`` is mandatory provenance and must be ``"eval"`` or ``"train"``.
    Only documented Arrow artifacts are normalized: whitelisted cross-domain,
    cross-variant, and optional-key schema-unification nulls, plus date/midnight
    timestamp objects at documented calendar-date paths.  The normalized object
    is then checked by domain-, variant-, and path-aware shape rules and by exact
    canonical-row digest membership.  Anything else fails closed.

    The input row is not mutated.  Tuples, non-string object keys, unknown extra
    keys, wrong scalar types, nonfinite floats, corrupted required nested nulls,
    and rows absent from the canonical split are rejected.
    """
    if not isinstance(row, Mapping):
        raise TypeError("HF row must be a mapping object")
    # Validate split before any transformation so missing/typoed provenance
    # cannot accidentally select a different admission boundary.
    _split_parameters(split)
    domain = row.get("domain")
    if domain not in _STATE_KEYS:
        raise ValueError("HF row domain is missing or not a canonical finance-v1 domain")
    normalized = _normalize_value(row, (), _null_artifact_paths(row, domain))
    if not isinstance(normalized, dict):
        raise TypeError("HF row must normalize to a dictionary")
    _validate_normalized_shape(normalized)

    digest = _canonical_object_digest(normalized)
    if digest not in _canonical_object_digest_set(split):
        raise ValueError(f"normalized HF row is not an exact canonical finance-v1 {split} row")
    return normalized


def validate_hf_rows(rows: Iterable[Mapping[str, Any]], *, split: str) -> list[dict[str, Any]]:
    """Validate a complete canonical HF split and return normalized rows.

    Validation is stronger than row-by-row membership: row count and the ordered
    canonical digest sequence must match exactly.  Missing, duplicated, extra,
    or reordered rows therefore fail closed even when every individual row is a
    canonical row.
    """
    if isinstance(rows, Mapping) or isinstance(rows, (str, bytes)):
        raise TypeError("HF rows must be an iterable of row mappings, not one mapping/string")
    entries = _canonical_entries(split)
    try:
        materialized = list(rows)
    except TypeError as exc:
        raise TypeError("HF rows must be an iterable of row mappings") from exc
    if len(materialized) != len(entries):
        raise ValueError(
            f"canonical finance-v1 {split} split has {len(entries)} rows; "
            f"received {len(materialized)}"
        )

    normalized_rows: list[dict[str, Any]] = []
    for index, row in enumerate(materialized):
        normalized = normalize_hf_row(row, split=split)
        digest = _canonical_object_digest(normalized)
        expected = entries[index].canonical_object_sha256
        if digest != expected:
            raise ValueError(
                f"canonical finance-v1 {split} row order mismatch at position {index}"
            )
        normalized_rows.append(normalized)
    return normalized_rows
