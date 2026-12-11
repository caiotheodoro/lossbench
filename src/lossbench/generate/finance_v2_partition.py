"""Finance-v2 role-independent partition construction (D058/D059/D060).

This module is prefreeze machinery only. It performs no inference, network
access, suite registration, freeze, or measurement. The suite role being
assigned is never an input to a partition digest.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import dataclass

PARTITION_KEY = b"lossbench-financev2-partition-v1"
PARTITION_ALGORITHM = "keyed-blake2s-256-role-independent-paired-comparison-v1"
PARTITION_KEY_TEXT = PARTITION_KEY.decode("ascii")
MIN_ENTITY_CANDIDATES = 80
_WHITESPACE = re.compile(r"\s+")


class FinanceV2PartitionError(ValueError):
    """Fail-closed partition-construction error."""


def canonicalize_surface_form(value: str) -> str:
    """Exact registered Unicode NFC/casefold/whitespace canonicalization."""

    if not isinstance(value, str):
        raise FinanceV2PartitionError("candidate surface forms must be strings")
    normalized = unicodedata.normalize("NFC", value).casefold()
    return _WHITESPACE.sub(" ", normalized).strip()


def keyed_partition_digest(domain: str, context_type: str, canonical_form: str) -> bytes:
    """Keyed BLAKE2s-256 over domain/NUL/context/NUL/canonical-form bytes.

    No train/eval role string or bit is accepted by this function or encoded in
    its input. The key is public domain separation, not a secret.
    """

    if not canonical_form:
        raise FinanceV2PartitionError("canonical digest input must be non-empty")
    payload = b"\x00".join(
        (domain.encode("utf-8"), context_type.encode("utf-8"), canonical_form.encode("utf-8"))
    )
    return hashlib.blake2s(payload, key=PARTITION_KEY, digest_size=32).digest()


@dataclass(frozen=True)
class PartitionedForms:
    """One disjoint train/eval assignment with audit-ready construction metadata."""

    train: tuple[str, ...]
    eval: tuple[str, ...]
    metadata: dict


def _canonical_rows(
    forms: Iterable[str], *, minimum: int, context_label: str
) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    seen: set[str] = set()
    for original in forms:
        canonical = canonicalize_surface_form(original)
        if not canonical:
            raise FinanceV2PartitionError(f"{context_label} contains an empty canonical form")
        if canonical in seen:
            raise FinanceV2PartitionError(
                f"{context_label} contains duplicate canonical form {canonical!r}"
            )
        seen.add(canonical)
        rows.append((canonical, original))
    if len(rows) < minimum:
        raise FinanceV2PartitionError(
            f"{context_label} has {len(rows)} distinct canonical forms; at least {minimum} required"
        )
    if len(rows) % 2:
        raise FinanceV2PartitionError(f"{context_label} must have even size")
    rows.sort(key=lambda row: row[0].encode("utf-8"))
    return rows


def partition_forms_role_independent(
    *,
    domain: str,
    context_type: str,
    forms: Iterable[str],
    minimum: int = MIN_ENTITY_CANDIDATES,
    digest_fn: Callable[[str, str, str], bytes] = keyed_partition_digest,
) -> PartitionedForms:
    """Assign paired forms to train/eval by the registered keyed comparison.

    Candidate forms are sorted by canonical UTF-8 bytes and consecutive
    unordered pairs are formed. Within each pair, the lower exact digest bytes
    are train and the higher are eval; equality fails closed. No role string is
    hashed. ``digest_fn`` is injectable only so regression tests can force the
    equality failure without brute-forcing a cryptographic collision.
    """

    if not domain or not context_type:
        raise FinanceV2PartitionError("domain and context type must be non-empty")
    context_label = f"{domain}/{context_type} candidate pool"
    rows = _canonical_rows(forms, minimum=minimum, context_label=context_label)
    train: list[str] = []
    eval_: list[str] = []
    pair_rows: list[dict] = []
    for pair_index in range(0, len(rows), 2):
        (left_canonical, left_original), (right_canonical, right_original) = rows[
            pair_index : pair_index + 2
        ]
        left_digest = digest_fn(domain, context_type, left_canonical)
        right_digest = digest_fn(domain, context_type, right_canonical)
        if len(left_digest) != 32 or len(right_digest) != 32:
            raise FinanceV2PartitionError("partition digests must be exactly 32 bytes")
        if left_digest == right_digest:
            raise FinanceV2PartitionError(
                f"equal keyed partition digests in {context_label} pair {pair_index // 2}"
            )
        if left_digest < right_digest:
            train_form, eval_form = left_original, right_original
            train_canonical, eval_canonical = left_canonical, right_canonical
        else:
            train_form, eval_form = right_original, left_original
            train_canonical, eval_canonical = right_canonical, left_canonical
        train.append(train_form)
        eval_.append(eval_form)
        pair_rows.append(
            {
                "pair_index": pair_index // 2,
                "left_canonical": left_canonical,
                "right_canonical": right_canonical,
                "left_digest_sha256": hashlib.sha256(left_digest).hexdigest(),
                "right_digest_sha256": hashlib.sha256(right_digest).hexdigest(),
                "train_canonical": train_canonical,
                "eval_canonical": eval_canonical,
                "orientation": "lower_digest_train_higher_digest_eval",
            }
        )
    metadata = {
        "algorithm": PARTITION_ALGORITHM,
        "key_ascii": PARTITION_KEY_TEXT,
        "digest_size_bytes": 32,
        "role_in_digest_input": False,
        "digest_input": "domain || NUL || context-type || NUL || canonical-surface-form",
        "canonicalization": "Unicode NFC, casefold, whitespace sequences to one ASCII space, strip",
        "pairing": "canonical UTF-8 byte sort, consecutive unordered pairs",
        "orientation": "lower keyed digest train; higher keyed digest eval",
        "candidate_count": len(rows),
        "train_count": len(train),
        "eval_count": len(eval_),
        "pairs": pair_rows,
    }
    return PartitionedForms(tuple(train), tuple(eval_), metadata)
