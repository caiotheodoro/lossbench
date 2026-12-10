"""Stdlib MinHash near-duplicate measurement for task input states.

The registered parameters are deliberately small and explicit: 5-character
shingles, 128 independent universal-hash permutations, coefficient seed 11,
and a near-duplicate threshold of 0.8. No network, model, or third-party
locality-sensitive-hashing package is involved.

Canonicalisation is a measurement choice, not an implementation accident.
The document compared here is the same ontology as ``input_signature``:
``domain`` plus whitespace-normalised ``initial_state``. ``id``, ``seed``,
``signature``, prompt text, answer key, severity and difficulty are excluded.
This is deliberate: finance-v1 prompts repeat a long invariant instruction
block, so including them would make unrelated same-domain tasks look alike;
including gold would reintroduce the altered-answer blind spot the input-only
audit exists to close. The exact-signature monitor remains the strict surface
check. This MinHash audit is a bounded input-state near-duplicate measurement,
not semantic decontamination.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from lossbench.schema import Task

MINHASH_SHINGLE_WIDTH = 5
MINHASH_PERMUTATIONS = 128
MINHASH_THRESHOLD = 0.8
MINHASH_SEED = 11
MINHASH_METHOD = "lossbench-input-state-minhash-v1"

# A Mersenne prime larger than the 64-bit shingle hashes' effective entropy in
# practice and standard for independent universal-hash minwise permutations.
_MINHASH_PRIME = (1 << 61) - 1
_SIGNATURE_CACHE: dict[str, tuple[int, ...]] = {}


def _normalise(value: Any) -> Any:
    """Whitespace-normalise strings without changing scalar types or structure."""
    if isinstance(value, dict):
        return {str(key): _normalise(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_normalise(item) for item in value]
    if isinstance(value, str):
        return " ".join(value.split())
    return value


def canonical_input_payload(task: Task) -> dict[str, Any]:
    """The input-state object compared by the MinHash audit.

    This is intentionally *not* the ``task_signature`` payload. The exact
    signature answers "is this the same task surface?"; this payload answers
    "did the same or nearly the same input case enter the training side even
    if the prompt or answer key changed?"
    """
    return {
        "domain": task.domain,
        "initial_state": _normalise(task.initial_state),
    }


def canonical_input_text(task: Task) -> str:
    """Stable UTF-8 JSON text for :func:`canonical_input_payload`."""
    return json.dumps(
        canonical_input_payload(task),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )


def char_shingles(text: str, width: int = MINHASH_SHINGLE_WIDTH) -> set[str]:
    """Distinct character shingles of ``width``; a short input is one shingle."""
    if width < 1:
        raise ValueError("shingle width must be positive")
    if len(text) <= width:
        return {text} if text else set()
    return {text[index : index + width] for index in range(len(text) - width + 1)}


def _stable_shingle_hash(shingle: str) -> int:
    """Stable 64-bit shingle id (Python's str hash is process-randomised)."""
    digest = hashlib.sha256(shingle.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


@lru_cache(maxsize=8)
def _coefficients(permutations: int, seed: int) -> tuple[tuple[int, int], ...]:
    """Deterministic independent universal-hash coefficients."""
    if permutations < 1:
        raise ValueError("permutations must be positive")
    rng = random.Random(seed)
    return tuple(
        (rng.randrange(1, _MINHASH_PRIME), rng.randrange(0, _MINHASH_PRIME))
        for _ in range(permutations)
    )


def _hash_values(shingle: str, coefficients: tuple[tuple[int, int], ...]) -> tuple[int, ...]:
    x = _stable_shingle_hash(shingle)
    prime = _MINHASH_PRIME
    return tuple((a * x + b) % prime for a, b in coefficients)


def _signature_text_serial(
    text: str,
    *,
    permutations: int = MINHASH_PERMUTATIONS,
    shingle_width: int = MINHASH_SHINGLE_WIDTH,
    seed: int = MINHASH_SEED,
    hash_cache: dict[str, tuple[int, ...]] | None = None,
) -> tuple[int, ...]:
    coefficients = _coefficients(permutations, seed)
    cache = hash_cache if hash_cache is not None else {}
    mins = [_MINHASH_PRIME] * permutations
    for shingle in char_shingles(text, shingle_width):
        values = cache.get(shingle)
        if values is None:
            values = _hash_values(shingle, coefficients)
            cache[shingle] = values
        # This loop is deliberately simple Python: the audit is stdlib-only,
        # deterministic, and small enough for the shipped corpus. Batch callers
        # parallelise independent rows rather than hiding a third-party LSH.
        for index, value in enumerate(values):
            if value < mins[index]:
                mins[index] = value
    return tuple(mins)


def _signature_chunk(
    arguments: tuple[list[str], int, int, int],
) -> list[tuple[int, ...]]:
    """Worker entry point for a deterministic ordered chunk of input texts."""
    texts, permutations, shingle_width, seed = arguments
    cache: dict[str, tuple[int, ...]] = {}
    return [
        _signature_text_serial(
            text,
            permutations=permutations,
            shingle_width=shingle_width,
            seed=seed,
            hash_cache=cache,
        )
        for text in texts
    ]


def minhash_signatures(
    texts: Sequence[str],
    *,
    permutations: int = MINHASH_PERMUTATIONS,
    shingle_width: int = MINHASH_SHINGLE_WIDTH,
    seed: int = MINHASH_SEED,
    workers: int | None = None,
) -> list[tuple[int, ...]]:
    """MinHash signatures in input order.

    Repeated canonical rows are cached by exact input text. Rows are hashed
    independently; for corpus-sized batches, the default uses up to eight
    worker processes when available. Parallelism changes wall time only, never
    ordering or values: each input position is reassembled from ordered chunks.
    """
    if workers is None:
        cpu_count = os.cpu_count() or 1
        workers = min(8, cpu_count) if len(texts) >= 512 and cpu_count > 1 else 1
    if workers < 1:
        raise ValueError("workers must be positive")

    use_cache = (
        permutations == MINHASH_PERMUTATIONS
        and shingle_width == MINHASH_SHINGLE_WIDTH
        and seed == MINHASH_SEED
    )
    results: list[tuple[int, ...] | None] = []
    missing_positions: list[int] = []
    missing_texts: list[str] = []
    for index, text in enumerate(texts):
        cached = _SIGNATURE_CACHE.get(text) if use_cache else None
        if cached is None:
            missing_positions.append(index)
            missing_texts.append(text)
            results.append(None)
        else:
            results.append(cached)

    if missing_texts:
        if workers == 1 or len(missing_texts) < 2:
            cache: dict[str, tuple[int, ...]] = {}
            computed = [
                _signature_text_serial(
                    text,
                    permutations=permutations,
                    shingle_width=shingle_width,
                    seed=seed,
                    hash_cache=cache,
                )
                for text in missing_texts
            ]
        else:
            n_chunks = min(workers, len(missing_texts))
            chunk_size = (len(missing_texts) + n_chunks - 1) // n_chunks
            chunks = [
                missing_texts[start : start + chunk_size]
                for start in range(0, len(missing_texts), chunk_size)
            ]
            jobs = [(chunk, permutations, shingle_width, seed) for chunk in chunks]
            # Spawned/forked workers are an implementation detail. Ordered
            # executor.map over ordered chunks makes the result byte-deterministic.
            with ProcessPoolExecutor(max_workers=n_chunks) as executor:
                computed = [
                    signature
                    for chunk_result in executor.map(_signature_chunk, jobs)
                    for signature in chunk_result
                ]
        for position, text, signature in zip(
            missing_positions, missing_texts, computed, strict=True
        ):
            results[position] = signature
            if use_cache:
                _SIGNATURE_CACHE[text] = signature

    # The None fill above is control-flow only; strict zip guarantees every
    # missing position was computed before this return.
    return [signature for signature in results if signature is not None]


def task_input_signatures(
    tasks: Sequence[Task],
    *,
    workers: int | None = None,
) -> list[tuple[int, ...]]:
    """Canonical input-state MinHash signatures for tasks, in input order."""
    return minhash_signatures([canonical_input_text(task) for task in tasks], workers=workers)


@dataclass(frozen=True)
class NearestNeighbor:
    """Exact nearest neighbour under the computed MinHash signature."""

    eval_index: int
    train_index: int | None
    equal_permutations: int
    similarity: float


def nearest_neighbors(
    train_signatures: Sequence[Sequence[int]],
    eval_signatures: Sequence[Sequence[int]],
) -> list[NearestNeighbor]:
    """Exact maximum-simplicity nearest neighbour over MinHash signatures.

    The implementation uses bit planes over train rows: each bitset bit is one
    train row, and bitwise addition counts matching permutation positions in
    parallel. It then scans the finite train split once per eval row, so the
    result is exact for the computed signatures rather than an LSH approximation.
    Ties resolve to the first train row in input order.
    """
    if not eval_signatures:
        return []
    if not train_signatures:
        return [
            NearestNeighbor(
                eval_index=index,
                train_index=None,
                equal_permutations=0,
                similarity=0.0,
            )
            for index in range(len(eval_signatures))
        ]
    width = len(train_signatures[0])
    if width < 1:
        raise ValueError("signatures must not be empty")
    if any(len(signature) != width for signature in train_signatures) or any(
        len(signature) != width for signature in eval_signatures
    ):
        raise ValueError("all signatures must have the same length")

    inverted: list[dict[int, int]] = []
    for position in range(width):
        by_value: dict[int, int] = {}
        for row_index, signature in enumerate(train_signatures):
            value = signature[position]
            by_value[value] = by_value.get(value, 0) | (1 << row_index)
        inverted.append(by_value)

    bit_planes = max(1, width.bit_length())
    output: list[NearestNeighbor] = []
    for eval_index, signature in enumerate(eval_signatures):
        counts = [0] * bit_planes
        for position, value in enumerate(signature):
            carry = inverted[position].get(value, 0)
            bit = 0
            while carry and bit < bit_planes:
                next_carry = counts[bit] & carry
                counts[bit] ^= carry
                carry = next_carry
                bit += 1

        best_count = -1
        best_row: int | None = None
        for row_index in range(len(train_signatures)):
            count = 0
            for bit, plane in enumerate(counts):
                count |= ((plane >> row_index) & 1) << bit
            if count > best_count:
                best_count = count
                best_row = row_index
        assert best_row is not None  # train_signatures is non-empty above
        output.append(
            NearestNeighbor(
                eval_index=eval_index,
                train_index=best_row,
                equal_permutations=best_count,
                similarity=best_count / width,
            )
        )
    return output


def similarity_histogram(
    similarities: Sequence[float], bins: int = 10
) -> list[dict[str, float | int]]:
    """Contiguous decile histogram with an exact count for 1.0 in the final bin."""
    if bins < 1:
        raise ValueError("bins must be positive")
    counts = [0] * bins
    for value in similarities:
        if not 0.0 <= value <= 1.0:
            raise ValueError("similarity outside [0, 1]")
        index = min(bins - 1, int(value * bins))
        counts[index] += 1
    return [
        {
            "lower_inclusive": index / bins,
            "upper_exclusive": 1.0 if index == bins - 1 else (index + 1) / bins,
            "includes_upper": index == bins - 1,
            "count": counts[index],
        }
        for index in range(bins)
    ]


def audit_task_inputs(
    train: Sequence[Task],
    eval_set: Sequence[Task],
    *,
    threshold: float = MINHASH_THRESHOLD,
    workers: int | None = None,
) -> dict[str, Any]:
    """Measured train/eval input near-duplicate summary for finite task lists."""
    train_texts = [canonical_input_text(task) for task in train]
    eval_texts = [canonical_input_text(task) for task in eval_set]
    signatures = minhash_signatures(train_texts + eval_texts, workers=workers)
    train_signatures = signatures[: len(train_texts)]
    eval_signatures = signatures[len(train_texts) :]
    nearest = nearest_neighbors(train_signatures, eval_signatures)
    similarities = [row.similarity for row in nearest]
    near_count = sum(1 for value in similarities if value >= threshold)
    return {
        "method": MINHASH_METHOD,
        "parameters": {
            "shingle_width": MINHASH_SHINGLE_WIDTH,
            "permutations": MINHASH_PERMUTATIONS,
            "threshold": threshold,
            "seed": MINHASH_SEED,
            "prime": _MINHASH_PRIME,
            "document": (
                "canonical sorted compact JSON of domain plus whitespace-normalised "
                "initial_state; prompt, gold and metadata excluded"
            ),
        },
        "train_rows": len(train),
        "eval_rows": len(eval_set),
        "near_duplicate_eval_rows": near_count,
        "near_duplicate_eval_rate": (near_count / len(eval_set)) if eval_set else 0.0,
        "max_nearest_similarity": max(similarities, default=0.0),
        "nearest_similarity_histogram": similarity_histogram(similarities),
        "nearest": nearest,
    }


def audit_summary_only(audit: dict[str, Any]) -> dict[str, Any]:
    """Certificate/artifact summary without row-level nearest-neighbour data."""
    return {key: value for key, value in audit.items() if key != "nearest"}
