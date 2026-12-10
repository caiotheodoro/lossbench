"""MinHash input near-duplicate measurement unit tests."""

from __future__ import annotations

import random

from lossbench.contamination.minhash import (
    MINHASH_PERMUTATIONS,
    MINHASH_SEED,
    MINHASH_SHINGLE_WIDTH,
    MINHASH_THRESHOLD,
    audit_task_inputs,
    canonical_input_text,
    char_shingles,
    minhash_signatures,
    nearest_neighbors,
)
from lossbench.generate import generate_suite


def test_registered_parameters_are_exact() -> None:
    assert MINHASH_SHINGLE_WIDTH == 5
    assert MINHASH_PERMUTATIONS == 128
    assert MINHASH_THRESHOLD == 0.8
    assert MINHASH_SEED == 11


def test_canonical_input_excludes_prompt_gold_and_metadata() -> None:
    task = generate_suite("reconciliation", seed=7, n_tasks=1)[0]
    changed = task.model_copy(
        update={
            "id": "metadata-changed",
            "seed": task.seed + 1,
            "signature": "not-part-of-input",
            "prompt": "entirely different prompt text",
            "gold": {"altered": True},
            "difficulty": 0.99,
        }
    )
    assert canonical_input_text(task) == canonical_input_text(changed)
    assert "prompt" not in canonical_input_text(task)
    assert "gold" not in canonical_input_text(task)


def test_canonical_input_normalizes_string_whitespace() -> None:
    task = generate_suite("reconciliation", seed=7, n_tasks=1)[0]

    def whitespace(value):
        if isinstance(value, dict):
            return {key: whitespace(item) for key, item in value.items()}
        if isinstance(value, list):
            return [whitespace(item) for item in value]
        return f"  {value}\n" if isinstance(value, str) else value

    changed = task.model_copy(update={"initial_state": whitespace(task.initial_state)})
    assert changed.initial_state != task.initial_state
    assert canonical_input_text(task) == canonical_input_text(changed)


def test_shingles_and_signatures_are_deterministic() -> None:
    text = "abcdefghij"
    assert char_shingles(text, 5) == {"abcde", "bcdef", "cdefg", "defgh", "efghi", "fghij"}
    first = minhash_signatures([text, text], workers=1)
    second = minhash_signatures([text, text], workers=1)
    assert first == second
    assert len(first) == 2
    assert len(first[0]) == 128
    assert first[0] == first[1]


def test_nearest_neighbors_bitplanes_match_naive_scan() -> None:
    rng = random.Random(11)
    train = [tuple(rng.randrange(1 << 30) for _ in range(16)) for _ in range(23)]
    evals = [tuple(rng.randrange(1 << 30) for _ in range(16)) for _ in range(9)]
    # Force exact and partial matches into the random set.
    evals[0] = train[3]
    evals[1] = tuple(train[5][i] if i < 12 else rng.randrange(1 << 30) for i in range(16))

    measured = nearest_neighbors(train, evals)
    for eval_index, row in enumerate(measured):
        naive = max(
            (
                (
                    sum(a == b for a, b in zip(evals[eval_index], candidate, strict=True)),
                    train_index,
                )
                for train_index, candidate in enumerate(train)
            ),
            key=lambda item: item[0],
        )
        # Ties are first-in-train-order under both scans because max keeps the
        # first best count here as well.
        assert row.equal_permutations == naive[0]
        assert row.train_index == naive[1]
        assert row.similarity == naive[0] / 16


def test_audit_task_inputs_exact_copy_and_empty_train() -> None:
    train = generate_suite("reconciliation", seed=101, n_tasks=8)
    eval_set = [train[2].model_copy(update={"id": "copy", "seed": 999})]
    audit = audit_task_inputs(train, eval_set, workers=1)
    assert audit["near_duplicate_eval_rows"] == 1
    assert audit["near_duplicate_eval_rate"] == 1.0
    assert audit["nearest"][0].similarity == 1.0

    empty = audit_task_inputs([], eval_set, workers=1)
    assert empty["near_duplicate_eval_rows"] == 0
    assert empty["nearest"][0].train_index is None
    assert empty["nearest"][0].similarity == 0.0


def test_parallel_and_serial_signatures_match() -> None:
    texts = [
        canonical_input_text(task)
        for task in generate_suite("reconciliation", seed=7, n_tasks=30)
    ]
    serial = minhash_signatures(texts, workers=1)
    parallel = minhash_signatures(texts, workers=2)
    assert parallel == serial
