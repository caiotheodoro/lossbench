"""Registered D030 fixed-artifact hidden-state pilot machinery.

The functions in this module are deterministic and contain no model calls.
They implement strict parsing, fixed-artifact gates, repeat comparison and
artifact validation for ``docs/VNEXT-HIDDEN-PILOT.md``.
"""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta, binomtest

from lossbench.schema import Task
from lossbench.vnext.controls import control_by_name, input_has_explicit_answer_key
from lossbench.vnext.hidden_state import (
    SCENARIOS,
    generate_hidden_suite,
    state_signature,
    verifier_hidden_reconciliation_v0,
)

TRAIN_SEED = 7101
TRAIN_TASKS = 400
EVAL_SEEDS = (7001, 7002, 7003)
EVAL_TASKS_PER_SEED = 200
EVAL_TASKS = 600
EVAL_SUITE_SHA256 = "94d2d903f91dcad2962668218efaaf5ccb56bdbe53e3156fa5ac70c30c2ed8e3"
TRAIN_SUITE_SHA256 = "d55199f36610a2bd741a7270e80d13e24dfec1e9e67001b650b6c4bce9c7aefc"
MODEL_ID = "phi-4-mini-instruct-q4_k_m"
MODEL_SHA256 = "01999f17c39cc3074afae5e9c539bc82d45f2dd7faa3917c66cbef76fce8c0c2"
MODEL_BYTES = 2_491_874_688
N_CTX = 2048
MAX_TOKENS = 96
TEMPERATURE = 0.0
THREADS = 4
MARGIN_COUNT = 57
MIN_STRICT_JSON_COUNT = 540
MIN_STRICT_CORRECT_COUNT = 375
MIN_CONDITIONAL_RECONSTRUCTION = 0.65
REPEAT_POSITIONS = [
    10,
    14,
    19,
    23,
    26,
    44,
    51,
    59,
    71,
    77,
    92,
    93,
    98,
    99,
    108,
    116,
    137,
    144,
    188,
    192,
    193,
    195,
    201,
    211,
    228,
    234,
    242,
    248,
    266,
    278,
    285,
    333,
    341,
    348,
    360,
    380,
    390,
    400,
    402,
    411,
    417,
    427,
    440,
    447,
    453,
    458,
    465,
    492,
    500,
    513,
    521,
    524,
    529,
    536,
    538,
    566,
    569,
    578,
    580,
    587,
]
HEALTH_PROMPTS = [
    'Health check A. Reply with exactly one compact JSON object: {"ok":true}.',
    'Health check B. Do not explain. Return only {"status":"ready","value":2}.',
    (
        "Health check C. Return a JSON object with keys ok and mode, where ok is true "
        'and mode is "health".'
    ),
]
STOP_BUDGETS = {
    "max_requests": 663,
    "max_generation_wall_seconds": 21600,
    "max_generation_cpu_seconds": 41400,
    "max_download_wall_seconds": 7200,
    "max_scoring_wall_seconds": 3600,
    "max_scoring_cpu_seconds": 3600,
}
COMPARATORS = ("explicit_lookup", "naive_latest")
CONTROL_NAMES_ALL = (
    "schema_only",
    "modal_constant",
    "explicit_lookup",
    "naive_latest",
    "evidence_oracle",
)
SERVING_CONFIG = {
    "engine": "llama-cpp-python",
    "engine_version": "0.3.38",
    "n_ctx": N_CTX,
    "n_threads": THREADS,
    "n_threads_batch": THREADS,
    "seed": 0,
}


class StrictJSONError(ValueError):
    """A completion is not one strict duplicate-free JSON value."""


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def serving_fingerprint() -> str:
    return sha256_json(SERVING_CONFIG)


def cache_key(weights_sha256: str, prompt: str) -> str:
    """Expected D030 response-cache key for one eval/repeat prompt."""

    body = {
        "weights_sha256": weights_sha256,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "serving_fingerprint": serving_fingerprint(),
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def _reject_constant(value: str) -> None:
    raise StrictJSONError(f"non-standard JSON constant {value}")


def _object_no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise StrictJSONError(f"duplicate object key {key!r}")
        out[key] = value
    return out


def strict_parse_completion(text: str) -> dict[str, Any] | None:
    """Parse one complete strict JSON object exactly as D030 defines."""

    stripped = text.strip()
    if not stripped:
        return None
    try:
        value = json.loads(
            stripped,
            parse_constant=_reject_constant,
            object_pairs_hook=_object_no_duplicates,
        )
    except (ValueError, StrictJSONError):
        return None
    return value if isinstance(value, dict) else None


def answered_strict(parsed: dict[str, Any] | None) -> bool:
    return parsed is not None and isinstance(parsed.get("verdict"), str)


def amount_matches(proposed: Any, expected: Any) -> bool:
    if expected is None:
        return proposed is None
    try:
        return f"{Decimal(str(proposed)).quantize(Decimal('0.01'))}" == str(expected)
    except (InvalidOperation, ValueError):
        return False


def hidden_suites() -> tuple[list[Task], dict[int, list[Task]], list[Task]]:
    train = generate_hidden_suite(TRAIN_SEED, TRAIN_TASKS)
    by_seed = {seed: generate_hidden_suite(seed, EVAL_TASKS_PER_SEED) for seed in EVAL_SEEDS}
    eval_tasks = [task for seed in sorted(by_seed) for task in by_seed[seed]]
    return train, by_seed, eval_tasks


def suite_integrity(train: list[Task], eval_tasks: list[Task]) -> dict[str, Any]:
    train_states = {state_signature(task.initial_state) for task in train}
    eval_states = [state_signature(task.initial_state) for task in eval_tasks]
    train_prompts = {sha256_text(task.prompt) for task in train}
    eval_prompts = [sha256_text(task.prompt) for task in eval_tasks]
    return {
        "explicit_answer_key_tasks": sum(
            input_has_explicit_answer_key(task.initial_state) for task in eval_tasks
        ),
        "train_eval_state_signature_overlap": len(train_states & set(eval_states)),
        "train_eval_prompt_hash_overlap": len(train_prompts & set(eval_prompts)),
        "unique_eval_state_signatures": len(set(eval_states)),
        "unique_eval_prompt_hashes": len(set(eval_prompts)),
        "eval_suite_sha256": sha256_json([task.model_dump(mode="json") for task in eval_tasks]),
        "train_suite_sha256": sha256_json([task.model_dump(mode="json") for task in train]),
    }


def control_vectors(train: list[Task], eval_tasks: list[Task]) -> dict[str, list[bool]]:
    vectors: dict[str, list[bool]] = {}
    for name in CONTROL_NAMES_ALL:
        control = control_by_name(name, train if name == "modal_constant" else None)
        vectors[name] = [
            verifier_hidden_reconciliation_v0(task, control(task.initial_state))
            for task in eval_tasks
        ]
    return vectors


def clopper_pearson(k: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    lower = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    upper = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return [lower, upper]


def paired_comparison(model: list[bool], control: list[bool]) -> dict[str, Any]:
    b = sum(m and not c for m, c in zip(model, control, strict=True))
    c = sum((not m) and c for m, c in zip(model, control, strict=True))
    discordant = b + c
    p = float(binomtest(b, discordant, 0.5).pvalue) if discordant else 1.0
    difference = (b - c) / len(model)
    return {
        "control_passes": sum(control),
        "model_passes": sum(model),
        "b": b,
        "c": c,
        "discordant": discordant,
        "randomization_reference_mcnemar_exact_two_sided_p": p,
        "difference": difference,
        "difference_count": b - c,
        "direction": "model" if b > c else ("control" if c > b else "none"),
    }


def bootstrap_difference(
    model: list[bool], control: list[bool], resamples: int = 20_000
) -> list[float]:
    """Descriptive task-level percentile interval; not population inference."""

    rng = np.random.default_rng(20261207)
    differences = np.empty(resamples, dtype=float)
    n = len(model)
    mv = np.asarray(model, dtype=bool)
    cv = np.asarray(control, dtype=bool)
    for index in range(resamples):
        take = rng.integers(0, n, n)
        differences[index] = float(np.mean(mv[take]) - np.mean(cv[take]))
    return [float(np.quantile(differences, 0.025)), float(np.quantile(differences, 0.975))]


def apply_holm(endpoints: dict[str, dict[str, Any]]) -> None:
    ordered = sorted(
        (
            (name, row["randomization_reference_mcnemar_exact_two_sided_p"])
            for name, row in endpoints.items()
        ),
        key=lambda item: item[1],
    )
    if len(ordered) != 2:
        raise ValueError("D030 expects exactly two comparator endpoints")
    small = min(1.0, 2 * ordered[0][1])
    large = min(1.0, max(2 * ordered[0][1], ordered[1][1]))
    endpoints[ordered[0][0]]["holm_descriptive_p"] = small
    endpoints[ordered[1][0]]["holm_descriptive_p"] = large


def outcome_label(
    *,
    strict_parse_count: int,
    strict_correct_count: int,
    strict_parseable_correct: int,
    differences_count: dict[str, int],
    repeat_correctness_changed: int,
) -> str:
    margin = MARGIN_COUNT
    if any(diff <= -margin for diff in differences_count.values()):
        return "BELOW_COMPARATOR_FIXED_ARTIFACT"
    positive = (
        strict_parse_count >= MIN_STRICT_JSON_COUNT
        and strict_correct_count >= MIN_STRICT_CORRECT_COUNT
        and strict_parse_count > 0
        and strict_parseable_correct / strict_parse_count >= MIN_CONDITIONAL_RECONSTRUCTION
        and all(diff >= margin for diff in differences_count.values())
    )
    if positive:
        if repeat_correctness_changed == 0:
            return "FIXED_SUITE_COMPARATOR_SEPARATION_STABLE"
        return "FIXED_SUITE_COMPARATOR_SEPARATION_STABILITY_SENSITIVE"
    if (
        differences_count.get("explicit_lookup", 0) >= margin
        and differences_count.get("naive_latest", margin) < margin
    ):
        return "EXPLICIT_LOOKUP_SEPARATION_ONLY"
    return "SEPARATION_NOT_OBSERVED_FIXED_ARTIFACT"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":"), default=str) + "\n")
        handle.flush()


def scenario_for_position(position: int) -> str:
    within_seed = position % EVAL_TASKS_PER_SEED
    return SCENARIOS[within_seed % len(SCENARIOS)]


def eval_seed_for_position(position: int) -> int:
    return EVAL_SEEDS[position // EVAL_TASKS_PER_SEED]


def incomplete_summary(reason: str, label: str = "INCOMPLETE_NO_MODEL_EVIDENCE") -> dict[str, Any]:
    return {
        "schema_version": "vnext-hidden-pilot-summary-v1.0",
        "outcome_label": label,
        "failure_interpretation": reason,
        "accuracy_scored": False,
        "note": (
            "Registered incomplete/infeasible outcome. Raw partial evidence may exist, "
            "but no accuracy claim positive or negative is made."
        ),
    }
