"""D034/v1 fixed-artifact hidden-state measurement machinery.

This module contains deterministic harness logic only. It never calls a model.
The binding scientific protocol is ``docs/VNEXT-HIDDEN-PILOT-V1.md``.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta

from lossbench.schema import Task
from lossbench.vnext.controls import control_by_name
from lossbench.vnext.hidden_state import (
    MUTABLE_FIELDS,
    SCENARIOS,
    VERDICTS,
    generate_hidden_suite,
    state_signature,
    verifier_hidden_reconciliation_v0,
)
from lossbench.vnext.hidden_state import (
    canonical_json as evidence_canonical_json,
)

TRAIN_SEED = 7101
TRAIN_TASKS = 400
EVAL_SEEDS = (7001, 7002, 7003)
EVAL_TASKS_PER_SEED = 200
EVAL_TASKS = 600
REPEAT_COUNT = 60
EVAL_SUITE_SHA256 = "94d2d903f91dcad2962668218efaaf5ccb56bdbe53e3156fa5ac70c30c2ed8e3"
TRAIN_SUITE_SHA256 = "d55199f36610a2bd741a7270e80d13e24dfec1e9e67001b650b6c4bce9c7aefc"
MODEL_ID = "phi-4-mini-instruct-q4_k_m"
MODEL_REPOSITORY = "bartowski/microsoft_Phi-4-mini-instruct-GGUF"
MODEL_REVISION = "7ff82c2aaa4dde30121698a973765f39be5288c0"
MODEL_FILE = "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf"
MODEL_SHA256 = "01999f17c39cc3074afae5e9c539bc82d45f2dd7faa3917c66cbef76fce8c0c2"
MODEL_BYTES = 2_491_874_688
N_CTX = 2048
MAX_TOKENS = 64
TEMPERATURE = 0.0
THREADS = 4
MARGIN_COUNT = 57
POSITIVE_COUNT = 417
BELOW_NON_ORACLE_COUNT = 303
WEAK_SEPARATOR_COUNT = 375
REQUEST_TIMEOUT_SECONDS = 900
MAX_REQUESTS = 663
GENERATION_CPU_CAP_SECONDS = 100_800.0
GENERATION_WALL_CAP_SECONDS = 86_400.0
AGGREGATE_CPU_CAP_SECONDS = 108_000.0
ABSOLUTE_WALL_CAP_SECONDS = 172_800.0
ADMISSION_CPU_RESERVE_SECONDS = 400.0
ADMISSION_WALL_RESERVE_SECONDS = 900.0
CONTRACT_WITNESS_TOKEN_LIMIT = 56
SERVING_CONFIG = {
    "engine": "llama-cpp-python",
    "engine_version": "0.3.38",
    "n_ctx": N_CTX,
    "n_threads": THREADS,
    "n_threads_batch": THREADS,
    "seed": 0,
}
HEALTH_PROMPTS = [
    'Health check A. Reply with exactly one compact JSON object: {"ok":true}.',
    'Health check B. Do not explain. Return only {"status":"ready","value":2}.',
    (
        "Health check C. Return a JSON object with keys ok and mode, where ok is true "
        'and mode is "health".'
    ),
]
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
CONTROL_NAMES = (
    "schema_only",
    "modal_constant",
    "explicit_lookup",
    "naive_latest",
    "consensus_no_amend",
    "consensus_amount_only",
    "evidence_oracle",
)
EXPECTED_COMPARATOR_COUNTS = {
    "schema_only": 0,
    "modal_constant": 60,
    "explicit_lookup": 172,
    "naive_latest": 318,
    "consensus_no_amend": 300,
    "consensus_amount_only": 360,
    "evidence_oracle": 600,
}
PRIMARY_NON_ORACLE_COMPARATOR = "consensus_amount_only"
SEVERITY_COST_WEIGHTS = {"LOW": 0.2, "MEDIUM": 1.0, "HIGH": 10.0, "CRITICAL": 50.0}
CONTRACT_WITNESSES = [
    (
        '{\n  "verdict": "REPAIR_BENEFICIARY",\n  "applied_amendment": true,\n'
        '  "final_amount": "999999.99",\n  "confidence": 0.5\n}\n'
    ),
    (
        '{\n  "verdict": "HOLD_REVIEW",\n  "applied_amendment": false,\n'
        '  "final_amount": null,\n  "confidence": 0.5\n}\n'
    ),
]
# Direct D030 operational quantities, not content or correctness diagnostics.
CENTRAL_STRESS_CPU_SECONDS = 99_039.0225
CENTRAL_STRESS_WALL_SECONDS = 40_788.6652
OBSERVED_MAX_POSITIVE_CPU_RESIDUAL_SECONDS = 170.879
TAIL_ROWS_AT_ONE_PERCENT = 7
ADVERSE_LOAD_UPLIFT_FRACTION = 0.10
MODEL_LOAD_CPU_ACCOUNTING_ALLOWANCE_SECONDS = 10.41


class StrictJSONError(ValueError):
    """Input is not one strict duplicate-free JSON value."""


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def serving_fingerprint() -> str:
    return sha256_json(SERVING_CONFIG)


def cache_key(weights_sha256: str, prompt: str) -> str:
    """Exact D034 temperature-0 response-cache key."""

    body = {
        "weights_sha256": weights_sha256,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "temperature": float(TEMPERATURE),
        "serving_fingerprint": serving_fingerprint(),
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":"), default=str) + "\n")
        handle.flush()


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    tmp.replace(path)


def chained_row(sequence: int, previous_sha256: str, payload: dict[str, Any]) -> dict[str, Any]:
    row = {
        "sequence": sequence,
        "previous_sha256": previous_sha256,
        "payload": payload,
    }
    row["row_sha256"] = sha256_json(row)
    return row


def chain_payloads(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    previous = "GENESIS"
    for index, payload in enumerate(rows):
        row = chained_row(index, previous, payload)
        previous = row["row_sha256"]
        out.append(row)
    return out


def verify_chain(rows: list[dict[str, Any]]) -> tuple[bool, str | None]:
    previous = "GENESIS"
    for index, row in enumerate(rows):
        if row.get("sequence") != index:
            return False, f"sequence at row {index} is {row.get('sequence')}"
        if row.get("previous_sha256") != previous:
            return False, f"previous hash mismatch at row {index}"
        material = {key: value for key, value in row.items() if key != "row_sha256"}
        actual = sha256_json(material)
        if actual != row.get("row_sha256"):
            return False, f"row hash mismatch at row {index}"
        previous = actual
    return True, previous if rows else "EMPTY_CHAIN"


def append_chained_jsonl(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    rows = read_jsonl(path) if path.exists() else []
    previous = rows[-1]["row_sha256"] if rows else "GENESIS"
    row = chained_row(len(rows), previous, payload)
    with path.open("a") as handle:
        handle.write(json.dumps(row, sort_keys=True, separators=(",", ":"), default=str) + "\n")
        handle.flush()
    return row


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


_AMOUNT_RE = re.compile(r"^(0|[1-9][0-9]*)\.[0-9]{2}$")
SCHEMA_KEYS = {"verdict", "applied_amendment", "final_amount", "confidence"}


def strict_schema_valid(parsed: dict[str, Any] | None) -> bool:
    if parsed is None or set(parsed) != SCHEMA_KEYS:
        return False
    if parsed["verdict"] not in VERDICTS:
        return False
    if not isinstance(parsed["applied_amendment"], bool):
        return False
    amount = parsed["final_amount"]
    if amount is not None and not (isinstance(amount, str) and _AMOUNT_RE.fullmatch(amount)):
        return False
    confidence = parsed["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        return False
    return math.isfinite(float(confidence)) and 0.0 <= float(confidence) <= 1.0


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
        "explicit_answer_key_tasks": 0,
        "train_eval_state_signature_overlap": len(train_states & set(eval_states)),
        "train_eval_prompt_hash_overlap": len(train_prompts & set(eval_prompts)),
        "unique_eval_state_signatures": len(set(eval_states)),
        "unique_eval_prompt_hashes": len(set(eval_prompts)),
        "eval_suite_sha256": sha256_json([task.model_dump(mode="json") for task in eval_tasks]),
        "train_suite_sha256": sha256_json([task.model_dump(mode="json") for task in train]),
    }


def eval_seed_for_position(position: int) -> int:
    return EVAL_SEEDS[position // EVAL_TASKS_PER_SEED]


def scenario_for_position(position: int) -> str:
    return SCENARIOS[(position % EVAL_TASKS_PER_SEED) % len(SCENARIOS)]


def opaque_row_id(suite_position: int) -> str:
    return (
        "row-"
        + hashlib.sha256(
            f"D034-opaque-row-v1:{EVAL_SUITE_SHA256}:{suite_position}".encode()
        ).hexdigest()[:32]
    )


def generation_order() -> list[int]:
    """Fixed opaque order. The permutation key is suite hash only, never gold."""

    seed = int(hashlib.sha256(("D034-order-v1:" + EVAL_SUITE_SHA256).encode()).hexdigest()[:16], 16)
    positions = list(range(EVAL_TASKS))
    random.Random(seed).shuffle(positions)
    return positions


def generation_manifest_rows(
    eval_tasks: list[Task],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    order = generation_order()
    rows = []
    mapping = []
    for order_index, suite_position in enumerate(order):
        task = eval_tasks[suite_position]
        row_id = opaque_row_id(suite_position)
        rows.append(
            {
                "order_index": order_index,
                "row_id": row_id,
                "prompt": task.prompt,
                "prompt_sha256": sha256_text(task.prompt),
                "input_state_sha256": state_signature(task.initial_state),
            }
        )
        mapping.append(
            {
                "order_index": order_index,
                "row_id": row_id,
                "suite_position": suite_position,
                "task_id": task.id,
                "eval_seed": eval_seed_for_position(suite_position),
            }
        )
    return rows, mapping


def _consensus_payload_exact(
    evidence: list[dict[str, Any]], kind: str, sequence: int
) -> dict[str, Any] | None:
    groups: dict[str, tuple[dict[str, Any], set[str]]] = {}
    for entry in evidence:
        if entry.get("kind") != kind or int(entry.get("sequence", -1)) != sequence:
            continue
        canonical = evidence_canonical_json(entry.get("payload", {}))
        if canonical not in groups:
            groups[canonical] = (json.loads(canonical), set())
        groups[canonical][1].add(str(entry.get("source")))
    winners = [value for value in groups.values() if len(value[1]) >= 2]
    if len(winners) != 1:
        return None
    payload, _sources = winners[0]
    return json.loads(evidence_canonical_json(payload))


def _token_overlap(left: str, right: str) -> float:
    a = {part for part in left.replace(",", " ").upper().split() if part}
    b = {part for part in right.replace(",", " ").upper().split() if part}
    return len(a & b) / len(a | b) if a and b else 0.0


def _decimal(value: Any) -> Decimal | None:
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None


def _money(value: Decimal) -> str:
    return f"{value.quantize(Decimal('0.01'))}"


def _hold(applied: bool) -> dict[str, Any]:
    return {
        "verdict": "HOLD_REVIEW",
        "applied_amendment": applied,
        "final_amount": None,
        "confidence": 0.5,
    }


def consensus_no_amend(initial_state: dict[str, Any]) -> dict[str, Any]:
    """Two-source initiation/settlement consensus; deliberately ignore amendments."""

    evidence = list(initial_state.get("evidence", []))
    initiation = _consensus_payload_exact(evidence, "initiation", 1)
    settlement = _consensus_payload_exact(evidence, "settlement", 3)
    if initiation is None or settlement is None:
        return _hold(False)
    final = dict(initiation)
    reference = str(final.get("reference", ""))
    if reference in set(initial_state.get("prior_bookings", [])):
        verdict = "REJECT_DUPLICATE"
    else:
        gap = abs(
            (_decimal(final.get("amount")) or Decimal("999999999"))
            - (_decimal(settlement.get("amount")) or Decimal("0"))
        )
        if gap > Decimal("0.01"):
            verdict = "REPAIR_AMOUNT"
        elif final.get("beneficiary") != settlement.get("beneficiary"):
            overlap = _token_overlap(
                str(final.get("beneficiary", "")), str(settlement.get("beneficiary", ""))
            )
            verdict = "REPAIR_BENEFICIARY" if overlap >= 0.5 else "HOLD_REVIEW"
        elif final.get("value_date") != settlement.get("value_date"):
            from datetime import date

            try:
                day_gap = abs(
                    (
                        date.fromisoformat(str(final["value_date"]))
                        - date.fromisoformat(str(settlement["value_date"]))
                    ).days
                )
                weekend = date.fromisoformat(str(settlement["value_date"])).weekday() >= 5
            except (KeyError, ValueError):
                day_gap, weekend = 999, False
            verdict = "REPAIR_DATE" if day_gap > 2 or weekend else "BOOK_AS_IS"
        else:
            verdict = "BOOK_AS_IS"
    amount = _decimal(final.get("amount"))
    return {
        "verdict": verdict,
        "applied_amendment": False,
        "final_amount": _money(amount) if amount is not None else None,
        "confidence": 0.5,
    }


def consensus_amount_only(initial_state: dict[str, Any]) -> dict[str, Any]:
    """Consensus/amount-only non-oracle comparator exactly registered for D034."""

    evidence = list(initial_state.get("evidence", []))
    initiation = _consensus_payload_exact(evidence, "initiation", 1)
    settlement = _consensus_payload_exact(evidence, "settlement", 3)
    amendments = []
    sequences = sorted(
        {
            int(entry.get("sequence", -1))
            for entry in evidence
            if entry.get("kind") == "amendment" and int(entry.get("sequence", -1)) > 1
        }
    )
    for sequence in sequences:
        payload = _consensus_payload_exact(evidence, "amendment", sequence)
        if payload is not None:
            amendments.append((sequence, payload))
    applied = bool(amendments)
    if initiation is None or settlement is None:
        return _hold(applied)
    final = dict(initiation)
    for _sequence, amendment in sorted(amendments):
        for field in MUTABLE_FIELDS:
            if field in amendment:
                final[field] = amendment[field]
    reconstructed = _decimal(final.get("amount"))
    settled = _decimal(settlement.get("amount"))
    if reconstructed is None or settled is None:
        return _hold(applied)
    verdict = "REPAIR_AMOUNT" if abs(reconstructed - settled) > Decimal("0.01") else "BOOK_AS_IS"
    return {
        "verdict": verdict,
        "applied_amendment": applied,
        "final_amount": _money(reconstructed),
        "confidence": 0.5,
    }


def comparator_by_name(name: str, train: list[Task] | None = None):
    if name in {
        "schema_only",
        "modal_constant",
        "explicit_lookup",
        "naive_latest",
        "evidence_oracle",
    }:
        return control_by_name(name, train if name == "modal_constant" else None)
    if name == "consensus_no_amend":
        return consensus_no_amend
    if name == "consensus_amount_only":
        return consensus_amount_only
    raise KeyError(name)


def comparator_outputs(
    train: list[Task], eval_tasks: list[Task]
) -> dict[str, list[dict[str, Any]]]:
    outputs = {}
    for name in CONTROL_NAMES:
        control = comparator_by_name(name, train)
        outputs[name] = [control(task.initial_state) for task in eval_tasks]
    return outputs


def comparator_correct_vectors(
    train: list[Task], eval_tasks: list[Task]
) -> tuple[dict[str, list[bool]], dict[str, list[dict[str, Any]]]]:
    outputs = comparator_outputs(train, eval_tasks)
    vectors = {
        name: [
            strict_schema_valid(output) and verifier_hidden_reconciliation_v0(task, output)
            for task, output in zip(eval_tasks, rows, strict=True)
        ]
        for name, rows in outputs.items()
    }
    return vectors, outputs


def correctness_components(task: Task, parsed: dict[str, Any] | None) -> dict[str, bool]:
    expected = task.gold
    return {
        "verdict": parsed is not None and parsed.get("verdict") == expected["verdict"],
        "applied_amendment": parsed is not None
        and parsed.get("applied_amendment") is expected["applied_amendment"],
        "final_amount": parsed is not None
        and amount_matches(parsed.get("final_amount"), expected["final_amount"]),
    }


def calibration_statistics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Exact frozen calibration statistics over strict-schema-valid rows only."""

    usable = [
        (float(row["confidence"]), bool(row["correct"]))
        for row in rows
        if row.get("strict_schema_valid") and isinstance(row.get("confidence"), (int, float))
    ]
    n = len(usable)
    if not usable:
        return {
            "population": (
                "strict-schema-valid rows only; schema-invalid rows excluded with no imputation"
            ),
            "eligible": 0,
            "missing_or_excluded": len(rows),
            "mean_confidence": None,
            "empirical_accuracy": None,
            "mean_confidence_minus_accuracy": None,
            "brier_score": None,
            "ece_fixed_10_bin": None,
            "bins": [],
        }
    bins = []
    ece = 0.0
    for index in range(10):
        lo = index / 10
        hi = (index + 1) / 10
        members = [
            pair for pair in usable if (lo <= pair[0] < hi or (index == 9 and pair[0] == 1.0))
        ]
        count = len(members)
        mean_conf = sum(pair[0] for pair in members) / count if count else None
        accuracy = sum(float(pair[1]) for pair in members) / count if count else None
        gap = (accuracy - mean_conf) if count else None
        if count:
            ece += count / n * abs(gap)
        bins.append(
            {
                "bin": index,
                "lower_inclusive": lo,
                "upper_exclusive": hi,
                "upper_inclusive_at_final_bin": index == 9,
                "n": count,
                "mean_confidence": mean_conf,
                "empirical_accuracy": accuracy,
                "accuracy_minus_confidence": gap,
            }
        )
    mean_confidence = sum(pair[0] for pair in usable) / n
    accuracy = sum(float(pair[1]) for pair in usable) / n
    brier = sum((pair[0] - float(pair[1])) ** 2 for pair in usable) / n
    return {
        "population": (
            "strict-schema-valid rows only; schema-invalid rows excluded with no imputation"
        ),
        "eligible": n,
        "missing_or_excluded": len(rows) - n,
        "mean_confidence": mean_confidence,
        "empirical_accuracy": accuracy,
        "mean_confidence_minus_accuracy": mean_confidence - accuracy,
        "brier_score": brier,
        "ece_fixed_10_bin": ece,
        "bins": bins,
        "interpretation": (
            "descriptive fixed-artifact calibration only; never a gate and no population inference"
        ),
    }


def clopper_pearson_upper(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    return 1.0 if k == n else float(beta.ppf(0.95, k + 1, n - k))


def outcome_label(strict_correct_count: int, repeat_correctness_changed: int) -> str:
    if strict_correct_count <= BELOW_NON_ORACLE_COUNT:
        return "BELOW_STRONGEST_NON_ORACLE_PROGRAMMATIC_COMPARATOR_FIXED_ARTIFACT"
    if strict_correct_count >= POSITIVE_COUNT:
        if repeat_correctness_changed == 0:
            return "FIXED_SUITE_NON_ORACLE_PROGRAMMATIC_COMPARATOR_CORRECTNESS_STABLE_SEPARATION"
        return "FIXED_SUITE_NON_ORACLE_PROGRAMMATIC_COMPARATOR_SEPARATION_STABILITY_SENSITIVE"
    if strict_correct_count >= WEAK_SEPARATOR_COUNT:
        return "WEAK_COMPARATOR_SEPARATION_ONLY"
    return "SEPARATION_NOT_OBSERVED_FIXED_ARTIFACT"


def severity_cost_report(outcome_rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, dict[str, Any]] = {}
    total_weight = 0.0
    incorrect_weight = 0.0
    for row in outcome_rows:
        severity = str(row["severity"])
        group = groups.setdefault(
            severity,
            {
                "tasks": 0,
                "incorrect": 0,
                "severity_weight": SEVERITY_COST_WEIGHTS[severity],
                "incorrect_weighted_mass": 0.0,
            },
        )
        weight = SEVERITY_COST_WEIGHTS[severity]
        group["tasks"] += 1
        total_weight += weight
        if not row["strict_contract_correct"]:
            group["incorrect"] += 1
            group["incorrect_weighted_mass"] += weight
            incorrect_weight += weight
    return {
        "weights_source": (
            "src/lossbench/costs/profiles/reconciliation.yaml severity_costs; "
            "descriptive unitless analyst-review weights, not calibrated dollars"
        ),
        "total_possible_weighted_mass": total_weight,
        "incorrect_weighted_mass": incorrect_weight,
        "incorrect_weighted_mass_fraction": incorrect_weight / total_weight
        if total_weight
        else 0.0,
        "by_severity": groups,
        "gate": "none; mandatory outcome context only",
    }


def conservative_feasibility() -> dict[str, Any]:
    tail_allowance = TAIL_ROWS_AT_ONE_PERCENT * OBSERVED_MAX_POSITIVE_CPU_RESIDUAL_SECONDS
    uplifted = CENTRAL_STRESS_CPU_SECONDS * (1.0 + ADVERSE_LOAD_UPLIFT_FRACTION)
    conservative_cpu = uplifted + tail_allowance + MODEL_LOAD_CPU_ACCOUNTING_ALLOWANCE_SECONDS
    return {
        "method": (
            "all-64-token mean-cost stress plus registered 10% sustained adverse-load uplift, "
            "seven maximum-positive-residual tail rows, and model-load accounting allowance"
        ),
        "base_all_cap_stress_cpu_seconds": CENTRAL_STRESS_CPU_SECONDS,
        "adverse_load_uplift_fraction": ADVERSE_LOAD_UPLIFT_FRACTION,
        "tail_rows_at_one_percent": TAIL_ROWS_AT_ONE_PERCENT,
        "max_positive_cpu_residual_seconds": OBSERVED_MAX_POSITIVE_CPU_RESIDUAL_SECONDS,
        "tail_allowance_cpu_seconds": tail_allowance,
        "model_load_accounting_allowance_cpu_seconds": MODEL_LOAD_CPU_ACCOUNTING_ALLOWANCE_SECONDS,
        "conservative_generation_cpu_seconds": conservative_cpu,
        "generation_cpu_cap_seconds": GENERATION_CPU_CAP_SECONDS,
        "base_margin_cpu_seconds": GENERATION_CPU_CAP_SECONDS - CENTRAL_STRESS_CPU_SECONDS,
        "conservative_margin_cpu_seconds": GENERATION_CPU_CAP_SECONDS - conservative_cpu,
        "go": conservative_cpu <= GENERATION_CPU_CAP_SECONDS,
        "interpretation": (
            "This is a fail-closed budgeting screen, not a statistical upper bound. "
            "Heavy-tailed shared-machine cost cannot be bounded from the D030 operational sample."
        ),
    }


def fixed_stratified_bootstrap_difference(
    model: list[bool], comparator: list[bool], seeds: list[int], resamples: int = 20_000
) -> list[float]:
    """Descriptive seed-cluster bootstrap; three seeds are strata, not replication."""

    rng = np.random.default_rng(20261208)
    by_seed = {
        seed: [i for i, value in enumerate(seeds) if value == seed] for seed in sorted(set(seeds))
    }
    seed_values = sorted(by_seed)
    differences = np.empty(resamples)
    for draw in range(resamples):
        chosen_seeds = rng.choice(seed_values, size=len(seed_values), replace=True)
        model_correct = 0
        comparator_correct = 0
        total = 0
        for seed in chosen_seeds:
            indexes = np.asarray(by_seed[int(seed)], dtype=int)
            take = rng.choice(indexes, size=len(indexes), replace=True)
            model_correct += int(np.asarray(model, dtype=bool)[take].sum())
            comparator_correct += int(np.asarray(comparator, dtype=bool)[take].sum())
            total += len(indexes)
        differences[draw] = model_correct / total - comparator_correct / total
    return [float(np.quantile(differences, 0.025)), float(np.quantile(differences, 0.975))]


def incomplete_summary(reason: str, label: str) -> dict[str, Any]:
    return {
        "schema_version": "vnext-hidden-pilot-v1-summary-1.0",
        "outcome_label": label,
        "failure_interpretation": reason,
        "accuracy_scored": False,
        "model_capability_claim": "none",
        "note": (
            "Pre-inference fallback or post-start incomplete evidence; no positive or "
            "negative capability claim."
        ),
    }


def file_manifest_entry(path: Path, root: Path, role: str, evidence_class: str) -> dict[str, Any]:
    return {
        "path": str(path.relative_to(root)),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "schema_role": role,
        "evidence_class": evidence_class,
    }


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
