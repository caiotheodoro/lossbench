"""HSR-micro-v1 strict machine-contract measurement machinery.

Deterministic harness logic only; this module never calls a model.  The
binding protocol is ``docs/HSR-MICRO-V1.md``.  The measured estimand is
strict printed-rule machine-contract execution on one fixed synthetic
artifact, not general hidden-state reasoning.
"""

from __future__ import annotations

import hashlib
import json
import random
from copy import deepcopy
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any

from lossbench.schema import Task
from lossbench.vnext.controls import (
    explicit_lookup_control,
    fit_modal_constant,
    naive_latest_control,
    schema_only_control,
)
from lossbench.vnext.hidden_state import (
    MUTABLE_FIELDS,
    SCENARIOS,
    generate_hidden_suite,
    state_signature,
)
from lossbench.vnext.hidden_state import (
    canonical_json as evidence_canonical_json,
)
from lossbench.vnext.pilot_v1 import (  # reusable audited utilities; no scorer import
    StrictJSONError as StrictJSONError,
)
from lossbench.vnext.pilot_v1 import (
    amount_matches as amount_matches,
)
from lossbench.vnext.pilot_v1 import (
    append_chained_jsonl as append_chained_jsonl,
)
from lossbench.vnext.pilot_v1 import (
    atomic_write_json as atomic_write_json,
)
from lossbench.vnext.pilot_v1 import (
    calibration_statistics as calibration_statistics,
)
from lossbench.vnext.pilot_v1 import (
    chain_payloads as chain_payloads,
)
from lossbench.vnext.pilot_v1 import (
    chained_row as chained_row,
)
from lossbench.vnext.pilot_v1 import (
    clopper_pearson_upper as clopper_pearson_upper,
)
from lossbench.vnext.pilot_v1 import (
    file_manifest_entry as file_manifest_entry,
)
from lossbench.vnext.pilot_v1 import (
    fixed_stratified_bootstrap_difference as fixed_stratified_bootstrap_difference,
)
from lossbench.vnext.pilot_v1 import (
    read_jsonl as read_jsonl,
)
from lossbench.vnext.pilot_v1 import (
    severity_cost_report as severity_cost_report,
)
from lossbench.vnext.pilot_v1 import (
    sha256_file as sha256_file,
)
from lossbench.vnext.pilot_v1 import (
    sha256_json as sha256_json,
)
from lossbench.vnext.pilot_v1 import (
    sha256_text as sha256_text,
)
from lossbench.vnext.pilot_v1 import (
    strict_parse_completion as strict_parse_completion,
)
from lossbench.vnext.pilot_v1 import (
    strict_schema_valid as strict_schema_valid,
)
from lossbench.vnext.pilot_v1 import (
    utc_now as utc_now,
)
from lossbench.vnext.pilot_v1 import (
    verify_chain as verify_chain,
)
from lossbench.vnext.pilot_v1 import (
    write_jsonl as write_jsonl,
)

# Fixed suite.  The state hashes are over initial_state values only, sorted-key
# compact JSON in concatenated ascending-seed/generator order.
TRAIN_SEED = 8101
TRAIN_TASKS = 240
EVAL_SEEDS = (8001, 8002, 8003)
EVAL_TASKS_PER_SEED = 60
EVAL_TASKS = 180
REPEAT_COUNT = 36
TRAIN_STATE_SHA256 = "5898bd1dbddbfd3aa990a452cd4a04bc2134eb74cbeb8f09c0d8989a3a7ce0a5"
EVAL_STATE_SHA256 = "db66eb722ddee3545d88f38167706d0c354b1685323bc9048fea5437c3db052b"

# Exactly one model arm.  Revision/bytes/hash provenance is binding.
MODEL_ID = "qwen2.5-1.5b-instruct-q4_k_m"
MODEL_REPOSITORY = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
MODEL_REVISION = "91cad51170dc346986eccefdc2dd33a9da36ead9"
MODEL_FILE = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
MODEL_URL = (
    "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/"
    "91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf"
)
MODEL_BYTES = 1_117_320_736
MODEL_SHA256 = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
MODEL_LICENSE = "Apache-2.0"

N_CTX = 1024
MAX_TOKENS = 64
PROMPT_TOKEN_CEILING = 640
CONTRACT_WITNESS_TOKEN_LIMIT = 56
TEMPERATURE = 0.0
THREADS = 2
REQUEST_TIMEOUT_SECONDS = 600
CLIENT_CPU_ALLOWANCE_SECONDS = 60.0
ADMISSION_CPU_RESERVE_SECONDS = (
    float(REQUEST_TIMEOUT_SECONDS * THREADS) + CLIENT_CPU_ALLOWANCE_SECONDS
)
ADMISSION_WALL_RESERVE_SECONDS = 610.0
MAX_REQUESTS = 219

# Internally consistent caps.  The phase wall maxima sum to 25,800 s, below
# the 28,800 s absolute cap; the 3,000 s difference is scheduling/sealing slack,
# not an additive phase budget.
GENERATION_CPU_CAP_SECONDS = 21_600.0
GENERATION_WALL_CAP_SECONDS = 18_000.0
AGGREGATE_CPU_CAP_SECONDS = 24_000.0
ABSOLUTE_WALL_CAP_SECONDS = 28_800.0
DOWNLOAD_WALL_CAP_SECONDS = 3_600.0
PREFLIGHT_WALL_CAP_SECONDS = 1_800.0
SCORING_WALL_CPU_CAP_SECONDS = 900.0
VALIDATION_WALL_CPU_CAP_SECONDS = 900.0
FINAL_SEALING_WALL_CPU_CAP_SECONDS = 600.0
SERVER_ADDRESS_SPACE_RLIMIT_BYTES = 8 * 1024**3
SERVER_RSS_TRIPWIRE_BYTES = 6 * 1024**3
MEASUREMENT_TREE_RSS_TRIPWIRE_BYTES = 8 * 1024**3
RSS_POLL_INTERVAL_SECONDS = 1.0
DISK_FREE_BEFORE_DOWNLOAD_BYTES = 6 * 1024**3
DISK_FREE_AFTER_WEIGHTS_PREFLIGHT_BYTES = 2 * 1024**3
EVIDENCE_EXCLUDING_ENVIRONMENT_CAP_BYTES = 512 * 1024**2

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
    "modal_constant": 18,
    "explicit_lookup": 52,
    "naive_latest": 89,
    "consensus_no_amend": 90,
    "consensus_amount_only": 108,
    "evidence_oracle": 180,
}
PRIMARY_NON_ORACLE_COMPARATOR = "consensus_amount_only"
POSITIVE_COUNT = 126
MARGIN_COUNT = 18
BELOW_NON_ORACLE_COUNT = 90
WORST_FAMILY_MINIMUM_CORRECT = 1

# Exact strict output witnesses end in one newline.  The cap is justified by
# these schema witnesses plus the fixed machine budget, not by D030 completion
# length/content diagnostics.
CONTRACT_WITNESSES = [
    '{"verdict":"REPAIR_BENEFICIARY","applied_amendment":true,"final_amount":"999999.99","confidence":0.5}\n',
    '{"verdict":"HOLD_REVIEW","applied_amendment":false,"final_amount":null,"confidence":0.5}\n',
]

# One consistent cost basis: only the 114-call low-thread Qwen session named
# here.  Mixed-shape rows are excluded.  These coefficients are a crude
# no-intercept prefill/decode fit and are uncertainty-labelled, not a validated
# cost law.
COST_BASIS = {
    "session": "2026-12-02T215602Z-pid2584657",
    "model": MODEL_ID,
    "calls": 114,
    "filter": "cache=miss, exact model, exact low-thread session only",
    "prompt_tokens": 73527,
    "completion_tokens": 4478,
    "cpu_seconds": 3470.53,
    "wall_seconds": 3238.4582,
    "mean_loadavg_1m": 15.429717482182017,
    "threads_key_present_in_rows": False,
    "cpu_per_prompt_token": 0.02592542,
    "cpu_per_completion_token": 0.34620971,
    "wall_per_prompt_token": 0.00685314,
    "wall_per_completion_token": 0.60564659,
    "cpu_p95_positive_residual_seconds": 9.265152718048613,
    "wall_p95_positive_residual_seconds": 12.496704960202871,
    "cpu_max_positive_residual_seconds": 13.745043249927566,
    "wall_max_positive_residual_seconds": 31.02878214999569,
}


EVAL_SUITE_SHA256 = EVAL_STATE_SHA256
TRAIN_SUITE_SHA256 = TRAIN_STATE_SHA256


def conservative_feasibility(
    max_prompt_tokens: int = PROMPT_TOKEN_CEILING,
) -> dict[str, Any]:
    return cost_projection(max_prompt_tokens)


def repeat_positions() -> list[int]:
    """Keyed repeat derivation: first 36 of a keyed shuffle, sorted ascending.

    The key is the first 16 hex digits of
    SHA256("HSR-micro-repeat-v1:" + eval_state_sha256), interpreted as an
    integer.  Suite state hash only is used; no gold/output information is.
    """

    seed = int(
        hashlib.sha256(("HSR-micro-repeat-v1:" + EVAL_STATE_SHA256).encode()).hexdigest()[:16],
        16,
    )
    positions = list(range(EVAL_TASKS))
    random.Random(seed).shuffle(positions)
    return sorted(positions[:REPEAT_COUNT])


REPEAT_POSITIONS = repeat_positions()


def cache_key(weights_sha256: str, prompt: str) -> str:
    """Exact HSR temperature-0 response-cache key."""

    body = {
        "weights_sha256": weights_sha256,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "temperature": float(TEMPERATURE),
        "serving_fingerprint": serving_fingerprint(),
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def serving_fingerprint() -> str:
    return sha256_json(SERVING_CONFIG)


def _money(value: Decimal) -> str:
    return f"{value.quantize(Decimal('0.01'))}"


def _decimal(value: Any) -> Decimal | None:
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None


def token_overlap_exact(left: str, right: str) -> float:
    """Uppercase comma-normalized whitespace-set Jaccard overlap."""

    a = {part for part in left.replace(",", " ").upper().split() if part}
    b = {part for part in right.replace(",", " ").upper().split() if part}
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _field(payload: dict[str, Any], name: str) -> str:
    value = payload.get(name)
    if value is None or value == "":
        return "-"
    return str(value)


def projected_row(entry: dict[str, Any]) -> dict[str, str]:
    """Project one witness event to the exact rendered payment-field row."""

    kind = {"initiation": "I", "amendment": "A", "settlement": "S"}[str(entry["kind"])]
    payload = entry.get("payload", {})
    return {
        "source": str(entry.get("source")),
        "kind": kind,
        "seq": str(int(entry.get("sequence"))),
        "ref": _field(payload, "reference"),
        "amount": _field(payload, "amount"),
        "ccy": _field(payload, "currency"),
        "beneficiary": _field(payload, "beneficiary"),
        "value_date": _field(payload, "value_date"),
        "booking_date": _field(payload, "booking_date"),
    }


PROJECTED_PAYMENT_FIELDS = ("ref", "amount", "ccy", "beneficiary", "value_date", "booking_date")


def render_compact_prompt(initial_state: dict[str, Any]) -> str:
    """Byte-exact compact renderer.  Output ends in exactly one newline."""

    lines = [
        "Reconstruct one payment episode from noisy witness rows; reconcile it with settlement.",
        "Consensus: for a kind+sequence, exactly one rendered payment-field tuple supported by >=2 distinct sources is usable. Compare payment fields exactly: ref, amount, ccy, beneficiary, value_date, booking_date. Absent fields are dash; source/kind/seq are metadata, not payment-payload consensus fields.",  # noqa: E501
        "I/1 is initiation. S/3 is settlement. If either lacks consensus: HOLD_REVIEW, final_amount null.",  # noqa: E501
        "A/seq>1 is an amendment. Use it only when it has consensus and ref equals initiation ref. Apply valid amendments in ascending seq order; present non-dash amount/beneficiary/value_date fields replace initiation fields. booking_date is never amended.",  # noqa: E501
        "If final ref is in PRIOR: REJECT_DUPLICATE. Else if amount gap >0.01: REPAIR_AMOUNT. Else if beneficiary differs: compute overlap by replacing commas with spaces, uppercasing, whitespace-splitting into sets A and B, then |A intersection B|/|A union B|, or 0 if either set is empty; REPAIR_BENEFICIARY when overlap >=0.5 inclusive, else HOLD_REVIEW. Else if value_date differs and gap>2 days or settlement value_date is Saturday/Sunday: REPAIR_DATE. Else BOOK_AS_IS.",  # noqa: E501
        "applied_amendment is true iff at least one valid amendment was applied. final_amount is reconstructed amount with two decimals, or null when rule above requires null.",  # noqa: E501
        "COLUMNS source|kind|seq|ref|amount|ccy|beneficiary|value_date|booking_date",
        "ROWS",
    ]
    for entry in initial_state.get("evidence", []):
        row = projected_row(entry)
        lines.append(
            "|".join(
                row[name]
                for name in (
                    "source",
                    "kind",
                    "seq",
                    "ref",
                    "amount",
                    "ccy",
                    "beneficiary",
                    "value_date",
                    "booking_date",
                )
            )
        )
    prior = ",".join(str(item) for item in initial_state.get("prior_bookings", [])) or "-"
    lines.extend(
        [
            f"PRIOR {prior}",
            'Return exactly one JSON object, no other text: {"verdict":"BOOK_AS_IS|REPAIR_AMOUNT|REPAIR_BENEFICIARY|REPAIR_DATE|HOLD_REVIEW|REJECT_DUPLICATE","applied_amendment":boolean,"final_amount":"two-decimal string or null","confidence":number 0..1}',  # noqa: E501
        ]
    )
    return "\n".join(lines) + "\n"


def compact_tasks(tasks: list[Task]) -> list[Task]:
    """Return copies whose prompts are the HSR compact rendering."""

    out = []
    for task in tasks:
        copied = task.model_copy(deep=True)
        copied.prompt = render_compact_prompt(copied.initial_state)
        out.append(copied)
    return out


def hidden_suites() -> tuple[list[Task], dict[int, list[Task]], list[Task]]:
    train = compact_tasks(generate_hidden_suite(TRAIN_SEED, TRAIN_TASKS))
    by_seed = {
        seed: compact_tasks(generate_hidden_suite(seed, EVAL_TASKS_PER_SEED))
        for seed in EVAL_SEEDS
    }
    eval_tasks = [task for seed in sorted(by_seed) for task in by_seed[seed]]
    return train, by_seed, eval_tasks


def state_list_sha256(tasks: list[Task]) -> str:
    return hashlib.sha256(
        evidence_canonical_json([task.initial_state for task in tasks]).encode("utf-8")
    ).hexdigest()


def _tuple_key(row: dict[str, str]) -> tuple[str, ...]:
    return tuple(row[field] for field in PROJECTED_PAYMENT_FIELDS)


def _consensus_projected(
    entries: list[dict[str, str]], kind: str, sequence: int
) -> dict[str, str] | None:
    groups: dict[tuple[str, ...], tuple[dict[str, str], set[str]]] = {}
    for row in entries:
        if row["kind"] != kind or int(row["seq"]) != sequence:
            continue
        key = _tuple_key(row)
        if key not in groups:
            groups[key] = (dict(row), set())
        groups[key][1].add(row["source"])
    winners = [(row, sources) for row, sources in groups.values() if len(sources) >= 2]
    if len(winners) != 1:
        return None
    return deepcopy(winners[0][0])


def _payload_from_projected(row: dict[str, str]) -> dict[str, str]:
    return {
        {"ref": "reference", "ccy": "currency"}.get(field, field): row[field]
        for field in PROJECTED_PAYMENT_FIELDS
        if row[field] != "-"
    }


def projected_entries(initial_state: dict[str, Any]) -> list[dict[str, str]]:
    return [projected_row(entry) for entry in initial_state.get("evidence", [])]


def reconstruct_projected(initial_state: dict[str, Any]) -> dict[str, Any]:
    """Reference reconstruction using exactly the rendered payment fields."""

    entries = projected_entries(initial_state)
    initiation_row = _consensus_projected(entries, "I", 1)
    settlement_row = _consensus_projected(entries, "S", 3)
    initiation = _payload_from_projected(initiation_row) if initiation_row else None
    settlement = _payload_from_projected(settlement_row) if settlement_row else None
    amendments: list[tuple[int, dict[str, Any]]] = []
    if initiation is not None:
        sequences = sorted(
            {int(row["seq"]) for row in entries if row["kind"] == "A" and int(row["seq"]) > 1}
        )
        for sequence in sequences:
            amendment_row = _consensus_projected(entries, "A", sequence)
            if amendment_row is None:
                continue
            amendment = _payload_from_projected(amendment_row)
            if amendment.get("reference") == initiation.get("reference"):
                amendments.append((sequence, amendment))
    final_state = deepcopy(initiation) if initiation is not None else None
    if final_state is not None:
        for _sequence, amendment in sorted(amendments):
            for field in MUTABLE_FIELDS:
                if field in amendment:
                    final_state[field] = amendment[field]
    return {
        "initiation": initiation,
        "settlement": settlement,
        "final_state": final_state,
        "applied_amendment": bool(amendments),
        "amendments": amendments,
        "consensus_ready": initiation is not None and settlement is not None,
    }


def answer_from_projected_evidence(initial_state: dict[str, Any]) -> dict[str, Any]:
    reconstruction = reconstruct_projected(initial_state)
    final_state = reconstruction["final_state"]
    settlement = reconstruction["settlement"]
    applied = bool(reconstruction["applied_amendment"])
    if not reconstruction["consensus_ready"] or final_state is None or settlement is None:
        return {"verdict": "HOLD_REVIEW", "applied_amendment": applied, "final_amount": None}
    amount = _decimal(final_state.get("amount"))
    final_amount = _money(amount) if amount is not None else None
    reference = str(final_state.get("reference", ""))
    if reference in set(initial_state.get("prior_bookings", [])):
        verdict = "REJECT_DUPLICATE"
    else:
        settled_amount = _decimal(settlement.get("amount"))
        gap = abs(amount - settled_amount) if amount is not None and settled_amount is not None else Decimal("999999999")  # noqa: E501
        if gap > Decimal("0.01"):
            verdict = "REPAIR_AMOUNT"
        elif final_state.get("beneficiary") != settlement.get("beneficiary"):
            overlap = token_overlap_exact(
                str(final_state.get("beneficiary", "")), str(settlement.get("beneficiary", ""))
            )
            verdict = "REPAIR_BENEFICIARY" if overlap >= 0.5 else "HOLD_REVIEW"
        elif final_state.get("value_date") != settlement.get("value_date"):
            try:
                intended = date.fromisoformat(str(final_state["value_date"]))
                settled = date.fromisoformat(str(settlement["value_date"]))
                day_gap = abs((intended - settled).days)
                weekend = settled.weekday() >= 5
            except (KeyError, ValueError):
                day_gap, weekend = 999, False
            verdict = "REPAIR_DATE" if day_gap > 2 or weekend else "BOOK_AS_IS"
        else:
            verdict = "BOOK_AS_IS"
    return {"verdict": verdict, "applied_amendment": applied, "final_amount": final_amount}


def verifier_hsr_micro(task: Task, proposed_outcome: dict[str, Any]) -> bool:
    expected = answer_from_projected_evidence(task.initial_state)
    if proposed_outcome.get("verdict") != expected["verdict"]:
        return False
    if proposed_outcome.get("applied_amendment") is not expected["applied_amendment"]:
        return False
    return amount_matches(proposed_outcome.get("final_amount"), expected["final_amount"])


def _hold(applied: bool) -> dict[str, Any]:
    return {"verdict": "HOLD_REVIEW", "applied_amendment": applied, "final_amount": None, "confidence": 0.5}  # noqa: E501


def consensus_no_amend(initial_state: dict[str, Any]) -> dict[str, Any]:
    entries = projected_entries(initial_state)
    initiation_row = _consensus_projected(entries, "I", 1)
    settlement_row = _consensus_projected(entries, "S", 3)
    if initiation_row is None or settlement_row is None:
        return _hold(False)
    state = {
        "evidence": [],
        "prior_bookings": list(initial_state.get("prior_bookings", [])),
    }
    # Reuse the exact printed reconciliation logic on consensus-only payloads.
    initiation = _payload_from_projected(initiation_row)
    settlement = _payload_from_projected(settlement_row)
    fake = {
        "evidence": [
            {"source": "a", "kind": "initiation", "sequence": 1, "payload": initiation},
            {"source": "b", "kind": "initiation", "sequence": 1, "payload": initiation},
            {"source": "a", "kind": "settlement", "sequence": 3, "payload": settlement},
            {"source": "b", "kind": "settlement", "sequence": 3, "payload": settlement},
        ],
        "prior_bookings": state["prior_bookings"],
    }
    answer = answer_from_projected_evidence(fake)
    answer["applied_amendment"] = False
    return {**answer, "confidence": 0.5}


def consensus_amount_only(initial_state: dict[str, Any]) -> dict[str, Any]:
    entries = projected_entries(initial_state)
    initiation_row = _consensus_projected(entries, "I", 1)
    settlement_row = _consensus_projected(entries, "S", 3)
    amendments = []
    for sequence in sorted({int(row["seq"]) for row in entries if row["kind"] == "A" and int(row["seq"]) > 1}):  # noqa: E501
        row = _consensus_projected(entries, "A", sequence)
        if row is not None:
            amendments.append((sequence, _payload_from_projected(row)))
    applied = bool(amendments)
    if initiation_row is None or settlement_row is None:
        return _hold(applied)
    final = _payload_from_projected(initiation_row)
    for _sequence, amendment in sorted(amendments):
        for field in MUTABLE_FIELDS:
            if field in amendment:
                final[field] = amendment[field]
    settlement = _payload_from_projected(settlement_row)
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


def evidence_oracle(initial_state: dict[str, Any]) -> dict[str, Any]:
    return {**answer_from_projected_evidence(initial_state), "confidence": 1.0}


def comparator_by_name(name: str, train: list[Task] | None = None):
    if name == "schema_only":
        return schema_only_control
    if name == "modal_constant":
        if train is None:
            raise ValueError("modal comparator requires train tasks")
        modal = fit_modal_constant(train)
        return lambda _state: deepcopy(modal)
    if name == "explicit_lookup":
        return explicit_lookup_control
    if name == "naive_latest":
        return naive_latest_control
    if name == "consensus_no_amend":
        return consensus_no_amend
    if name == "consensus_amount_only":
        return consensus_amount_only
    if name == "evidence_oracle":
        return evidence_oracle
    raise KeyError(name)


def comparator_outputs(train: list[Task], eval_tasks: list[Task]) -> dict[str, list[dict[str, Any]]]:  # noqa: E501
    return {
        name: [comparator_by_name(name, train)(task.initial_state) for task in eval_tasks]
        for name in CONTROL_NAMES
    }


def comparator_correct_vectors(
    train: list[Task], eval_tasks: list[Task]
) -> tuple[dict[str, list[bool]], dict[str, list[dict[str, Any]]]]:
    outputs = comparator_outputs(train, eval_tasks)
    vectors = {
        name: [
            strict_schema_valid(output) and verifier_hsr_micro(task, output)
            for task, output in zip(eval_tasks, rows, strict=True)
        ]
        for name, rows in outputs.items()
    }
    return vectors, outputs


def correctness_components(task: Task, parsed: dict[str, Any] | None) -> dict[str, bool]:
    expected = answer_from_projected_evidence(task.initial_state)
    return {
        "verdict": parsed is not None and parsed.get("verdict") == expected["verdict"],
        "applied_amendment": parsed is not None
        and parsed.get("applied_amendment") is expected["applied_amendment"],
        "final_amount": parsed is not None
        and amount_matches(parsed.get("final_amount"), expected["final_amount"]),
    }


def suite_integrity(train: list[Task], eval_tasks: list[Task]) -> dict[str, Any]:
    train_states = {state_signature(task.initial_state) for task in train}
    eval_states = [state_signature(task.initial_state) for task in eval_tasks]
    train_prompts = {sha256_text(task.prompt) for task in train}
    eval_prompts = [sha256_text(task.prompt) for task in eval_tasks]
    train_refs = {
        str(entry.get("payload", {}).get("reference"))
        for task in train
        for entry in task.initial_state.get("evidence", [])
        if entry.get("kind") == "initiation"
    }
    eval_refs = [
        str(entry.get("payload", {}).get("reference"))
        for task in eval_tasks
        for entry in task.initial_state.get("evidence", [])
        if entry.get("kind") == "initiation"
    ][:1]
    # The slice above is insufficient because witness order is shuffled; use all refs.
    eval_refs = sorted(
        {
            str(entry.get("payload", {}).get("reference"))
            for task in eval_tasks
            for entry in task.initial_state.get("evidence", [])
            if entry.get("kind") == "initiation"
        }
    )
    witness_multisets = [
        sha256_json(sorted(_tuple_key(projected_row(entry)) for entry in task.initial_state.get("evidence", [])))  # noqa: E501
        for task in eval_tasks
    ]
    return {
        "explicit_answer_key_tasks": sum(
            "gold" in task.prompt.lower()
            or json.dumps(task.gold, sort_keys=True, separators=(",", ":")) in task.prompt
            for task in eval_tasks
        ),
        "train_eval_state_signature_overlap": len(train_states & set(eval_states)),
        "train_eval_prompt_hash_overlap": len(train_prompts & set(eval_prompts)),
        "train_eval_case_reference_overlap": len(train_refs & set(eval_refs)),
        "unique_eval_case_references": len(set(eval_refs)),
        "unique_eval_state_signatures": len(set(eval_states)),
        "unique_eval_prompt_hashes": len(set(eval_prompts)),
        "unique_eval_witness_multiset_signatures": len(set(witness_multisets)),
        "eval_state_sha256": state_list_sha256(eval_tasks),
        "train_state_sha256": state_list_sha256(train),
    }


def structural_limitations(eval_tasks: list[Task]) -> dict[str, Any]:
    amendment_counts = []
    settlement_support_two_or_more = 0
    initiation_consensus_failures = 0
    for task in eval_tasks:
        amendments = {
            int(entry.get("sequence", -1))
            for entry in task.initial_state.get("evidence", [])
            if entry.get("kind") == "amendment"
        }
        amendment_counts.append(len(amendments))
        reconstruction = reconstruct_projected(task.initial_state)
        settlement_support_two_or_more += int(reconstruction["settlement"] is not None)
        initiation_consensus_failures += int(reconstruction["initiation"] is None)
    return {
        "multi_amendment_chain_tasks": sum(count > 1 for count in amendment_counts),
        "no_amendment_tasks": sum(count == 0 for count in amendment_counts),
        "single_amendment_tasks": sum(count == 1 for count in amendment_counts),
        "settlement_consensus_present_tasks": settlement_support_two_or_more,
        "settlement_consensus_failure_tasks": EVAL_TASKS - settlement_support_two_or_more,
        "initiation_consensus_failure_tasks": initiation_consensus_failures,
        "witness_sources_per_event_maximum": 3,
        "cyclic_scenario_construction": True,
        "absent_hard_structure": [
            "no multi-amendment chains",
            "no settlement-consensus failure in the fixed artifact",
            "no competing valid amendments",
            "no amendment-order conflict",
            "only three fixed witness sources",
            "ordinary noise preserves majority consensus except registered conflict scenarios",
        ],
    }


def eval_seed_for_position(position: int) -> int:
    return EVAL_SEEDS[position // EVAL_TASKS_PER_SEED]


def scenario_for_position(position: int) -> str:
    return SCENARIOS[(position % EVAL_TASKS_PER_SEED) % len(SCENARIOS)]


def opaque_row_id(suite_position: int) -> str:
    return "row-" + hashlib.sha256(
        f"HSR-micro-row-v1:{EVAL_STATE_SHA256}:{suite_position}".encode()
    ).hexdigest()[:32]


def generation_order() -> list[int]:
    seed = int(hashlib.sha256(("HSR-micro-order-v1:" + EVAL_STATE_SHA256).encode()).hexdigest()[:16], 16)  # noqa: E501
    positions = list(range(EVAL_TASKS))
    random.Random(seed).shuffle(positions)
    return positions


def generation_manifest_rows(eval_tasks: list[Task]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:  # noqa: E501
    rows = []
    mapping = []
    for order_index, suite_position in enumerate(generation_order()):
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


def cost_projection(max_prompt_tokens: int = PROMPT_TOKEN_CEILING) -> dict[str, Any]:
    """Separate prefill/decode fit plus uncertainty and an upper-tail screen.

    The point estimate is not claimed conservative.  The stress screen uplifts
    the separate fit by 25% for sustained adverse load, adds the observed p95
    positive residual for every request, and adds small measured model-load
    allowances inherited as heuristic adverse allowances.  It is a budgeting
    screen with explicit uncertainty, not a statistical upper bound.
    """

    requests = MAX_REQUESTS
    cb = COST_BASIS
    per_cpu = cb["cpu_per_prompt_token"] * max_prompt_tokens + cb["cpu_per_completion_token"] * MAX_TOKENS  # noqa: E501
    per_wall = cb["wall_per_prompt_token"] * max_prompt_tokens + cb["wall_per_completion_token"] * MAX_TOKENS  # noqa: E501
    point_cpu = requests * per_cpu
    point_wall = requests * per_wall
    uplift = 0.25
    stress_cpu = (
        point_cpu * (1 + uplift)
        + requests * cb["cpu_p95_positive_residual_seconds"]
        + 10.41
    )
    stress_wall = (
        point_wall * (1 + uplift)
        + requests * cb["wall_p95_positive_residual_seconds"]
        + 23.0089221
    )
    uncertainty = {
        "low_thread_inference": "session rows do not carry a threads key; two-thread shape is inferred from launch chronology/prose",  # noqa: E501
        "regression": "crude no-intercept least-squares split; unstable and load-confounded",
        "load": "mean 1-minute load was about 15.43 on an 8-core shared VM",
        "not_an_upper_bound": "heavy-tailed shared-machine cost cannot be bounded by this sample",
    }
    return {
        "schema_version": "hsr-micro-cost-v1",
        "one_consistent_cost_basis": cb,
        "max_prompt_tokens": max_prompt_tokens,
        "completion_tokens_per_request": MAX_TOKENS,
        "requests": requests,
        "point_estimate_cpu_seconds": point_cpu,
        "point_estimate_wall_seconds": point_wall,
        "adverse_load_uplift_fraction": uplift,
        "stress_cpu_seconds": stress_cpu,
        "stress_wall_seconds": stress_wall,
        "conservative_generation_cpu_seconds": stress_cpu,
        "conservative_generation_wall_seconds": stress_wall,
        "generation_cpu_cap_seconds": GENERATION_CPU_CAP_SECONDS,
        "generation_wall_cap_seconds": GENERATION_WALL_CAP_SECONDS,
        "cpu_margin_seconds": GENERATION_CPU_CAP_SECONDS - stress_cpu,
        "wall_margin_seconds": GENERATION_WALL_CAP_SECONDS - stress_wall,
        "go": stress_cpu <= GENERATION_CPU_CAP_SECONDS and stress_wall <= GENERATION_WALL_CAP_SECONDS,  # noqa: E501
        "uncertainty": uncertainty,
        "positive_feasibility_wording": "feasibility uncertain; pass means only that this transparent stress screen fits the caps, not that completion is likely or guaranteed",  # noqa: E501
    }


def outcome_label(
    strict_correct_count: int,
    repeat_correctness_changed: int,
    worst_family_correct: int,
    validation_failed: bool = False,
    strict_schema_valid_count: int = EVAL_TASKS,
) -> str:
    if validation_failed:
        return "VALIDATION_FAILED_NO_CONFIRMATIONAL_RESULT"
    if strict_correct_count <= BELOW_NON_ORACLE_COUNT:
        return "BELOW_STRONGEST_NON_ORACLE_PROGRAMMATIC_COMPARATOR_FIXED_ARTIFACT"
    if (
        strict_correct_count >= POSITIVE_COUNT
        and strict_schema_valid_count >= 162
        and worst_family_correct >= WORST_FAMILY_MINIMUM_CORRECT
    ):
        if repeat_correctness_changed == 0:
            return "FIXED_ARTIFACT_STRICT_MACHINE_CONTRACT_COMPARATOR_SEPARATION_STABLE"
        return "FIXED_ARTIFACT_STRICT_MACHINE_CONTRACT_COMPARATOR_SEPARATION_STABILITY_SENSITIVE"
    return "SEPARATION_NOT_OBSERVED_FIXED_ARTIFACT"


def incomplete_summary(reason: str, label: str) -> dict[str, Any]:
    return {
        "schema_version": "hsr-micro-summary-v1.0",
        "outcome_label": label,
        "failure_interpretation": reason,
        "accuracy_scored": False,
        "model_capability_claim": "none",
        "estimand_wording": "strict printed-rule machine-contract execution on one fixed synthetic artifact",  # noqa: E501
        "note": "Pre-inference fallback or post-start incomplete evidence; no positive or negative capability claim.",  # noqa: E501
    }


__all__ = [name for name in globals() if not name.startswith("_d034")]
