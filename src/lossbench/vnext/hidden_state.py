"""Hidden-state reconciliation v0: noisy witness evidence over payment episodes.

This module is deliberately outside the frozen D005 suite. It generates a
small synthetic benchmark in which the answer is not named by any explicit
input signal. A solver must reconstruct a multi-step payment episode from
out-of-order, incomplete or corrupted witness evidence, decide which
amendment achieved independent support, and reconcile the reconstructed
instruction with the settlement record.

The verifier reads ``initial_state`` only, never ``task.gold``. Gold labels
are therefore executable and deterministic, but they are not independent
human or operational labels; that limitation is part of the registered v0
protocol in ``docs/VNEXT-HIDDEN-STATE.md``.
"""

from __future__ import annotations

import hashlib
import json
import random
from copy import deepcopy
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any

from lossbench.generate.taxonomy import task_signature
from lossbench.schema import Severity, Task

DOMAIN = "hidden_reconciliation_v0"
VERIFIER = "verifier_hidden_reconciliation_v0"
SOURCES = ("core_system", "bank_message", "operations_note")
MUTABLE_FIELDS = ("amount", "beneficiary", "value_date")
ANSWER_KEYS = ("verdict", "applied_amendment", "final_amount")
VERDICTS = (
    "BOOK_AS_IS",
    "REPAIR_AMOUNT",
    "REPAIR_BENEFICIARY",
    "REPAIR_DATE",
    "HOLD_REVIEW",
    "REJECT_DUPLICATE",
)

SCENARIOS = (
    "clean_no_amendment",
    "valid_amount_amendment",
    "valid_amount_amendment_applied",
    "valid_beneficiary_amendment",
    "valid_date_amendment",
    "decoy_amount_only",
    "unsupported_conflict",
    "duplicate_booking",
    "noisy_amount_witness",
    "beneficiary_hard_hold",
)

SEVERITY_BY_VERDICT = {
    "BOOK_AS_IS": Severity.LOW,
    "REPAIR_AMOUNT": Severity.HIGH,
    "REPAIR_BENEFICIARY": Severity.HIGH,
    "REPAIR_DATE": Severity.MEDIUM,
    "HOLD_REVIEW": Severity.MEDIUM,
    "REJECT_DUPLICATE": Severity.CRITICAL,
}

_BENEFICIARIES = (
    "ACME INDUSTRIES GMBH",
    "NORTHWIND TRADING LTD",
    "BLUE RIDGE ENERGY LLC",
    "GLOBAL MARITIME SA",
    "PACIFIC SUN CORP",
)
_CURRENCIES = ("USD", "EUR", "GBP")
_TOLERANCE = Decimal("0.01")


def _money(value: Decimal) -> str:
    return f"{value.quantize(Decimal('0.01'))}"


def _decimal(value: Any) -> Decimal | None:
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None


def _jsonable(value: Any) -> Any:
    if isinstance(value, Decimal):
        return _money(value)
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def canonical_json(value: Any) -> str:
    """Canonical JSON used for consensus groups, hashes and comparisons."""

    return json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"))


def state_signature(initial_state: dict[str, Any]) -> str:
    """SHA-256 over only the evidence visible to a solver."""

    return hashlib.sha256(canonical_json(initial_state).encode("utf-8")).hexdigest()


def _token_overlap(left: str, right: str) -> float:
    a = {part for part in left.replace(",", " ").upper().split() if part}
    b = {part for part in right.replace(",", " ").upper().split() if part}
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _is_weekend(iso_date: str) -> bool:
    return date.fromisoformat(iso_date).weekday() >= 5


def _canonical_event_key(entry: dict[str, Any]) -> tuple[str, int, str]:
    return (
        str(entry.get("kind")),
        int(entry.get("sequence", -1)),
        canonical_json(entry.get("payload", {})),
    )


def _consensus_payload(
    evidence: list[dict[str, Any]], kind: str, sequence: int
) -> tuple[dict[str, Any] | None, int, list[str]]:
    """Return the payload independently supported by at least two sources.

    Payloads must agree exactly after canonical JSON normalization. The
    returned count is the number of distinct witness sources supporting the
    winning payload. ``variant_count`` counts distinct payload variants at
    that kind/sequence and is exposed for diagnostics.
    """

    groups: dict[tuple[str, int, str], tuple[dict[str, Any], set[str]]] = {}
    variants: set[str] = set()
    for entry in evidence:
        if entry.get("kind") != kind or int(entry.get("sequence", -1)) != sequence:
            continue
        key = _canonical_event_key(entry)
        variants.add(key[2])
        if key not in groups:
            groups[key] = (deepcopy(entry.get("payload", {})), set())
        groups[key][1].add(str(entry.get("source")))
    winners = [
        (payload, sources)
        for (_, _, _), (payload, sources) in groups.items()
        if len(sources) >= 2
    ]
    if len(winners) != 1:
        return None, 0, sorted(variants)
    payload, sources = winners[0]
    return payload, len(sources), sorted(variants)


def reconstruct_episode(initial_state: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct the payment state using only the public evidence rules.

    The rules are deliberately deterministic and published in the prompt:

    1. An initiation or settlement payload is usable only when at least two
       independent witness sources agree on it exactly.
    2. An amendment is valid only when at least two independent sources agree
       on it exactly, its sequence is later than initiation, and its
       reference matches the reconstructed initiation.
    3. Valid amendments are applied in sequence order. Single-witness decoys
       and corrupted minority variants are ignored.
    4. If initiation or settlement lacks consensus, the operational decision
       is HOLD_REVIEW and no final amount is asserted.
    """

    evidence = list(initial_state.get("evidence", []))
    initiation, initiation_support, _ = _consensus_payload(evidence, "initiation", 1)
    settlement, settlement_support, _ = _consensus_payload(evidence, "settlement", 3)
    amendments: list[tuple[int, dict[str, Any], int]] = []
    if initiation is not None:
        amendment_sequences = sorted(
            {
                int(entry.get("sequence", -1))
                for entry in evidence
                if entry.get("kind") == "amendment" and int(entry.get("sequence", -1)) > 1
            }
        )
        for sequence in amendment_sequences:
            payload, support, _ = _consensus_payload(evidence, "amendment", sequence)
            if payload is not None and payload.get("reference") == initiation.get("reference"):
                amendments.append((sequence, payload, support))

    final_state: dict[str, Any] | None = deepcopy(initiation) if initiation is not None else None
    if final_state is not None:
        for _, amendment, _ in sorted(amendments):
            for field in MUTABLE_FIELDS:
                if field in amendment:
                    final_state[field] = amendment[field]

    return {
        "initiation": initiation,
        "settlement": settlement,
        "final_state": final_state,
        "applied_amendment": bool(amendments),
        "amendments": [
            {"sequence": sequence, "payload": payload, "support": support}
            for sequence, payload, support in sorted(amendments)
        ],
        "initiation_support": initiation_support,
        "settlement_support": settlement_support,
        "consensus_ready": initiation is not None and settlement is not None,
    }


def answer_from_evidence(initial_state: dict[str, Any]) -> dict[str, Any]:
    """The reference answer derived solely from the visible evidence state."""

    reconstruction = reconstruct_episode(initial_state)
    final_state = reconstruction["final_state"]
    settlement = reconstruction["settlement"]
    applied = bool(reconstruction["applied_amendment"])

    if not reconstruction["consensus_ready"] or final_state is None or settlement is None:
        return {
            "verdict": "HOLD_REVIEW",
            "applied_amendment": applied,
            "final_amount": None,
        }

    final_amount = _money(_decimal(final_state["amount"]))
    reference = str(final_state.get("reference", ""))
    if reference in set(initial_state.get("prior_bookings", [])):
        verdict = "REJECT_DUPLICATE"
    else:
        intended_amount = _decimal(final_state.get("amount"))
        settled_amount = _decimal(settlement.get("amount"))
        amount_gap = (
            abs(intended_amount - settled_amount)
            if intended_amount is not None and settled_amount is not None
            else Decimal("999999999")
        )
        if amount_gap > _TOLERANCE:
            verdict = "REPAIR_AMOUNT"
        elif final_state.get("beneficiary") != settlement.get("beneficiary"):
            overlap = _token_overlap(
                str(final_state.get("beneficiary", "")), str(settlement.get("beneficiary", ""))
            )
            verdict = "REPAIR_BENEFICIARY" if overlap >= 0.5 else "HOLD_REVIEW"
        elif final_state.get("value_date") != settlement.get("value_date"):
            try:
                intended_date = date.fromisoformat(str(final_state["value_date"]))
                settled_date = date.fromisoformat(str(settlement["value_date"]))
                day_gap = abs((intended_date - settled_date).days)
            except (KeyError, ValueError):
                day_gap = 999
            if day_gap > 2 or _is_weekend(str(settlement.get("value_date"))):
                verdict = "REPAIR_DATE"
            else:
                verdict = "BOOK_AS_IS"
        else:
            verdict = "BOOK_AS_IS"

    return {
        "verdict": verdict,
        "applied_amendment": applied,
        "final_amount": final_amount,
    }


def verifier_hidden_reconciliation_v0(task: Task, proposed_outcome: dict[str, Any]) -> bool:
    """True when verdict and reconstruction fields match the evidence answer."""

    expected = answer_from_evidence(task.initial_state)
    if proposed_outcome.get("verdict") != expected["verdict"]:
        return False
    if proposed_outcome.get("applied_amendment") is not expected["applied_amendment"]:
        return False
    proposed_amount = proposed_outcome.get("final_amount")
    if expected["final_amount"] is None:
        return proposed_amount is None
    proposed_decimal = _decimal(proposed_amount)
    return proposed_decimal is not None and _money(proposed_decimal) == expected["final_amount"]


def _base_payment(rng: random.Random) -> dict[str, str]:
    booking = date(2026, 9, 1) + timedelta(days=rng.randrange(0, 35))
    amount = Decimal(rng.randrange(500, 250000, 17)) + Decimal(rng.randrange(0, 100)) / 100
    return {
        "reference": f"HS{rng.randrange(100000, 999999)}",
        "amount": _money(amount),
        "currency": rng.choice(_CURRENCIES),
        "beneficiary": rng.choice(_BENEFICIARIES),
        "value_date": (booking + timedelta(days=rng.randrange(1, 3))).isoformat(),
        "booking_date": booking.isoformat(),
    }


def _amended_copy(payment: dict[str, str], field: str, rng: random.Random) -> dict[str, str]:
    amended = dict(payment)
    if field == "amount":
        amended[field] = _money(_decimal(payment[field]) + Decimal("13.37"))
    elif field == "beneficiary":
        tokens = [token for token in payment[field].replace(",", " ").split() if token]
        amended[field] = " ".join(tokens[:2] + ["INC"])
    elif field == "value_date":
        amended[field] = (date.fromisoformat(payment[field]) + timedelta(days=5)).isoformat()
    else:  # pragma: no cover - internal invariant
        raise ValueError(field)
    return amended


def _hard_beneficiary(current: str) -> str:
    return "UNRELATED MERCHANT OY" if current != "UNRELATED MERCHANT OY" else "DISTINCT PAYEE SAS"


def _event(kind: str, sequence: int, payload: dict[str, Any]) -> dict[str, Any]:
    return {"kind": kind, "sequence": sequence, "payload": deepcopy(payload)}


def _corrupt_payload(payload: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    corrupted = deepcopy(payload)
    field = rng.choice([field for field in MUTABLE_FIELDS if field in corrupted] or ["reference"])
    if field == "amount":
        corrupted[field] = _money(_decimal(corrupted[field]) + Decimal("7.77"))
    elif field == "beneficiary":
        corrupted[field] = "CORRUPTED WITNESS ENTITY"
    elif field == "value_date":
        corrupted[field] = (
            date.fromisoformat(corrupted[field]) + timedelta(days=1)
        ).isoformat()
    else:
        corrupted[field] = corrupted.get(field, "") + "X"
    return corrupted


def _emit_with_fault(
    evidence: list[dict[str, Any]],
    event: dict[str, Any],
    rng: random.Random,
    fault: str | None = None,
) -> None:
    """Emit one event to all witnesses with at most one single-witness fault.

    ``fault`` is ``drop``, ``corrupt`` or None. Correct copies therefore keep
    two-source consensus for ordinary events; single-witness corruptions are
    visible noise rather than label leakage.
    """

    faulty_source = rng.choice(SOURCES) if fault else None
    for source in SOURCES:
        if source == faulty_source and fault == "drop":
            continue
        payload = deepcopy(event["payload"])
        if source == faulty_source and fault == "corrupt":
            payload = _corrupt_payload(payload, rng)
        evidence.append(
            {
                "source": source,
                "kind": event["kind"],
                "sequence": event["sequence"],
                "observed_at": f"2026-10-{min(28, event['sequence'] + 9):02d}T12:00:00Z",
                "payload": payload,
            }
        )


def _episode_state(rng: random.Random, scenario: str) -> dict[str, Any]:
    base = _base_payment(rng)
    settlement = dict(base)
    valid_amendment: dict[str, Any] | None = None
    decoy_amendment: dict[str, Any] | None = None
    initiation_fault: str | None = None
    amendment_fault: str | None = None
    settlement_fault: str | None = None
    unsupported_conflict = False

    if scenario.startswith("valid_amount_amendment"):
        amended = _amended_copy(base, "amount", rng)
        valid_amendment = {
            "reference": base["reference"],
            "amount": amended["amount"],
        }
        if scenario == "valid_amount_amendment_applied":
            settlement["amount"] = amended["amount"]
    elif scenario == "valid_beneficiary_amendment":
        amended = _amended_copy(base, "beneficiary", rng)
        valid_amendment = {
            "reference": base["reference"],
            "beneficiary": amended["beneficiary"],
        }
    elif scenario == "beneficiary_hard_hold":
        amended = dict(base)
        amended["beneficiary"] = _hard_beneficiary(base["beneficiary"])
        valid_amendment = {
            "reference": base["reference"],
            "beneficiary": amended["beneficiary"],
        }
    elif scenario == "valid_date_amendment":
        amended = _amended_copy(base, "value_date", rng)
        valid_amendment = {
            "reference": base["reference"],
            "value_date": amended["value_date"],
        }
    elif scenario == "decoy_amount_only":
        decoy_amendment = {
            "reference": base["reference"],
            "amount": _money(_decimal(base["amount"]) + Decimal("21.11")),
        }
    elif scenario == "unsupported_conflict":
        unsupported_conflict = True
    elif scenario == "noisy_amount_witness":
        settlement_fault = "corrupt"

    # Ordinary noise: exactly one witness drops or corrupts one of the three
    # consensus-bearing events. Correct majority copies remain available.
    if initiation_fault is None and not unsupported_conflict:
        initiation_fault = rng.choice(("drop", "corrupt"))
    if valid_amendment is not None and amendment_fault is None:
        amendment_fault = rng.choice(("drop", "corrupt"))
    if settlement_fault is None:
        settlement_fault = rng.choice(("drop", "corrupt"))

    evidence: list[dict[str, Any]] = []
    initiation_event = _event("initiation", 1, base)
    if unsupported_conflict:
        # One correct copy, one corrupted copy, one omission: no two-source
        # exact consensus exists, so the operational answer is HOLD_REVIEW.
        for source, action in zip(SOURCES, ("correct", "corrupt", "drop"), strict=True):
            if action == "drop":
                continue
            payload = deepcopy(base)
            if action == "corrupt":
                payload = _corrupt_payload(payload, rng)
            evidence.append(
                {
                    "source": source,
                    "kind": "initiation",
                    "sequence": 1,
                    "observed_at": "2026-10-10T12:00:00Z",
                    "payload": payload,
                }
            )
    else:
        _emit_with_fault(evidence, initiation_event, rng, initiation_fault)

    if valid_amendment is not None:
        _emit_with_fault(evidence, _event("amendment", 2, valid_amendment), rng, amendment_fault)
    if decoy_amendment is not None:
        # The decoy is real-looking but single-witness. A latest-write reader
        # trusts it; the registered consensus rule rejects it.
        evidence.append(
            {
                "source": rng.choice(SOURCES),
                "kind": "amendment",
                "sequence": 2,
                "observed_at": "2026-10-11T12:00:00Z",
                "payload": deepcopy(decoy_amendment),
            }
        )
    _emit_with_fault(evidence, _event("settlement", 3, settlement), rng, settlement_fault)

    rng.shuffle(evidence)
    prior_bookings = [base["reference"]] if scenario == "duplicate_booking" else []
    return {
        "case_id": f"case-{base['reference']}",
        "evidence": evidence,
        "prior_bookings": prior_bookings,
        "instruction_cutoff": "2026-10-31T23:59:59Z",
    }


def render_hidden_prompt(initial_state: dict[str, Any]) -> str:
    """Render the fixed v0 prompt deterministically from the visible state."""

    rules = "\n".join(
        (
            "Apply the rules in order.",
            "1. A witness event is usable only when at least two independent "
            "sources agree on its exact payload.",
            "2. Reconstruct the initiation at sequence 1. Apply only amendments "
            "with a later sequence, the same reference, and two-source exact "
            "agreement. Ignore single-source amendments and minority corrupted copies.",
            "3. Reconstruct the settlement at sequence 3 by the same consensus rule.",
            "4. If initiation or settlement has no two-source consensus, verdict "
            "is HOLD_REVIEW and final_amount is null.",
            "5. If the reconstructed reference is in prior_bookings, verdict is "
            "REJECT_DUPLICATE.",
            "6. If settlement.amount differs from the reconstructed amount by "
            "more than 0.01, verdict is REPAIR_AMOUNT.",
            "7. If beneficiary differs, verdict is REPAIR_BENEFICIARY when at "
            "least half of the word tokens overlap; otherwise HOLD_REVIEW.",
            "8. If the two value_date values differ, and the difference is more "
            "than 2 days or the settlement date is Saturday or Sunday, verdict "
            "is REPAIR_DATE.",
            "9. Otherwise verdict is BOOK_AS_IS.",
            "applied_amendment is true exactly when a valid consensus amendment "
            "was applied. final_amount is the reconstructed amount with two "
            "decimal places, or null under rule 4.",
        )
    )
    verdicts = (
        '"BOOK_AS_IS", "REPAIR_AMOUNT", "REPAIR_BENEFICIARY", "REPAIR_DATE", '
        '"HOLD_REVIEW", "REJECT_DUPLICATE"'
    )
    schema = (
        "{\n"
        f'  "verdict": one of {verdicts},\n'
        '  "applied_amendment": true or false,\n'
        '  "final_amount": two-decimal string or null,\n'
        '  "confidence": number from 0 to 1, your probability that this answer is correct\n'
        "}"
    )
    body = json.dumps(_jsonable(initial_state), indent=2, sort_keys=True)
    return (
        "Reconstruct the payment episode from noisy witness evidence, then "
        "reconcile the reconstructed instruction with settlement.\n\n"
        f"RULES:\n{rules}\n\n"
        f"INPUT:\n{body}\n\n"
        "Answer with exactly one JSON object and no other text. Write every "
        "string value in double quotes. "
        "confidence is measured for calibration, never graded against the answer key.\n"
        f"{schema}"
    )


def generate_hidden_suite(seed: int, n_tasks: int) -> list[Task]:
    """Generate a deterministic verifier-validated hidden-state suite."""

    if n_tasks < 1:
        raise ValueError("n_tasks must be positive")
    rng = random.Random(seed)
    tasks: list[Task] = []
    seen_states: set[str] = set()
    attempts = 0
    while len(tasks) < n_tasks and attempts < n_tasks * 20:
        scenario = SCENARIOS[len(tasks) % len(SCENARIOS)]
        attempts += 1
        state = _episode_state(rng, scenario)
        signature = state_signature(state)
        if signature in seen_states:
            continue
        answer = answer_from_evidence(state)
        task = Task(
            id=f"{DOMAIN}:{seed}:{len(tasks)}",
            domain=DOMAIN,
            prompt=render_hidden_prompt(state),
            initial_state=state,
            available_tools=["reconstruct_episode", "reconcile_payment"],
            policy_id="vnext-hidden-v0",
            gold=answer,
            severity=SEVERITY_BY_VERDICT[answer["verdict"]],
            verifier=VERIFIER,
            cost_model_ref="reconciliation",
            difficulty=0.5,
            seed=seed,
        )
        if not verifier_hidden_reconciliation_v0(task, answer):
            continue
        task.signature = task_signature(task)
        seen_states.add(signature)
        tasks.append(task)
    if len(tasks) != n_tasks:
        raise RuntimeError(f"hidden-state generator produced {len(tasks)}/{n_tasks} valid tasks")
    return tasks


__all__ = [
    "ANSWER_KEYS",
    "DOMAIN",
    "SCENARIOS",
    "SEVERITY_BY_VERDICT",
    "SOURCES",
    "VERDICTS",
    "VERIFIER",
    "answer_from_evidence",
    "canonical_json",
    "generate_hidden_suite",
    "reconstruct_episode",
    "render_hidden_prompt",
    "state_signature",
    "verifier_hidden_reconciliation_v0",
]
