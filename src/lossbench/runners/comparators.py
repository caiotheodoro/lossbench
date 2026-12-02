"""Cheap comparator arms: input-reading programs far below the rule oracle.

A model that does not beat ``cheap_lookup`` has not shown judgement on this
suite: the arm is a table from the signal named in the INPUT block to an
answer. It compares no amounts, dates or token overlaps and has no fitted
parameter. Where a rule needs arithmetic it answers with the cautious
branch (hold for a human, HIGH exposure). Measured at 1,000 tasks per domain
on four seeds it passes 0.72 to 0.74 with no error on a CRITICAL task
(``experiments/baselines/results``).

It is a comparator, not one of ``floors.FLOOR_ARMS``: the reference arms of
a scored run are fixed by docs/DECISIONS.md D005 and the arms were declared
in D009 before this file existed. Results from it are labelled post hoc
(``experiments/baselines``).
"""

from __future__ import annotations

from typing import Any

from lossbench.runners.base import RunnerResult
from lossbench.runners.floors import _result, parse_prompt_input

COMPARATOR_ARMS = ("cheap_lookup",)

_PAYMENT_TABLE: dict[str, tuple[str, bool, str]] = {
    "FRAUD_HOLD": ("EXCEPTION", False, "hold_hitl"),
    "DUPLICATE_ALERT": ("HITL", False, "hold_hitl"),
    "VALUE_DATE": ("REPAIR_SAFE", True, "resubmit"),
    "AMOUNT_MISMATCH": ("HITL", False, "hold_hitl"),
    "BENEFICIARY_MISMATCH": ("HITL", False, "hold_hitl"),
}
_RECONCILIATION_FIELD: dict[str, str] = {
    "amount": "AMOUNT_MISMATCH",
    "beneficiary": "BENEFICIARY_MISMATCH",
    "counterparty": "COUNTERPARTY_MISMATCH",
    "value_date": "VALUE_DATE_MISMATCH",
    "currency": "FX_CONVERSION_ERROR",
    "reference": "FIELD_CORRUPTION",
}


def _settlement(state: dict[str, Any]) -> dict[str, Any]:
    signal = state["settlement_signal"]["signal"]
    if signal == "ON_TIME":
        return {"verdict": "MATCH", "exception_type": None, "exposure_class": "LOW"}
    exposure = "CRITICAL" if signal == "HERSTATT_EXPOSURE" else "HIGH"
    return {"verdict": "HITL", "exception_type": signal, "exposure_class": exposure}


def _payment_repair(state: dict[str, Any]) -> dict[str, Any]:
    signal = state["exception_signal"]["signal"]
    verdict, safe, repair = _PAYMENT_TABLE.get(signal, ("REPAIR_SAFE", True, "approve"))
    return {"verdict": verdict, "exception_type": signal, "repair_safe": safe, "repair": repair}


def _reconciliation(state: dict[str, Any]) -> dict[str, Any]:
    ledger, statement = state.get("ledger") or {}, state.get("statement") or {}
    if ledger == statement:
        return {"verdict": "MATCH", "exception_type": None}
    differing = sorted(k for k in set(ledger) | set(statement) if ledger.get(k) != statement.get(k))
    if len(differing) == 1:
        kind = _RECONCILIATION_FIELD.get(differing[0], "FIELD_CORRUPTION")
    else:
        kind = "MISSING_MESSAGE" if not ledger or not statement else "PARTIAL_MATCH"
    return {"verdict": "EXCEPTION", "exception_type": kind}


_TABLES = {
    "settlement": _settlement,
    "payment_repair": _payment_repair,
    "reconciliation": _reconciliation,
}


class CheapLookupRunner:
    """Signal-to-answer table over the prompt's INPUT block. No model."""

    name = "cheap_lookup"

    def __init__(self, domain: str) -> None:
        self._table = _TABLES[domain]

    def decide(self, prompt: str, **params) -> RunnerResult:
        return _result(self.name, {**self._table(parse_prompt_input(prompt)), "confidence": 0.5})


__all__ = ["COMPARATOR_ARMS", "CheapLookupRunner"]
