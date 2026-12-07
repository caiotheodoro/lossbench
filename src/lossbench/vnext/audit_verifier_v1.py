"""Audit implementation of the D034 hidden reconciliation rules.

Written as a separate implementation for rescoring validation. It deliberately
shares no rule logic with ``hidden_state.py``; identical outcomes are evidence
against scorer mistakes, not independent human truth.
"""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import date
from decimal import Decimal
from typing import Any


def canon(value: Any) -> str:
    def convert(item: Any) -> Any:
        if isinstance(item, Decimal):
            return f"{item.quantize(Decimal('0.01'))}"
        if isinstance(item, dict):
            return {key: convert(val) for key, val in item.items()}
        if isinstance(item, list):
            return [convert(val) for val in item]
        return item

    return json.dumps(convert(value), sort_keys=True, separators=(",", ":"))


def money(value: Any) -> str:
    return f"{Decimal(str(value)).quantize(Decimal('0.01'))}"


def consensus(events: list[dict[str, Any]], kind: str, sequence: int) -> dict[str, Any] | None:
    grouped: dict[str, tuple[dict[str, Any], set[str]]] = {}
    for event in events:
        if event.get("kind") != kind or int(event.get("sequence", -1)) != sequence:
            continue
        encoded = canon(event.get("payload", {}))
        grouped.setdefault(encoded, (deepcopy(event.get("payload", {})), set()))
        grouped[encoded][1].add(str(event.get("source")))
    winners = [item for item in grouped.values() if len(item[1]) >= 2]
    return deepcopy(winners[0][0]) if len(winners) == 1 else None


def overlap(left: str, right: str) -> float:
    a = set(left.replace(",", " ").upper().split())
    b = set(right.replace(",", " ").upper().split())
    return len(a & b) / len(a | b) if a and b else 0.0


def audit_answer(initial_state: dict[str, Any]) -> dict[str, Any]:
    events = list(initial_state.get("evidence", []))
    start = consensus(events, "initiation", 1)
    settle = consensus(events, "settlement", 3)
    amendments = []
    if start is not None:
        seqs = sorted(
            {
                int(event.get("sequence", -1))
                for event in events
                if event.get("kind") == "amendment" and int(event.get("sequence", -1)) > 1
            }
        )
        for seq in seqs:
            amendment = consensus(events, "amendment", seq)
            if amendment is not None and amendment.get("reference") == start.get("reference"):
                amendments.append((seq, amendment))
    applied = bool(amendments)
    if start is None or settle is None:
        return {"verdict": "HOLD_REVIEW", "applied_amendment": applied, "final_amount": None}
    final = deepcopy(start)
    for _seq, amendment in sorted(amendments):
        for field in ("amount", "beneficiary", "value_date"):
            if field in amendment:
                final[field] = amendment[field]
    amount = money(final["amount"])
    if str(final.get("reference")) in set(initial_state.get("prior_bookings", [])):
        verdict = "REJECT_DUPLICATE"
    elif abs(Decimal(str(final["amount"])) - Decimal(str(settle["amount"]))) > Decimal("0.01"):
        verdict = "REPAIR_AMOUNT"
    elif final.get("beneficiary") != settle.get("beneficiary"):
        verdict = (
            "REPAIR_BENEFICIARY"
            if overlap(str(final.get("beneficiary", "")), str(settle.get("beneficiary", ""))) >= 0.5
            else "HOLD_REVIEW"
        )
    elif final.get("value_date") != settle.get("value_date"):
        try:
            intended = date.fromisoformat(str(final["value_date"]))
            settled = date.fromisoformat(str(settle["value_date"]))
            gap = abs((intended - settled).days)
            weekend = settled.weekday() >= 5
        except (KeyError, ValueError):
            gap, weekend = 999, False
        verdict = "REPAIR_DATE" if gap > 2 or weekend else "BOOK_AS_IS"
    else:
        verdict = "BOOK_AS_IS"
    return {"verdict": verdict, "applied_amendment": applied, "final_amount": amount}


def audit_correct(initial_state: dict[str, Any], proposed: dict[str, Any]) -> bool:
    expected = audit_answer(initial_state)
    if proposed.get("verdict") != expected["verdict"]:
        return False
    if proposed.get("applied_amendment") is not expected["applied_amendment"]:
        return False
    if expected["final_amount"] is None:
        return proposed.get("final_amount") is None
    try:
        return money(proposed.get("final_amount")) == expected["final_amount"]
    except Exception:
        return False
