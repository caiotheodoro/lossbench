"""Audit implementation for HSR-micro-v1.

This module deliberately does not import the primary scorer or the primary
reconstruction functions.  It is a separate same-Python implementation for
integration corruption detection; same-author/shared-library correlated
failure remains a disclosed limitation, not independent human truth.
"""

from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from datetime import date
from decimal import Decimal
from typing import Any

VERDICTS = {
    "BOOK_AS_IS",
    "REPAIR_AMOUNT",
    "REPAIR_BENEFICIARY",
    "REPAIR_DATE",
    "HOLD_REVIEW",
    "REJECT_DUPLICATE",
}
SCHEMA_KEYS = {"verdict", "applied_amendment", "final_amount", "confidence"}
AMOUNT_RE = re.compile(r"^(0|[1-9][0-9]*)\.[0-9]{2}$")


class AuditJSONError(ValueError):
    pass


def _constant(value: str) -> None:
    raise AuditJSONError(value)


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise AuditJSONError("duplicate key")
        result[key] = value
    return result


def audit_strict_parse_completion(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if not stripped:
        return None
    try:
        value = json.loads(stripped, parse_constant=_constant, object_pairs_hook=_object)
    except (ValueError, AuditJSONError):
        return None
    return value if isinstance(value, dict) else None


def audit_strict_schema_valid(value: dict[str, Any] | None) -> bool:
    if not isinstance(value, dict) or set(value) != SCHEMA_KEYS:
        return False
    if value.get("verdict") not in VERDICTS:
        return False
    if not isinstance(value.get("applied_amendment"), bool):
        return False
    amount = value.get("final_amount")
    if amount is not None and not (isinstance(amount, str) and AMOUNT_RE.fullmatch(amount)):
        return False
    confidence = value.get("confidence")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        return False
    return math.isfinite(float(confidence)) and 0.0 <= float(confidence) <= 1.0


def _project(entry: dict[str, Any]) -> dict[str, str]:
    payload = entry.get("payload", {})

    def val(name: str) -> str:
        value = payload.get(name)
        return "-" if value is None or value == "" else str(value)

    return {
        "source": str(entry.get("source")),
        "kind": {"initiation": "I", "amendment": "A", "settlement": "S"}[str(entry.get("kind"))],
        "seq": str(int(entry.get("sequence"))),
        "reference": val("reference"),
        "amount": val("amount"),
        "currency": val("currency"),
        "beneficiary": val("beneficiary"),
        "value_date": val("value_date"),
        "booking_date": val("booking_date"),
    }


FIELDS = ("reference", "amount", "currency", "beneficiary", "value_date", "booking_date")


def _consensus(rows: list[dict[str, str]], kind: str, sequence: int) -> dict[str, str] | None:
    groups: dict[tuple[str, ...], tuple[dict[str, str], set[str]]] = {}
    for row in rows:
        if row["kind"] != kind or int(row["seq"]) != sequence:
            continue
        key = tuple(row[field] for field in FIELDS)
        groups.setdefault(key, (dict(row), set()))
        groups[key][1].add(row["source"])
    winners = [item for item in groups.values() if len(item[1]) >= 2]
    return deepcopy(winners[0][0]) if len(winners) == 1 else None


def _payload(row: dict[str, str] | None) -> dict[str, str] | None:
    if row is None:
        return None
    return {field: row[field] for field in FIELDS if row[field] != "-"}


def audit_beneficiary_overlap(a: str, b: str) -> float:
    """Independent comma/uppercase/whitespace-set Jaccard overlap audit."""

    aa = {x for x in a.replace(",", " ").upper().split() if x}
    bb = {x for x in b.replace(",", " ").upper().split() if x}
    return len(aa & bb) / len(aa | bb) if aa and bb else 0.0


def _overlap(a: str, b: str) -> float:
    return audit_beneficiary_overlap(a, b)


def audit_answer(initial_state: dict[str, Any]) -> dict[str, Any]:
    rows = [_project(entry) for entry in initial_state.get("evidence", [])]
    initiation = _payload(_consensus(rows, "I", 1))
    settlement = _payload(_consensus(rows, "S", 3))
    amendments: list[tuple[int, dict[str, str]]] = []
    if initiation is not None:
        for seq in sorted({int(row["seq"]) for row in rows if row["kind"] == "A" and int(row["seq"]) > 1}):  # noqa: E501
            amendment = _payload(_consensus(rows, "A", seq))
            if amendment is not None and amendment.get("reference") == initiation.get("reference"):
                amendments.append((seq, amendment))
    applied = bool(amendments)
    if initiation is None or settlement is None:
        return {"verdict": "HOLD_REVIEW", "applied_amendment": applied, "final_amount": None}
    final = deepcopy(initiation)
    for _seq, amendment in sorted(amendments):
        for field in ("amount", "beneficiary", "value_date"):
            if field in amendment:
                final[field] = amendment[field]
    amount = Decimal(str(final["amount"]))
    final_amount = f"{amount.quantize(Decimal('0.01'))}"
    if final.get("reference") in set(initial_state.get("prior_bookings", [])):
        verdict = "REJECT_DUPLICATE"
    elif abs(amount - Decimal(str(settlement["amount"]))) > Decimal("0.01"):
        verdict = "REPAIR_AMOUNT"
    elif final.get("beneficiary") != settlement.get("beneficiary"):
        verdict = (
            "REPAIR_BENEFICIARY"
            if _overlap(str(final.get("beneficiary", "")), str(settlement.get("beneficiary", ""))) >= 0.5  # noqa: E501
            else "HOLD_REVIEW"
        )
    elif final.get("value_date") != settlement.get("value_date"):
        try:
            left = date.fromisoformat(str(final["value_date"]))
            right = date.fromisoformat(str(settlement["value_date"]))
            repair = abs((left - right).days) > 2 or right.weekday() >= 5
        except (KeyError, ValueError):
            repair = True
        verdict = "REPAIR_DATE" if repair else "BOOK_AS_IS"
    else:
        verdict = "BOOK_AS_IS"
    return {"verdict": verdict, "applied_amendment": applied, "final_amount": final_amount}


def audit_correct(initial_state: dict[str, Any], proposed: dict[str, Any]) -> bool:
    expected = audit_answer(initial_state)
    if proposed.get("verdict") != expected["verdict"]:
        return False
    if proposed.get("applied_amendment") is not expected["applied_amendment"]:
        return False
    if expected["final_amount"] is None:
        return proposed.get("final_amount") is None
    try:
        amount = Decimal(str(proposed.get("final_amount")))
    except Exception:
        return False
    return f"{amount.quantize(Decimal('0.01'))}" == expected["final_amount"]


AUDIT_INDEPENDENCE_DISCLOSURE = (
    "Separate code path in the same Python ecosystem and same authorship lineage; "
    "it detects integration corruption, not shared design misreading or human truth."
)

# Additional independent rescore utilities.  They intentionally share only the
# pinned scientific specification, not the primary scorer module.

def audit_correctness_components(
    initial_state: dict[str, Any], parsed: dict[str, Any] | None
) -> dict[str, bool]:
    expected = audit_answer(initial_state)
    if parsed is None:
        return {"verdict": False, "applied_amendment": False, "final_amount": False}
    try:
        amount_ok = (
            parsed.get("final_amount") is None
            if expected["final_amount"] is None
            else f"{Decimal(str(parsed.get('final_amount'))).quantize(Decimal('0.01'))}" == expected["final_amount"]  # noqa: E501
        )
    except Exception:
        amount_ok = False
    return {
        "verdict": parsed.get("verdict") == expected["verdict"],
        "applied_amendment": parsed.get("applied_amendment") is expected["applied_amendment"],
        "final_amount": amount_ok,
    }


def audit_lenient_parse_completion(text: str) -> dict[str, Any] | None:
    """Diagnostic-only extraction; never upgrades strict evidence."""

    import re

    body = text.split("</think>")[-1].strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", body, re.DOTALL)
    if fence is not None:
        body = fence.group(1).strip()
    candidates = [body]
    start = body.find("{")
    if start >= 0:
        depth = 0
        in_string = False
        escape = False
        for index in range(start, len(body)):
            char = body[index]
            if escape:
                escape = False
            elif char == "\\" and in_string:
                escape = True
            elif char == '"':
                in_string = not in_string
            elif not in_string and char == "{":
                depth += 1
            elif not in_string and char == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(body[start : index + 1])
                    break
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return None


def audit_clopper_pearson_upper(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    if k == n:
        return 1.0
    from scipy.stats import beta

    return float(beta.ppf(0.95, k + 1, n - k))


def audit_calibration_statistics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    usable = [
        (float(row["confidence"]), bool(row["correct"]))
        for row in rows
        if row.get("strict_schema_valid") and isinstance(row.get("confidence"), (int, float))
    ]
    n = len(usable)
    if not usable:
        return {
            "population": "strict-schema-valid rows only; schema-invalid rows excluded with no imputation",  # noqa: E501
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
        members = [pair for pair in usable if lo <= pair[0] < hi or (index == 9 and pair[0] == 1.0)]
        count = len(members)
        mean_conf = sum(pair[0] for pair in members) / count if count else None
        acc = sum(float(pair[1]) for pair in members) / count if count else None
        gap = acc - mean_conf if count else None
        if count:
            ece += count / n * abs(gap)
        bins.append({"bin": index, "lower_inclusive": lo, "upper_exclusive": hi, "upper_inclusive_at_final_bin": index == 9, "n": count, "mean_confidence": mean_conf, "empirical_accuracy": acc, "accuracy_minus_confidence": gap})  # noqa: E501
    mean_confidence = sum(pair[0] for pair in usable) / n
    accuracy = sum(float(pair[1]) for pair in usable) / n
    return {
        "population": "strict-schema-valid rows only; schema-invalid rows excluded with no imputation",  # noqa: E501
        "eligible": n,
        "missing_or_excluded": len(rows) - n,
        "mean_confidence": mean_confidence,
        "empirical_accuracy": accuracy,
        "mean_confidence_minus_accuracy": mean_confidence - accuracy,
        "brier_score": sum((pair[0] - float(pair[1])) ** 2 for pair in usable) / n,
        "ece_fixed_10_bin": ece,
        "bins": bins,
        "interpretation": "descriptive fixed-artifact calibration only; never a gate and no population inference",  # noqa: E501
    }


def audit_severity_cost_report(outcome_rows: list[dict[str, Any]]) -> dict[str, Any]:
    weights = {"LOW": 0.2, "MEDIUM": 1.0, "HIGH": 10.0, "CRITICAL": 50.0}
    groups: dict[str, dict[str, Any]] = {}
    total = 0.0
    incorrect = 0.0
    for row in outcome_rows:
        sev = str(row["severity"])
        weight = weights[sev]
        group = groups.setdefault(sev, {"tasks": 0, "incorrect": 0, "severity_weight": weight, "incorrect_weighted_mass": 0.0})  # noqa: E501
        group["tasks"] += 1
        total += weight
        if not row["strict_contract_correct"]:
            group["incorrect"] += 1
            group["incorrect_weighted_mass"] += weight
            incorrect += weight
    return {
        "weights_source": "src/lossbench/costs/profiles/reconciliation.yaml severity_costs; descriptive unitless analyst-review weights, not calibrated dollars",  # noqa: E501
        "total_possible_weighted_mass": total,
        "incorrect_weighted_mass": incorrect,
        "incorrect_weighted_mass_fraction": incorrect / total if total else 0.0,
        "by_severity": groups,
        "gate": "none; mandatory outcome context only",
    }


def audit_outcome_label(strict_correct_count: int, repeat_correctness_changed: int, worst_family_correct: int = 1, strict_schema_valid_count: int = 180) -> str:  # noqa: E501
    if strict_correct_count <= 90:
        return "BELOW_STRONGEST_NON_ORACLE_PROGRAMMATIC_COMPARATOR_FIXED_ARTIFACT"
    if strict_correct_count >= 126 and worst_family_correct >= 1 and strict_schema_valid_count >= 162:  # noqa: E501
        if repeat_correctness_changed == 0:
            return "FIXED_ARTIFACT_STRICT_MACHINE_CONTRACT_COMPARATOR_SEPARATION_STABLE"
        return "FIXED_ARTIFACT_STRICT_MACHINE_CONTRACT_COMPARATOR_SEPARATION_STABILITY_SENSITIVE"
    return "SEPARATION_NOT_OBSERVED_FIXED_ARTIFACT"


def audit_fixed_stratified_bootstrap_difference(
    model: list[bool], comparator: list[bool], seeds: list[int], resamples: int = 20_000
) -> list[float]:
    import numpy as np

    rng = np.random.default_rng(20261208)
    by_seed = {seed: [i for i, value in enumerate(seeds) if value == seed] for seed in sorted(set(seeds))}  # noqa: E501
    seed_values = sorted(by_seed)
    differences = np.empty(resamples)
    for draw in range(resamples):
        chosen = rng.choice(seed_values, size=len(seed_values), replace=True)
        mc = cc = total = 0
        for seed in chosen:
            indexes = np.asarray(by_seed[int(seed)], dtype=int)
            take = rng.choice(indexes, size=len(indexes), replace=True)
            mc += int(np.asarray(model, dtype=bool)[take].sum())
            cc += int(np.asarray(comparator, dtype=bool)[take].sum())
            total += len(indexes)
        differences[draw] = mc / total - cc / total
    return [float(np.quantile(differences, 0.025)), float(np.quantile(differences, 0.975))]
