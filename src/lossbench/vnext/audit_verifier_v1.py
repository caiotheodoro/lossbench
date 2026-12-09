"""Audit implementation of the D034 hidden reconciliation rules.

Written as a separate implementation for rescoring validation. It deliberately
shares no rule logic with ``hidden_state.py``; identical outcomes are evidence
against scorer mistakes, not independent human truth.
"""

from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from datetime import date
from decimal import Decimal
from fractions import Fraction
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


# --- Independent validator-side parsing and scoring helpers -----------------
# These implementations are deliberately separate from the production parser,
# schema, lenient extractor, and scoring routines. They may share Python/JSON
# library behavior; that correlated-failure limitation is disclosed in the
# validation report. They are not human truth and are never used to mutate
# evidence.


class AuditStrictJSONError(ValueError):
    pass


def _audit_no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise AuditStrictJSONError(f"duplicate key {key!r}")
        out[key] = value
    return out


def _audit_reject_constant(_value: str) -> None:
    raise AuditStrictJSONError("nonstandard JSON constant")


def audit_strict_parse_completion(text: str) -> dict[str, Any] | None:
    """Independent strict parse: one duplicate-free JSON object and nothing else."""

    candidate = text.strip()
    if not candidate:
        return None
    try:
        value = json.loads(
            candidate,
            parse_constant=_audit_reject_constant,
            object_pairs_hook=_audit_no_duplicates,
        )
    except (ValueError, AuditStrictJSONError):
        return None
    return value if isinstance(value, dict) else None


_AUDIT_AMOUNT_RE = re.compile(r"^(0|[1-9][0-9]*)\.[0-9]{2}$")
_AUDIT_KEYS = {"verdict", "applied_amendment", "final_amount", "confidence"}
_AUDIT_VERDICTS = {
    "BOOK_AS_IS",
    "REPAIR_AMOUNT",
    "REPAIR_BENEFICIARY",
    "REPAIR_DATE",
    "REJECT_DUPLICATE",
    "HOLD_REVIEW",
}


def audit_strict_schema_valid(parsed: dict[str, Any] | None) -> bool:
    if parsed is None or set(parsed) != _AUDIT_KEYS:
        return False
    if parsed["verdict"] not in _AUDIT_VERDICTS:
        return False
    if not isinstance(parsed["applied_amendment"], bool):
        return False
    amount = parsed["final_amount"]
    if amount is not None and not (isinstance(amount, str) and _AUDIT_AMOUNT_RE.fullmatch(amount)):
        return False
    confidence = parsed["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        return False
    return math.isfinite(float(confidence)) and 0.0 <= float(confidence) <= 1.0


def _audit_first_balanced_object(text: str) -> str:
    start = text.find("{")
    if start < 0:
        return ""
    depth = 0
    for index in range(start, len(text)):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return ""


_AUDIT_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def audit_lenient_parse_completion(text: str) -> dict[str, Any] | None:
    """Independent implementation of the frozen diagnostic lenient extraction."""

    body = text.split("</think>")[-1].strip()
    fence = _AUDIT_FENCE_RE.search(body)
    if fence is not None:
        body = fence.group(1).strip()
    for candidate in (body, _audit_first_balanced_object(body)):
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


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
            else money(parsed.get("final_amount")) == expected["final_amount"]
        )
    except Exception:
        amount_ok = False
    return {
        "verdict": parsed.get("verdict") == expected["verdict"],
        "applied_amendment": parsed.get("applied_amendment") is expected["applied_amendment"],
        "final_amount": amount_ok,
    }


def audit_clopper_pearson_upper(k: int, n: int) -> float:
    """Exact frozen one-sided beta bound, implemented from integer fractions.

    The result is compared exactly in validator/rescore equality checks.
    scipy is intentionally
    not needed here because this is only a deterministic incomplete-beta value
    for a small integer count. Use scipy when available because it is part of
    the pinned environment; fall back to exact rational summation.
    """

    if n == 0:
        return 1.0
    if k == n:
        return 1.0
    try:
        from scipy.stats import beta

        return float(beta.ppf(0.95, k + 1, n - k))
    except Exception:
        # Invert the regularized incomplete beta monotonically. This fallback
        # is slow but only used in environments without scipy.
        def cdf(x: float) -> float:
            # I_x(k+1,n-k) for integer parameters via the binomial tail identity.
            a = k + 1
            b = n - k
            total = Fraction(0, 1)
            xf = Fraction(str(x))
            for j in range(a, a + b):
                total += Fraction(math.comb(a + b - 1, j), 1) * xf**j * (1 - xf) ** (a + b - 1 - j)
            return float(total)

        lo, hi = 0.0, 1.0
        for _ in range(100):
            mid = (lo + hi) / 2
            if cdf(mid) < 0.95:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2


def audit_calibration_statistics(rows: list[dict[str, Any]]) -> dict[str, Any]:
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
        members = [pair for pair in usable if lo <= pair[0] < hi or (index == 9 and pair[0] == 1.0)]
        count = len(members)
        if count:
            mean_conf = sum(pair[0] for pair in members) / count
            accuracy = sum(float(pair[1]) for pair in members) / count
            gap = accuracy - mean_conf
            ece += count / n * abs(gap)
        else:
            mean_conf = None
            accuracy = None
            gap = None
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


def audit_severity_cost_report(outcome_rows: list[dict[str, Any]]) -> dict[str, Any]:
    weights = {"LOW": 0.2, "MEDIUM": 1.0, "HIGH": 10.0, "CRITICAL": 50.0}
    groups: dict[str, dict[str, Any]] = {}
    total_weight = 0.0
    incorrect_weight = 0.0
    for row in outcome_rows:
        severity = str(row["severity"])
        weight = weights[severity]
        group = groups.setdefault(
            severity,
            {
                "tasks": 0,
                "incorrect": 0,
                "severity_weight": weight,
                "incorrect_weighted_mass": 0.0,
            },
        )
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


def audit_outcome_label(strict_correct_count: int, repeat_correctness_changed: int) -> str:
    if strict_correct_count <= 303:
        return "BELOW_STRONGEST_NON_ORACLE_PROGRAMMATIC_COMPARATOR_FIXED_ARTIFACT"
    if strict_correct_count >= 417:
        if repeat_correctness_changed == 0:
            return "FIXED_SUITE_NON_ORACLE_PROGRAMMATIC_COMPARATOR_CORRECTNESS_STABLE_SEPARATION"
        return "FIXED_SUITE_NON_ORACLE_PROGRAMMATIC_COMPARATOR_SEPARATION_STABILITY_SENSITIVE"
    if strict_correct_count >= 375:
        return "WEAK_COMPARATOR_SEPARATION_ONLY"
    return "SEPARATION_NOT_OBSERVED_FIXED_ARTIFACT"


def audit_fixed_stratified_bootstrap_difference(
    model: list[bool], comparator: list[bool], seeds: list[int], resamples: int = 20_000
) -> list[float]:
    import numpy as np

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
