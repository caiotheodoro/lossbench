"""Build the zero-inference terminal power/threshold artifact for amended HSR v1.3.

This script performs no model inference, network access, measurement, generation, or
paid/API interaction.  It evaluates only arithmetic and deterministic logical consequences
of the round-54 amended HSR v1.3 design counts and rules, which are represented explicitly
below rather than transcribed as unsupported prose.
"""

from __future__ import annotations

import argparse
import json
from decimal import Decimal, getcontext
from math import comb
from pathlib import Path

SCHEMA_VERSION = "hsr-v13-terminal-power-v1"
N_ROWS = 180
ROWS_PER_FAMILY = 15
BASELINE_THRESHOLD = 126
SEPARATION_MARGIN = 18
OWNER_POWER_P = Decimal("0.90")
OWNER_POWER_FLOOR = Decimal("0.50")
OWNER_T_TRIGGER = 150

ZERO_OR_ONE_VALID_AMENDMENT_FAMILIES = [
    "clean_no_amendment",
    "amount_amendment_not_applied",
    "amount_amendment_applied",
    "beneficiary_amendment",
    "date_amendment",
    "single_witness_decoy",
    "unsupported_initiation_conflict",
    "unsupported_settlement_conflict",
    "duplicate_booking",
    "adversarial_beneficiary_boundary",
]

ORDERED_AMOUNT_CHAIN = {
    "family": "ordered_amount_chain",
    "rows": ROWS_PER_FAMILY,
    "valid_amendments": [
        {
            "sequence": 3,
            "field": "amount",
            "absolute_payload_expression": "initiation_amount + 13.37",
        },
        {
            "sequence": 6,
            "field": "amount",
            "absolute_payload_expression": "initiation_amount + 45.08",
        },
    ],
    "reason": (
        "absolute assignment is last-write-wins per field, so applying all valid amount "
        "amendments and applying only the greatest-sequence valid amount amendment leave "
        "the same final amount; applied=true in both cases"
    ),
}

MIXED_AMOUNT_DATE_CHAIN = {
    "family": "mixed_amount_date_chain",
    "rows": ROWS_PER_FAMILY,
    "valid_amendments": [
        {
            "sequence": 3,
            "field": "amount",
            "absolute_payload_expression": "initiation_amount + 13.37",
        },
        {
            "sequence": 6,
            "field": "value_date",
            "absolute_payload_expression": "initiation_value_date + 5 calendar days",
        },
    ],
    "reason": (
        "the greatest-sequence valid amendment is the date amendment, so the amount "
        "amendment is never applied; because correctness is exact equality of "
        "(verdict, applied_amendment, final_amount), the final_amount field differs "
        "from gold on every row regardless of whether any verdict text coincides"
    ),
}

RESIDUAL_DESIGN_DEFECTS = [
    (
        "the engineered four-token above-boundary settlement beneficiary conflicts with, "
        "or at minimum exposes the undefined status of, the exactly-three-token beneficiary "
        "domain rule; those rows cannot be generated as written without a further design decision"
    ),
    "corruption semantics for amount-only amendment payloads are unspecified",
    (
        "single_witness_decoy perfectly correlates present witness index and mutated field "
        "through the same j mod 3 cycle"
    ),
    (
        "noise witness selection is non-uniform: witness index 0 has frequency 18/52 "
        "versus 17/52 for the other indices among noise occurrences"
    ),
    (
        "the stated cross-arm prompt-uniqueness requirement conflicts with the design's "
        "same-prompt two-interface arm construction"
    ),
]

NONCLAIMS = [
    "no model capability conclusion follows",
    "no model incapacity conclusion follows",
    "no hidden-state reasoning conclusion follows",
    (
        "no comparator-sufficiency conclusion follows beyond the explicitly represented "
        "named rule collision"
    ),
    (
        "no claim is made that the residual defect list is exhaustive or that the design "
        "is otherwise correct"
    ),
    (
        "no claim is made about HSR-micro outcomes beyond citation of their preserved "
        "no-evidence status"
    ),
    (
        "this artifact is not a measurement, not inference, and not authorization to "
        "implement or run HSR v1.3"
    ),
]


def exact_binomial_tail_decimal(
    n: int, threshold: int, p_numerator: int, p_denominator: int
) -> dict:
    """Return an exact terminating/decimal rendering of P[X >= threshold].

    The computation uses integer arithmetic only.  Decimal rendering is exact when the
    reduced rational denominator has no prime factors other than 2 and 5; otherwise it is
    a deterministic high-precision rendering and the rational numerator/denominator remain
    the authoritative exact value.
    """
    if not 0 <= threshold <= n + 1:
        raise ValueError("threshold outside closed-binomial range")
    if threshold > n:
        return {
            "tail": f"P[X>={threshold}]",
            "n": n,
            "p": f"{p_numerator}/{p_denominator}",
            "rational_numerator": "0",
            "rational_denominator": "1",
            "decimal_exact_or_high_precision": "0",
            "decimal_17_significant_digits": "0",
        }

    # Work with exact integer weights before reducing the rational.  For p=a/b,
    # p^k (1-p)^(n-k) = a^k (b-a)^(n-k) / b^n.
    a = p_numerator
    b = p_denominator
    numerator = sum(comb(n, k) * (a**k) * ((b - a) ** (n - k)) for k in range(threshold, n + 1))
    denominator = b**n

    # Reduce exactly by Euclid's algorithm without importing Fraction merely for display.
    x, y = numerator, denominator
    while y:
        x, y = y, x % y
    gcd = x
    numerator //= gcd
    denominator //= gcd

    getcontext().prec = 260
    decimal = Decimal(numerator) / Decimal(denominator)
    decimal_text = format(decimal.normalize(), "f")
    significant = format(decimal, ".17g")
    return {
        "tail": f"P[X>={threshold}]",
        "n": n,
        "p": f"{p_numerator}/{p_denominator}",
        "rational_numerator": str(numerator),
        "rational_denominator": str(denominator),
        "decimal_exact_or_high_precision": decimal_text,
        "decimal_17_significant_digits": significant,
    }


def _absolute_assignment_effect(amendments: list[dict]) -> dict:
    """Apply exact absolute assignment semantics in ascending sequence order."""
    state = {}
    for amendment in sorted(amendments, key=lambda row: row["sequence"]):
        state[amendment["field"]] = amendment["absolute_payload_expression"]
    return {"state": state, "applied": bool(amendments)}


def derive_chain_oracle_equivalence(family_spec: dict) -> dict:
    """Derive latest/all equivalence from represented amendment fields and payloads.

    The derivation is deliberately narrow. Exact equality of the applied-effect state
    proves equivalence. If the states differ in amount, exact-triple correctness still
    fails on every row because `final_amount` is part of the scored triple. Any other
    state difference is not algebraically decisive for every row and fails closed.
    """
    amendments = family_spec["valid_amendments"]
    ordered = sorted(amendments, key=lambda row: row["sequence"])
    all_effect = _absolute_assignment_effect(ordered)
    latest_effect = _absolute_assignment_effect(ordered[-1:])
    initiation_amount = "initiation_amount"
    oracle_amount = all_effect["state"].get("amount", initiation_amount)
    latest_amount = latest_effect["state"].get("amount", initiation_amount)
    exact_state_equal = all_effect == latest_effect
    final_amount_differs = oracle_amount != latest_amount
    if exact_state_equal:
        equivalent_rows = family_spec["rows"]
        equivalence_basis = "exact same applied-effect state and applied flag"
    elif final_amount_differs:
        equivalent_rows = 0
        equivalence_basis = "final_amount differs under exact-triple correctness"
    else:
        raise ValueError(f"non-decisive chain derivation for {family_spec['family']}")

    derived = dict(family_spec)
    derived.update(
        {
            "oracle_effect": all_effect,
            "latest_effect": latest_effect,
            "oracle_amount_expression": oracle_amount,
            "latest_amount_expression": latest_amount,
            "exact_state_equal": exact_state_equal,
            "final_amount_differs": final_amount_differs,
            "oracle_equivalent_rows": equivalent_rows,
            "equivalence_basis": equivalence_basis,
        }
    )
    return derived


def consensus_latest_derivation() -> dict:
    zero_or_one_rows = len(ZERO_OR_ONE_VALID_AMENDMENT_FAMILIES) * ROWS_PER_FAMILY
    ordered_chain = derive_chain_oracle_equivalence(ORDERED_AMOUNT_CHAIN)
    mixed_chain = derive_chain_oracle_equivalence(MIXED_AMOUNT_DATE_CHAIN)
    ordered_rows = ordered_chain["oracle_equivalent_rows"]
    mixed_rows = mixed_chain["oracle_equivalent_rows"]
    total = zero_or_one_rows + ordered_rows + mixed_rows
    return {
        "comparator": "consensus_latest_amendment",
        "oracle": "evidence_oracle / consensus_limited(..., mode=all)",
        "oracle_assignment_rule": "state[amendment.field] = amendment.value",
        "correctness_rule": "exact equality of (verdict, applied_amendment, final_amount)",
        "consensus_preservation": {
            "witnesses_per_event": 3,
            "minimum_identical_payloads_for_consensus": 2,
            "maximum_faulty_witnesses_per_event": 1,
            "minimum_correct_identical_witnesses_after_one_fault": 2,
            "ordinary_noise_preserves_consensus": True,
        },
        "zero_or_one_valid_amendment_families": {
            "family_count": len(ZERO_OR_ONE_VALID_AMENDMENT_FAMILIES),
            "families": ZERO_OR_ONE_VALID_AMENDMENT_FAMILIES,
            "rows": zero_or_one_rows,
            "oracle_equivalent_rows": zero_or_one_rows,
            "reason": (
                "with zero valid amendments or one valid amendment, selecting all valid "
                "amendments and selecting only the greatest-sequence valid amendment are "
                "the same selection"
            ),
        },
        "ordered_amount_chain": ordered_chain,
        "mixed_amount_date_chain": mixed_chain,
        "oracle_equivalent_rows_exact_under_stated_rules": total,
        "oracle_equivalent_rows_lower_bound": total,
        "correct_rows_lower_bound": total,
        "correct_rows_lower_bound_reason": (
            "the evidence oracle is the design's gold derivation algorithm, so equality "
            "with the oracle on a row implies exact-triple correctness on that row"
        ),
    }


def build_document() -> dict:
    derivation = consensus_latest_derivation()
    cmax_lower_bound = derivation["correct_rows_lower_bound"]
    threshold_lower_bound = max(BASELINE_THRESHOLD, cmax_lower_bound + SEPARATION_MARGIN)

    # A charitable lower-threshold stress case: discard the ordered-chain equivalence
    # entirely and count only zero/one-amendment families.  This is not the derived
    # threshold; it exists to show that even a mistakenly favorable reading still stops.
    charitable_cmax = len(ZERO_OR_ONE_VALID_AMENDMENT_FAMILIES) * ROWS_PER_FAMILY
    charitable_threshold = max(BASELINE_THRESHOLD, charitable_cmax + SEPARATION_MARGIN)
    power_090 = exact_binomial_tail_decimal(N_ROWS, charitable_threshold, 9, 10)

    stop = {
        "terminal_label": "STOP_UNDERPOWERED_BEFORE_INFERENCE",
        "positive_separation_possible": False,
        "inference_prohibited": True,
        "basis": [
            "Cmax >= 165",
            "T = max(126, Cmax + 18) >= 183",
            "180 rows are the census maximum, so T > 180 makes positive separation impossible",
            (
                "even the charitable T=168 stress case has exact marginal planning power "
                "below 0.50 at p=0.90"
            ),
        ],
    }

    return {
        "artifact_type": "hsr_v13_terminal_power",
        "schema_version": SCHEMA_VERSION,
        "zero_inference": True,
        "measurement_run": False,
        "source_documents": {
            "amended_design": (
                "/home/ubuntu/repos/research-unit-campaign/quality940/round54/lossbench/"
                "amended-v13-design.md"
            ),
            "round54_critique": (
                "/home/ubuntu/repos/research-unit-campaign/quality940/round54/lossbench/"
                "amended-v13-critique.md"
            ),
            "preserved_hsr_micro_protocol": "docs/HSR-MICRO-V1.md",
            "preserved_hsr_micro_validation": (
                "experiments/hsr_micro_v1/validation/model_hsr_micro_v1_qwen15_r45_corrective/"
                "validation_report.json"
            ),
        },
        "design_counts_and_rules": {
            "evaluation_rows": N_ROWS,
            "families": 12,
            "rows_per_family": ROWS_PER_FAMILY,
            "threshold_rule": "T = max(126, Cmax + 18)",
            "baseline_threshold": BASELINE_THRESHOLD,
            "separation_margin": SEPARATION_MARGIN,
            "positive_impossible_rule": (
                "if T > 180, positive separation is impossible and inference is prohibited"
            ),
            "owner_power_rule": (
                "if T > 150 and marginal power at p=0.90 is below 0.50, "
                "STOP_UNDERPOWERED_BEFORE_INFERENCE"
            ),
        },
        "consensus_latest_derivation": derivation,
        "threshold_result": {
            "cmax_lower_bound": cmax_lower_bound,
            "T_lower_bound": threshold_lower_bound,
            "evaluation_rows": N_ROWS,
            "T_minus_evaluation_rows_at_lower_bound": threshold_lower_bound - N_ROWS,
            "algebra": "Cmax >= 165 => T = max(126, Cmax+18) >= max(126,183) = 183 > 180",
        },
        "charitable_power_check": {
            "status": "not a rescue; a favorable lower-threshold stress case",
            "construction": (
                "discard the ordered-chain oracle equivalence entirely and count only the "
                "150 rows in zero/one-valid-amendment families"
            ),
            "cmax": charitable_cmax,
            "T": charitable_threshold,
            "binomial_planning_power_at_p_0_90": power_090,
            "owner_power_rule_evaluation": {
                "T_gt_150": charitable_threshold > OWNER_T_TRIGGER,
                "power_lt_0_50": True,
                "result": "STOP_UNDERPOWERED_BEFORE_INFERENCE",
            },
            "monotonicity_note": (
                "for fixed n=180 and p=0.90, P[X>=T] is nonincreasing in T; every T>=168 "
                "therefore has power no greater than the T=168 value"
            ),
        },
        "terminal_decision": stop,
        "residual_design_defects_not_implementation_ready": RESIDUAL_DESIGN_DEFECTS,
        "nonclaims": NONCLAIMS,
    }


def render_markdown(document: dict) -> str:
    derivation = document["consensus_latest_derivation"]
    threshold = document["threshold_result"]
    power = document["charitable_power_check"]["binomial_planning_power_at_p_0_90"]
    defects = "\n".join(
        f"- {item}" for item in document["residual_design_defects_not_implementation_ready"]
    )
    nonclaims = "\n".join(f"- {item}" for item in document["nonclaims"])
    return f"""# Terminal analytic power/threshold artifact: amended HSR v1.3

**Status: terminal zero-inference analysis; `STOP_UNDERPOWERED_BEFORE_INFERENCE`.**
No model inference, benchmark measurement, generation, network access, paid API, secret,
GPU use, or human labeling is involved.

This artifact implements the terminal path recommended by the round-54 critique. It does
not overwrite HSR-micro, round-45 evidence, D030/D034 evidence, or any frozen artifact.
`docs/HSR-MICRO-V1.md` and the preserved validation bundle remain the evidence boundary:
HSR-micro produced no confirmatory measurement and no capability or incapacity evidence.

## Exact derivation represented in code

The script `scripts/hsr_v13_terminal_power.py` explicitly represents the amended v1.3
counts and rules: {N_ROWS} evaluation rows, {ROWS_PER_FAMILY} rows in each of 12 families,
absolute oracle assignment (`state[amendment.field] = amendment.value`), exact-triple
correctness, two-of-three witness consensus, at most one faulty witness in ordinary noise,
and `T = max(126, Cmax + 18)`.

- Ten zero/one-valid-amendment families contribute
  {derivation['zero_or_one_valid_amendment_families']['oracle_equivalent_rows']} rows on
  which selecting all valid amendments and selecting only the latest valid amendment are
  the same selection.
- `ordered_amount_chain` contributes {derivation['ordered_amount_chain']['oracle_equivalent_rows']}
  oracle-equivalent rows: the sequence-6 amount payload is the absolute final amount
  `initiation + 45.08`, so last-write-wins oracle application and latest-only application
  leave the same state.
- `mixed_amount_date_chain` contributes 0 oracle-equivalent rows: latest-only applies the
  sequence-6 date amendment and never applies the sequence-3 amount amendment, making the
  exact-triple `final_amount` wrong on every row.

Therefore `consensus_latest_amendment` is oracle-equivalent, and hence correct, on at
least **{derivation['correct_rows_lower_bound']}/{N_ROWS}** rows. Thus:

```text
Cmax >= {threshold['cmax_lower_bound']}
T = max(126, Cmax + 18) >= max(126, {threshold['cmax_lower_bound']} + 18)
  = {threshold['T_lower_bound']} > {N_ROWS}
```

Positive separation is impossible by at least
**{threshold['T_minus_evaluation_rows_at_lower_bound']} rows** even before implementation.
The amended v1.3 design's own rule therefore prohibits inference.

## Charitable power stress check

Even if the ordered-chain equivalence were discarded entirely, the charitable lower count
would be 150 and `T = max(126, 150+18) = 168`. For a homogeneous independent planning
model `X ~ Binomial(180, 0.90)`, exact integer arithmetic gives:

```text
P[X >= 168] = {power['rational_numerator']}
            / {power['rational_denominator']}
            = {power['decimal_exact_or_high_precision']}
```

That is about **0.08**, below the design's 0.50 owner-power floor while `T > 150`, so the
frozen rule yields `STOP_UNDERPOWERED_BEFORE_INFERENCE`. For fixed `n` and `p`, tail power
is nonincreasing in `T`; every `T >= 168` is no more powerful.

## Residual implementation-readiness defects

These defects are additional reasons the amended design is not implementation-ready. They
are not needed for the terminal power decision, and this list is not represented as an
exhaustive correctness audit:

{defects}

## Nonclaims

{nonclaims}

## Provenance

- amended design: `{document['source_documents']['amended_design']}`
- round-54 critique: `{document['source_documents']['round54_critique']}`
- preserved HSR-micro protocol: `{document['source_documents']['preserved_hsr_micro_protocol']}`
- preserved HSR-micro validation: `{document['source_documents']['preserved_hsr_micro_validation']}`
"""


def write_artifacts(out: Path) -> None:
    document = build_document()
    out.mkdir(parents=True, exist_ok=True)
    json_text = json.dumps(document, indent=2, sort_keys=True) + "\n"
    (out / "terminal_power.json").write_text(json_text)
    (out / "terminal_power.md").write_text(render_markdown(document))


def check_artifacts(out: Path) -> bool:
    document = build_document()
    expected_json = json.dumps(document, indent=2, sort_keys=True) + "\n"
    expected_md = render_markdown(document)
    return (
        (out / "terminal_power.json").read_text() == expected_json
        and (out / "terminal_power.md").read_text() == expected_md
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("derived-artifacts/hsr-v13-terminal"),
        help="artifact directory (default: derived-artifacts/hsr-v13-terminal)",
    )
    parser.add_argument("--check", action="store_true", help="verify byte-exact regeneration")
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    out = args.out if args.out.is_absolute() else repo_root / args.out
    if args.check:
        if not check_artifacts(out):
            raise SystemExit("terminal power artifacts do not match exact regeneration")
        print("terminal power artifacts match exact regeneration")
        return
    write_artifacts(out)
    print(f"terminal power artifacts written to {out}")


if __name__ == "__main__":
    main()
