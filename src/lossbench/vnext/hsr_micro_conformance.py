"""Frozen parser/schema/verifier conformance corpus for HSR-micro."""

from __future__ import annotations

import json
from typing import Any

from lossbench.vnext.hsr_micro import strict_parse_completion, strict_schema_valid

VALID = {
    "verdict": "BOOK_AS_IS",
    "applied_amendment": False,
    "final_amount": "12.34",
    "confidence": 0.5,
}


def parser_cases() -> list[dict[str, Any]]:
    valid_text = json.dumps(VALID, sort_keys=True)
    cases = [
        {"id": "valid_compact", "text": valid_text, "parse": True, "schema": True},
        {
            "id": "valid_unicode_outer_whitespace",
            "text": "\u2003" + valid_text + "\n",
            "parse": True,
            "schema": True,
        },
        {
            "id": "duplicate_key",
            "text": '{"verdict":"BOOK_AS_IS","verdict":"HOLD_REVIEW"}',
            "parse": False,
            "schema": False,
        },
        {"id": "nan", "text": valid_text.replace("0.5", "NaN"), "parse": False, "schema": False},
        {
            "id": "infinity",
            "text": valid_text.replace("0.5", "Infinity"),
            "parse": False,
            "schema": False,
        },
        {
            "id": "markdown_fence",
            "text": "```json\n" + valid_text + "\n```",
            "parse": False,
            "schema": False,
        },
        {"id": "prose_prefix", "text": "answer: " + valid_text, "parse": False, "schema": False},
        {"id": "array_top", "text": "[" + valid_text + "]", "parse": False, "schema": False},
        {
            "id": "trailing_second_object",
            "text": valid_text + "{}",
            "parse": False,
            "schema": False,
        },
    ]
    schema_mutations = [
        ("missing_confidence", lambda x: x.pop("confidence")),
        ("extra_key", lambda x: x.update(extra=1)),
        ("bad_verdict", lambda x: x.update(verdict="MAYBE")),
        ("bool_confidence", lambda x: x.update(confidence=True)),
        ("negative_confidence", lambda x: x.update(confidence=-0.01)),
        ("above_one_confidence", lambda x: x.update(confidence=1.01)),
        ("int_final_amount", lambda x: x.update(final_amount=12)),
        ("one_decimal", lambda x: x.update(final_amount="12.3")),
        ("leading_zero_amount", lambda x: x.update(final_amount="012.30")),
        ("string_applied", lambda x: x.update(applied_amendment="false")),
    ]
    for name, mutate in schema_mutations:
        value = dict(VALID)
        mutate(value)
        cases.append(
            {"id": name, "text": json.dumps(value, sort_keys=True), "parse": True, "schema": False}
        )
    for confidence in (0, 1, 0.0, 1.0):
        value = dict(VALID, confidence=confidence)
        cases.append(
            {
                "id": f"confidence_boundary_{confidence}",
                "text": json.dumps(value),
                "parse": True,
                "schema": True,
            }
        )
    value = dict(VALID, final_amount=None)
    cases.append(
        {
            "id": "null_amount_schema_valid",
            "text": json.dumps(value, sort_keys=True),
            "parse": True,
            "schema": True,
        }
    )
    # Exact beneficiary-overlap arithmetic/boundary cases.  These are not
    # prompts; they pin normalization, denominator, and inclusive threshold.
    cases.extend([
        {"id": "overlap_jaccard_two_of_five_is_0p4", "overlap_left": "ALPHA BETA GAMMA", "overlap_right": "ALPHA BETA DELTA EPSILON", "expected_overlap": 0.4, "parse": None, "schema": None},  # noqa: E501
        {"id": "overlap_jaccard_two_of_four_is_0p5_inclusive", "overlap_left": "ALPHA BETA GAMMA", "overlap_right": "ALPHA BETA DELTA", "expected_overlap": 0.5, "parse": None, "schema": None},  # noqa: E501
        {"id": "overlap_comma_uppercase_normalization", "overlap_left": "acme industries, gmbh", "overlap_right": "ACME INDUSTRIES GMBH", "expected_overlap": 1.0, "parse": None, "schema": None},  # noqa: E501
        {"id": "overlap_empty_is_zero", "overlap_left": "", "overlap_right": "ACME", "expected_overlap": 0.0, "parse": None, "schema": None},  # noqa: E501
    ])
    return cases


def evaluate_conformance() -> dict[str, Any]:
    rows = []
    for case in parser_cases():
        row = dict(case)
        if "expected_overlap" not in case:
            parsed = strict_parse_completion(case["text"])
            row["observed_parse"] = parsed is not None
            row["observed_schema"] = strict_schema_valid(parsed)
        if "expected_overlap" in case:
            from lossbench.vnext.hsr_micro import token_overlap_exact

            row["observed_overlap"] = token_overlap_exact(case["overlap_left"], case["overlap_right"])  # noqa: E501
            row["pass"] = row["observed_overlap"] == case["expected_overlap"]
        else:
            row["pass"] = (
                row["observed_parse"] == case["parse"] and row["observed_schema"] == case["schema"]
            )
        rows.append(row)
    return {
        "schema_version": "hsr-micro-conformance-v1",
        "cases": rows,
        "pass": all(row["pass"] for row in rows),
    }
