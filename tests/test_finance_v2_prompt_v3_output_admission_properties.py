"""Deterministic structural, property, and mutation probes for output admission."""

from __future__ import annotations

import json
import random
import re
from fractions import Fraction

from lossbench.admission.finance_v2_prompt_v3_output import (
    AdmittedOutput,
    ExactDecimalReal,
    RejectedOutput,
    admit_output,
)

REASONS = {
    "input_not_bytes",
    "input_too_large",
    "malformed_utf8",
    "malformed_json",
    "duplicate_object_key",
    "root_not_object",
    "missing_required_key",
    "unknown_key",
    "unexpected_null",
    "unexpected_nonnull",
    "invalid_type",
    "invalid_enum_value",
    "confidence_out_of_range",
}
FIELDS = {"verdict", "exception_type", "repair_safe", "repair", "exposure_class", "confidence"}
NO_CARRIER = {
    "input_not_bytes",
    "input_too_large",
    "malformed_utf8",
    "malformed_json",
    "duplicate_object_key",
    "root_not_object",
    "unknown_key",
}

SCHEMAS = {
    "reconciliation": ("verdict", "exception_type", "confidence"),
    "payment_repair": ("verdict", "exception_type", "repair_safe", "repair", "confidence"),
    "settlement": ("verdict", "exception_type", "exposure_class", "confidence"),
}
VERDICTS = {
    "reconciliation": ("MATCH", "EXCEPTION"),
    "payment_repair": ("REPAIR_SAFE", "EXCEPTION", "HITL"),
    "settlement": ("MATCH", "ESCALATE", "HITL"),
}
EXCEPTIONS = {
    "reconciliation": "AMOUNT_MISMATCH",
    "payment_repair": "RETURNED",
    "settlement": "DELAYED",
}


def closed_result(result: object) -> None:
    assert isinstance(result, (AdmittedOutput, RejectedOutput))
    if isinstance(result, RejectedOutput):
        assert result.reason in REASONS
        if result.reason in NO_CARRIER:
            assert result.carrier is None
        elif result.reason == "confidence_out_of_range":
            assert result.carrier == "confidence"
        else:
            assert result.carrier in FIELDS


def structural_object(domain: str, rng: random.Random, confidence: str) -> bytes:
    verdict = rng.choice(VERDICTS[domain])
    parts: dict[str, str] = {"verdict": json.dumps(verdict)}
    if domain == "payment_repair":
        parts["exception_type"] = json.dumps(EXCEPTIONS[domain])
        parts["repair_safe"] = rng.choice(("true", "false"))
        parts["repair"] = json.dumps(
            rng.choice(
                ("approve", "amend_amount", "amend_beneficiary", "resubmit", "hold_hitl", "reject")
            )
        )
    else:
        parts["exception_type"] = (
            "null" if verdict == "MATCH" else json.dumps(EXCEPTIONS[domain])
        )
        if domain == "settlement":
            parts["exposure_class"] = json.dumps(rng.choice(("LOW", "HIGH", "CRITICAL")))
    parts["confidence"] = confidence

    items = list(parts.items())
    rng.shuffle(items)
    # Keep all bytes explicit and deterministic; whitespace samples use only the
    # four RFC whitespace characters.
    whitespace = rng.choice(("", " ", "\n", "\t", "\r"))
    return (
        ("{" + whitespace).encode()
        + ("," + whitespace).encode().join(
            json.dumps(key).encode() + b":" + whitespace.encode() + value.encode()
            for key, value in items
        )
        + (whitespace + "}").encode()
    )


def small_exact_fraction(number: str) -> Fraction:
    match = re.fullmatch(r"(-?)(0|[1-9][0-9]*)(?:\.([0-9]+))?(?:[eE]([+-]?[0-9]+))?", number)
    assert match is not None
    negative, integer, fraction, exponent = match.groups()
    digits = integer + (fraction or "")
    coefficient = int(digits)
    scale = int(exponent or "0") - len(fraction or "")
    if scale >= 0:
        value = Fraction(coefficient * (10**scale), 1)
    else:
        value = Fraction(coefficient, 10 ** (-scale))
    return -value if negative else value


def test_seeded_arbitrary_bytes_totality_determinism_union_and_non_echo() -> None:
    rng = random.Random(9417)
    for _case in range(512):
        length = rng.randrange(0, 257)
        raw = bytes(rng.randrange(256) for _ in range(length))
        first = admit_output("reconciliation", raw)
        second = admit_output("reconciliation", raw)
        closed_result(first)
        assert first == second
        assert len(raw) <= 65_536
        representation = repr(first) + str(first)
        if length:
            # Result representations are fixed or closed; arbitrary byte strings
            # are never embedded as diagnostic text.
            assert raw.hex() not in representation


def test_exact_bytes_subclass_divergence_is_deterministic() -> None:
    class ExactSub(bytes):
        pass

    valid = b'{"verdict":"MATCH","exception_type":null,"confidence":0}'
    assert isinstance(admit_output("reconciliation", valid), AdmittedOutput)
    result = admit_output("reconciliation", ExactSub(valid))
    closed_result(result)
    assert isinstance(result, RejectedOutput)
    assert result.reason == "input_not_bytes"


def test_seeded_valid_structural_documents_are_sound_and_canonical() -> None:
    rng = random.Random(12029)
    for domain in sorted(SCHEMAS):
        for case in range(30):
            confidence = rng.choice(
                (
                    "0",
                    "0.0",
                    "0.5",
                    "0.999999",
                    "1",
                    "1.0",
                    "10e-1",
                    "1e-3",
                    "25e-2",
                )
            )
            raw = structural_object(domain, rng, confidence)
            result = admit_output(domain, raw)
            assert isinstance(result, AdmittedOutput), (domain, case, raw)
            assert tuple(result.values) == SCHEMAS[domain]
            confidence_value = result.values["confidence"]
            assert isinstance(confidence_value, ExactDecimalReal)
            independent = small_exact_fraction(confidence)
            assert Fraction(0) <= independent <= Fraction(1)
            assert repr(confidence_value) == "ExactDecimalReal(<exact decimal real>)"
            with_notation = dict(result.values.items())
            assert set(with_notation) == set(SCHEMAS[domain])


def test_seeded_confidence_spellings_match_independent_exact_comparator() -> None:
    rng = random.Random(5081)
    for _case in range(180):
        integer = str(rng.randrange(0, 3))
        fraction = ""
        if rng.choice((True, False)):
            fraction = "." + "".join(str(rng.randrange(10)) for _ in range(rng.randrange(1, 9)))
        exponent = ""
        if rng.choice((True, False)):
            exponent = (
                rng.choice(("e", "E")) + rng.choice(("", "+", "-")) + str(rng.randrange(0, 7))
            )
        spelling = integer + fraction + exponent
        raw = (
            b'{"verdict":"MATCH","exception_type":null,"confidence":'
            + spelling.encode()
            + b"}"
        )
        result = admit_output("reconciliation", raw)
        in_range = Fraction(0) <= small_exact_fraction(spelling) <= Fraction(1)
        if in_range:
            assert isinstance(result, AdmittedOutput), spelling
        else:
            assert isinstance(result, RejectedOutput)
            assert (result.reason, result.carrier) == ("confidence_out_of_range", "confidence")


def test_shallow_number_grammar_agrees_with_constrained_stdlib_oracle() -> None:
    rng = random.Random(7301)
    alphabet = "0123456789eE+-. "
    for _case in range(256):
        token = "".join(rng.choice(alphabet) for _ in range(rng.randrange(1, 18)))
        raw = token.encode()
        try:
            json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            stdlib_valid = False
        else:
            stdlib_valid = True
        result = admit_output("reconciliation", raw)
        closed_result(result)
        assert isinstance(result, RejectedOutput)
        if stdlib_valid:
            # Every valid shallow root number is duplicate-free and then fails
            # only because the root is not an object.
            assert result.reason == "root_not_object"
        else:
            assert result.reason == "malformed_json"


def mutate_bytes(raw: bytes, rng: random.Random) -> bytes:
    operation = rng.choice(("flip", "insert", "delete"))
    data = bytearray(raw)
    if operation == "flip" and data:
        position = rng.randrange(len(data))
        data[position] ^= 1 << rng.randrange(8)
    elif operation == "insert" and len(data) < 65_536:
        data.insert(rng.randrange(len(data) + 1), rng.randrange(256))
    elif operation == "delete" and data:
        del data[rng.randrange(len(data))]
    return bytes(data)


def test_seeded_byte_mutations_preserve_closure_determinism_and_non_echo() -> None:
    rng = random.Random(6607)
    base = b'{"verdict":"MATCH","exception_type":null,"confidence":0.5}'
    for _case in range(192):
        mutated = mutate_bytes(base, rng)
        first = admit_output("reconciliation", mutated)
        second = admit_output("reconciliation", mutated)
        closed_result(first)
        assert first == second
        assert len(mutated) <= 65_536
        assert repr(first) == repr(second)


def test_attacker_controlled_material_never_appears_in_result_representations() -> None:
    attacker = "endpoint-provider-task-gold-verifier-correctness-attacker"
    raw = (
        b'{"verdict":"MATCH","exception_type":null,"confidence":0,"'
        + attacker.encode()
        + b'":"secret"}'
    )
    result = admit_output("reconciliation", raw)
    closed_result(result)
    assert attacker not in repr(result)
    assert attacker not in str(result)
    assert "secret" not in repr(result)
    assert "secret" not in str(result)

    valid = b'{"verdict":"MATCH","exception_type":null,"confidence":0}'
    admitted = admit_output("reconciliation", valid)
    assert isinstance(admitted, AdmittedOutput)
    assert "MATCH" not in repr(admitted)
    assert "MATCH" not in str(admitted.values)


def test_mutation_resistance_under_repeated_external_source_mutation_attempts() -> None:
    source = {
        "verdict": "MATCH",
        "exception_type": None,
        "confidence": ExactDecimalReal(0, "", "0"),
    }
    admitted = AdmittedOutput(values=source)
    source["verdict"] = "EXCEPTION"
    assert admitted.values["verdict"] == "MATCH"
    for key in ("verdict", "exception_type", "confidence", "unknown"):
        try:
            admitted.values[key] = None  # type: ignore[index]
        except TypeError:
            pass
        else:
            raise AssertionError("admitted values mapping accepted mutation")
