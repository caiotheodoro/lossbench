"""Adversarial contract-oracle tests for isolated prompt-v3 output admission."""

from __future__ import annotations

import ast
import hashlib
import inspect
import io
import sys
from pathlib import Path

import pytest

from lossbench.admission.finance_v2_prompt_v3_output import (
    AdmissionResult,
    AdmittedOutput,
    ExactDecimalReal,
    RejectedOutput,
    admit_output,
)
from lossbench.generate.prompt import render_prompt, schema_block

SENTINEL = "Answer with exactly one JSON object and no other text. "
QUOTE_SENTENCE = "Write every string value in double quotes, spelled exactly as listed. "
CONFIDENCE_SENTENCE = (
    "Use null where a field does not apply. confidence is your own calibrated probability "
    "that the rest of the object is correct; it is measured for calibration, never graded "
    "against the answer key.\n"
)
DIGEST_LABEL = b"lossbench.prompt-v3-output-text-digest-input.v1"

CONSTRUCTOR_PINS = {
    "reconciliation": (
        673,
        "102246858aee439cd5d8d106d132d36546d6e051e95b378179ab22387cfcbcc3",
        "91aca84e1b7c4a520e223052a8fe9cfab1322bc9c22885f0222b28f9172423e3",
    ),
    "payment_repair": (
        777,
        "39de7a7ca71f4b374cc9379fbd5368d40967cf12566435446a393023ba069cfe",
        "4284710fc156fc7370151e55240d3080e66f38124c4c07b79635aef455e092e8",
    ),
    "settlement": (
        657,
        "a9cb3a1211d20a3e88a15c15481fd4d62411e2de712d5c7d905f5c5960e04812",
        "43fdad37a5186748537e143cdb58bc37188b848e2299e7fc5ee825fc11ae4dbd",
    ),
}


def constructor_text(domain: str) -> str:
    return SENTINEL + QUOTE_SENTENCE + CONFIDENCE_SENTENCE + schema_block(domain, 3)


def constructor_bytes(domain: str) -> bytes:
    return constructor_text(domain).encode("utf-8")


def digest_input(domain: str) -> bytes:
    return DIGEST_LABEL + b"\x00" + domain.encode("utf-8") + b"\x00" + constructor_bytes(domain)


def rejected(result: AdmissionResult, reason: str, carrier: str | None = None) -> None:
    assert isinstance(result, RejectedOutput)
    assert result.reason == reason
    assert result.carrier == carrier


def confidence_document(number: str | bytes) -> bytes:
    number_bytes = number if isinstance(number, bytes) else number.encode("utf-8")
    return (
        b'{"verdict":"MATCH","exception_type":null,"confidence":' + number_bytes + b"}"
    )


def confidence_result(number: str | bytes) -> AdmissionResult:
    return admit_output("reconciliation", confidence_document(number))


def valid_document(domain: str, verdict: str) -> dict[str, object]:
    if domain == "reconciliation":
        return {
            "verdict": f'"{verdict}"',
            "exception_type": None if verdict == "MATCH" else "\"AMOUNT_MISMATCH\"",
            "confidence": "0",
        }
    if domain == "payment_repair":
        return {
            "verdict": f'"{verdict}"',
            "exception_type": "\"RETURNED\"",
            "repair_safe": "true",
            "repair": "\"approve\"",
            "confidence": "1",
        }
    return {
        "verdict": f'"{verdict}"',
        "exception_type": None if verdict == "MATCH" else "\"DELAYED\"",
        "exposure_class": "\"LOW\"",
        "confidence": "0.5",
    }


def encode_object(parts: dict[str, object]) -> bytes:
    # Test-only byte construction. Values in this helper are deliberately exact
    # JSON spellings, not lossy semantic serialization.
    body = b",".join(
        b'"' + key.encode() + b'":'
        + ("null" if value is None else str(value)).encode()
        for key, value in parts.items()
    )
    return b"{" + body + b"}"


@pytest.mark.parametrize("domain", sorted(CONSTRUCTOR_PINS))
def test_constructor_digest_label_separators_and_prompt_tail_probes(domain: str) -> None:
    expected_length, expected_constructor_sha, expected_digest_sha = CONSTRUCTOR_PINS[domain]
    tail = constructor_bytes(domain)
    assert len(tail) == expected_length
    assert hashlib.sha256(tail).hexdigest() == expected_constructor_sha
    assert hashlib.sha256(digest_input(domain)).hexdigest() == expected_digest_sha
    expected_prefix = DIGEST_LABEL + b"\x00" + domain.encode("utf-8") + b"\x00"
    assert digest_input(domain).startswith(expected_prefix)
    assert digest_input(domain).count(b"\x00") == 2
    assert digest_input(domain).endswith(tail)

    ordinary = render_prompt("ordinary instruction", {"probe": "ordinary"}, domain, version=3)
    instruction_probe = render_prompt(
        "prefix " + SENTINEL + " suffix", {"probe": "ordinary"}, domain, version=3
    )
    input_probe = render_prompt(
        "ordinary instruction", {"probe": "prefix " + SENTINEL + " suffix"}, domain, version=3
    )
    for probe, expected_count in ((ordinary, 1), (instruction_probe, 2), (input_probe, 2)):
        encoded = probe.encode("utf-8")
        assert encoded.endswith(tail)
        assert encoded[-len(tail) :] == tail
        assert probe.count(SENTINEL) == expected_count

    # The constructor is direct concatenation, not sentinel extraction. Moving
    # the sentinel into caller-controlled material changes only occurrence counts.
    assert ordinary.encode("utf-8")[-len(tail) :] == input_probe.encode("utf-8")[-len(tail) :]


@pytest.mark.parametrize("bad_domain", [None, b"reconciliation", "", "RECONCILIATION", 3, object()])
def test_invalid_domain_is_fixed_non_echoing_caller_contract_failure(bad_domain: object) -> None:
    with pytest.raises(ValueError) as caught:
        admit_output(bad_domain, b"{}")  # type: ignore[arg-type]
    assert str(caught.value) == "invalid finance-v2 prompt-v3 domain"
    assert repr(caught.value) == "ValueError('invalid finance-v2 prompt-v3 domain')"


class BytesSubclass(bytes):
    pass


@pytest.mark.parametrize(
    "value",
    [
        bytearray(b"{}"),
        memoryview(b"{}"),
        BytesSubclass(b"{}"),
        "{}",
        None,
        [123, 125],
        io.BytesIO(b"{}"),
        object(),
    ],
)
def test_only_exact_bytes_reach_byte_admission(value: object) -> None:
    rejected(admit_output("reconciliation", value), "input_not_bytes")


def test_exact_bytes_and_inclusive_cap_are_ordered_before_prefix_inspection() -> None:
    rejected(admit_output("reconciliation", b""), "malformed_json")
    rejected(admit_output("reconciliation", b"{"), "malformed_json")

    valid = confidence_document("0")
    padded = valid + b" " * (65_536 - len(valid))
    assert len(padded) == 65_536
    assert isinstance(admit_output("reconciliation", padded), AdmittedOutput)

    for prefix in (valid, b"\xff", b"{"):
        too_large = prefix + b" " * (65_537 - len(prefix))
        assert len(too_large) == 65_537
        rejected(admit_output("reconciliation", too_large), "input_too_large")

    for length in (0, 1, 65_535, 65_536):
        probe = b" " * length
        result = admit_output("reconciliation", probe)
        assert isinstance(result, RejectedOutput)
        assert result.reason != "input_too_large"
    rejected(admit_output("reconciliation", b" " * 65_537), "input_too_large")


@pytest.mark.parametrize(
    "raw",
    [
        b"\x80",
        b"\xc2",
        b"\xc2{}",
        b"\xc0\x80",
        b"\xe0\x80\x80",
        b"\xed\xa0\x80",
        b"\xed\xbf\xbf",
        b"\xf4\x90\x80\x80",
        b"\xf5\x80\x80\x80",
        b"\xe2\x82",
        b"{}\x80",
    ],
)
def test_invalid_utf8_classes(raw: bytes) -> None:
    rejected(admit_output("reconciliation", raw), "malformed_utf8")


def test_bom_is_not_stripped_and_empty_input_is_json_malformed() -> None:
    rejected(admit_output("reconciliation", b""), "malformed_json")
    rejected(admit_output("reconciliation", b"\xef\xbb\xbf{}"), "malformed_json")


@pytest.mark.parametrize(
    "raw",
    [
        b"x{}",
        b"{}x",
        b"```json\n{}\n```",
        b"{} {}",
        b"{} []",
        b'{"a":1,}',
        b"[1,]",
        b"//x\n{}",
        b"{'a':1}",
        b"{a:1}",
        b'{ "a" 1}',
        b'TRUE',
        b'False',
        b'NULL',
        b'truex',
        b'\x0b{}',
        b'\xc2\xa0{}',
    ],
)
def test_strict_single_document_closure_and_whitespace(raw: bytes) -> None:
    rejected(admit_output("reconciliation", raw), "malformed_json")


@pytest.mark.parametrize("raw", [b"[]", b'"x"', b"0", b"true", b"false", b"null"])
def test_nonobject_roots_are_root_not_object_after_syntax(raw: bytes) -> None:
    rejected(admit_output("reconciliation", raw), "root_not_object")


@pytest.mark.parametrize(
    "number",
    [
        "0",
        "-0",
        "1",
        "-1",
        "10",
        "0.1",
        "1e0",
        "1E+0",
        "1e-0",
        "123456789012345678901234567890",
    ],
)
def test_number_grammar_positive_controls(number: str) -> None:
    result = confidence_result(number)
    assert isinstance(result, (AdmittedOutput, RejectedOutput))
    assert not (isinstance(result, RejectedOutput) and result.reason == "malformed_json")


@pytest.mark.parametrize(
    "number",
    [
        "00",
        "01",
        ".1",
        "1.",
        "1e",
        "1e+",
        "1e-",
        "+1",
        "NaN",
        "Infinity",
        "+Infinity",
        "-Infinity",
        "0x1",
        "1_0",
        "--1",
        "٠",
    ],
)
def test_number_grammar_negative_controls(number: str) -> None:
    rejected(confidence_result(number), "malformed_json")


def test_very_long_coefficient_and_exponent_lexemes_are_decidable() -> None:
    coefficient = "1" + "0" * 5000
    long_one = coefficient + "e-" + str(len(coefficient) - 1)
    assert isinstance(confidence_result(long_one), AdmittedOutput)
    tiny_positive = b"1e-" + b"9" * 5000
    assert isinstance(confidence_result(tiny_positive), AdmittedOutput)
    rejected(confidence_result(b"-1e-" + b"9" * 5000), "confidence_out_of_range", "confidence")


def surrogate_case(case: bytes) -> bytes:
    return b'{"x":"' + case + b'"}'


@pytest.mark.parametrize(
    "case",
    [
        rb"\uD800",
        rb"\uD800\u0041",
        rb"\uD800x",
        rb"\uD800\n",
        rb"\uD800\uD800",
        rb"\uDC00",
        rb"\uDC00\uD800",
        rb"\uD800\uDC00\uDC00",
        rb"\uD800\uDC00\uD800",
        rb"\u12G4",
        rb"\u123",
        rb"\q",
        b"\x01",
    ],
)
def test_unicode_escape_surrogate_and_control_malformed_matrix(case: bytes) -> None:
    rejected(admit_output("reconciliation", surrogate_case(case)), "malformed_json")


def test_valid_unicode_escape_pair_direct_spellings_and_intentional_replacement() -> None:
    # A valid BMP escape in a key is decoded before declared-key matching.
    escaped_key = rb'{"\u0076erdict":"MATCH","exception_type":null,"confidence":0}'
    assert isinstance(admit_output("reconciliation", escaped_key), AdmittedOutput)

    direct = "😀".encode()
    pair_document = b'{"\\uD83D\\uDE00":0}'
    direct_document = b'{"' + direct + b'":0}'
    assert not isinstance(admit_output("reconciliation", pair_document), type(None))
    rejected(admit_output("reconciliation", pair_document), "missing_required_key", "verdict")
    rejected(admit_output("reconciliation", direct_document), "missing_required_key", "verdict")

    duplicate_pair = b'{"' + direct + b'":0,"\\uD83D\\uDE00":1}'
    rejected(admit_output("reconciliation", duplicate_pair), "duplicate_object_key")

    replacement = '{"x":"�"}'.encode()
    escaped_replacement = rb'{"x":"\uFFFD"}'
    for raw in (replacement, escaped_replacement):
        rejected(admit_output("reconciliation", raw), "missing_required_key", "verdict")

    # Direct slash and escaped solidus decode to the same object-member name.
    slash_collision = rb'{"/":0,"\/":1}'
    rejected(admit_output("reconciliation", slash_collision), "duplicate_object_key")


def test_unicode_escape_enum_spelling_is_decoded_before_exact_enum_matching() -> None:
    raw = rb'{"verdict":"M\u0041TCH","exception_type":null,"confidence":0}'
    assert isinstance(admit_output("reconciliation", raw), AdmittedOutput)


def test_root_nested_depth_direct_escaped_and_schema_irrelevant_duplicates() -> None:
    root_direct = (
        b'{"verdict":"MATCH","verdict":"MATCH","exception_type":null,"confidence":0}'
    )
    rejected(admit_output("reconciliation", root_direct), "duplicate_object_key")

    root_escaped = (
        rb'{"\u0076erdict":"MATCH","verdict":"MATCH","exception_type":null,"confidence":0}'
    )
    rejected(admit_output("reconciliation", root_escaped), "duplicate_object_key")

    nested_object = (
        b'{"verdict":{"x":{"a":1,"a":2}},"exception_type":null,"confidence":0}'
    )
    rejected(admit_output("reconciliation", nested_object), "duplicate_object_key")

    nested_array = b'{"verdict":[[{"a":1,"a":2}]],"exception_type":null,"confidence":0}'
    rejected(admit_output("reconciliation", nested_array), "duplicate_object_key")

    root_array_duplicate = b'[{"a":1,"a":2}]'
    rejected(admit_output("reconciliation", root_array_duplicate), "duplicate_object_key")

    malformed_after_duplicate = b'{"a":1,"a":2} trailing'
    rejected(admit_output("reconciliation", malformed_after_duplicate), "malformed_json")

    siblings = b'{"verdict":[{"a":1},{"a":2}],"exception_type":null,"confidence":0}'
    rejected(admit_output("reconciliation", siblings), "invalid_type", "verdict")


def minimal_payment_bytes(verdict: str = "REPAIR_SAFE") -> bytes:
    return encode_object(valid_document("payment_repair", verdict))


def minimal_settlement_bytes(verdict: str = "MATCH") -> bytes:
    return encode_object(valid_document("settlement", verdict))


def minimal_reconciliation_bytes(verdict: str = "MATCH") -> bytes:
    return encode_object(valid_document("reconciliation", verdict))


@pytest.mark.parametrize(
    ("domain", "verdicts", "factory"),
    [
        ("reconciliation", ("MATCH", "EXCEPTION"), minimal_reconciliation_bytes),
        ("payment_repair", ("REPAIR_SAFE", "EXCEPTION", "HITL"), minimal_payment_bytes),
        ("settlement", ("MATCH", "ESCALATE", "HITL"), minimal_settlement_bytes),
    ],
)
def test_minimal_objects_for_every_domain_verdict_branch(
    domain: str, verdicts: tuple[str, ...], factory: object
) -> None:
    for verdict in verdicts:
        result = admit_output(domain, factory(verdict))
        assert isinstance(result, AdmittedOutput)
        assert tuple(result.values) == tuple(valid_document(domain, verdict))


def test_member_order_is_irrelevant_and_output_order_is_canonical() -> None:
    reordered = b'{"confidence":0,"exception_type":null,"verdict":"MATCH"}'
    result = admit_output("reconciliation", reordered)
    assert isinstance(result, AdmittedOutput)
    assert tuple(result.values) == ("verdict", "exception_type", "confidence")


@pytest.mark.parametrize(
    ("domain", "canonical"),
    [
        ("reconciliation", ("verdict", "exception_type", "confidence")),
        ("payment_repair", ("verdict", "exception_type", "repair_safe", "repair", "confidence")),
        ("settlement", ("verdict", "exception_type", "exposure_class", "confidence")),
    ],
)
def test_missing_key_carriers_follow_canonical_order(
    domain: str, canonical: tuple[str, ...]
) -> None:
    complete = valid_document(domain, "MATCH" if domain != "payment_repair" else "REPAIR_SAFE")
    for missing in canonical:
        partial = {key: value for key, value in complete.items() if key != missing}
        rejected(admit_output(domain, encode_object(partial)), "missing_required_key", missing)

    partial = {key: value for key, value in complete.items() if key != "confidence"}
    raw = encode_object(partial)[:-1] + b',"attacker-controlled-unknown":0}'
    rejected(admit_output(domain, raw), "missing_required_key", "confidence")


def test_unknown_key_has_no_carrier_and_is_not_echoed() -> None:
    attacker = "attacker-unknown-key-endpoint-gold-verifier"
    complete = valid_document("reconciliation", "MATCH")
    raw = encode_object(complete)[:-1] + b',"' + attacker.encode() + b'":0}'
    result = admit_output("reconciliation", raw)
    rejected(result, "unknown_key")
    assert attacker not in repr(result)
    assert attacker not in str(result)


def test_unknown_key_after_all_required_keys_and_schema_precedence() -> None:
    complete = valid_document("reconciliation", "MATCH")
    raw = encode_object(complete)[:-1] + b',"extra":0}'
    rejected(admit_output("reconciliation", raw), "unknown_key")

    # A verdict defect precedes every later field defect.
    raw = b'{"verdict":0,"exception_type":1,"confidence":2}'
    rejected(admit_output("reconciliation", raw), "invalid_type", "verdict")

    # Within confidence, nullability precedes type and type precedes range.
    rejected(confidence_result("null"), "unexpected_null", "confidence")
    rejected(confidence_result("true"), "invalid_type", "confidence")
    rejected(confidence_result("2"), "confidence_out_of_range", "confidence")


@pytest.mark.parametrize(
    "raw",
    [
        b'{"verdict":"MATCH","exception_type":"AMOUNT_MISMATCH","confidence":0}',
        b'{"verdict":"EXCEPTION","exception_type":null,"confidence":0}',
    ],
)
def test_reconciliation_exception_nullability_matrix(raw: bytes) -> None:
    expected = "unexpected_nonnull" if b'"MATCH"' in raw else "unexpected_null"
    rejected(admit_output("reconciliation", raw), expected, "exception_type")


def test_payment_fields_are_always_applicable_and_nonnull() -> None:
    base = valid_document("payment_repair", "REPAIR_SAFE")
    for field in ("exception_type", "repair_safe", "repair", "confidence"):
        changed = dict(base)
        changed[field] = "null"
        rejected(admit_output("payment_repair", encode_object(changed)), "unexpected_null", field)


@pytest.mark.parametrize("verdict", ["ESCALATE", "HITL"])
def test_settlement_exception_nonnull_for_nonmatch(verdict: str) -> None:
    raw = encode_object(valid_document("settlement", verdict))
    assert isinstance(admit_output("settlement", raw), AdmittedOutput)
    base = valid_document("settlement", verdict)
    base["exception_type"] = "null"
    rejected(admit_output("settlement", encode_object(base)), "unexpected_null", "exception_type")


def test_settlement_match_requires_null_exception_and_exposure_is_required() -> None:
    base = valid_document("settlement", "MATCH")
    base["exception_type"] = '"DELAYED"'
    result = admit_output("settlement", encode_object(base))
    rejected(result, "unexpected_nonnull", "exception_type")
    base = valid_document("settlement", "MATCH")
    base["exposure_class"] = "null"
    rejected(admit_output("settlement", encode_object(base)), "unexpected_null", "exposure_class")


@pytest.mark.parametrize(
    ("domain", "field", "bad_spellings"),
    [
        ("reconciliation", "verdict", ('"match"', '" MATCH"', '"MATCH\\n"', '"MATC\\u2048"')),
        ("payment_repair", "repair", ('"Approve"', '"approve "', '"amend-amount"')),
        ("settlement", "exposure_class", ('"low"', '"HIGH "', '"CRITICA"')),
    ],
)
def test_enum_spelling_is_exact(domain: str, field: str, bad_spellings: tuple[str, ...]) -> None:
    verdict = "REPAIR_SAFE" if domain == "payment_repair" else "MATCH"
    base = valid_document(domain, verdict)
    for spelling in bad_spellings:
        changed = dict(base)
        changed[field] = spelling
        rejected(admit_output(domain, encode_object(changed)), "invalid_enum_value", field)


def test_wrong_exact_json_type_and_bool_integer_confusion() -> None:
    base = valid_document("payment_repair", "REPAIR_SAFE")
    cases = {
        "verdict": ("true", "0", "[]", "{}"),
        "exception_type": ("true", "0", "[]", "{}"),
        "repair_safe": ("1", '"true"', "[]", "{}"),
        "repair": ("false", "0", "[]", "{}"),
        "confidence": ("true", '"0.5"', "[]", "{}"),
    }
    for field, spellings in cases.items():
        for spelling in spellings:
            changed = dict(base)
            changed[field] = spelling
            rejected(admit_output("payment_repair", encode_object(changed)), "invalid_type", field)


@pytest.mark.parametrize(
    ("number", "admitted"),
    [
        ("0", True),
        ("0.0", True),
        ("-0", True),
        ("-0.0", True),
        ("-0e999999", True),
        ("0e999999", True),
        ("1", True),
        ("1.0", True),
        ("1e0", True),
        ("1.0000000000000000000000000", True),
        ("10e-1", True),
        ("1e-100000", True),
        ("0.9999999999999999999999999", True),
        ("1e100000", False),
        ("1.0000000000000000000000001", False),
        ("-1e-100000", False),
        ("-0.0000000000000000000000001", False),
        ("2", False),
    ],
)
def test_exact_confidence_mathematical_real_boundaries(number: str, admitted: bool) -> None:
    result = confidence_result(number)
    if admitted:
        assert isinstance(result, AdmittedOutput)
    else:
        rejected(result, "confidence_out_of_range", "confidence")


def test_mathematically_equal_confidence_spellings_compare_and_hash_equal() -> None:
    spellings = ("1", "1.0", "1e0", "10e-1", "1.0000000000000000000000000")
    values = []
    for spelling in spellings:
        result = confidence_result(spelling)
        assert isinstance(result, AdmittedOutput)
        values.append(result.values["confidence"])
    first = values[0]
    assert all(value == first for value in values[1:])
    assert len({hash(value) for value in values}) == 1

    zero_spellings = ("0", "0.0", "-0", "-0.0", "-0e999999", "0e999999")
    zeros = []
    for spelling in zero_spellings:
        result = confidence_result(spelling)
        assert isinstance(result, AdmittedOutput)
        zeros.append(result.values["confidence"])
    assert all(value == zeros[0] for value in zeros[1:])
    assert len({hash(value) for value in zeros}) == 1


def test_exponent_guard_evasion_is_exact_not_saturated_or_float_like() -> None:
    huge_positive = "1e+" + "0" * 1000 + "1"
    rejected(confidence_result(huge_positive), "confidence_out_of_range", "confidence")
    huge_negative = "1e-" + "0" * 1000 + "1"
    assert isinstance(confidence_result(huge_negative), AdmittedOutput)
    negative_tiny = "-1e-" + "0" * 1000 + "1"
    rejected(confidence_result(negative_tiny), "confidence_out_of_range", "confidence")


def test_result_union_carrier_closure_immutability_determinism_and_non_echo() -> None:
    raw = confidence_document("0")
    first = admit_output("reconciliation", raw)
    second = admit_output("reconciliation", raw)
    assert first == second
    assert repr(first) == "AdmittedOutput(<immutable admitted values>)"
    assert str(first) == repr(first)
    assert isinstance(first, AdmittedOutput)
    assert repr(first.values) == "<immutable admitted values>"
    assert "MATCH" not in repr(first)
    assert "MATCH" not in str(first.values)
    with pytest.raises(TypeError):
        first.values["verdict"] = "EXCEPTION"  # type: ignore[index]
    with pytest.raises(AttributeError):
        first.values.pop("verdict")  # type: ignore[attr-defined]
    confidence = first.values["confidence"]
    assert isinstance(confidence, ExactDecimalReal)
    assert repr(confidence) == "ExactDecimalReal(<exact decimal real>)"
    assert not hasattr(confidence, "__float__")
    with pytest.raises(Exception, match="cannot assign to field"):
        confidence._sign = -1  # type: ignore[misc]

    mutable_source = {"verdict": "MATCH"}
    copy = AdmittedOutput(values=mutable_source)
    mutable_source["verdict"] = "EXCEPTION"
    assert copy.values["verdict"] == "MATCH"

    unknown = b'{"verdict":"MATCH","exception_type":null,"confidence":0,"secret-attacker":1}'
    rejection = admit_output("reconciliation", unknown)
    assert isinstance(rejection, RejectedOutput)
    assert rejection.carrier is None
    assert "secret-attacker" not in repr(rejection)
    assert "secret-attacker" not in str(rejection)
    assert not hasattr(rejection, "values")


def test_iterative_deep_nesting_far_above_lowered_interpreter_recursion_limit() -> None:
    depth = 5_000
    raw = (
        b'{"verdict":'
        + b"[" * depth
        + b"0"
        + b"]" * depth
        + b',"exception_type":null,"confidence":0}'
    )
    old_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(50)
    try:
        rejected(admit_output("reconciliation", raw), "invalid_type", "verdict")
    finally:
        sys.setrecursionlimit(old_limit)


def test_deep_nesting_near_byte_cap_is_decided_iteratively() -> None:
    depth = 30_000
    nested = b"[" * depth + b"0" + b"]" * depth
    raw = b'{"verdict":' + nested + b',"exception_type":null,"confidence":0}'
    assert len(raw) <= 65_536
    rejected(admit_output("reconciliation", raw), "invalid_type", "verdict")


def test_no_forbidden_coupling_or_forbidden_parser_mechanism_in_module_source() -> None:
    import lossbench.admission.finance_v2_prompt_v3_output as module

    source_path = Path(inspect.getfile(module))
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module)
    forbidden_prefixes = (
        "lossbench.eval",
        "lossbench.run",
        "lossbench.runner",
        "lossbench.endpoint",
        "lossbench.verifier",
        "lossbench.score",
        "lossbench.artifact",
        "lossbench.generate",
        "lossbench.schema",
        "lossbench.util",
        "httpx",
        "openai",
    )
    assert not any(
        name == prefix or name.startswith(prefix + ".")
        for name in imported
        for prefix in forbidden_prefixes
    )
    source = source_path.read_text(encoding="utf-8")
    assert "json.loads" not in source
    assert "float(" not in source
    assert "10 **" not in source
    assert "lossbench.util.strict_json" not in source


def test_every_exact_enum_member_is_accepted_in_its_correct_position() -> None:
    reconciliation_exceptions = (
        "AMOUNT_MISMATCH",
        "FX_CONVERSION_ERROR",
        "BENEFICIARY_MISMATCH",
        "COUNTERPARTY_MISMATCH",
        "VALUE_DATE_MISMATCH",
        "MISSING_MESSAGE",
        "PARTIAL_MATCH",
        "DUPLICATE",
        "FIELD_CORRUPTION",
    )
    for exception in reconciliation_exceptions:
        parts = valid_document("reconciliation", "EXCEPTION")
        parts["exception_type"] = f'"{exception}"'
        assert isinstance(admit_output("reconciliation", encode_object(parts)), AdmittedOutput)

    payment_exceptions = (
        "FRAUD_HOLD",
        "AMOUNT_MISMATCH",
        "BENEFICIARY_MISMATCH",
        "RETURNED",
        "REJECTED",
        "VALUE_DATE",
        "DUPLICATE_ALERT",
        "MISSING_FIELD",
    )
    repairs = ("approve", "amend_amount", "amend_beneficiary", "resubmit", "hold_hitl", "reject")
    for exception in payment_exceptions:
        for repair in repairs:
            parts = valid_document("payment_repair", "REPAIR_SAFE")
            parts["exception_type"] = f'"{exception}"'
            parts["repair"] = f'"{repair}"'
            assert isinstance(admit_output("payment_repair", encode_object(parts)), AdmittedOutput)

    settlement_exceptions = (
        "DELAYED",
        "MISSING_CONFIRMATION",
        "LIMIT_BREACH",
        "COUNTERPARTY_MISMATCH",
        "HERSTATT_EXPOSURE",
    )
    exposures = ("LOW", "HIGH", "CRITICAL")
    for exception in settlement_exceptions:
        for exposure in exposures:
            parts = valid_document("settlement", "ESCALATE")
            parts["exception_type"] = f'"{exception}"'
            parts["exposure_class"] = f'"{exposure}"'
            assert isinstance(admit_output("settlement", encode_object(parts)), AdmittedOutput)


def test_exactly_four_json_whitespace_scalars_are_accepted_positional_controls() -> None:
    valid = confidence_document("0")
    for whitespace in (b" ", b"\t", b"\n", b"\r"):
        padded = whitespace + valid[:-1] + whitespace + b"}" + whitespace
        assert isinstance(admit_output("reconciliation", padded), AdmittedOutput)


def test_nullability_beats_type_and_later_field_defects_follow_canonical_order() -> None:
    # Under MATCH, even a non-string non-null exception is first an applicability
    # violation, not a type violation.
    raw = b'{"verdict":"MATCH","exception_type":0,"confidence":0}'
    rejected(admit_output("reconciliation", raw), "unexpected_nonnull", "exception_type")

    # Under EXCEPTION, a null exception precedes any confidence defect because
    # exception_type precedes confidence in canonical schema order.
    raw = b'{"verdict":"EXCEPTION","exception_type":null,"confidence":2}'
    rejected(admit_output("reconciliation", raw), "unexpected_null", "exception_type")

    # For a non-null exception, exact type precedes enum membership.
    raw = b'{"verdict":"EXCEPTION","exception_type":true,"confidence":0}'
    rejected(admit_output("reconciliation", raw), "invalid_type", "exception_type")

    # Unicode lookalikes and normalization-distinct spellings are not enum membership.
    parts = valid_document("reconciliation", "EXCEPTION")
    parts["exception_type"] = '"AMOUNT_MISMAΤCH"'
    result = admit_output("reconciliation", encode_object(parts))
    rejected(result, "invalid_enum_value", "exception_type")


def test_module_public_surface_is_exactly_the_frozen_names() -> None:
    import lossbench.admission.finance_v2_prompt_v3_output as module

    expected = [
        "AdmissionField",
        "AdmissionReason",
        "AdmissionResult",
        "AdmittedOutput",
        "ExactDecimalReal",
        "FinanceV2PromptV3Domain",
        "RejectedOutput",
        "admit_output",
    ]
    assert module.__all__ == expected
    assert sorted(name for name in vars(module) if not name.startswith("_")) == sorted(expected)
