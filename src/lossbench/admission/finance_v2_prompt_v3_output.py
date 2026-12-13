"""Frozen finance-v2 prompt-v3 structural output admission.

This module is deliberately isolated from endpoint, runner, verifier, scoring,
cache, artifact, and task-answer machinery.  It admits only exact byte strings
containing one complete strict JSON document and then applies the frozen
closed-schema structural contract.  It never judges semantic correctness.
"""

from collections.abc import Iterator as _Iterator
from collections.abc import Mapping as _Mapping
from dataclasses import dataclass as _dataclass
from typing import Literal as _Literal
from typing import TypeAlias as _TypeAlias

FinanceV2PromptV3Domain = _Literal["reconciliation", "payment_repair", "settlement"]

AdmissionReason = _Literal[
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
]

AdmissionField = _Literal[
    "verdict",
    "exception_type",
    "repair_safe",
    "repair",
    "exposure_class",
    "confidence",
]

_REASONS = frozenset(
    (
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
    )
)
_FIELDS = frozenset(
    ("verdict", "exception_type", "repair_safe", "repair", "exposure_class", "confidence")
)
_NO_CARRIER_REASONS = frozenset(
    (
        "input_not_bytes",
        "input_too_large",
        "malformed_utf8",
        "malformed_json",
        "duplicate_object_key",
        "root_not_object",
        "unknown_key",
    )
)
_FIELD_CARRIER_REASONS = frozenset(
    (
        "missing_required_key",
        "unexpected_null",
        "unexpected_nonnull",
        "invalid_type",
        "invalid_enum_value",
    )
)

_DOMAIN_SCHEMAS: dict[str, tuple[str, ...]] = {
    "reconciliation": ("verdict", "exception_type", "confidence"),
    "payment_repair": ("verdict", "exception_type", "repair_safe", "repair", "confidence"),
    "settlement": ("verdict", "exception_type", "exposure_class", "confidence"),
}

_VERDICTS: dict[str, tuple[str, ...]] = {
    "reconciliation": ("MATCH", "EXCEPTION"),
    "payment_repair": ("REPAIR_SAFE", "EXCEPTION", "HITL"),
    "settlement": ("MATCH", "ESCALATE", "HITL"),
}
_EXCEPTIONS: dict[str, tuple[str, ...]] = {
    "reconciliation": (
        "AMOUNT_MISMATCH",
        "FX_CONVERSION_ERROR",
        "BENEFICIARY_MISMATCH",
        "COUNTERPARTY_MISMATCH",
        "VALUE_DATE_MISMATCH",
        "MISSING_MESSAGE",
        "PARTIAL_MATCH",
        "DUPLICATE",
        "FIELD_CORRUPTION",
    ),
    "payment_repair": (
        "FRAUD_HOLD",
        "AMOUNT_MISMATCH",
        "BENEFICIARY_MISMATCH",
        "RETURNED",
        "REJECTED",
        "VALUE_DATE",
        "DUPLICATE_ALERT",
        "MISSING_FIELD",
    ),
    "settlement": (
        "DELAYED",
        "MISSING_CONFIRMATION",
        "LIMIT_BREACH",
        "COUNTERPARTY_MISMATCH",
        "HERSTATT_EXPOSURE",
    ),
}
_REPAIRS = ("approve", "amend_amount", "amend_beneficiary", "resubmit", "hold_hitl", "reject")
_EXPOSURES = ("LOW", "HIGH", "CRITICAL")
_CAP_BYTES = 65_536
_WHITESPACE = frozenset((" ", "\t", "\n", "\r"))
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_DECIMAL_DIGITS = frozenset("0123456789")


def _canonical_decimal_exponent(sign: int, digits: str) -> str:
    magnitude = digits.lstrip("0")
    if magnitude == "" or sign == 0:
        return "0"
    if sign < 0:
        return "-" + magnitude
    return magnitude


def _split_decimal_exponent(value: str) -> tuple[int, str]:
    if value.startswith("-"):
        return -1, value[1:]
    if value == "0":
        return 0, "0"
    return 1, value


def _compare_unsigned_decimal(left: str, right: str) -> int:
    if len(left) != len(right):
        return -1 if len(left) < len(right) else 1
    if left == right:
        return 0
    return -1 if left < right else 1


def _compare_signed_decimal(left: str, right: str) -> int:
    left_sign, left_magnitude = _split_decimal_exponent(left)
    right_sign, right_magnitude = _split_decimal_exponent(right)
    if left_sign != right_sign:
        return -1 if left_sign < right_sign else 1
    if left_sign == 0:
        return 0
    magnitude_order = _compare_unsigned_decimal(left_magnitude, right_magnitude)
    return magnitude_order if left_sign > 0 else -magnitude_order


def _add_unsigned_decimal(left: str, right: str) -> str:
    left_index = len(left) - 1
    right_index = len(right) - 1
    carry = 0
    output: list[str] = []
    while left_index >= 0 or right_index >= 0 or carry:
        total = carry
        if left_index >= 0:
            total += ord(left[left_index]) - ord("0")
            left_index -= 1
        if right_index >= 0:
            total += ord(right[right_index]) - ord("0")
            right_index -= 1
        output.append(chr(ord("0") + (total % 10)))
        carry = total // 10
    return "".join(reversed(output))


def _subtract_unsigned_decimal(left: str, right: str) -> str:
    # Requires left >= right.  Both inputs are canonical non-negative decimal strings.
    left_index = len(left) - 1
    right_index = len(right) - 1
    borrow = 0
    output: list[str] = []
    while left_index >= 0:
        digit = ord(left[left_index]) - ord("0") - borrow
        if right_index >= 0:
            digit -= ord(right[right_index]) - ord("0")
            right_index -= 1
        if digit < 0:
            digit += 10
            borrow = 1
        else:
            borrow = 0
        output.append(chr(ord("0") + digit))
        left_index -= 1
    return "".join(reversed(output)).lstrip("0") or "0"


def _add_bounded_decimal_offset(value: str, offset: int) -> str:
    """Add a bounded host-created integer to a canonical decimal integer string.

    Exponent digits are never passed to whole-string integer conversion.  The
    only host integer here is the implementation-created bounded digit-count
    offset, at most the fixed byte cap in magnitude.
    """
    value_sign, value_magnitude = _split_decimal_exponent(value)
    offset_sign = 0 if offset == 0 else (1 if offset > 0 else -1)
    offset_magnitude = str(abs(offset))
    if value_sign == 0:
        return _canonical_decimal_exponent(offset_sign, offset_magnitude)
    if offset_sign == 0:
        return value
    if value_sign == offset_sign:
        return _canonical_decimal_exponent(
            value_sign, _add_unsigned_decimal(value_magnitude, offset_magnitude)
        )
    order = _compare_unsigned_decimal(value_magnitude, offset_magnitude)
    if order == 0:
        return "0"
    if order > 0:
        return _canonical_decimal_exponent(
            value_sign, _subtract_unsigned_decimal(value_magnitude, offset_magnitude)
        )
    return _canonical_decimal_exponent(
        offset_sign, _subtract_unsigned_decimal(offset_magnitude, value_magnitude)
    )


@_dataclass(frozen=True, slots=True)
class ExactDecimalReal:
    """Canonical exact mathematical decimal real; intentionally has no float API."""

    _sign: int
    _digits: str
    _exponent: str

    def __post_init__(self) -> None:
        if type(self._sign) is not int or self._sign not in (-1, 0, 1):
            raise ValueError("invalid exact-real sign")
        if type(self._digits) is not str or type(self._exponent) is not str:
            raise ValueError("invalid exact-real representation")
        if self._sign == 0:
            if self._digits != "" or self._exponent != "0":
                raise ValueError("invalid exact-real zero representation")
            return
        if (
            self._digits == ""
            or any(character not in _DECIMAL_DIGITS for character in self._digits)
            or self._digits[0] == "0"
            or self._digits[-1] == "0"
        ):
            raise ValueError("invalid exact-real significand")
        exponent_digits = self._exponent[1:] if self._exponent.startswith("-") else self._exponent
        if (
            exponent_digits == ""
            or any(character not in _DECIMAL_DIGITS for character in exponent_digits)
            or (len(exponent_digits) > 1 and exponent_digits.startswith("0"))
            or (self._exponent.startswith("-") and exponent_digits == "0")
        ):
            raise ValueError("invalid exact-real exponent")

    def __repr__(self) -> str:
        return "ExactDecimalReal(<exact decimal real>)"

    def _in_unit_interval(self) -> bool:
        if self._sign == 0:
            return True
        if self._sign < 0:
            return False
        order_of_magnitude = _add_bounded_decimal_offset(self._exponent, len(self._digits))
        order = _compare_signed_decimal(order_of_magnitude, "1")
        if order < 0:
            return True
        if order > 0:
            return False
        return self._digits == "1"


_AdmittedScalar: _TypeAlias = str | bool | None | ExactDecimalReal


class _ImmutableValues(_Mapping[str, _AdmittedScalar]):
    """Immutable mapping with a fixed non-echoing representation."""

    __slots__ = ("_entries",)

    def __init__(self, entries: tuple[tuple[str, _AdmittedScalar], ...]) -> None:
        self._entries = entries

    def __getitem__(self, key: str) -> _AdmittedScalar:
        for entry_key, value in self._entries:
            if entry_key == key:
                return value
        raise KeyError(key)

    def __iter__(self) -> _Iterator[str]:
        return (key for key, _value in self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _Mapping):
            return NotImplemented
        return dict(self.items()) == dict(other.items())

    def __hash__(self) -> int:
        return hash(self._entries)

    def __repr__(self) -> str:
        return "<immutable admitted values>"


@_dataclass(frozen=True, slots=True)
class AdmittedOutput:
    values: _Mapping[str, _AdmittedScalar]

    def __post_init__(self) -> None:
        entries = tuple(self.values.items())
        for key, value in entries:
            if type(key) is not str or type(value) not in (str, bool, type(None), ExactDecimalReal):
                raise ValueError("invalid admitted values")
        object.__setattr__(self, "values", _ImmutableValues(entries))

    def __repr__(self) -> str:
        return "AdmittedOutput(<immutable admitted values>)"


@_dataclass(frozen=True, slots=True)
class RejectedOutput:
    reason: AdmissionReason
    carrier: AdmissionField | None

    def __post_init__(self) -> None:
        if type(self.reason) is not str or self.reason not in _REASONS:
            raise ValueError("invalid admission rejection")
        if self.carrier is not None and (
            type(self.carrier) is not str or self.carrier not in _FIELDS
        ):
            raise ValueError("invalid admission carrier")
        if self.reason in _NO_CARRIER_REASONS and self.carrier is not None:
            raise ValueError("invalid admission carrier")
        if self.reason in _FIELD_CARRIER_REASONS and self.carrier not in _FIELDS:
            raise ValueError("invalid admission carrier")
        if self.reason == "confidence_out_of_range" and self.carrier != "confidence":
            raise ValueError("invalid admission carrier")


AdmissionResult = AdmittedOutput | RejectedOutput


def _reject(reason: AdmissionReason, carrier: AdmissionField | None = None) -> RejectedOutput:
    return RejectedOutput(reason=reason, carrier=carrier)


def _skip_whitespace(text: str, index: int) -> int:
    while index < len(text) and text[index] in _WHITESPACE:
        index += 1
    return index


def _hex_value(character: str) -> int:
    if "0" <= character <= "9":
        return ord(character) - ord("0")
    if "a" <= character <= "f":
        return ord(character) - ord("a") + 10
    return ord(character) - ord("A") + 10


def _parse_string(text: str, index: int) -> tuple[str, int] | None:
    # text[index] is the opening quotation mark.  Lone surrogate code units are
    # never materialized; a valid pair is combined before scalar creation.
    index += 1
    output: list[str] = []
    while index < len(text):
        character = text[index]
        if character == '"':
            return "".join(output), index + 1
        if ord(character) < 0x20:
            return None
        if character != "\\":
            output.append(character)
            index += 1
            continue

        index += 1
        if index >= len(text):
            return None
        escape = text[index]
        simple = {
            '"': '"',
            "\\": "\\",
            "/": "/",
            "b": "\b",
            "f": "\f",
            "n": "\n",
            "r": "\r",
            "t": "\t",
        }
        if escape in simple:
            output.append(simple[escape])
            index += 1
            continue
        if escape != "u":
            return None
        if index + 4 >= len(text):
            return None
        digits = text[index + 1 : index + 5]
        if len(digits) != 4 or any(digit not in _HEX_DIGITS for digit in digits):
            return None
        code_unit = 0
        for digit in digits:
            code_unit = code_unit * 16 + _hex_value(digit)
        index += 5

        if 0xD800 <= code_unit <= 0xDBFF:
            # A high surrogate is legal only as part of one immediately
            # consecutive low-surrogate unicode escape in this same string.
            if (
                index + 5 >= len(text)
                or text[index] != "\\"
                or text[index + 1] != "u"
            ):
                return None
            low_digits = text[index + 2 : index + 6]
            if len(low_digits) != 4 or any(digit not in _HEX_DIGITS for digit in low_digits):
                return None
            low_unit = 0
            for digit in low_digits:
                low_unit = low_unit * 16 + _hex_value(digit)
            if not 0xDC00 <= low_unit <= 0xDFFF:
                return None
            scalar = 0x10000 + ((code_unit - 0xD800) << 10) + (low_unit - 0xDC00)
            output.append(chr(scalar))
            index += 6
            continue
        if 0xDC00 <= code_unit <= 0xDFFF:
            return None
        output.append(chr(code_unit))
    return None


def _decimal_real_from_number(
    negative: bool,
    integer_digits: str,
    fraction_digits: str,
    exponent_negative: bool,
    exponent_digits: str,
) -> ExactDecimalReal:
    exponent_sign = -1 if exponent_negative else 1
    exponent = _canonical_decimal_exponent(exponent_sign, exponent_digits)
    coefficient = (integer_digits + fraction_digits).lstrip("0")
    if coefficient == "":
        return ExactDecimalReal(0, "", "0")
    trailing_zeros = len(coefficient) - len(coefficient.rstrip("0"))
    significant = coefficient[: len(coefficient) - trailing_zeros]
    adjusted_exponent = _add_bounded_decimal_offset(
        exponent, trailing_zeros - len(fraction_digits)
    )
    return ExactDecimalReal(-1 if negative else 1, significant, adjusted_exponent)


def _parse_number(text: str, index: int) -> tuple[ExactDecimalReal, int] | None:
    negative = text[index] == "-"
    if negative:
        index += 1
        if index >= len(text):
            return None
    integer_start = index
    if text[index] == "0":
        index += 1
        if index < len(text) and "0" <= text[index] <= "9":
            return None
    elif "1" <= text[index] <= "9":
        index += 1
        while index < len(text) and "0" <= text[index] <= "9":
            index += 1
    else:
        return None
    integer_digits = text[integer_start:index]

    fraction_digits = ""
    if index < len(text) and text[index] == ".":
        index += 1
        fraction_start = index
        while index < len(text) and "0" <= text[index] <= "9":
            index += 1
        if index == fraction_start:
            return None
        fraction_digits = text[fraction_start:index]

    exponent_negative = False
    exponent_digits = "0"
    if index < len(text) and text[index] in ("e", "E"):
        index += 1
        if index < len(text) and text[index] in ("+", "-"):
            exponent_negative = text[index] == "-"
            index += 1
        exponent_start = index
        while index < len(text) and "0" <= text[index] <= "9":
            index += 1
        if index == exponent_start:
            return None
        exponent_digits = text[exponent_start:index]

    return (
        _decimal_real_from_number(
            negative, integer_digits, fraction_digits, exponent_negative, exponent_digits
        ),
        index,
    )


def _parse_document(text: str) -> tuple[object, bool] | None:
    """Parse exactly one JSON document iteratively, recording duplicate keys.

    The parser is a single forward pass over the decoded text.  Container
    recursion is represented by an explicit stack rather than call recursion.
    Duplicate object membership is recorded but not returned early: malformed
    syntax anywhere in the complete input has higher admission precedence.
    """
    index = 0
    duplicate = False
    root: object = None
    have_root = False
    stack: list[dict[str, object]] = []
    mode = "value"

    def complete_value(value: object) -> str:
        nonlocal root, have_root
        if not stack:
            root = value
            have_root = True
            return "done"
        frame = stack[-1]
        if frame["kind"] == "array":
            items = frame["items"]
            assert isinstance(items, list)
            items.append(value)
            return "array_after_value"
        items = frame["items"]
        pending_key = frame["pending_key"]
        assert isinstance(items, dict)
        assert isinstance(pending_key, str)
        items[pending_key] = value
        frame["pending_key"] = None
        return "object_after_value"

    def close_container() -> str:
        frame = stack.pop()
        return complete_value(frame["items"])

    while mode != "done":
        if mode == "value":
            index = _skip_whitespace(text, index)
            if index >= len(text):
                return None
            character = text[index]
            if character == "{":
                stack.append(
                    {
                        "kind": "object",
                        "items": {},
                        "keys": set(),
                        "pending_key": None,
                    }
                )
                index += 1
                mode = "object_key_or_end"
                continue
            if character == "[":
                stack.append({"kind": "array", "items": []})
                index += 1
                mode = "array_value_or_end"
                continue
            if character == '"':
                parsed_string = _parse_string(text, index)
                if parsed_string is None:
                    return None
                value, index = parsed_string
                mode = complete_value(value)
                continue
            if character == "t" and text.startswith("true", index):
                index += 4
                mode = complete_value(True)
                continue
            if character == "f" and text.startswith("false", index):
                index += 5
                mode = complete_value(False)
                continue
            if character == "n" and text.startswith("null", index):
                index += 4
                mode = complete_value(None)
                continue
            if character == "-" or "0" <= character <= "9":
                parsed_number = _parse_number(text, index)
                if parsed_number is None:
                    return None
                number_value, index = parsed_number
                mode = complete_value(number_value)
                continue
            return None

        if mode == "array_value_or_end":
            index = _skip_whitespace(text, index)
            if index >= len(text):
                return None
            if text[index] == "]":
                index += 1
                mode = close_container()
            else:
                mode = "value"
            continue

        if mode == "array_after_value":
            index = _skip_whitespace(text, index)
            if index >= len(text):
                return None
            if text[index] == ",":
                index += 1
                mode = "value"
                continue
            if text[index] == "]":
                index += 1
                mode = close_container()
                continue
            return None

        if mode in ("object_key_or_end", "object_key_required"):
            index = _skip_whitespace(text, index)
            if index >= len(text):
                return None
            if mode == "object_key_or_end" and text[index] == "}":
                index += 1
                mode = close_container()
                continue
            if text[index] != '"':
                return None
            parsed_key = _parse_string(text, index)
            if parsed_key is None:
                return None
            key, index = parsed_key
            frame = stack[-1]
            keys = frame["keys"]
            assert isinstance(keys, set)
            if key in keys:
                duplicate = True
            else:
                keys.add(key)
            frame["pending_key"] = key
            mode = "object_colon"
            continue

        if mode == "object_colon":
            index = _skip_whitespace(text, index)
            if index >= len(text) or text[index] != ":":
                return None
            index += 1
            mode = "value"
            continue

        if mode == "object_after_value":
            index = _skip_whitespace(text, index)
            if index >= len(text):
                return None
            if text[index] == ",":
                index += 1
                mode = "object_key_required"
                continue
            if text[index] == "}":
                index += 1
                mode = close_container()
                continue
            return None

        return None

    if not have_root:
        return None
    index = _skip_whitespace(text, index)
    if index != len(text):
        return None
    return root, duplicate


def _validate_verdict(domain: str, value: object) -> RejectedOutput | None:
    if value is None:
        return _reject("unexpected_null", "verdict")
    if type(value) is not str:
        return _reject("invalid_type", "verdict")
    if value not in _VERDICTS[domain]:
        return _reject("invalid_enum_value", "verdict")
    return None


def _validate_exception_type(domain: str, verdict: object, value: object) -> RejectedOutput | None:
    applies = domain == "payment_repair" or verdict != "MATCH"
    if value is None:
        if applies:
            return _reject("unexpected_null", "exception_type")
        return None
    if not applies:
        return _reject("unexpected_nonnull", "exception_type")
    if type(value) is not str:
        return _reject("invalid_type", "exception_type")
    if value not in _EXCEPTIONS[domain]:
        return _reject("invalid_enum_value", "exception_type")
    return None


def _validate_string_enum(
    field: AdmissionField, value: object, allowed: tuple[str, ...]
) -> RejectedOutput | None:
    if value is None:
        return _reject("unexpected_null", field)
    if type(value) is not str:
        return _reject("invalid_type", field)
    if value not in allowed:
        return _reject("invalid_enum_value", field)
    return None


def _validate_field(
    domain: str, field: str, value: object, verdict: object
) -> RejectedOutput | None:
    if field == "verdict":
        return _validate_verdict(domain, value)
    if field == "exception_type":
        return _validate_exception_type(domain, verdict, value)
    if field == "repair_safe":
        if value is None:
            return _reject("unexpected_null", "repair_safe")
        if type(value) is not bool:
            return _reject("invalid_type", "repair_safe")
        return None
    if field == "repair":
        return _validate_string_enum("repair", value, _REPAIRS)
    if field == "exposure_class":
        return _validate_string_enum("exposure_class", value, _EXPOSURES)
    if field == "confidence":
        if value is None:
            return _reject("unexpected_null", "confidence")
        if type(value) is not ExactDecimalReal:
            return _reject("invalid_type", "confidence")
        if not value._in_unit_interval():
            return _reject("confidence_out_of_range", "confidence")
        return None
    raise ValueError("invalid schema field")


def admit_output(domain: FinanceV2PromptV3Domain, value: object) -> AdmissionResult:
    """Apply the frozen structural admission contract to one exact byte string."""
    if type(domain) is not str or domain not in _DOMAIN_SCHEMAS:
        raise ValueError("invalid finance-v2 prompt-v3 domain")
    if type(value) is not bytes:
        return _reject("input_not_bytes")
    if len(value) > _CAP_BYTES:
        return _reject("input_too_large")
    try:
        text = value.decode("utf-8")
    except UnicodeDecodeError:
        return _reject("malformed_utf8")

    parsed = _parse_document(text)
    if parsed is None:
        return _reject("malformed_json")
    root, duplicate = parsed
    if duplicate:
        return _reject("duplicate_object_key")
    if type(root) is not dict:
        return _reject("root_not_object")

    fields = _DOMAIN_SCHEMAS[domain]
    for field in fields:
        if field not in root:
            return _reject("missing_required_key", field)
    field_set = frozenset(fields)
    for key in root:
        if key not in field_set:
            return _reject("unknown_key")

    output: dict[str, _AdmittedScalar] = {}
    verdict = root.get("verdict")
    for field in fields:
        field_value = root[field]
        rejection = _validate_field(domain, field, field_value, verdict)
        if rejection is not None:
            return rejection
        assert type(field_value) in (str, bool, type(None), ExactDecimalReal)
        output[field] = field_value
    return AdmittedOutput(values=output)


__all__ = [
    "AdmissionField",
    "AdmissionReason",
    "AdmissionResult",
    "AdmittedOutput",
    "ExactDecimalReal",
    "FinanceV2PromptV3Domain",
    "RejectedOutput",
    "admit_output",
]
