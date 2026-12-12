"""Historical prompt v2 remains replayable; current v3 sharpens it (D011/D074)."""

from __future__ import annotations

import hashlib
import re

import pytest

from lossbench.generate import DOMAINS, generate_suite
from lossbench.generate.prompt import (
    DEFAULT_PROMPT_VERSION,
    OUTPUT_SCHEMAS,
    PROMPT_VERSION_ENV,
    policy_rules,
    render_prompt,
    schema_block,
)
from lossbench.generate.reconciliation import compute_verdict_from_state

# sha256 over the 120 seed-101 prompts (40 per domain) as every run before
# D011 saw them; computed at commit 8e273db.
V1_SMOKE_PROMPTS_SHA256 = "ddf2b79913b26c7797b8bdc3e731a014394bca72ec96488907fa8502caf991a3"
# sha256 over the same 120 seed-101 prompts under historical prompt version 2,
# computed before D074. Version 2 must remain byte-renderable for replay.
V2_SMOKE_PROMPTS_SHA256 = "86a3a3a3bc891e03379e53cadd3c8c8f35a0ed7c285d68853a103a8bdde6ef05"

LEDGER = {
    "reference": "REF1",
    "amount": "100.00",
    "currency": "USD",
    "counterparty": "DEUTDEFF",
    "beneficiary": "ACME INDUSTRIES GMBH",
    "value_date": "2026-08-04",
    "booking_date": "2026-08-03",
}


def _state(**statement_changes):
    return {"ledger": dict(LEDGER), "statement": {**LEDGER, **statement_changes}}


def _printed_order() -> list[str]:
    """Exception types in the order the current rules print them."""
    text = "\n".join(policy_rules("reconciliation", 3))
    types = OUTPUT_SCHEMAS["reconciliation"]["exception_type"]
    return sorted(types, key=text.index)


def _seed101_prompt_digest(version: str, monkeypatch) -> str:
    monkeypatch.setenv(PROMPT_VERSION_ENV, version)
    digest = hashlib.sha256()
    for domain in DOMAINS:
        for task in generate_suite(domain, 101, 40):
            digest.update(task.prompt.encode())
    return digest.hexdigest()


def test_default_is_version_3_and_historical_versions_are_byte_identical(monkeypatch):
    assert DEFAULT_PROMPT_VERSION == 3
    assert _seed101_prompt_digest("1", monkeypatch) == V1_SMOKE_PROMPTS_SHA256
    assert _seed101_prompt_digest("2", monkeypatch) == V2_SMOKE_PROMPTS_SHA256
    monkeypatch.setenv(PROMPT_VERSION_ENV, "4")
    with pytest.raises(ValueError):
        render_prompt("i", {}, "reconciliation")


def test_versions_differ_only_in_rules_and_template_never_in_input_or_gold(monkeypatch):
    def suite():
        return [t for d in DOMAINS for t in generate_suite(d, 7, 30)]

    new = suite()
    monkeypatch.setenv(PROMPT_VERSION_ENV, "1")
    old = suite()
    for a, b in zip(old, new, strict=True):
        assert (a.id, a.gold, a.severity) == (b.id, b.gold, b.severity)
        assert a.initial_state == b.initial_state
        assert a.prompt != b.prompt
        assert (
            a.prompt.split("INPUT:")[1].split("Answer with")[0]
            == (b.prompt.split("INPUT:")[1].split("Answer with")[0])
        )


def test_version_2_changes_the_task_signature_and_not_the_content_signatures(monkeypatch):
    """D013 part 1, correcting D011: the default signature covers the prompt."""
    from lossbench.contamination.monitor import (
        content_signature,
        signature_overlap,
        task_signature,
        template_signature,
    )

    def suite():
        return [t for d in DOMAINS for t in generate_suite(d, 101, 40)]

    new = suite()
    monkeypatch.setenv(PROMPT_VERSION_ENV, "1")
    old = suite()
    for a, b in zip(old, new, strict=True):
        assert a.signature == task_signature(a) and b.signature == task_signature(b)
        assert a.signature != b.signature
        assert content_signature(a) == content_signature(b)
        assert template_signature(a) == template_signature(b)
    # The verbatim check sees no copy between the two versions of one suite.
    assert signature_overlap(old, new) == 0.0


@pytest.mark.parametrize("domain", DOMAINS)
@pytest.mark.parametrize("version", (2, 3))
def test_every_enum_value_is_shown_quoted(domain, version):
    block = schema_block(domain, version)
    for values in OUTPUT_SCHEMAS[domain].values():
        for value in values or ():
            assert f'"{value}"' in block
    # no bare upper-case word is offered as a value anywhere in the template
    assert not re.search(r"(?:one of|,) [A-Z_]{3,}\b", block)
    assert re.search(r"one of [A-Z_]{3,}", schema_block(domain, 1))


def test_the_rules_name_the_tolerance_and_every_exception_type():
    text = "\n".join(policy_rules("reconciliation", 3))
    assert "more than 0.01" in text and "more than 2 days" in text
    assert "Saturday or Sunday" in text and "prior_bookings" in text
    for value in OUTPUT_SCHEMAS["reconciliation"]["exception_type"]:
        assert value in text


def test_the_printed_tolerance_is_the_verifier_s():
    assert compute_verdict_from_state(_state(amount="100.01"))["verdict"] == "MATCH"
    over = compute_verdict_from_state(_state(amount="100.02"))
    assert over["exception_type"] == "AMOUNT_MISMATCH"
    # value date: differs but weekday and within 2 days of booking -> MATCH
    assert compute_verdict_from_state(_state(value_date="2026-08-05"))["verdict"] == "MATCH"
    late = compute_verdict_from_state(_state(value_date="2026-08-06"))
    assert late["exception_type"] == "VALUE_DATE_MISMATCH"
    weekend = compute_verdict_from_state(_state(value_date="2026-08-08"))
    assert weekend["exception_type"] == "VALUE_DATE_MISMATCH"


def test_the_rules_are_printed_in_the_order_the_verifier_applies_them():
    """Trigger two checks at once; the verifier must pick the one printed first."""
    triggers = {
        "FIELD_CORRUPTION": {"reference": ""},
        "FX_CONVERSION_ERROR": {"currency": "EUR"},
        "AMOUNT_MISMATCH": {"amount": "250.00"},
        "PARTIAL_MATCH": {"beneficiary": "ACME INDUSTRIES INC"},
        "BENEFICIARY_MISMATCH": {"beneficiary": "TOTALLY DIFFERENT ENTITY OY"},
        "COUNTERPARTY_MISMATCH": {"counterparty": "CHASUS33"},
        "VALUE_DATE_MISMATCH": {"value_date": "2026-08-08"},
    }
    order = _printed_order()
    assert order[0] == "MISSING_MESSAGE"
    assert compute_verdict_from_state({"ledger": dict(LEDGER), "statement": None}) == {
        "verdict": "EXCEPTION",
        "exception_type": "MISSING_MESSAGE",
    }
    for first in triggers:
        for second in triggers:
            if {first, second} == {"PARTIAL_MATCH", "BENEFICIARY_MISMATCH"} or first == second:
                continue  # one field, one rule
            state = _state(**triggers[first], **triggers[second])
            expected = min((first, second), key=order.index)
            assert compute_verdict_from_state(state)["exception_type"] == expected
    # DUPLICATE sits after the amount check and before the beneficiary check
    duplicate = {**_state(), "prior_bookings": ["REF1"]}
    assert compute_verdict_from_state(duplicate)["exception_type"] == "DUPLICATE"
    duplicate["statement"]["beneficiary"] = "TOTALLY DIFFERENT ENTITY OY"
    assert compute_verdict_from_state(duplicate)["exception_type"] == "DUPLICATE"
    duplicate["statement"]["amount"] = "250.00"
    assert compute_verdict_from_state(duplicate)["exception_type"] == "AMOUNT_MISMATCH"
    assert order.index("AMOUNT_MISMATCH") < order.index("DUPLICATE") < order.index("PARTIAL_MATCH")
