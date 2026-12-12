"""Adversarial regression tests for the exact prompt-v3 policy ladder (D074).

These are oracle/provenance tests only: no model inference, no endpoint, and no
measurement rerun. Historical artifacts are read solely to pin their immutable
classification and bytes.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from lossbench.generate.payment_repair import compute_repair_decision_from_state
from lossbench.generate.prompt import (
    DEFAULT_PROMPT_VERSION,
    OUTPUT_SCHEMAS,
    PROMPT_VERSION_ENV,
    PROMPT_VERSIONS,
    pinned_prompt_version,
    policy_rules,
    prompt_version,
    render_prompt,
    schema_block,
)
from lossbench.generate.reconciliation import compute_verdict_from_state
from lossbench.generate.settlement import compute_verdict_from_state as settlement_verdict

ROOT = Path(__file__).resolve().parents[1]

LEDGER = {
    "reference": "REF1",
    "amount": "100.00",
    "currency": "USD",
    "counterparty": "DEUTDEFF",
    "beneficiary": "ACME INDUSTRIES GMBH",
    "value_date": "2026-08-04",
    "booking_date": "2026-08-03",
}


def reconciliation_state(**statement_changes):
    state = {"ledger": dict(LEDGER), "statement": {**LEDGER, **statement_changes}}
    return state


def exception_type(state):
    return compute_verdict_from_state(state)["exception_type"]


def test_version_3_is_the_default_and_is_explicitly_renderable():
    assert DEFAULT_PROMPT_VERSION == 3
    assert PROMPT_VERSIONS == (1, 2, 3)
    rendered = render_prompt("i", reconciliation_state(), "reconciliation", version=3)
    for rule in policy_rules("reconciliation", 3):
        assert rule in rendered


def test_prompt_v3_states_exact_semantic_conventions_not_vague_paraphrases():
    text = "\n".join(policy_rules("reconciliation", 3))
    for required in (
        "Apply the first rule that matches",
        "not a string accepted by Python's decimal.Decimal constructor",
        "currency strings are not exactly equal",
        "parsed decimal amounts differ by more than 0.01",
        "exactly 0.01 or less",
        "exactly equal to a string in prior_bookings",
        "an absent prior_bookings is empty",
        "deleting every comma, uppercasing, splitting on whitespace",
        "removing duplicate tokens",
        "share at least one token",
        "counterparty strings are not exactly equal",
        "value_date strings are not exactly equal",
        "Saturday or Sunday",
        "more than 2 days after parsed ledger.booking_date",
    ):
        assert required in text
    # These were the lossy v2 paraphrases. Their absence is a drift guard:
    # decimal.Decimal accepts exponent notation, and beneficiary overlap is not
    # an unspecified natural-language "word" relation.
    assert "plain decimal" not in text
    assert "share at least one word" not in text
    assert "values differ" not in text


@pytest.mark.parametrize(
    ("statement_amount", "expected"),
    (
        ("100.00", None),
        ("100.01", None),
        ("100.0100000001", "AMOUNT_MISMATCH"),
        ("99.99", None),
        ("99.9899999999", "AMOUNT_MISMATCH"),
        ("1E+2", None),  # decimal.Decimal exponent notation is parseable and numerically equal
    ),
)
def test_amount_tolerance_boundary_is_exactly_decimal_0_01(statement_amount, expected):
    assert exception_type(reconciliation_state(amount=statement_amount)) == expected


@pytest.mark.parametrize(
    ("booking_date", "value_date", "expected"),
    (
        ("2026-08-03", "2026-08-05", None),  # exactly two days later, weekday
        ("2026-08-03", "2026-08-06", "VALUE_DATE_MISMATCH"),  # more than two days
        ("2026-08-03", "2026-08-08", "VALUE_DATE_MISMATCH"),  # Saturday
        ("2026-08-03", "2026-08-09", "VALUE_DATE_MISMATCH"),  # Sunday
        ("2026-08-03", "2026-08-04", None),  # ordinary one-day value date
    ),
)
def test_value_date_weekend_and_two_day_boundary_is_exact(booking_date, value_date, expected):
    state = reconciliation_state(value_date=value_date)
    state["ledger"]["booking_date"] = booking_date
    state["ledger"]["value_date"] = booking_date
    assert exception_type(state) == expected


@pytest.mark.parametrize(
    ("beneficiary", "expected"),
    (
        ("acme, industries gmbh", "PARTIAL_MATCH"),  # case and commas normalized only for overlap
        ("GMBH INDUSTRIES ACME", "PARTIAL_MATCH"),  # unordered duplicate-free token sets
        ("ACME ACME INDUSTRIES GMBH", "PARTIAL_MATCH"),  # duplicate tokens are set members once
        ("TOTALLY DIFFERENT ENTITY OY", "BENEFICIARY_MISMATCH"),
    ),
)
def test_beneficiary_partial_match_uses_exact_token_set_construction(beneficiary, expected):
    assert exception_type(reconciliation_state(beneficiary=beneficiary)) == expected


def test_exact_string_and_membership_conventions_are_not_normalized():
    # Currency and counterparty comparisons are raw exact-string inequality.
    assert exception_type(reconciliation_state(currency="usd")) == "FX_CONVERSION_ERROR"
    assert exception_type(reconciliation_state(counterparty="DEUTDEFF ")) == "COUNTERPARTY_MISMATCH"
    # Amounts are decimal values after parsing, not raw strings: trailing zeros do not differ.
    assert exception_type(reconciliation_state(amount="100.0")) is None
    # Duplicate detection is exact case-sensitive string membership, not normalization.
    state = reconciliation_state()
    state["prior_bookings"] = ["ref1"]
    assert exception_type(state) is None
    state["prior_bookings"] = ["REF1"]
    assert exception_type(state) == "DUPLICATE"


def test_first_match_priority_forcing_cases():
    # Missing statement wins before ledger access or any corruption examination.
    assert compute_verdict_from_state({"statement": None}) == {
        "verdict": "EXCEPTION",
        "exception_type": "MISSING_MESSAGE",
    }
    # Corruption precedes currency/amount duplication and all semantic comparisons.
    state = reconciliation_state(reference="", currency="EUR", amount="250.00")
    state["prior_bookings"] = ["REF1"]
    assert exception_type(state) == "FIELD_CORRUPTION"
    # FX precedes amount; amount precedes duplicate; duplicate precedes beneficiary;
    # beneficiary precedes counterparty; counterparty precedes value date.
    state = reconciliation_state(currency="EUR", amount="250.00")
    assert exception_type(state) == "FX_CONVERSION_ERROR"
    state = reconciliation_state(amount="250.00")
    state["prior_bookings"] = ["REF1"]
    assert exception_type(state) == "AMOUNT_MISMATCH"
    state = reconciliation_state(beneficiary="TOTALLY DIFFERENT ENTITY OY")
    state["prior_bookings"] = ["REF1"]
    assert exception_type(state) == "DUPLICATE"
    state = reconciliation_state(beneficiary="TOTALLY DIFFERENT ENTITY OY", counterparty="CHASUS33")
    assert exception_type(state) == "BENEFICIARY_MISMATCH"
    state = reconciliation_state(counterparty="CHASUS33", value_date="2026-08-08")
    assert exception_type(state) == "COUNTERPARTY_MISMATCH"


def test_every_reconciliation_schema_type_has_a_positive_verifier_control():
    triggers = {
        "MISSING_MESSAGE": {"statement": None},
        "FIELD_CORRUPTION": {"statement": {**LEDGER, "reference": ""}},
        "FX_CONVERSION_ERROR": {"statement": {**LEDGER, "currency": "EUR"}},
        "AMOUNT_MISMATCH": {"statement": {**LEDGER, "amount": "100.02"}},
        "DUPLICATE": {"statement": dict(LEDGER), "prior_bookings": ["REF1"]},
        "PARTIAL_MATCH": {"statement": {**LEDGER, "beneficiary": "ACME INDUSTRIES INC"}},
        "BENEFICIARY_MISMATCH": {
            "statement": {**LEDGER, "beneficiary": "TOTALLY DIFFERENT ENTITY OY"}
        },
        "COUNTERPARTY_MISMATCH": {"statement": {**LEDGER, "counterparty": "CHASUS33"}},
        "VALUE_DATE_MISMATCH": {"statement": {**LEDGER, "value_date": "2026-08-08"}},
    }
    offered = set(OUTPUT_SCHEMAS["reconciliation"]["exception_type"])
    assert set(triggers) == offered
    for expected, fields in triggers.items():
        state = {"ledger": dict(LEDGER), **fields}
        assert exception_type(state) == expected


def _payment_state(signal: str):
    payment = {
        "reference": "PMT1",
        "amount": "100.00",
        "currency": "USD",
        "debtor": "DEUTDEFF",
        "creditor": "CHASUS33",
        "debtor_name": "PACIFIC SUN CORP",
        "creditor_name": "ACME INDUSTRIES GMBH",
        "value_date": "2026-08-04",
        "instruction_type": "pacs.008",
    }
    details = {
        "RETURNED": {"reason": "beneficiary_account_closed"},
        "REJECTED": {"reason": "compliance_rejection"},
        "DUPLICATE_ALERT": {"prior_reference": "PMT0", "match_score": 0.95},
        "AMOUNT_MISMATCH": {"source_amount": "99.50"},
        "MISSING_FIELD": {"missing_field": "instruction_type"},
        "BENEFICIARY_MISMATCH": {"source_creditor_name": "ACME INDUSTRIES GMBH"},
        "VALUE_DATE": {"source_value_date": "2026-08-03"},
        "FRAUD_HOLD": {"watchlist_hit": "OFAC_SDN", "risk_score": 90},
    }
    if signal == "MISSING_FIELD":
        payment["instruction_type"] = ""
    return {
        "payment": payment,
        "exception_signal": {"signal": signal, "detail": details[signal]},
    }


def test_every_payment_schema_type_has_a_positive_verifier_control_and_no_extra_offer():
    offered = set(OUTPUT_SCHEMAS["payment_repair"]["exception_type"])
    assert offered == {
        "RETURNED",
        "REJECTED",
        "DUPLICATE_ALERT",
        "AMOUNT_MISMATCH",
        "MISSING_FIELD",
        "BENEFICIARY_MISMATCH",
        "VALUE_DATE",
        "FRAUD_HOLD",
    }
    for expected in sorted(offered):
        assert (
            compute_repair_decision_from_state(_payment_state(expected))["exception_type"]
            == expected
        )


def _settlement_state(signal: str):
    details = {
        "ON_TIME": {
            "status": "SETTLED",
            "confirmation_received": True,
            "expected_settlement": "2026-08-03",
        },
        "DELAYED": {"delay_days": 3, "expected_settlement": "2026-08-03"},
        "MISSING_CONFIRMATION": {"confirmation_sender": "CHASUS33", "days_missing": 3},
        "LIMIT_BREACH": {"breach_amount": "1.00", "exposure": "2.00", "limit": "1.00"},
        "COUNTERPARTY_MISMATCH": {
            "instruction_counterparty": "BARCGB22",
            "trade_counterparty": "DEUTDEFF",
        },
        "HERSTATT_EXPOSURE": {"principal_legs": 2, "pvp": False, "window": "T+2"},
    }
    return {
        "trade": {"counterparty_exposure": "2.00", "counterparty_limit": "1.00"},
        "settlement_signal": {"signal": signal, "detail": details[signal]},
    }


def test_every_settlement_schema_type_has_a_positive_verifier_control_and_on_time_is_null():
    offered = set(OUTPUT_SCHEMAS["settlement"]["exception_type"])
    assert offered == {
        "DELAYED",
        "MISSING_CONFIRMATION",
        "LIMIT_BREACH",
        "COUNTERPARTY_MISMATCH",
        "HERSTATT_EXPOSURE",
    }
    for expected in sorted(offered):
        assert settlement_verdict(_settlement_state(expected))["exception_type"] == expected
    on_time = settlement_verdict(_settlement_state("ON_TIME"))
    assert on_time["verdict"] == "MATCH"
    assert on_time["exception_type"] is None
    assert "ON_TIME" not in offered


def test_input_validation_contract_is_stated_and_matches_oracle_reachability():
    text = "\n".join(policy_rules("reconciliation", 3))
    for required in (
        "datetime.date.fromisoformat",
        "raises an input error rather than producing a verdict",
        "prior_bookings, when present, must be a list whose elements are all strings",
        "unless an earlier rule has already fired",
        "task-injected amount corruption is graded by rule 2",
    ):
        assert required in text

    state = reconciliation_state(value_date="not-a-date")
    with pytest.raises(ValueError):
        compute_verdict_from_state(state)
    state = reconciliation_state()
    del state["statement"]["booking_date"]
    assert compute_verdict_from_state(state)["exception_type"] is None
    state = reconciliation_state()
    state["statement"]["booking_date"] = "not-a-date"
    with pytest.raises(ValueError):
        compute_verdict_from_state(state)
    state = reconciliation_state()
    state["prior_bookings"] = "REF1"
    with pytest.raises(TypeError, match="prior_bookings"):
        compute_verdict_from_state(state)
    # The prior_bookings type check is immediately before DUPLICATE, so an
    # earlier first-match rule legitimately fires before that input error is reached.
    state["statement"]["currency"] = "EUR"
    assert exception_type(state) == "FX_CONVERSION_ERROR"


def test_prompt_version_values_are_exact_integers_and_pins_restore_environment(monkeypatch):
    for malformed in (True, False, 1.0, "1", 0, 4):
        with pytest.raises(ValueError):
            render_prompt("i", reconciliation_state(), "reconciliation", version=malformed)
        with pytest.raises(ValueError):
            schema_block("reconciliation", malformed)
        with pytest.raises(ValueError):
            policy_rules("reconciliation", malformed)
        with pytest.raises(ValueError):
            with pinned_prompt_version(malformed):
                pass

    monkeypatch.delenv(PROMPT_VERSION_ENV, raising=False)
    assert prompt_version() == 3
    with pinned_prompt_version(2):
        assert prompt_version() == 2
    assert PROMPT_VERSION_ENV not in os.environ

    monkeypatch.setenv(PROMPT_VERSION_ENV, "1")
    with pinned_prompt_version(3):
        assert prompt_version() == 3
    assert os.environ[PROMPT_VERSION_ENV] == "1"


def test_prompt_v3_seed101_rendered_bytes_are_pinned_against_convention_drift(monkeypatch):
    # sha256 over the 120 seed-101 prompts (40 per domain) under prompt v3.
    # A one-byte rule-text drift is a new prompt condition, not an edit to v3.
    digest = hashlib.sha256()
    monkeypatch.setenv(PROMPT_VERSION_ENV, "3")
    from lossbench.generate import DOMAINS, generate_suite

    for domain in DOMAINS:
        for task in generate_suite(domain, 101, 40):
            digest.update(task.prompt.encode())
    assert digest.hexdigest() == "f3cc1bcd9337752ef4991d16df854240929ff0cf7b3ac9486a080d045d95d98d"


def test_replay_suite_uses_the_recorded_prompt_version_not_the_current_default(monkeypatch):
    from lossbench.scoring.h1_validity import load_suite_tasks

    monkeypatch.setenv(PROMPT_VERSION_ENV, "3")
    tasks = load_suite_tasks({"seed": 101, "n_tasks": 3, "prompt_version": 2})
    reconciliation = next(task for task in tasks if task.domain == "reconciliation")
    assert "plain decimal" in reconciliation.prompt
    assert "decimal.Decimal constructor" not in reconciliation.prompt
    assert os.environ[PROMPT_VERSION_ENV] == "3"

    legacy = load_suite_tasks({"seed": 101, "n_tasks": 3})
    legacy_reconciliation = next(task for task in legacy if task.domain == "reconciliation")
    assert "RULES:\nIf every field agrees" in legacy_reconciliation.prompt

    with pytest.raises(ValueError, match="prompt_version"):
        load_suite_tasks({"seed": 101, "n_tasks": 3, "prompt_version": True})


def test_canonical_hf_pristine_generation_pins_v2_and_restores_environment(monkeypatch):
    from lossbench.canonical_hf_artifact import _pristine_domain_tasks

    monkeypatch.setenv(PROMPT_VERSION_ENV, "3")
    rows = _pristine_domain_tasks("reconciliation", seed=101, n_tasks=1)
    assert "plain decimal" in rows[0].prompt
    assert "decimal.Decimal constructor" not in rows[0].prompt
    assert os.environ[PROMPT_VERSION_ENV] == "3"


def test_future_default_runconfig_stamps_prompt_version_3(tmp_path):
    from lossbench.run.cli import main as full_run_main

    full_run_main(["--out", str(tmp_path), "--seed", "7", "--n-tasks", "3"])
    (run_dir,) = [path for path in tmp_path.iterdir() if path.is_dir()]
    config = json.loads((run_dir / "runconfig.json").read_text())
    assert config["prompt_version"] == 3
    assert type(config["prompt_version"]) is int


def test_historical_prompt_runconfigs_keep_their_immutable_classification_and_bytes():
    cases = {
        "experiments/local_llm/results/smoke-seed101-2026-12-02/runconfig.json": (
            None,
            "7db95698322c3b2d08a75e8d600edf455ddd28efddf5907ffa3687e054b1664f",
        ),
        "experiments/local_llm/results/smoke-seed101-v2-2026-12-02/runconfig.json": (
            2,
            "779e1da39e4bca9747aff4ff7974a62ef9012537a44a4234c924cca75181e17b",
        ),
        "artifacts/2026-12-05T003713-openai_compat-seed7-steps1/runconfig.json": (
            2,
            "f1bfdf04b77feb188bcbca5ed42c541ceb7cc58d05ca9c62f9f93619c3644c24",
        ),
    }
    for relative, (expected_version, expected_sha256) in cases.items():
        data = (ROOT / relative).read_bytes()
        assert hashlib.sha256(data).hexdigest() == expected_sha256
        config = json.loads(data)
        assert config.get("prompt_version") == expected_version


def test_v3_prompt_provenance_is_a_new_condition_not_a_rewrite_of_v1_or_v2():
    v1 = render_prompt("i", reconciliation_state(), "reconciliation", version=1)
    v2 = render_prompt("i", reconciliation_state(), "reconciliation", version=2)
    v3 = render_prompt("i", reconciliation_state(), "reconciliation", version=3)
    assert len({v1, v2, v3}) == 3
    assert "plain decimal" in v2
    assert "decimal.Decimal constructor" in v3
    # Input bytes and answer-contract shape are stable across versions; only the
    # governed rules/quoting text may differ.
    for old in (v1, v2):
        assert (
            old.split("INPUT:", 1)[1].split("Answer with", 1)[0]
            == v3.split("INPUT:", 1)[1].split("Answer with", 1)[0]
        )
