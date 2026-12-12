"""Pin the settlement ON_TIME schema-mismatch resolution (issue #15 task 2).

The mismatch: the settlement rules referenced ``signal ON_TIME`` while
``ON_TIME`` was absent from the schema's exception_type enum, so the schema
block never offered it. The resolution retained in prompt v3 is the
remove-from-enum branch of the issue's "add to signals or remove from rules":
ON_TIME is never an exception_type value at all — it yields verdict MATCH
with exception_type null — so the enum offers exactly the signals that can be
exception types, and the rules text states the ON_TIME mapping explicitly.
These tests pin that resolution in both prompt versions and assert the
issue's acceptance contract: every verifier-reachable exception_type is
offered in its domain's schema block, and nothing unreachable is offered as
an exception_type.
"""

from __future__ import annotations

import pytest

from lossbench.generate import DOMAINS, generate_suite
from lossbench.generate.prompt import OUTPUT_SCHEMAS, render_prompt, schema_block
from lossbench.generate.settlement import SIGNALS, compute_verdict_from_state

SETTLEMENT_EXCEPTION_ENUM = OUTPUT_SCHEMAS["settlement"]["exception_type"]


def test_on_time_is_a_signal_but_never_an_exception_type_value():
    assert "ON_TIME" in SIGNALS
    assert SETTLEMENT_EXCEPTION_ENUM is not None
    assert "ON_TIME" not in SETTLEMENT_EXCEPTION_ENUM
    # The enum is exactly the non-ON_TIME signals: every signal the verifier
    # can return as an exception_type is offered, and nothing else is.
    assert set(SETTLEMENT_EXCEPTION_ENUM) == set(SIGNALS) - {"ON_TIME"}


@pytest.mark.parametrize("version", (1, 2, 3))
def test_schema_block_does_not_offer_on_time_as_exception_type(version):
    block = schema_block("settlement", version)
    assert "ON_TIME" not in block


@pytest.mark.parametrize("version", (1, 2, 3))
def test_rendered_settlement_prompt_states_the_on_time_null_mapping(version):
    state = {"settlement_signal": {"signal": "ON_TIME"}}
    rendered = render_prompt("i", state, "settlement", version=version)
    assert "signal ON_TIME -> MATCH with exception_type null" in rendered
    assert "except for ON_TIME" in rendered


@pytest.mark.parametrize("seed", (7, 101, 777))
def test_verifier_never_reaches_on_time_as_exception_type(seed):
    """Across generated suites, ON_TIME tasks always resolve to MATCH/null."""
    tasks = generate_suite("settlement", seed=seed, n_tasks=120)
    on_time_seen = 0
    for task in tasks:
        expected = compute_verdict_from_state(task.initial_state)
        if task.initial_state["settlement_signal"]["signal"] == "ON_TIME":
            on_time_seen += 1
            assert expected["verdict"] == "MATCH"
            assert expected["exception_type"] is None
        assert expected["exception_type"] != "ON_TIME"
    assert on_time_seen > 0, "suite must actually exercise the ON_TIME class"


@pytest.mark.parametrize("domain", DOMAINS)
@pytest.mark.parametrize("seed", (7, 101, 777))
def test_every_verifier_reachable_exception_type_is_offered_in_schema(domain, seed):
    """Issue #15 acceptance: the schema enum covers every exception_type the
    verifier can expect, and the gold key agrees with the schema."""
    allowed = OUTPUT_SCHEMAS[domain]["exception_type"]
    assert allowed is not None
    for task in generate_suite(domain, seed=seed, n_tasks=120):
        value = task.gold.get("exception_type")
        if value is None:
            continue
        assert value in allowed, f"{domain}: verifier-reachable {value!r} not in schema enum"
