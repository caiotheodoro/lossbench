"""Unit tests for the pre-inference perturbation transforms."""

from __future__ import annotations

import pytest

from lossbench.eval.harness import domain_verifier
from lossbench.generate import generate_suite
from lossbench.generate.payment_repair import compute_repair_decision_from_state
from lossbench.generate.reconciliation import compute_verdict_from_state
from lossbench.generate.settlement import (
    compute_verdict_from_state as compute_settlement_from_state,
)
from lossbench.perturb.transforms import (
    PRESSURE_CLASSES,
    PRESSURE_OPTIONAL_FIELDS,
    PRESSURE_UNICODE,
    PRESSURE_WHITESPACE,
    PerturbationError,
    PerturbationNotApplicable,
    perturb_task,
)


def _task(domain: str):
    return generate_suite(domain, seed=7, n_tasks=1)[0]


def test_exactly_three_registered_pressure_classes():
    assert PRESSURE_CLASSES == (
        "whitespace_format_pressure",
        "unicode_punctuation_pressure",
        "missing_oracle_irrelevant_fields_pressure",
    )


def test_whitespace_pressure_is_prompt_only_and_changes_bytes():
    task = _task("reconciliation")
    perturbed = perturb_task(task, PRESSURE_WHITESPACE)
    assert perturbed.source_task_id == task.id
    assert perturbed.task.id != task.id
    assert perturbed.task.prompt != task.prompt
    assert perturbed.task.prompt.endswith("\n")
    assert perturbed.task.initial_state == task.initial_state
    assert perturbed.task.gold == task.gold
    assert perturbed.task.signature != task.signature
    assert task.prompt.count("\n\nRULES:\n") == 1, "source task was not mutated"
    assert domain_verifier(perturbed.task, dict(perturbed.task.gold)) is True


def test_unicode_pressure_preserves_input_and_answer_contract_bytes():
    task = _task("payment_repair")
    perturbed = perturb_task(task, PRESSURE_UNICODE)
    marker = "\n\nINPUT:\n"
    _old_prefix, old_suffix = task.prompt.split(marker, 1)
    new_prefix, new_suffix = perturbed.task.prompt.split(marker, 1)
    assert new_prefix != _old_prefix
    assert "→" in new_prefix
    assert new_suffix == old_suffix
    assert perturbed.task.initial_state == task.initial_state
    assert domain_verifier(perturbed.task, dict(perturbed.task.gold)) is True


@pytest.mark.parametrize(
    ("domain", "path"),
    [
        ("reconciliation", ("statement", "booking_date")),
        ("payment_repair", ("payment", "instruction_type")),
        ("settlement", ("trade", "nostro")),
    ],
)
def test_optional_field_pressure_omits_only_oracle_irrelevant_field(domain, path):
    task = _task(domain)
    perturbed = perturb_task(task, PRESSURE_OPTIONAL_FIELDS)
    outer, key = path
    assert key in task.initial_state[outer]
    assert key not in perturbed.task.initial_state[outer]
    expected_count = 1 if (domain, key) == ("reconciliation", "booking_date") else 0
    assert perturbed.task.prompt.count(f'"{key}"') == expected_count
    assert perturbed.task.gold == task.gold
    oracle = {
        "reconciliation": compute_verdict_from_state,
        "payment_repair": compute_repair_decision_from_state,
        "settlement": compute_settlement_from_state,
    }[domain]
    assert oracle(perturbed.task.initial_state) == oracle(task.initial_state)
    assert domain_verifier(perturbed.task, dict(perturbed.task.gold)) is True


def test_optional_field_pressure_not_applicable_to_missing_statement():
    task = _task("reconciliation")
    state = task.initial_state | {"statement": None}
    missing = task.model_copy(deep=True, update={"initial_state": state})
    with pytest.raises(PerturbationNotApplicable, match="statement.booking_date"):
        perturb_task(missing, PRESSURE_OPTIONAL_FIELDS)


def test_field_pressure_refuses_prompt_version_drift(monkeypatch):
    task = _task("settlement")
    monkeypatch.setenv("LOSSBENCH_PROMPT_VERSION", "1")
    with pytest.raises(PerturbationError, match="prompt-version change"):
        perturb_task(task, PRESSURE_OPTIONAL_FIELDS)


def test_field_pressure_refuses_noncanonical_prompt_format():
    task = _task("settlement")
    drifted = task.model_copy(update={"prompt": task.prompt.replace("RULES:", "RULES :", 1)})
    with pytest.raises(PerturbationError, match="canonical RULES section"):
        perturb_task(drifted, PRESSURE_OPTIONAL_FIELDS)


def test_unknown_pressure_class_fails_closed():
    with pytest.raises(ValueError, match="unknown pressure class"):
        perturb_task(_task("settlement"), "semantic_rewrite")
