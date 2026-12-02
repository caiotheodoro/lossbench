"""The format audit separates format-only failures from wrong answers.

Round-0 audit: a correct answer in lower case or single quotes scores 0.0
and string booleans 0.667. The scorer is frozen; the audit measures it.
"""

import json

import pytest

from lossbench.eval.harness import domain_verifier, parse_outcome
from lossbench.generate import DOMAINS, generate_suite
from lossbench.scoring.format_audit import (
    audit_rows,
    classify,
    lenient_parse,
    normalize_outcome,
)

TASKS = [t for d in DOMAINS for t in generate_suite(d, seed=101, n_tasks=30)]


def _lower(gold: dict) -> dict:
    return {k: v.lower() if isinstance(v, str) else v for k, v in gold.items()}


def _stringly(gold: dict) -> dict:
    out = {}
    for k, v in gold.items():
        out[k] = "null" if v is None else str(v).lower() if isinstance(v, bool) else v
    return out


def _wrong(task) -> dict:
    return {**task.gold, "verdict": "HITL" if task.gold["verdict"] != "HITL" else "EXCEPTION"}


def test_gold_is_pass_strict_for_every_task():
    assert {classify(t, json.dumps(t.gold)) for t in TASKS} == {"pass_strict"}


@pytest.mark.parametrize(
    "render",
    [
        lambda g: json.dumps(_lower(g)),
        lambda g: repr(g),  # single quotes, None/True/False
        lambda g: json.dumps(_stringly(g)),
        lambda g: json.dumps({k: f" {v} " if isinstance(v, str) else v for k, v in g.items()}),
    ],
    ids=["lowercase", "python_literal", "string_null_and_bool", "padded"],
)
def test_a_reformatted_gold_answer_is_never_wrong(render):
    categories = {classify(t, render(t.gold)) for t in TASKS}
    assert categories <= {"pass_strict", "format_only"}
    assert "format_only" in categories


def test_the_strict_scorer_does_fail_those_renderings():
    # The defect the audit exists to measure; if this starts passing, the
    # scorer changed and D009's note about it is out of date.
    failed = [
        t for t in TASKS
        if not domain_verifier(t, parse_outcome(json.dumps(_lower(t.gold))) or {})
    ]
    assert len(failed) == len(TASKS)


def test_a_wrong_answer_stays_wrong_in_every_rendering():
    for task in TASKS:
        wrong = _wrong(task)
        for text in (json.dumps(wrong), json.dumps(_lower(wrong)), repr(wrong)):
            assert classify(task, text) == "wrong"


@pytest.mark.parametrize(
    "text", [None, "", "   ", "I cannot help", '{"error": "rate limited"}', "[1, 2]", 7]
)
def test_non_answers_are_no_answer(text):
    assert classify(TASKS[0], text) == "no_answer"


def test_normalisation_never_invents_a_value():
    out = normalize_outcome("settlement", {"verdict": "matched", "exposure_class": "sev1"})
    assert out == {"verdict": "matched", "exposure_class": "sev1"}
    assert lenient_parse("{'verdict': __import__('os')}") is None


def test_audit_rows_counts_and_rates():
    tasks = TASKS[:4]
    rows = [
        {"arm": "a", "task_id": tasks[0].id, "text": json.dumps(tasks[0].gold)},
        {"arm": "a", "task_id": tasks[1].id, "text": json.dumps(_lower(tasks[1].gold))},
        {"arm": "a", "task_id": tasks[2].id, "text": json.dumps(_wrong(tasks[2]))},
        {"arm": "a", "task_id": tasks[3].id, "text": json.dumps(tasks[3].gold), "error": "boom"},
    ]
    arm = audit_rows(tasks, rows)["arms"]["a"]
    assert (arm["pass_strict"], arm["format_only"], arm["wrong"], arm["no_answer"]) == (1, 1, 1, 1)
    assert arm["strict_pass_rate"] == 0.25
    assert arm["lenient_pass_rate"] == 0.5
    assert arm["format_only_share_of_failures"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        audit_rows(tasks, [{"arm": "a", "task_id": "nope", "text": "{}"}])
