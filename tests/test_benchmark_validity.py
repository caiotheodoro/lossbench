"""Benchmark validity: floors, ceiling, and the retry leak.

These tests pin what an arm that reads nothing scores, what an arm that
applies the published rules scores, and how much the harness's corrective
retries hand to an arm that reads nothing. A model result is interpretable
only between those reference points.
"""

from __future__ import annotations

import inspect

import pytest

from lossbench.eval import EvalHarness
from lossbench.generate import DOMAINS, generate_suite
from lossbench.runners.floors import (
    FLOOR_ARMS,
    FLOOR_TRAIN_SEED,
    make_floor_runner,
    parse_prompt_input,
    ranked_train_golds,
)

N_PER_DOMAIN = 100


def _pass_rate(arm: str, seed: int, max_steps: int | None = None) -> float:
    passed = total = 0
    for domain in DOMAINS:
        tasks = generate_suite(domain, seed=seed, n_tasks=N_PER_DOMAIN)
        runner = make_floor_runner(arm, domain)
        harness = (
            EvalHarness(runner) if max_steps is None else EvalHarness(runner, max_steps=max_steps)
        )
        results = harness.run_suite(tasks, trials=1, seed=1)
        passed += sum(r.success for r in results)
        total += len(results)
    return passed / total


def test_scored_default_is_single_shot():
    default = inspect.signature(EvalHarness.__init__).parameters["max_steps"].default
    assert default == 1
    with pytest.raises(ValueError):
        EvalHarness(make_floor_runner("rule_oracle", "settlement"), max_steps=0)


def test_blind_enumerator_equals_modal_constant_at_default():
    """With no retries, enumerating labels buys nothing over a constant."""
    modal = _pass_rate("modal_constant", seed=7)
    blind = _pass_rate("blind_enumerator", seed=7)
    assert blind == modal
    # The chance floor of the seed-7 suite; a model must clear this.
    assert modal == pytest.approx(0.2533, abs=0.02)


def test_retries_leak_the_answer_key_to_an_input_blind_arm():
    """The reason max_steps=1 is the scored configuration.

    The enumerator never reads the prompt. Every extra step tells it the
    previous label was wrong, so its "pass rate" climbs monotonically.
    """
    rates = [_pass_rate("blind_enumerator", seed=7, max_steps=k) for k in (1, 2, 4, 8)]
    assert rates == sorted(rates)
    assert rates[0] == pytest.approx(0.2533, abs=0.02)
    assert rates[-1] > 0.80


@pytest.mark.parametrize("seed", [7, 777])
def test_rule_oracle_is_exactly_one(seed: int):
    assert _pass_rate("rule_oracle", seed=seed) == 1.0


@pytest.mark.parametrize("seed", [777, 2024])
def test_modal_floor_is_stable_across_eval_seeds(seed: int):
    assert _pass_rate("modal_constant", seed=seed) == pytest.approx(0.2533, abs=0.05)


def test_floors_are_fitted_on_train_seed_only():
    """The blind arms may know train label frequencies, never eval ones."""
    assert FLOOR_TRAIN_SEED == 101
    for domain in DOMAINS:
        ranked = ranked_train_golds(domain)
        freqs = [f for _, f in ranked]
        assert freqs == sorted(freqs, reverse=True)
        assert sum(freqs) == pytest.approx(1.0)
        runner = make_floor_runner("modal_constant", domain)
        assert runner.train_seed == FLOOR_TRAIN_SEED


def test_blind_arms_ignore_the_prompt():
    for arm in ("modal_constant", "blind_enumerator"):
        runner = make_floor_runner(arm, "reconciliation")
        a = runner.decide("anything at all", task_id="x", step=0, seed=0).text
        b = runner.decide("something else entirely", task_id="y", step=0, seed=9).text
        assert a == b


def test_oracle_uses_only_the_prompt():
    """The ceiling reads the INPUT block a model is shown, not the Task."""
    task = generate_suite("payment_repair", seed=7, n_tasks=5)[0]
    assert parse_prompt_input(task.prompt) == task.initial_state
    with pytest.raises(ValueError):
        make_floor_runner("rule_oracle", "settlement").decide("no input block here")


def test_floor_arms_state_a_confidence_so_ece_is_measured():
    task = generate_suite("settlement", seed=7, n_tasks=3)[0]
    for arm in FLOOR_ARMS:
        result = EvalHarness(make_floor_runner(arm, "settlement")).run_task(task, seed=0)
        outcome = result.events[-1].observed_outcome
        assert outcome["confidence_source"] == "model"
        assert result.events[-1].calibrated_probability == pytest.approx(
            1.0 - outcome["confidence"]
        )


def test_unknown_floor_arm_rejected():
    with pytest.raises(ValueError):
        make_floor_runner("clairvoyant", "settlement")
