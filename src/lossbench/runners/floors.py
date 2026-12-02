"""Key-free floor and ceiling arms, run alongside every evaluation.

A benchmark number means nothing without the score of an arm that knows
nothing and the score of an arm that knows everything. These three runners
need no API key and are deterministic, so every artifact carries them:

``modal_constant``
    Answers every task with the most frequent gold object of its domain,
    fitted on the TRAIN seed only. Never reads the prompt. This is the chance
    floor a model has to beat.

``blind_enumerator``
    Answers step ``s`` with the ``s``-th most frequent train gold. Never reads
    the prompt. At ``max_steps=1`` it is identical to ``modal_constant``; at
    ``max_steps>1`` it converts the harness's corrective retries into an
    answer-key search, which is why the scored configuration is single-shot.
    It is kept as an arm so a retry-assisted run always shows its own leak.

``rule_oracle``
    Parses the INPUT block out of the prompt and applies the published domain
    rule functions (the same ones the verifier uses). It is the ceiling, and
    it states openly that the suite is solvable by a few dozen lines of
    rules given only what the prompt contains.

All three state a confidence, so their calibration is a measurement: the
blind arms state the train frequency of the answer they give, the oracle
states 1.0.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from typing import Any

from lossbench.generate import generate_suite
from lossbench.generate.payment_repair import compute_repair_decision_from_state
from lossbench.generate.reconciliation import (
    compute_verdict_from_state as _reconciliation_rules,
)
from lossbench.generate.settlement import compute_verdict_from_state as _settlement_rules
from lossbench.runners.base import RunnerResult

FLOOR_TRAIN_SEED = 101
FLOOR_TRAIN_TASKS = 200
FLOOR_ARMS = ("modal_constant", "blind_enumerator", "rule_oracle")

_RULES: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "reconciliation": _reconciliation_rules,
    "payment_repair": compute_repair_decision_from_state,
    "settlement": _settlement_rules,
}

_INPUT_MARKER = "\n\nINPUT:\n"


def ranked_train_golds(
    domain: str,
    train_seed: int = FLOOR_TRAIN_SEED,
    n_train: int = FLOOR_TRAIN_TASKS,
) -> list[tuple[dict[str, Any], float]]:
    """(gold, train frequency) pairs for a domain, most frequent first.

    Fitted on the train seed only. Ties break on the canonical JSON so the
    ranking is deterministic.
    """
    tasks = generate_suite(domain, seed=train_seed, n_tasks=n_train)
    counts = Counter(json.dumps(t.gold, sort_keys=True) for t in tasks)
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [(json.loads(text), count / len(tasks)) for text, count in ordered]


def _result(name: str, payload: dict[str, Any]) -> RunnerResult:
    return RunnerResult(
        text=json.dumps(payload, sort_keys=True),
        model_id=name,
        latency_ms=0.0,
        token_usage={"prompt_tokens": 0, "completion_tokens": 0},
        cost=0.0,
        raw={},
    )


class ModalConstantRunner:
    """Input-blind: the single most frequent train gold for one domain."""

    name = "modal_constant"

    def __init__(self, domain: str, train_seed: int = FLOOR_TRAIN_SEED) -> None:
        self.train_seed = train_seed
        gold, freq = ranked_train_golds(domain, train_seed)[0]
        self._payload = {**gold, "confidence": round(freq, 4)}

    def decide(self, prompt: str, **params) -> RunnerResult:
        return _result(self.name, self._payload)


class BlindEnumeratorRunner:
    """Input-blind: the step-th most frequent train gold for one domain."""

    name = "blind_enumerator"

    def __init__(self, domain: str, train_seed: int = FLOOR_TRAIN_SEED) -> None:
        self.train_seed = train_seed
        self._ranked = ranked_train_golds(domain, train_seed)

    def decide(self, prompt: str, **params) -> RunnerResult:
        step = int(params.get("step", 0))
        gold, freq = self._ranked[min(step, len(self._ranked) - 1)]
        return _result(self.name, {**gold, "confidence": round(freq, 4)})


def parse_prompt_input(prompt: str) -> dict[str, Any]:
    """Recover ``initial_state`` from a rendered prompt's INPUT block.

    Uses only what a model is shown. Works on the corrective re-prompt too,
    because that embeds the original prompt verbatim.
    """
    start = prompt.index(_INPUT_MARKER) + len(_INPUT_MARKER)
    state, _ = json.JSONDecoder().raw_decode(prompt[start:])
    if not isinstance(state, dict):
        raise ValueError("INPUT block is not a JSON object")
    return state


class RuleOracleRunner:
    """Ceiling: the published domain rules applied to the prompt's INPUT."""

    name = "rule_oracle"

    def __init__(self, domain: str) -> None:
        self._rules = _RULES[domain]

    def decide(self, prompt: str, **params) -> RunnerResult:
        answer = self._rules(parse_prompt_input(prompt))
        return _result(self.name, {**answer, "confidence": 1.0})


def make_floor_runner(arm: str, domain: str, train_seed: int = FLOOR_TRAIN_SEED):
    """Build one floor/ceiling arm for one domain."""
    if arm == "modal_constant":
        return ModalConstantRunner(domain, train_seed)
    if arm == "blind_enumerator":
        return BlindEnumeratorRunner(domain, train_seed)
    if arm == "rule_oracle":
        return RuleOracleRunner(domain)
    raise ValueError(f"unknown floor arm '{arm}'; expected one of {FLOOR_ARMS}")


__all__ = [
    "FLOOR_ARMS",
    "FLOOR_TRAIN_SEED",
    "BlindEnumeratorRunner",
    "ModalConstantRunner",
    "RuleOracleRunner",
    "make_floor_runner",
    "parse_prompt_input",
    "ranked_train_golds",
]
