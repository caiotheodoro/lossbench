"""Label-preserving input-pressure transforms for benchmark tasks.

This module is a pre-inference harness only. It is deliberately not wired
into generation or scoring: applying a transform is not a measurement, and
this package makes no robustness claim by itself.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from lossbench.generate.prompt import render_prompt
from lossbench.generate.taxonomy import task_signature
from lossbench.schema import Task

PRESSURE_WHITESPACE = "whitespace_format_pressure"
PRESSURE_UNICODE = "unicode_punctuation_pressure"
PRESSURE_OPTIONAL_FIELDS = "missing_oracle_irrelevant_fields_pressure"

PRESSURE_CLASSES = (PRESSURE_WHITESPACE, PRESSURE_UNICODE, PRESSURE_OPTIONAL_FIELDS)

TRANSFORM_IDS = {
    PRESSURE_WHITESPACE: "whitespace_format_v1",
    PRESSURE_UNICODE: "unicode_punctuation_v1",
    PRESSURE_OPTIONAL_FIELDS: "omit_oracle_irrelevant_fields_v1",
}


class PerturbationError(ValueError):
    """A transform cannot be applied without changing unrelated input format."""


class PerturbationNotApplicable(PerturbationError):
    """The task lacks the surface this pressure class perturbs."""


@dataclass(frozen=True)
class PerturbedTask:
    """One transformed task plus the provenance needed for paired analysis."""

    source_task_id: str
    pressure_class: str
    transform_id: str
    task: Task


def transform_id_for(pressure_class: str) -> str:
    """The single registered transform implementing a pressure class."""
    try:
        return TRANSFORM_IDS[pressure_class]
    except KeyError:
        raise ValueError(
            f"unknown pressure class {pressure_class!r}; expected one of {PRESSURE_CLASSES}"
        ) from None


def perturb_task(task: Task, pressure_class: str) -> PerturbedTask:
    """Apply one registered pressure class to a deep copy of ``task``.

    The transformed task id is metadata only. Its content signature is
    recomputed because the prompt and (for the field-omission class) the
    input state are content under the canonical signature contract.
    """
    transform_id = transform_id_for(pressure_class)
    if pressure_class == PRESSURE_WHITESPACE:
        prompt = _whitespace_format_prompt(task.prompt)
        return _copy(task, pressure_class, transform_id, prompt=prompt)
    if pressure_class == PRESSURE_UNICODE:
        prompt = _unicode_punctuation_prompt(task.prompt)
        return _copy(task, pressure_class, transform_id, prompt=prompt)
    if pressure_class == PRESSURE_OPTIONAL_FIELDS:
        state = _omit_oracle_irrelevant_fields(task)
        prompt = _rerender_exact_prompt(task, state)
        return _copy(task, pressure_class, transform_id, prompt=prompt, initial_state=state)
    raise AssertionError("transform_id_for accepted an unimplemented pressure class")


def perturb_suite(tasks: list[Task], pressure_class: str) -> list[PerturbedTask]:
    """Apply one pressure class to a suite in input order."""
    return [perturb_task(task, pressure_class) for task in tasks]


def _copy(
    source: Task,
    pressure_class: str,
    transform_id: str,
    *,
    prompt: str,
    initial_state: dict[str, Any] | None = None,
) -> PerturbedTask:
    update: dict[str, Any] = {
        "id": f"{source.id}#{transform_id}",
        "prompt": prompt,
    }
    if initial_state is not None:
        update["initial_state"] = initial_state
    changed = source.model_copy(deep=True, update=update)
    changed.signature = task_signature(changed)
    if changed.prompt == source.prompt and initial_state is None:
        raise PerturbationError(f"{transform_id} did not change the prompt")
    return PerturbedTask(
        source_task_id=source.id,
        pressure_class=pressure_class,
        transform_id=transform_id,
        task=changed,
    )


def _whitespace_format_prompt(prompt: str) -> str:
    """Add vertical whitespace around fixed prompt sections.

    Only prompt bytes change. ``initial_state`` and the output contract are
    untouched, so the oracle input is unchanged by construction.
    """
    changed = prompt.replace("\n\nRULES:\n", "\n\n\nRULES:\n\n", 1)
    changed = changed.replace("\n\nINPUT:\n", "\n\n\nINPUT:\n\n", 1)
    changed = changed.replace(
        "\n\nAnswer with exactly one JSON object",
        "\n\n\nAnswer with exactly one JSON object",
        1,
    )
    return changed + "\n"


def _unicode_punctuation_prompt(prompt: str) -> str:
    """Use typographic punctuation in the natural-language rules prefix.

    The INPUT JSON and the answer/schema suffix are byte-preserved. The
    replacement set is limited to punctuation with the same reading: arrows,
    apostrophes and hyphens in prose. Enum strings use underscores and are
    outside this prefix in the answer contract.
    """
    input_marker = "\n\nINPUT:\n"
    try:
        prefix, rest = prompt.split(input_marker, 1)
    except ValueError as exc:
        raise PerturbationError("prompt does not contain the canonical INPUT section") from exc
    prefix = prefix.replace("->", "→").replace("'", "’").replace("-", "‐")
    return prefix + input_marker + rest


def _omit_oracle_irrelevant_fields(task: Task) -> dict[str, Any]:
    """Drop nested input fields the domain oracle never reads.

    The allowlist is intentionally narrow and domain-specific. These are not
    "unimportant" fields in a business sense; they are fields absent from the
    verifier program, so removing them cannot change the programmatic label.
    """
    state = copy.deepcopy(task.initial_state)
    if task.domain == "reconciliation":
        statement = state.get("statement")
        if not isinstance(statement, dict) or "booking_date" not in statement:
            raise PerturbationNotApplicable(
                "reconciliation task lacks statement.booking_date"
            )
        statement.pop("booking_date")
        return state
    if task.domain == "payment_repair":
        payment = state.get("payment")
        if not isinstance(payment, dict) or "instruction_type" not in payment:
            raise PerturbationNotApplicable(
                "payment_repair task lacks payment.instruction_type"
            )
        payment.pop("instruction_type")
        return state
    if task.domain == "settlement":
        trade = state.get("trade")
        if not isinstance(trade, dict) or "nostro" not in trade:
            raise PerturbationNotApplicable("settlement task lacks trade.nostro")
        trade.pop("nostro")
        return state
    raise PerturbationNotApplicable(
        f"no oracle-irrelevant field transform registered for {task.domain!r}"
    )


def _rerender_exact_prompt(task: Task, state: dict[str, Any]) -> str:
    """Re-render after a state change, failing if formatting would also drift."""
    instruction = _instruction_prefix(task.prompt)
    original_render = render_prompt(instruction, task.initial_state, task.domain)
    if original_render != task.prompt:
        raise PerturbationError(
            "task prompt is not exactly renderable in the current prompt version; "
            "refusing to mix field pressure with a prompt-version change"
        )
    return render_prompt(instruction, state, task.domain)


def _instruction_prefix(prompt: str) -> str:
    marker = "\n\nRULES:\n"
    try:
        instruction, _rest = prompt.split(marker, 1)
    except ValueError as exc:
        raise PerturbationError("prompt does not contain the canonical RULES section") from exc
    if not instruction.strip():
        raise PerturbationError("prompt instruction prefix is empty")
    return instruction
