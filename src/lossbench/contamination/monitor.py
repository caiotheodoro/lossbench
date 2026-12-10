"""Signature-based contamination detection between train and eval task sets.

Four signals, from strictest to loosest:

* ``task_signature``: every content field, prompt included. Catches verbatim
  copies only; one trailing space in the prompt defeats it.
* ``answer_inclusive_signature``: ``domain + initial_state + gold`` with string
  whitespace normalised, prompt ignored. ``content_signature`` is the
  historical name of this same signature and is retained byte-compatibly.
* ``input_signature``: ``domain + initial_state`` with string whitespace
  normalised, prompt and gold excluded. This is the gold-independent state/input
  signature: it catches a copied input even when the answer key was altered or
  omitted, and it is deliberately broader than the answer-inclusive signature.
* ``template_signature``: the answer-inclusive content signature with every
  digit masked. Reported as a rate (``template_twin_rate``), never as
  pass/fail: the generators share templates by design, so twins are expected.
  It is a lower bound on template reuse, because names and bank codes are not
  masked.

The historical meanings are preserved: ``content_signature`` still includes
``gold`` exactly as it always has, ``template_signature`` is unchanged, and a
``monitor_report``'s ``clean`` key still means zero exact plus zero
answer-inclusive overlap. New input-only results are reported under explicit
``input_*`` keys rather than retroactively changing the meaning of ``clean``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Sequence
from typing import Any

from lossbench.schema import Task

_METADATA_FIELDS = frozenset({"id", "seed", "signature"})
_DIGITS = re.compile(r"\d")


def _sha(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def task_signature(task: Task) -> str:
    """SHA-256 hex over sorted (field, value) pairs of content fields, metadata excluded."""
    payload = json.dumps(
        task.model_dump(exclude=set(_METADATA_FIELDS)),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _normalise(value: Any, mask_digits: bool = False) -> Any:
    if isinstance(value, dict):
        return {str(k): _normalise(v, mask_digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalise(v, mask_digits) for v in value]
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, str):
        text = " ".join(value.split())
        return _DIGITS.sub("#", text) if mask_digits else text
    if mask_digits and isinstance(value, (int, float)):
        return _DIGITS.sub("#", str(value))
    return value


def answer_inclusive_signature(task: Task) -> str:
    """Signature of the underlying case plus its answer: domain + state + gold.

    Ignores the prompt and all metadata, and collapses whitespace inside
    strings, so a leaked answer-bearing task survives prompt re-wording,
    re-formatting and stray spaces. This is the explicit name for the
    historical ``content_signature`` semantics.
    """
    return _sha(
        {
            "domain": task.domain,
            "initial_state": _normalise(task.initial_state),
            "gold": _normalise(task.gold),
        }
    )


def content_signature(task: Task) -> str:
    """Historical alias of :func:`answer_inclusive_signature`.

    The name is retained for compatibility with existing callers and artifact
    semantics. In particular, this signature has always included ``gold`` and
    continues to do so; use :func:`input_signature` for gold-independent input
    overlap.
    """
    return answer_inclusive_signature(task)


def input_signature(task: Task) -> str:
    """Gold-independent state/input signature: domain + initial_state.

    The prompt, metadata and answer are excluded; string whitespace is
    collapsed. Because this signature is intentionally broader than the
    answer-inclusive signature, it must be interpreted as an input-overlap
    check, not as proof that the same answer key was present in training.
    """
    return _sha(
        {
            "domain": task.domain,
            "initial_state": _normalise(task.initial_state),
        }
    )


def template_signature(task: Task) -> str:
    """Answer-inclusive content signature with every digit masked."""
    return _sha(
        {
            "domain": task.domain,
            "initial_state": _normalise(task.initial_state, mask_digits=True),
            "gold": _normalise(task.gold, mask_digits=True),
        }
    )


def _signatures(tasks: Sequence[Task], fn: Callable[[Task], str] = task_signature) -> set[str]:
    return {fn(t) for t in tasks}


def signature_overlap(train: Sequence[Task], eval_set: Sequence[Task]) -> float:
    """|sig(train) ∩ sig(eval)| / |sig(train)|; 0.0 when train is empty."""
    if not train:
        return 0.0
    train_sigs = _signatures(train)
    eval_sigs = _signatures(eval_set)
    return len(train_sigs & eval_sigs) / len(train_sigs)


def eval_overlap(
    train: Sequence[Task],
    eval_set: Sequence[Task],
    signature: Callable[[Task], str] = content_signature,
) -> float:
    """Share of EVAL tasks whose signature also occurs in train; 0.0 if eval is empty.

    The denominator is the eval set because that is the question a reader of
    a leaderboard asks: what fraction of the scored tasks could have been
    seen in training?
    """
    if not eval_set:
        return 0.0
    train_sigs = _signatures(train, signature)
    return sum(1 for t in eval_set if signature(t) in train_sigs) / len(eval_set)


def leak_fraction_detected(
    train: Sequence[Task],
    eval_set: Sequence[Task],
    leaked: Sequence[Task],
    threshold: float = 0.0,
    signature: Callable[[Task], str] = task_signature,
) -> float:
    """Fraction of ``leaked`` tasks whose signature is found IN TRAIN.

    A leak is train containing an eval task, so only presence in train
    counts. (An earlier revision also counted presence in the eval set, which
    made detection 1.0 for any eval task whether or not it had leaked.)
    ``eval_set`` and ``threshold`` are accepted for call compatibility.
    """
    if not leaked:
        return 0.0
    train_sigs = _signatures(train, signature)
    return sum(1 for task in leaked if signature(task) in train_sigs) / len(leaked)


def monitor_report(
    train: Sequence[Task],
    eval_set: Sequence[Task],
    leaked: Sequence[Task] | None = None,
) -> dict[str, float | None]:
    """Overlap statistics for a train/eval pair.

    Keys: ``overlap`` (exact signature, share of train), ``content_overlap``
    and its explicit alias ``answer_inclusive_overlap`` (answer-inclusive
    signature, share of eval), ``input_overlap`` (gold-independent state/input
    signature, share of eval), ``template_twin_rate`` (digit-masked,
    answer-inclusive share of eval; descriptive only), ``clean`` (1.0 iff both
    the exact and the answer-inclusive overlap are zero), ``input_clean``
    (1.0 iff input overlap is zero), ``detection`` (share of ``leaked`` found
    in train by the answer-inclusive signature; ``None`` when no leak set was
    given, because nothing was measured), ``detection_input`` (same,
    state/input signature), and ``detection_exact`` (same, exact signature).
    The retired ``false_fire`` compatibility key is intentionally absent: its
    name was the opposite of its value, and a false-fire rate is meaningful
    only when an explicit clean-probe set is measured.

    ``clean`` intentionally retains its historical answer-inclusive meaning.
    It is not widened retroactively: an input-only collision is surfaced in
    ``input_overlap``/``input_clean`` so older certificates remain interpretable
    under the schema in force when they were written.
    """
    overlap = signature_overlap(train, eval_set)
    content = eval_overlap(train, eval_set, answer_inclusive_signature)
    input_overlap = eval_overlap(train, eval_set, input_signature)
    clean = 1.0 if overlap == 0.0 and content == 0.0 else 0.0
    input_clean = 1.0 if input_overlap == 0.0 else 0.0
    if leaked is None:
        detection = detection_exact = detection_input = None
    else:
        detection = leak_fraction_detected(
            train, eval_set, leaked, signature=answer_inclusive_signature
        )
        detection_input = leak_fraction_detected(
            train, eval_set, leaked, signature=input_signature
        )
        detection_exact = leak_fraction_detected(train, eval_set, leaked)
    return {
        "overlap": overlap,
        "content_overlap": content,
        "answer_inclusive_overlap": content,
        "input_overlap": input_overlap,
        "template_twin_rate": eval_overlap(train, eval_set, template_signature),
        "clean": clean,
        "input_clean": input_clean,
        "detection": detection,
        "detection_input": detection_input,
        "detection_exact": detection_exact,
    }
