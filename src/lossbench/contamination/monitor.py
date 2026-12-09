"""Signature-based contamination detection between train and eval task sets.

Three signals, from strictest to loosest:

* ``task_signature``: every content field, prompt included. Catches verbatim
  copies only; one trailing space in the prompt defeats it.
* ``content_signature``: ``domain + initial_state + gold`` with string
  whitespace normalised, prompt ignored. Catches a re-worded or re-formatted
  copy of the same underlying case.
* ``template_signature``: the content signature with every digit masked.
  Reported as a rate (``template_twin_rate``), never as pass/fail: the
  generators share templates by design, so twins are expected. It is a lower
  bound on template reuse, because names and bank codes are not masked.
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


def content_signature(task: Task) -> str:
    """Signature of the underlying case: domain + initial_state + gold.

    Ignores the prompt and all metadata, and collapses whitespace inside
    strings, so a leaked task survives prompt re-wording, re-formatting and
    stray spaces.
    """
    return _sha(
        {
            "domain": task.domain,
            "initial_state": _normalise(task.initial_state),
            "gold": _normalise(task.gold),
        }
    )


def template_signature(task: Task) -> str:
    """Content signature with every digit masked (template identity)."""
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
    (content signature, share of eval), ``template_twin_rate`` (digit-masked,
    share of eval; descriptive only), ``clean`` (1.0 iff both the exact and
    the content overlap are zero), ``detection`` (share of ``leaked`` found
    in train by the content signature; ``None`` when no leak set was given,
    because nothing was measured), ``detection_exact`` (same, exact
    signature). ``false_fire`` is a deprecated alias of ``clean`` kept for
    one release; its name was the opposite of its value.
    """
    overlap = signature_overlap(train, eval_set)
    content = eval_overlap(train, eval_set, content_signature)
    clean = 1.0 if overlap == 0.0 and content == 0.0 else 0.0
    if leaked is None:
        detection = detection_exact = None
    else:
        detection = leak_fraction_detected(train, eval_set, leaked, signature=content_signature)
        detection_exact = leak_fraction_detected(train, eval_set, leaked)
    return {
        "overlap": overlap,
        "content_overlap": content,
        "template_twin_rate": eval_overlap(train, eval_set, template_signature),
        "clean": clean,
        "false_fire": clean,
        "detection": detection,
        "detection_exact": detection_exact,
    }
