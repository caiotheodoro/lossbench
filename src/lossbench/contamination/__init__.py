"""Contamination monitor: signature-based train/eval overlap detection."""

from lossbench.contamination.minhash import (
    MINHASH_METHOD,
    MINHASH_PERMUTATIONS,
    MINHASH_SEED,
    MINHASH_SHINGLE_WIDTH,
    MINHASH_THRESHOLD,
    audit_task_inputs,
    canonical_input_text,
    minhash_signatures,
    nearest_neighbors,
    task_input_signatures,
)
from lossbench.contamination.monitor import (
    answer_inclusive_signature,
    content_signature,
    eval_overlap,
    input_signature,
    leak_fraction_detected,
    monitor_report,
    signature_overlap,
    task_signature,
    template_signature,
)

__all__ = [
    "MINHASH_METHOD",
    "MINHASH_PERMUTATIONS",
    "MINHASH_SEED",
    "MINHASH_SHINGLE_WIDTH",
    "MINHASH_THRESHOLD",
    "answer_inclusive_signature",
    "audit_task_inputs",
    "canonical_input_text",
    "content_signature",
    "eval_overlap",
    "input_signature",
    "leak_fraction_detected",
    "minhash_signatures",
    "monitor_report",
    "nearest_neighbors",
    "signature_overlap",
    "task_input_signatures",
    "task_signature",
    "template_signature",
]
