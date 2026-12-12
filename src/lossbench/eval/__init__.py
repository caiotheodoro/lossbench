"""LossBench agent-mode evaluation harness (P2.1)."""

from lossbench.eval.harness import (
    EvalHarness,
    TrialResult,
    domain_verifier,
    summarize_suite,
)
from lossbench.eval.oracle_free_harness import (
    OracleFreeEvalHarness,
    OracleFreeTrialResult,
)

__all__ = [
    "EvalHarness",
    "OracleFreeEvalHarness",
    "OracleFreeTrialResult",
    "TrialResult",
    "domain_verifier",
    "summarize_suite",
]
