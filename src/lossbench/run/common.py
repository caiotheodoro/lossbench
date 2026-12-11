"""Shared constants for benchmark run orchestration."""

from lossbench.runners.floors import FLOOR_TRAIN_SEED

# The split the floors are fitted on and the certificate compares against.
# The eval side of the certificate is the suite this run actually scores
# (args.seed), not a fixed seed nobody evaluated.
TRAIN_SEED = FLOOR_TRAIN_SEED
CERT_TRAIN_TASKS_PER_DOMAIN = 200

MODEL_IDS = [
    "reconforge-1.7b",
    "qwen3.8-27b",
    "nemotron-3.5-lightning",
    "deepseek-v4-flash",
]

RUNNER_STUB = "stub"
RUNNER_REAL = "openai_compat"
RUNNER_REPLAY = "replay"

# Arm classes (see _arm_classes). Only CLASS_LLM can count toward H1.
CLASS_LLM = "llm_endpoint"
CLASS_LLM_RETRY = "llm_endpoint_retry_assisted"
CLASS_REPLAY = "replayed_completions"

# Metric semantics written by new runs. Version 1 is the historical total-loss
# scoring of the committed seed-7 artifact; version 2 is mean-loss-per-trial,
# explicit same-sample metric-contract metadata, same-sample validated comparisons,
# and ranking-stability reporting.
METRIC_VERSION = 2

STUB_BANNER = "STUB PIPELINE SMOKE OUTPUT"
_STUB_INTERVALS_NOTE = (
    "Model arms in this run are the gold-keyed stub (answers looked up by "
    "task id), not models. A comparison that involves one is arithmetic on "
    "the answer key, not a measurement: it is listed with measurement=false, "
    "belongs to no multiplicity family, and its 'separated' flag is null. "
    "Only reference_vs_reference comparisons are measurements here."
)
_STUB_CARD_BANNER = (
    "## ⚠️ STUB PIPELINE SMOKE OUTPUT\n\n"
    "This card is **not** a LossBench result. The runner is gold-keyed by task "
    "id, so every model scores perfectly by construction. Set LOSSBENCH_API_KEY "
    "for real inference.\n\n"
)
