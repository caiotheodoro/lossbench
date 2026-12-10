"""Canonical baseline model registry.

UNVERIFIED PLACEHOLDERS. The model names are placeholders that no provider
is known to serve, and no figure here was read from a price sheet. The values
are USD per 1,000 tokens, as the key names say (0.00035 per 1k = 0.35 USD per
1M). An earlier revision stored the per-million magnitudes under the per-1k
keys, which overstated every cost 1,000-fold and stopped a budgeted run
after about 16 calls at a 1 USD ceiling.

``scripts/full_run.py`` does not read these prices. A real run takes its
prices from sourced ``--price MODEL=IN,OUT`` attestations (USD per 1M tokens)
and refuses to start under ``--max-cost`` when a model has none.
"""

from __future__ import annotations

BASELINE_MODELS: dict[str, dict] = {
    "reconforge-1.7b": {
        "model_id": "caiotheodoro/reconforge-recon-lora",
        "cost_per_1k_in": 0.0,
        "cost_per_1k_out": 0.0,
    },
    "qwen3.8-27b": {
        "model_id": "qwen/qwen3.8-27b",
        "cost_per_1k_in": 0.00035,
        "cost_per_1k_out": 0.0007,
    },
    "nemotron-3.5-lightning": {
        "model_id": "nvidia/nemotron-3.5-lightning",
        "cost_per_1k_in": 0.0002,
        "cost_per_1k_out": 0.0004,
    },
    "deepseek-v4-flash": {
        "model_id": "deepseek/deepseek-v4-flash",
        "cost_per_1k_in": 0.0001,
        "cost_per_1k_out": 0.0003,
    },
    "qwen3.8-2.4t-a95b": {
        "model_id": "qwen/qwen3.8-2.4t-a95b",
        "cost_per_1k_in": 0.0005,
        "cost_per_1k_out": 0.001,
    },
}
