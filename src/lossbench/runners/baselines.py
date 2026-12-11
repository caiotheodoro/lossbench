"""Canonical baseline model registry.

UNVERIFIED PLACEHOLDER IDENTITIES ONLY. The model names are placeholders that
no provider is known to serve. This registry deliberately carries no numeric
token prices: earlier placeholder figures were invented rather than read from
a price sheet, and an absent rate is unavailable information, never zero cost.

``scripts/full_run.py`` does not read this registry for prices. A real run
takes its prices from sourced ``--price MODEL=IN,OUT`` attestations (USD per
1M tokens) with matching ``--price-source`` metadata, or requires an explicit
unmetered-endpoint declaration. It refuses to start when a model has neither.
"""

from __future__ import annotations

BASELINE_MODELS: dict[str, dict] = {
    "reconforge-1.7b": {
        "model_id": "caiotheodoro/reconforge-recon-lora",
        "token_price_status": "unavailable_no_sourced_rate",
    },
    "qwen3.8-27b": {
        "model_id": "qwen/qwen3.8-27b",
        "token_price_status": "unavailable_no_sourced_rate",
    },
    "nemotron-3.5-lightning": {
        "model_id": "nvidia/nemotron-3.5-lightning",
        "token_price_status": "unavailable_no_sourced_rate",
    },
    "deepseek-v4-flash": {
        "model_id": "deepseek/deepseek-v4-flash",
        "token_price_status": "unavailable_no_sourced_rate",
    },
    "qwen3.8-2.4t-a95b": {
        "model_id": "qwen/qwen3.8-2.4t-a95b",
        "token_price_status": "unavailable_no_sourced_rate",
    },
}
