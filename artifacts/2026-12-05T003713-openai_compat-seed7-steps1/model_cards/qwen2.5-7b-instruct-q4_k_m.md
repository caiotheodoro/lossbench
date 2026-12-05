# qwen2.5-7b-instruct-q4_k_m — LossBench finance-v1

| Metric | Value |
|---|---|
| pass@1 | 0.647 |
| pass^k | 0.647 |
| false-success rate | n/a — self-verifying harness (see issue #10) |
| severity-weighted loss | 3465.4000 |
| total cost | 0.0000 |

Evaluation: LossBench finance-v1 (reconciliation / payment_repair /
settlement), seed 7, max_steps 1, verifier-as-oracle. Severity costs are
pluggable inputs; see the severity-cost registry.

Run: `uv run python -m scripts.full_run`
