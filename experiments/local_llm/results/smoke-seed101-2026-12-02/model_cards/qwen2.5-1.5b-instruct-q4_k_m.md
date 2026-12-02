# qwen2.5-1.5b-instruct-q4_k_m — LossBench finance-v1

| Metric | Value |
|---|---|
| pass@1 | 0.333 |
| pass^k | 0.333 |
| false-success rate | n/a — self-verifying harness (see issue #10) |
| severity-weighted loss | 753.6000 |
| total cost | 0.0000 |

Evaluation: LossBench finance-v1 (reconciliation / payment_repair /
settlement), seed 101, max_steps 1, verifier-as-oracle. Severity costs are
pluggable inputs; see the severity-cost registry.

Run: `uv run python -m scripts.full_run`
