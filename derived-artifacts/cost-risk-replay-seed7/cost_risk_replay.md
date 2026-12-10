# Cost/risk replay: finance-v1 seed 7

**Status: post hoc stored-completion sensitivity, zero inference. This is not a new measurement outcome and does not rewrite frozen finance-v1 losses.**

## Review-cost semantics

- semantics id: `review-cost-semantics-v1`
- serialized c_human YAML field: `escalate_cost`
- c_human meaning: cost of one human review, charged once per escalation
- false-positive rule: an explicit EXCEPTION verdict on a clean reconciliation MATCH task is priced at c_human instead of the task LOW severity band; the review cost is not charged twice
- other-error rule: all other verifier-failed outcomes keep K(task.severity)
- coverage rule: risk-coverage loss uses exact per-outcome error costs under the same review-cost semantics (false-positive reviews at c_human, other errors at K(task.severity), correct rows zero), plus c_human times escalated cases; reviewer_error_rate defaults to the explicit perfect-review assumption 0.0

## Stored-outcome replay

| arm | correct | false-positive reviews | other errors | CRITICAL errors | missing stated P(error) |
|---|---:|---:|---:|---:|---:|
| `phi-4-mini-instruct-q4_k_m` | 2067 | 153 | 780 | 0 | 0 |
| `qwen2.5-7b-instruct-q4_k_m` | 1940 | 64 | 996 | 0 | 0 |

## False-positive review-cost sensitivity

Frozen finance-v1 loss is printed beside the sensitivity loss. The delta is sensitivity minus frozen; it is a cost-semantics comparison over identical stored outcomes, not a regrade.

| arm | profile | c_human | frozen v1 loss | review-semantics loss | delta | FP review cost | other-error cost |
|---|---|---:|---:|---:|---:|---:|---:|
| `phi-4-mini-instruct-q4_k_m` | `flat` | 1.0000 | 933.0000 | 933.0000 | 0.0000 | 153.0000 | 780.0000 |
| `phi-4-mini-instruct-q4_k_m` | `reconciliation` | 1.0000 | 2890.8000 | 3013.2000 | 122.4000 | 153.0000 | 2860.2000 |
| `phi-4-mini-instruct-q4_k_m` | `principal_risk` | 1.0000 | 245544.0000 | 245544.0000 | 0.0000 | 153.0000 | 245391.0000 |
| `phi-4-mini-instruct-q4_k_m` | `review_heavy` | 25.0000 | 14454.0000 | 18126.0000 | 3672.0000 | 3825.0000 | 14301.0000 |
| `qwen2.5-7b-instruct-q4_k_m` | `flat` | 1.0000 | 1060.0000 | 1060.0000 | 0.0000 | 64.0000 | 996.0000 |
| `qwen2.5-7b-instruct-q4_k_m` | `reconciliation` | 1.0000 | 3465.4000 | 3516.6000 | 51.2000 | 64.0000 | 3452.6000 |
| `qwen2.5-7b-instruct-q4_k_m` | `principal_risk` | 1.0000 | 303397.0000 | 303397.0000 | 0.0000 | 64.0000 | 303333.0000 |
| `qwen2.5-7b-instruct-q4_k_m` | `review_heavy` | 25.0000 | 17327.0000 | 18863.0000 | 1536.0000 | 1600.0000 | 17263.0000 |

## Cost-included coverage curves

| arm | profile | minimum loss | review load at minimum | escalate-everything loss | interior-optimum control |
|---|---|---:|---:|---:|---|
| `phi-4-mini-instruct-q4_k_m` | `flat` | 933.0000 | 0.0000 | 3000.0000 | no |
| `phi-4-mini-instruct-q4_k_m` | `reconciliation` | 2643.2000 | 0.0540 | 3000.0000 | yes |
| `phi-4-mini-instruct-q4_k_m` | `principal_risk` | 3000.0000 | 1.0000 | 3000.0000 | no |
| `phi-4-mini-instruct-q4_k_m` | `review_heavy` | 18126.0000 | 0.0000 | 75000.0000 | no |
| `qwen2.5-7b-instruct-q4_k_m` | `flat` | 1060.0000 | 0.0000 | 3000.0000 | no |
| `qwen2.5-7b-instruct-q4_k_m` | `reconciliation` | 2237.4000 | 0.4703 | 3000.0000 | yes |
| `qwen2.5-7b-instruct-q4_k_m` | `principal_risk` | 3000.0000 | 1.0000 | 3000.0000 | no |
| `qwen2.5-7b-instruct-q4_k_m` | `review_heavy` | 18863.0000 | 0.0000 | 75000.0000 | no |

## Provenance

- source artifact: `artifacts/2026-12-05T003713-openai_compat-seed7-steps1`
- completion rows: 6000
- completions SHA256: `d8f7c002849a4f3c404030e640617000413ddd0d10f854f51e8dc00600cf677f`
- regenerated task manifest SHA256: `3b4dd40ae1ec1fe08ebb2758b72ac538e81a028759e9557de15ab212084f4760`
- task order SHA256: `ebeae800d9b5bc5095242355855a1eb906f4d334694f06e5bc175e854746668e`
- source runconfig SHA256: `f1bfdf04b77feb188bcbca5ed42c541ceb7cc58d05ca9c62f9f93619c3644c24`
- module SHA256: `9e50b685032b06c33dea20583b0bedadcfcebb77c0f29d3efb8ef7c5f171d6f8`
