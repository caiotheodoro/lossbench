# USD stakes: seed-7 committed completions

**Post hoc and descriptive; not H1 evidence. Zero model calls.**

Picking by pass rate chooses `cheap_lookup`; picking by USD loss chooses `phi-4-mini-instruct-q4_k_m`. The accuracy-minus-loss pick difference is $74,767.83 per 1,000 tasks (95% paired-task interval [$28,230.95, $122,705.55]) under `usd_back_office_v1`.

Registry low/high range for the same difference: $8,934.00 to $992,830.00 per 1,000 tasks.

The comparison is over the deployable candidate arms (the two measured models and the lookup rule). Oracle and floor rows are references, not candidates. No candidate arm errs on a CRITICAL task in this workload, so the pick dollar figures are driven by HIGH and below; the CRITICAL registry anchor still bounds the low/high sensitivity range.

| arm | pass rate | USD loss per 1,000 tasks |
|---|---:|---:|
| `qwen2.5-7b-instruct-q4_k_m` | 0.6467 | $392,966.50 |
| `phi-4-mini-instruct-q4_k_m` | 0.6890 | $318,052.33 |
| `cheap_lookup` | 0.7350 | $392,820.17 |
| `modal_constant` | 0.2477 | $103,928,328.83 |
| `blind_enumerator` | 0.2477 | $103,928,328.83 |
| `rule_oracle` | 1.0000 | $0.00 |

## Provenance

- source run: `2026-12-05T003713-openai_compat-seed7-steps1`
- schema: `lossbench.stakes-usd.v1`
- severity semantics: frozen finance-v1 `task.severity` for the primary cells
- exposure-aligned settlement cells are labelled post hoc construct sensitivity (D037)
- bootstrap seed: 20261209; resamples: 10,000; unit: task
