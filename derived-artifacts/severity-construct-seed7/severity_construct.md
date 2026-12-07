# Severity-construct sensitivity: finance-v1 seed 7

**Status: post hoc construct fragility evidence, not confirmatory H1 evidence.**

The frozen H1 verdict is `not_observed` (no profile has Holm-adjusted p_flip < alpha). It remains conditional on finance-v1 loss using the stored `task.severity` labels. The exposure-aligned cells below are a sensitivity analysis over the same stored completions; they are not new generations, not a new H1 verdict, and not evidence that H1 is true.

## Exact severity semantics

- `task.severity`: finance-v1 stores a generator-assigned nominal severity band. In settlement it is SEVERITY_BY_SIGNAL, so it is an exception-class label rather than a guaranteed state-derived exposure measure.
- computed `exposure_class`: settlement exposure is recomputed from initial_state by the published rule. It is part of the model's required answer, but it is not the frozen v1 loss label.
- cost multipliers: a CostProfile maps a severity band to K(severity), the cost of one outcome error. The profiles do not inspect amount or exposure and apply no additional multiplier: choosing the band is the whole severity construct.
- frozen cell: loss uses task.severity exactly as stored in finance-v1
- sensitivity cell: post hoc sensitivity only: settlement loss uses the state-derived exposure class; reconciliation and payment_repair remain unchanged
- retroactive uniqueness: not established. Frozen finance-v1 did not declare whether task.severity was an exception-class severity or the loss-consequence severity, so neither label can be selected retroactively as the confirmatory one after seeing outcomes.

## Settlement label/exposure mismatch

Settlement tasks: 1000. Strict scalar mismatches: 503 (0.5030). Review-threshold-crossing mismatches: 349 (0.3490).

LOW/MEDIUM are below the settlement HIGH-review threshold; HIGH/CRITICAL are at or above it. Crossing means the two labels disagree across that operational boundary.

| signal | task.severity | computed exposure | count | strict mismatch | crosses HIGH-review threshold |
|---|---|---|---:|---|---|
| COUNTERPARTY_MISMATCH | HIGH | LOW | 167 | yes | yes |
| DELAYED | MEDIUM | HIGH | 87 | yes | yes |
| DELAYED | MEDIUM | LOW | 85 | yes | no |
| HERSTATT_EXPOSURE | CRITICAL | CRITICAL | 179 | no | no |
| LIMIT_BREACH | HIGH | HIGH | 165 | no | no |
| MISSING_CONFIRMATION | MEDIUM | HIGH | 95 | yes | yes |
| MISSING_CONFIRMATION | MEDIUM | LOW | 69 | yes | no |
| ON_TIME | LOW | LOW | 153 | no | no |

## Stored-completion pair sensitivity beside frozen H1

Difference columns are `qwen2.5-7b-instruct-q4_k_m` minus `phi-4-mini-instruct-q4_k_m`. Positive error-rate difference means the first arm errs more often. Positive loss difference means the first arm is higher-loss. The same resample index matrix is reused in every cell.

| severity semantics | cost profile | first-arm loss | second-arm loss | loss difference | loss 95% CI | error-rate difference | error-rate 95% CI | rank-disagreement share |
|---|---|---:|---:|---:|---|---:|---|---:|
| frozen `task.severity` | reconciliation | 3465.4000 | 2890.8000 | 574.6000 | [193.7900, 951.6250] | 0.0423 | [0.0243, 0.0600] | 0.0017 |
| frozen `task.severity` | principal_risk | 303397.0000 | 245544.0000 | 57853.0000 | [19835.8500, 95763.1250] | 0.0423 | [0.0243, 0.0600] | 0.0017 |
| post hoc exposure-aligned | reconciliation | 1769.2000 | 2567.0000 | -797.8000 | [-1106.0000, -493.9850] | 0.0423 | [0.0243, 0.0600] | 1.0000 |
| post hoc exposure-aligned | principal_risk | 137671.0000 | 221460.0000 | -83789.0000 | [-114779.0250, -53766.9750] | 0.0423 | [0.0243, 0.0600] | 1.0000 |

## Provenance and interpretation

- source artifact: `artifacts/2026-12-05T003713-openai_compat-seed7-steps1`
- suite seed: 7; tasks: 3000; completion rows: 6000
- completions SHA256: `d8f7c002849a4f3c404030e640617000413ddd0d10f854f51e8dc00600cf677f`
- regenerated task manifest SHA256: `3b4dd40ae1ec1fe08ebb2758b72ac538e81a028759e9557de15ab212084f4760`
- task order SHA256: `ebeae800d9b5bc5095242355855a1eb906f4d334694f06e5bc175e854746668e`
- bootstrap: 10000 resamples, seed 20260828, domain-stratified paired tasks
- source runconfig SHA256: `f1bfdf04b77feb188bcbca5ed42c541ceb7cc58d05ca9c62f9f93619c3644c24`
- source intervals SHA256: `ebe3d5e1cd2edce50398b83de405e1f90fff451464bc485eba2384dd7b4968e4`

the sign of the Qwen-minus-Phi loss difference and the bootstrap rank ordering change when settlement severity is aligned to computed exposure.

these cells are not a pre-registered severity mapping, not new generations, not a new H1 verdict, and not evidence that H1 is true.
