# Loss-severity schema v1

**Schema id:** `lossbench.loss-severity.v1`  
**Forward suite schema id:** `finance-v2.loss-severity.v1`  
**Status:** frozen before any outcome inspection under that forward schema  
**Decision:** D042; pre-outcome MATCH completion amendment D060
**Executable contract:** `src/lossbench/severity_v1.py`  
**Regression contract:** `tests/test_loss_severity_v1.py`

This is an amendment surface, not a measurement. It creates no task, completion,
score, interval, verdict, or capability evidence. It does not mutate or re-read
frozen evidence into a new result.

## 1. Construct separation

For every suite that adopts this schema:

1. `event_class_severity` is a static label describing the nominal event or
   exception class. It may be shown to a solver or used for stratification when
   the suite protocol says so.
2. `loss_severity` is the sole severity input to `K(severity)` in
   `severity_weighted_loss`, `expected_decision_cost`, and every downstream loss
   comparison.
3. A cost-profile severity weight is never a license to infer `loss_severity`
   post hoc. The mapping from task state to `loss_severity` is part of the
   versioned suite schema and must exist before outcome inspection.
4. Stored legacy `task.severity` bytes are not edited, re-labelled, rescored,
   or reinterpreted by this schema.

## 2. Exact forward finance-v2 mapping

### `reconciliation`

`loss_severity = event_class_severity` under this schema. That is an explicit
construct choice: the v1 cost object prices the exception class, not transaction
amount or another contextual exposure measure. Any amount- or context-sensitive
reconciliation construct requires a new schema id before outcome inspection.
The exact mapping is:

| event class | loss/event severity |
|---|---|
| `AMOUNT_MISMATCH` | `HIGH` |
| `FX_CONVERSION_ERROR` | `HIGH` |
| `BENEFICIARY_MISMATCH` | `HIGH` |
| `COUNTERPARTY_MISMATCH` | `HIGH` |
| `VALUE_DATE_MISMATCH` | `MEDIUM` |
| `MISSING_MESSAGE` | `MEDIUM` |
| `PARTIAL_MATCH` | `MEDIUM` |
| `DUPLICATE` | `LOW` |
| `FIELD_CORRUPTION` | `LOW` |
| `MATCH` (clean no-exception outcome; D060 pre-outcome completion) | `LOW` |

The `MATCH` row is the minimum existing severity band for a clean no-exception
case, not a calibrated zero-loss claim and not a reinterpretation of finance-v1
stored rows. No existing evidence supports a zero-valued or amount-sensitive
reconciliation construct inside the four-band schema.

### `payment_repair`

`loss_severity = event_class_severity` under this schema, subject to the same
explicit limitation: amount-sensitive or otherwise contextual payment-loss
pricing is outside v1 and may not be substituted after outcomes are seen. The
exact mapping is:

| event class | loss/event severity |
|---|---|
| `FRAUD_HOLD` | `CRITICAL` |
| `AMOUNT_MISMATCH` | `HIGH` |
| `BENEFICIARY_MISMATCH` | `HIGH` |
| `RETURNED` | `MEDIUM` |
| `REJECTED` | `MEDIUM` |
| `VALUE_DATE` | `MEDIUM` |
| `DUPLICATE_ALERT` | `LOW` |
| `MISSING_FIELD` | `LOW` |

### `settlement`

For exposure-priced settlement tasks, `loss_severity` is **not** the static
settlement event-class label. It is the state-derived exposure band recomputed
from `initial_state` by the settlement rule:

| settlement signal/state | exact loss severity |
|---|---|
| `HERSTATT_EXPOSURE` | `CRITICAL` |
| `LIMIT_BREACH` with `counterparty_exposure > counterparty_limit` | `HIGH` |
| `LIMIT_BREACH` without that exceedance | `LOW` |
| `DELAYED` with `delay_days > 2` | `HIGH` |
| `DELAYED` with `delay_days <= 2` | `LOW` |
| `MISSING_CONFIRMATION` with `days_missing > 2` | `HIGH` |
| `MISSING_CONFIRMATION` with `days_missing <= 2` | `LOW` |
| `COUNTERPARTY_MISMATCH` | `LOW` |
| `ON_TIME` | `LOW` |

The static settlement event-class labels remain available only as
`event_class_severity`:

| settlement signal | event-class severity |
|---|---|
| `ON_TIME` | `LOW` |
| `DELAYED` | `MEDIUM` |
| `MISSING_CONFIRMATION` | `MEDIUM` |
| `LIMIT_BREACH` | `HIGH` |
| `COUNTERPARTY_MISMATCH` | `HIGH` |
| `HERSTATT_EXPOSURE` | `CRITICAL` |

## 3. Migration and provenance boundary

No existing evidence is migrated in place. The only permitted forward migration
is creation of a new task identity under a new suite version that carries an
explicit schema id and the fields needed to reproduce its `loss_severity`.
`finance_v2_severity_annotation` returns the required annotation shape:
`loss_severity_schema_id`, `event_class`, `event_class_severity`,
`loss_severity`, `loss_severity_derivation`, and
`loss_severity_provenance`.

| existing evidence family | preserved semantics | relationship to v1 |
|---|---|---|
| finance-v1 D016/H1 (`artifacts/2026-12-05T003713-openai_compat-seed7-steps1`) | loss was computed from stored `task.severity`; the frozen protocol did not uniquely declare whether that label was event-class or loss-construct severity | preserved exactly; no row is re-labelled; any corrected suite must use new finance-v2 task identities |
| severity-construct seed-7 sensitivity (`derived-artifacts/severity-construct-seed7/severity_construct.json`) | deterministic post hoc stored-completion sensitivity | remains disclosed construct-fragility evidence: the exposure-aligned relabelling reverses the frozen loss ordering under both H1 cost profiles, but it is not confirmatory H1 evidence and does not rescue the frozen result |
| D030 hidden-state pilot (`experiments/vnext_hidden/results/model_pilot_v0_phi4mini`) | hidden-reconciliation severity is descriptive incorrect-mass weighting from the correct verdict | no migration to `loss_severity`; it is not a financial loss construct |
| D034/D035/D036 hidden-state successor (`experiments/vnext_hidden_v1/results/model_pilot_v1_phi4mini`) | hidden-reconciliation severity is descriptive incorrect-mass weighting from the correct verdict | no migration to `loss_severity`; it is not a financial loss construct |
| HSR-micro/HSR hidden family (`experiments/hsr_micro_v1/results`, `docs/HSR-MICRO-V1.md`, `docs/HSR-V13-TERMINAL.md`) | severity output is descriptive unitless incorrect-mass weighting, expressly not calibrated dollars and not the cost-sensitive thesis endpoint | no migration to `loss_severity`; existing HSR bytes and terminal evidence remain untouched |

The exact hidden-reconciliation v0 descriptive mapping is preserved for
provenance in `HIDDEN_RECONCILIATION_V0_DESCRIPTIVE_SEVERITY_BY_VERDICT` but is
intentionally rejected by `finance_v2_loss_severity`: there is no silent lane
that turns those descriptive weights into financial loss severity.

## 4. Regression requirements

The tests must fail if any of the following change without a new schema id and
a dated decision entry:

* an event-class severity mapping;
* the settlement state-derived loss rule or its boundary at two days;
* the rule that hidden-reconciliation descriptive severity has no forward
  financial-loss migration lane;
* the provenance statements tying finance-v1/H1, D030, D034, HSR, and the
  exposure-aligned reversal sensitivity to preserved rather than rewritten
  evidence.

## 5. Non-claims

This schema does not establish external financial validity, calibrated dollar
losses, independent expert labels, model capability, or a new H1 verdict. It
only removes the future ambiguity that finance-v1 left open. The prior reversal
sensitivity remains part of the evidence record and is not hidden by the
forward correction.
