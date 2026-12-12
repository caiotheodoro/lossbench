# Metric definitions: same-sample comparison contract

This file is the shared metric contract for LossBench run artifacts, model
cards, leaderboard consumers, and publication renderers. It defines comparison
semantics only; it is not a measurement and does not re-score any frozen
artifact.

## Contract `lossbench-same-sample-metrics-v1`

For a run with `k` scored trials per task, the scored trial set is the complete
task-by-trial matrix that the run configuration declares. Any accuracy-vs-loss
comparison must use metrics defined over that same trial set.

The headline pair is:

1. **`pass_k` reliability**: the fraction of tasks whose `k` scored trials all
   succeed. A failure on any trial moves this metric for that task.
2. **`severity_weighted_loss_mean_per_trial`**: severity-weighted loss summed
   over the same complete task-by-trial matrix, divided by `k`. A failure on
   any trial moves this metric by that trial's severity-cost contribution.
   Dividing by `k` keeps the unit mean loss per trial rather than making the
   headline number grow mechanically when a run uses more trials. That mean is
   the loss unit for comparisons across runs with different `k`; the raw sum is
   not cross-run comparable.

`pass_at_1` remains reportable as secondary descriptive evidence about the
first trial. It is never the accuracy side of a divergence claim or any other
accuracy-vs-loss comparison when loss uses more than the first trial.

`severity_weighted_loss` in a metric-version-2 leaderboard row is a
compatibility alias for `severity_weighted_loss_mean_per_trial`.
`severity_weighted_loss_raw_sum` is required in metric-version-2 rows as
secondary provenance only: it is the undivided sum over the same matrix, useful for auditing arithmetic,
and is not headline, ranking, or cross-run-comparable loss.

## Enforcement boundary

Metric-version-2 writers must fail closed before paired comparisons when any
arm lacks the same tasks in the same order or when its result task-ID sequence
is not exactly `[task.id for task in tasks for _ in range(k)]`, the task-major
sequence. An aggregate result count is not sufficient: duplicated, missing,
skewed, and permuted count-preserving result matrices are incomplete coverage.
Leaderboard consumers and the publication path cannot reconstruct trial-level
coverage from aggregate rows; their enforcement seam is narrower and is to
reject rows whose mean-loss alias, raw-sum provenance, trial count, or contract
metadata disagree. The fixed `lossbench-same-sample-metrics-v1` metadata shape
has no optional or extension keys, so a key such as
`divergence_accuracy_metric` is malformed rather than a side channel.
`_divergence_note` remains claim-free: it validates supplied leaderboard
metadata but never scans pass@1 pairs or emits a divergence claim.

Metric-version-1 artifacts are immutable historical evidence. Their loss field
meant the undivided sum when written. They may be replayed with version-1
semantics, but they must not be relabelled or reinterpreted as version-2
measurements.

## Task regimes and pass@1 eligibility

Run regime provenance uses `lossbench-run-regime-v1`. A stamped artifact
carries exact-integer `max_steps`, `harness_id`, `harness_revision`,
`harness_version`, `task_regime`, `feedback_scope`, `oracle_feedback`,
`pass1_eligible`, `headline_eligible`, and `measurement_status` on the run
configuration, leaderboard document, each leaderboard row, report/interval
metadata, completion records, and (inside `observed_outcome` because the event
schema is frozen) oracle-free ledger events.

`lossbench.eval.oracle-free.v1` with exact integer `max_steps=1` and
`task_regime: single_shot` is the only clean, pass@1-eligible, headline-eligible
regime. Its raw completion contract is exactly one JSON object with no prose,
Markdown fencing, additional JSON value, or non-whitespace surrounding text;
the frozen legacy parser's extraction leniency is not part of the oracle-free
contract. Duplicate keys inside that object are malformed.
`task_regime: schema_recovery` is production-plausible recovery: only a
published output-contract failure may be returned to the model, and every row is
retry-assisted non-pass@1 evidence. Contract feedback may name malformed
fields or shape classes only; it must never disclose `task.gold`, an answer
key, a domain-verifier result, correct/incorrect outcome, pass/fail, or wrong
answer information.

Machine-read measurement/provenance JSON is duplicate-key-strict at every
nesting level. Report metadata keys consumed as provenance must occur exactly
once. The regime schema is flat: nested or container-contained occurrences of
its keys are forbidden non-schema metadata and fail admission rather than
corroborating, conflicting with, or supplementing the flat stamps. A fully
blank pre-regime immutable evidence chain remains legacy under-stamped
evidence; once a chain is presented as stamped current evidence, completion
records must carry the same exact type-and-value regime facts as the run
configuration, leaderboard, rows, and interval metadata.

The frozen `lossbench.eval.harness` is `legacy-frozen`. Its one-step legacy
artifacts are under-stamped historical evidence; even when a replay preserves
their first-call score, their stamped regime carries `pass1_eligible: false`
and `headline_eligible: false` because they predate the regime contract. Its
multi-step corrective path is `legacy_oracle_contaminated_retry`, carries
`oracle_feedback: true`, and is non-evidence for pass@1, H1, or headline
claims. Replay re-scores are machinery validation, never new inference.
Consumers must reject boolean or
non-integer `max_steps`, partial/mismatched regime stamps, oracle-feedback or
retry-assisted rows presented as pass@1, and any current single-shot claim
whose exact stamped fields do not match the oracle-free single-shot regime.

## Token cost is not operational loss

`mean_token_cost_usd_per_task` is an optional endpoint-accounting measurement:
mean direct API token spend per generated task under the run's declared trial
configuration. It is reportable only under
`lossbench-token-cost-reporting-v1` with complete per-model source/date rate
provenance. It is not `severity_weighted_loss` or
`severity_weighted_loss_mean_per_trial`, the benchmark's operational-loss
construct, and it is not the economic cost of local compute.

The immutable legacy key `total_cost` is internal run accounting from artifacts
written before that schema. It is unnormalized, may lack complete rate
provenance, and is unavailable as a consumer price. Consumers must suppress it
rather than copy it into `mean_token_cost_usd_per_task` or display it as zero,
free, or per-task spend. An explicitly unmetered endpoint has no applicable
metered token rate: the correct token-cost value is N/A/null, not numeric zero,
and local-compute cost remains unmeasured unless a future separately sourced
measurement protocol defines it.
