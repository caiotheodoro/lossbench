# vNext hidden-state extension, bounded v0 protocol

Registered 2026-12-05 in D017 before any model inference on this extension.
This file is the smallest executable construct-validity response to the
seed-7 trivial-lookup defeat. It is not a replacement for the frozen D005
suite, not an H1 measurement, and it does not change the reading of D016.

## Construct being isolated

The v0 suite tests whether an arm can reconstruct a payment's operational
state from noisy, incomplete, out-of-order evidence and then reconcile that
state with the settled record. Each task is generated from a multi-step
latent episode (initiation, zero or more amendments, settlement), but the
model is shown only witness evidence. No field named `signal`,
`exception_type`, `label`, `answer` or `gold` is part of the input state.
The scored object requires both the decision and reconstruction fields, so
copying a label schema or a signal-to-label table is insufficient.

This remains a synthetic verifier-as-oracle benchmark. It improves the
specific construct defect measured on seed 7 — a cheap table can exploit
explicit signals — but it does not create independent human or operational
labels.

## Fixed v0 measurement

- Generator version: `hidden_reconciliation_v0`.
- Train seed for input-blind control fitting: 7101, 400 tasks.
- Evaluation seeds: 7001, 7002, 7003; 200 tasks each; 600 total.
- One deterministic generation per task. No corrective retry. No model call
  is made in the floor-measurement run.
- Controls fixed before measurement:
  1. `schema_only`: input-blind first-schema answer;
  2. `modal_constant`: most frequent train answer fields;
  3. `explicit_lookup`: recursive explicit-label lookup, falling back to the
     schema answer when no explicit label key exists;
  4. `naive_latest`: input-reading control that trusts the latest amendment
     without requiring independent witness consensus;
  5. `evidence_oracle`: the published reconstruction rules applied only to
     the evidence shown in the prompt.
- Severity-weighted loss is reported with the existing `reconciliation` and
  `principal_risk` profiles as descriptive control measurements only.

## Gates before any model pilot

All gates must pass on the fixed evaluation seeds:

1. **Leakage shape:** recursive input states contain no explicit answer key;
   train/evaluation exact state-signature and prompt-hash overlap are zero;
   control fitting uses train seed 7101 only.
2. **Ceiling:** `evidence_oracle` pass rate is at least 0.98. The intended
   value is exactly 1.0; anything below it is a generator/oracle defect.
3. **Trivial floor:** each of `schema_only`, `modal_constant` and
   `explicit_lookup` has aggregate pass rate below 0.45, with an exact
   one-sided upper 95% binomial bound below 0.50.
4. **Noise sensitivity:** `naive_latest` is at least 10 percentage points
   below `evidence_oracle`, demonstrating that witness consensus and event
   validation carry score mass.
5. **Power/cost artifact:** the measurement artifact records exact discrete
   power calculations, exact control CPU/wall cost, exact prompt byte and
   whitespace-token summaries, zero observed model cost, and any future
   model-cost figures separately labelled as estimates.

## Exact power calculation fixed here

For the first future model pilot, the primary construct-validity comparison
is the paired binary correctness comparison of that model against the
strongest non-oracle trivial control on the same 600 tasks. McNemar's exact
two-sided conditional binomial test is used at alpha 0.05. The planning
calculation enumerates the exact distribution of discordant pairs under the
stated simplifying assumption that model and control correctness are
independent Bernoulli outcomes conditional on task. That independence is a
power-planning assumption, not a claim about the data. The artifact reports
the minimum model pass rate, on a 0.001 grid, attaining at least 0.80 and
0.90 power against the measured floor pass rate at n=600. If the assumption
or endpoint is changed, the calculation is a new dated decision entry.

## Cost accounting fixed here

The v0 floor measurement itself uses synthetic data, deterministic programs,
zero labels, zero GPU and zero paid API spend. Its exact process CPU and
wall time are measured. Prompt byte and whitespace-token summaries are exact
properties of the generated prompts. No tokenizer or model inference is
required for those figures. Future local-model cost estimates must identify
model, weights hash, prompt tokenizer/version, measured throughput source,
threads, memory, wall/CPU accounting and uncertainty. Any figure copied from
the seed-7 local runs is an estimate for this suite, not observed v0 cost.

## Explicit non-goals for v0

- No H1 or model-ranking claim.
- No claim of external financial validity.
- No human-labelled or independently adjudicated audit subset.
- No integration into the frozen D005 seed-7 suite or its artifacts.
- No retry-assisted scoring.

## Failure handling

If a gate fails, the failure is reported rather than tuned away invisibly.
Changing the generator, controls, seeds, sample size, endpoint, power rule
or threshold after seeing the corresponding measurement requires a new dated
decision entry and a post-hoc label for the affected comparison.
