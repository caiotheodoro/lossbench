# Related-work head-to-head (offline, recorded workload only)

This experiment makes zero model calls. It re-scores the committed seed-7
completions under escalation and routing rules drawn from prior work. It is
post hoc demonstration evidence because the workload outcomes were already
public; it is not H1 evidence and not a new model measurement.

## Comparators and provenance

- **LossBench rule:** `lossbench.policy.escalation.should_escalate` with
  `expected_loss_guard=True`; threshold fitted on training folds only by
  `fit_predicted_guard`, the local predicted-band adaptation documented in
  `run.py`. The frozen control helper cannot be reused unchanged because it
  fits the unguarded predicate.
- **Chow-style cost-blind reject option:** escalate when cross-fitted
  P(error) is in the top k on each held-out fold, where k is the number of
  cases the LossBench rule escalates there. This is a matched realised-review-
  budget reject rule; the ordering uses only decision-time probabilities. Only the bibliographic record for Chow 1970
  was opened (DOI 10.1109/TIT.1970.1054406); the operational rule is the
  form stated in the paper draft. No code is copied.
- **Conformal risk control:** `get_lhat` copied with provenance header from
  `aangelopoulos/conformal-risk` commit
  `3eff946390a8f188b1e5ab700fce21a66a215e7c`, MIT license verified. Lambdas
  are escalation thresholds ordered from most escalation/lower error loss to
  least escalation/higher error loss. The controlled CRC loss is the monotone
  error-loss component; review cost is deliberately outside lambda selection
  and is priced by the common scorer afterwards. Alpha is swept as multiples
  of the profile's review cost (0.5, 1, 2, 5, 10, 25, 50 and 100), wide
  enough to cross finite-sample B/(n+1) conservatism in high-critical-cost
  profiles; the matched point is the frontier point nearest the LossBench
  review load.
- **RouteLLM-style cost-only router (W1 only):** decision form only. RouteLLM commit
  `0b64fdafe049e596a3f5657c219329f24af24198`, Apache-2.0 license verified.
  No checkpoint or hosted embedding/API path is used. The calibrated default
  is the error-probability-difference threshold 0.5; the strong-arm share
  it induces on training folds is the budget `b` reported in the result. The
  loss-aware and random routers are held to the cost-only router's exact
  held-out strong-call count per fold.
- **Floors:** never escalate, always escalate, deterministic random review
  or routing at the matched share.

## Decision-time inputs and gold-leak boundary

Primary severity seen by every policy is the severity band implied by the
arm's own predicted class. Gold severity is used only to price realised
errors after the decision. Malformed or missing predictions are treated as
the arm having no valid predicted class; their predicted band is CRITICAL,
the conservative unknown-action band. This handling was fixed here before
the result generator was run. A gold-severity variant is reported only as a
labelled leak sensitivity, never as the headline.

## Matched-load and budget exactness

Review load and strong-arm budget are exact up to integer k. k is computed
from decision-time escalation/routing choices on each held-out fold, never
from gold outcomes. Risk models and the LossBench threshold are fitted on
training folds; router calibration uses the inner training-fold probabilities
for the same outer fold, never the concatenated outer out-of-fold vector
(rows in that vector were held out in a different fold). The comparator's
top-k operation is budget enforcement, not label fitting. Random comparators
choose exactly k deterministic seeded rows.

## Workloads

W1 is primary: qwen2.5-7b-instruct-q4_k_m and phi-4-mini-instruct-q4_k_m on
the committed 3,000-task seed-7 workload. Only W1 carries the fixed-budget
routing comparison because the issue protocol explicitly labels routing arms
"W1 only".

W2 is control-only and escalation-only: the D003 trained-local classifier
arms (`tfidf_lr`, `flat_tree`) rebuilt on the same seed-7 suite with the
frozen helpers in `experiments/h1_control/run.py` (train seed 101, zero model
calls), run through the same cross-fitted risk protocol and matched-load
escalation comparators. No W2 routing surface is run, reported, or claimed;
adding one would be an unauthorized protocol expansion, not a harmless extra
control. Every W2 escalation number is control-only evidence about the
measurement path and comparator behaviour; the classifier arms say nothing
about language models, and W2 is not H1 evidence.
`results/h2h_seed7_control.json` is therefore deliberately marked
`status: incomplete_control_only`: it is a non-protocol partial control
artifact, complete only for its escalation-control surface and incomplete as
a head-to-head comparison surface. For W2 the severity band the policy sees
is the train-seed band of the arm's predicted class, exactly as the frozen
control defines decision-time severity.

## Numerical portability boundary

The artifact does **not** claim that sklearn/liblinear training is bit-for-bit
portable across operating systems, CPU libraries, or floating-point
implementations. The exactness boundary is explicit instead: every binary
P(error) returned by `predict_proba` or `cross_val_predict` is converted from
its exact binary floating-point value through `Decimal` and rounded onto a
fixed millionths grid before any escalation threshold, ranking, CRC lambda,
routing decision, or JSON serialization can consume it. W2 classifier
confidences are put on the same grid, and class ties inside a 1e-12 top-probability
band are resolved by fixed class order rather than platform noise. Exact
half-grid risk outputs, non-finite probabilities, and outputs within 1e-12 of
a rounding boundary fail closed with `NumericalPortabilityError`; the runner
must not emit whichever bytes a platform happened to produce.

This is not hard-coding: every run refits the sklearn pipelines and recomputes
the comparison. It is also not a proof that every possible platform computes
the same pre-quantization value. It is the portability contract for the
supported Ubuntu/macOS CI environment: platform noise below the guard is
absorbed at the canonical boundary, and a value falling inside the guard fails
loudly. The guard cannot prove an upper bound on sklearn platform noise; byte
exactness therefore remains a CI-enforced supported-platform contract rather
than a mathematical claim about liblinear itself.

## Regeneration

```bash
uv run python -m experiments.related_work_h2h.run
uv run python -m experiments.related_work_h2h.run --check
```

`--check` rebuilds deterministically in memory and compares the committed
JSON byte-for-byte.
