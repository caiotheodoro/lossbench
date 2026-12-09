# Related-work head-to-head (offline, recorded workload only)

This experiment makes zero model calls. It re-scores the committed seed-7
completions under escalation and routing rules drawn from prior work. It is
post hoc demonstration evidence because the workload outcomes were already
public; it is not H1 evidence and not a new model measurement.

## Comparators and provenance

- **LossBench rule:** `lossbench.policy.escalation.should_escalate` with
  `expected_loss_guard=True`; threshold fitted on training folds only by
  `fit_escalation_threshold`.
- **Chow-style cost-blind reject option:** escalate when cross-fitted
  P(error) clears a threshold calibrated on training folds to the LossBench
  rule's training review load. Only the bibliographic record for Chow 1970
  was opened (DOI 10.1109/TIT.1970.1054406); the operational rule is the
  form stated in the paper draft. No code is copied.
- **Conformal risk control:** `get_lhat` copied with provenance header from
  `aangelopoulos/conformal-risk` commit
  `3eff946390a8f188b1e5ab700fce21a66a215e7c`, MIT license verified. Lambdas
  are escalation thresholds ordered from most escalation/lower error loss to
  least escalation/higher error loss. The controlled CRC loss is the monotone
  error-loss component; review cost is deliberately outside lambda selection
  and is priced by the common scorer afterwards. Alpha is swept as multiples
  of the profile's review cost; the matched point is the frontier point
  nearest the LossBench review load.
- **RouteLLM-style cost-only router:** decision form only. RouteLLM commit
  `0b64fdafe049e596a3f5657c219329f24af24198`, Apache-2.0 license verified.
  No checkpoint or hosted embedding/API path is used. The calibrated default
  is the natural error-probability-difference threshold 0.5; the strong-arm share it
  induces on training folds is the budget `b` reported in the result.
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

## Workloads

W1 is primary: qwen2.5-7b-instruct-q4_k_m and phi-4-mini-instruct-q4_k_m on
the committed 3,000-task seed-7 workload. W2 control-only output is not yet
claimed in this branch unless `results/h2h_seed7_control.json` carries
`status: complete`; the file is machine-readable either way.

## Regeneration

```bash
uv run python -m experiments.related_work_h2h.run
uv run python -m experiments.related_work_h2h.run --check
```

`--check` rebuilds deterministically in memory and compares the committed
JSON byte-for-byte.
