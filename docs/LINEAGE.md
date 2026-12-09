# Lineage and copied/comparator provenance

This file records code or decision rules inherited from upstream work. It is
not a complete bibliography; `docs/paper/lossbench-draft.md` carries the
scholarly references.

## conformal-risk

- Upstream: `https://github.com/aangelopoulos/conformal-risk`
- File copied: `core/get_lhat.py`
- Commit verified: `3eff946390a8f188b1e5ab700fce21a66a215e7c`
- License checked at copy time: MIT
- Local copy: `experiments/related_work_h2h/crc.py`
- Local adaptation: none to the five-line lambda-selection routine. LossBench
  constructs the monotone error-loss table and supplies the lambda grid and
  alpha. Review cost is priced by the shared scorer after lambda selection.
- Accessed: 2026-12-09

## RouteLLM

- Upstream: `https://github.com/lm-sys/RouteLLM`
- Routing entry point consulted: `routermodel.py`
- Commit verified: `0b64fdafe049e596a3f5657c219329f24af24198`
- License checked at copy time: Apache-2.0
- Local implementation: `experiments/related_work_h2h/routers.py`
- Local adaptation: no upstream code copied. The comparator keeps the
  threshold-on-a-strong-win-score routing rule with the calibrated default
  threshold 0.5, but replaces the preference-data router with a deterministic
  logistic score fitted from frozen recorded workload features. Model cost is
  intentionally held fixed so the comparison isolates the missing business-loss
  input rather than serving-cost estimation.

## Chow reject option

- Reference: C. K. Chow, "On optimum recognition error and reject tradeoff,"
  IEEE Transactions on Information Theory, 16(1):41-46, 1970.
- Local implementation: `experiments/related_work_h2h/run.py`, function
  `evaluate_escalation`, `reject` rule.
- Adaptation: a decision-time error-probability threshold matched to the
  LossBench arm's training review load. Its constant is one-half because review
  and error-cost magnitude are not part of the cost-blind comparator; pricing
  occurs only in the shared offline scorer.
