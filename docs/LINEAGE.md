# Lineage and copied/comparator provenance

This file records code or decision rules inherited from upstream work. It is
not a complete bibliography; `docs/paper/lossbench-draft.md` carries the
scholarly references.

| Idea | Predates LossBench (source opened) | LossBench adds |
|---|---|---|
| Reject option / selective prediction | Chow 1970 (bibliographic record; publisher text unavailable) | review priced per case and errors priced per severity band, in one replayable policy |
| Conformal risk control | Angelopoulos et al. 2022, arXiv:2208.02814; code commit `3eff946390a8f188b1e5ab700fce21a66a215e7c` | used as a comparator; LossBench does not claim a distribution-free guarantee |
| Learning to defer | Mozannar & Sontag 2020, arXiv:2006.01862 | not reproduced; named as prior. LossBench prices review and unreviewed errors in a replayable policy rather than learning a deferral loss jointly with a predictor |
| Cost-quality routing | Ong et al. 2024 (RouteLLM), arXiv:2406.18665; code commit `0b64fdafe049e596a3f5657c219329f24af24198` | prices the routed mistake, not only the call |
| Reliability over trials | Yao et al. 2024 (tau-bench pass^k), arXiv:2406.12045 | pass^k kept; loss added beside it |
| Cost-weighted ranking disagreement | Madeyski, Kitchenham, Shepperd 2025 (WMCC, arXiv:2511.12635): MCC and WMCC pick different best LLMs in 55% of evaluable reanalysis studies | the same question, asked of multi-step agent decisions with versioned cost profiles |

The sections below give the copied/comparator provenance in more detail.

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
  threshold 0.5, but replaces the preference-data router with an exact-rational
  naive-Bayes risk score fitted from frozen recorded workload features. Model cost is
  intentionally held fixed so the comparison isolates the missing business-loss
  input rather than serving-cost estimation.

## Frozen trained-local control inputs

- Local artifact: `experiments/related_work_h2h/results/w2_d003_frozen_inputs.json`
- Source protocol: `experiments/h1_control/run.py`, frozen D003 trained-local
  classifier helpers.
- Status: pre-measurement control inputs, not upstream evidence and not model
  evidence. The rows are sklearn classifier outputs frozen before the H2H
  artifact was finalized because liblinear training is not a portable exact
  reproduction boundary. Artifact reproduction validates the committed rows
  against regenerated seed-7 task identity and never refits those classifiers.
- One-time authoring command: `uv run python -m experiments.related_work_h2h.freeze_w2_inputs`.
  That command is input authoring, not reproduction, and is not part of the
  checked regeneration path.

## Chow reject option

- Reference: C. K. Chow, "On optimum recognition error and reject tradeoff,"
  IEEE Transactions on Information Theory, 16(1):41-46, 1970.
- Local implementation: `experiments/related_work_h2h/run.py`, function
  `evaluate_escalation`, `reject` rule.
- Adaptation: a decision-time error-probability threshold matched to the
  LossBench arm's training review load. Its constant is one-half because review
  and error-cost magnitude are not part of the cost-blind comparator; pricing
  occurs only in the shared offline scorer.

## Learning to defer

- Reference: H. Mozannar and D. Sontag, "Consistent Estimators for Learning to
  Defer to an Expert," ICML 2020, arXiv:2006.01862.
- Predates LossBench: deferral to an expert as a structured action with
  consistent surrogate estimators.
- What LossBench adds: nothing algorithmic — this repo does not reproduce or
  run learning-to-defer. It is named here as prior art. LossBench's addition
  relative to it is that review is priced per case and unreviewed errors are
  priced per severity band in one replayable policy, rather than a deferral
  loss learned jointly with a predictor.
- Not run locally: the method needs a trained predictor plus expert-decision
  samples; neither exists in this repository.

## tau-bench pass^k

- Reference: S. Yao, N. Shinn, P. Razavi, and K. Narasimhan, "tau-bench: A
  Benchmark for Tool-Agent-User Interaction in Real-World Domains," 2024,
  arXiv:2406.12045. Upstream: `https://github.com/sierra-research/tau-bench`,
  MIT license per the repository page.
- Predates LossBench: reliability-over-trials measurement of agents, with
  pass^k as the headline reliability statistic, and state-based verification
  of tool-agent-user interaction.
- What LossBench adds: pass^k is kept as a reliability statistic; LossBench
  adds realised loss beside it, pricing each failed task by severity band
  instead of scoring success as binary. The optional re-scoring of tau-bench's
  archived historical trajectories under a LossBench cost profile (issue #52,
  section 4) was not run: pricing those failures needs a per-task dollar
  mapping written down before the re-score, and the primary head-to-head is
  the demonstration this branch ships.

## WMCC cost-weighted ranking disagreement

- Reference: L. Madeyski, B. Kitchenham, and M. Shepperd, "LLM4SCREENLIT:
  Recommendations on assessing the performance of large language models for
  screening literature in systematic reviews" (introduces the Weighted
  Matthews Correlation Coefficient, WMCC), arXiv:2511.12635, 2025.
- Predates LossBench: the observation that accuracy-optimal (MCC) and
  cost-weighted (WMCC) rankings pick different best LLMs in 55% of evaluable
  reanalysis studies, in systematic-review screening.
- What LossBench adds: the same question asked of multi-step agent decisions
  with versioned cost profiles — the routing comparison in
  `experiments/related_work_h2h/` prices the routed mistake, not only the
  call, and makes the accuracy/cost ranking divergence measurable on agent
  workloads rather than document screening.
