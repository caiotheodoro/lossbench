# LossBench — Architecture

Expected-loss evaluation and control for agents that touch money.

This document is the complete technical reference: system diagram, data flows,
module map, contracts, and deployment modes. Design rationale lives in
`docs/superpowers/specs/2026-08-14-regretbench-design.md`; the staged build plan
and status log live in `docs/IMPLEMENTATION.md`.

## 1. System overview

LossBench is one project with two halves sharing one trajectory contract.

- **Evaluation half (the benchmark)**: seeded task generators with an
  input-blind verifier-as-oracle admission check (internal deterministic
  self-verification, not independently implemented or externally supplied
  labels), outcome-verified pass@k/pass^k scoring, severity-weighted loss,
  calibration, cost-sensitivity analysis, and the frontier report. TPS and
  false-success detection are implemented scoring
  components for recorded trajectories/claim-then-verify adapters; the committed
  flagship benchmark artifact carries no TPS measurement and marks false success
  as not applicable to its self-verifying harness. Hugging Face packaging exists,
  but no live external dataset/leaderboard artifact is claimed.
- **Control half (the control plane)**: record -> calibrate -> decide ->
  escalate -> replay. Library, CLI, HTTP service, and harness adapters
  (LangGraph middleware, dsh plugin bridge) that consume and produce the same
  `DecisionEvent` contract.

```mermaid
flowchart TB
    subgraph BENCH[Evaluation half]
        GEN[Task generators<br/>reconciliation / payment_repair / settlement]
        VER[Input-blind verifier-as-oracle<br/>100% generator/verifier agreement]
        EVAL[Eval harness<br/>trajectories, pass^k]
        SCORE[Benchmark scoring<br/>loss / pass^k / calibration]
        SENS[Cost-sensitivity<br/>rankings vs K ratios]
        REP[Frontier report]
        HF[(HF packaging<br/>not currently published)]
        GEN --> VER
        GEN --> EVAL
        EVAL --> SCORE
        SCORE --> SENS --> REP
        EVAL --> REP
        REP --> HF
    end

    subgraph CONTROL[Control half]
        REC[Recorder<br/>OTel spans / library proxy]
        LEDGER[(Audit ledger<br/>Postgres/DuckDB, hash-chained)]
        FEAT[Risk features]
        CAL[Calibration<br/>scipy + scikit-learn]
        POLICY[Policy engine<br/>Rego/JSON bundles]
        DECIDE{Decision point<br/>allow/route/verify/<br/>abstain/escalate/deny}
        HITL[Review service<br/>LangGraph interrupt / Temporal]
        REPLAY[Replay lab<br/>counterfactual simulator]
        REC --> LEDGER
        LEDGER --> FEAT --> CAL
        CAL --> POLICY --> DECIDE
        DECIDE --> HITL
        LEDGER --> REPLAY
        REPLAY --> REP
    end

    DECIDE -. runtime policy .-> CONTROL
    EVAL -. reference policies .-> POLICY
    LEDGER -. recorded workload .-> REPLAY
```

## 2. The metric (one paragraph)

`K(σ)` is the business cost of a failure at severity σ, from a versioned
`CostProfile` whose registry inputs carry machine-readable extraction
provenance; context-only sources and owner assumptions are not direct numeric
extraction. The severity band is therefore a construct, not a
cosmetic label: frozen finance-v1 loss uses stored `task.severity`; settlement
also has a state-derived `exposure_class`; and the cost profiles apply no
additional exposure or amount multiplier. The exact distinction, generated
mismatch evidence, the forward rule rationale, and D037 are in
`docs/SEVERITY.md`; the exact frozen forward schema is
`docs/LOSS-SEVERITY-V1.md` / `src/lossbench/severity_v1.py` under D042. Every
decision has calibrated risk `p̂` and total cost:

```
TotalLoss(π, τ) = Σ_t [ K(σ_t)·1[error at t]   (unreviewed errors only)
                     + escalate_cost·1[escalated at t]
                     + judge_cost·1[judge invoked]
                     + price(model_m(t)) ]
```

The control decision is Bayes-optimal: route to the model minimizing
`p̂·K + price`, escalate when expected avoided loss exceeds review cost. The
flat-cost theorem (H0) is an executable test: when K is flat, loss ranking
equals accuracy ranking — everyone's current scoreboard is the flat-K special
case.

## 3. Data flows

### 3.1 Benchmark flow (offline, deterministic)

```mermaid
sequenceDiagram
    participant G as generate_suite(domain, seed)
    participant V as domain verifier
    participant H as EvalHarness
    participant C as ResponseCache
    participant S as Scoring engine
    participant R as Frontier report
    G->>G: draw task (seeded RNG)
    G->>V: verify candidate outcome
    V-->>G: reject / accept (bounded retries)
    G->>H: Task list (byte-identical per seed)
    H->>C: cache_key(model, prompt_hash, seed)
    C-->>H: hit ? reuse : runner.decide(...)
    H->>S: TrialResult list
    S->>S: pass@k, pass^k, loss, calibration (false_success_rate n/a: self-verifying harness)
    S->>R: losses + sensitivities + calibration
    R->>R: markdown / HTML, honest limits
```

### 3.2 Control flow (online, policy-driven)

```mermaid
sequenceDiagram
    participant A as Agent (any harness)
    participant M as LossGuardMiddleware / dsh bridge
    participant E as PolicyEngine
    participant L as AuditLedger
    participant H as ReviewService
    A->>M: model call / tool call
    M->>E: DecisionRequest
    E-->>M: ALLOW / ROUTE / VERIFY / ABSTAIN / ESCALATE / DENY
    M->>L: DecisionEvent (append-only, hash-chained)
    alt ESCALATE
        M->>H: ReviewRequest (SLA, evidence)
        H-->>M: APPROVE / REJECT / AMEND
        H->>L: REVIEW_RESOLVED event
    end
    L->>L: verify() recomputes chain (stored-edit detection)
```

### 3.3 Replay flow (offline counterfactual, zero LLM calls)

```text
recorded DecisionEvents (ledger / JSONL)
        |
        v
ReplayLab.simulate(events, policy, new_threshold)
        |  deterministic re-decision of every event
        v
ReplayOutcome { before_loss, after_loss,
                before_review_load, after_review_load,
                total_before, total_after, per_case_diff }
```

The flagship demo: "re-run last month under a different risk policy" — flip a
threshold, replay the recorded workload, read the counterfactual cost. Replay
preflights severity before pricing: an absent severity key keeps the documented
LOW default, while a present malformed or explicit-null value fails closed. Its
zero missed-review default is a scenario assumption, and `review_miss_rate` is
a bounded sensitivity input, not measured human-review effectiveness.

## 4. Module map

| Package | Module | Responsibility |
|---|---|---|
| `lossbench.schema` | `schema.py` | Contract registry: `DecisionEvent`, `Task`, `DecisionRequest/Response`, `CostProfile`, `PolicyBundle`, `Severity`, `DecisionKind` |
| `lossbench.severity_v1` | `severity_v1.py` | Frozen `lossbench.loss-severity.v1` construct schema, exact forward mappings, and legacy-evidence provenance boundary |
| `lossbench.economic` | `economic.py` | Shared finite nonnegative money/loss scalar validation used at economic ingress boundaries |
| `lossbench.decision` | `decision.py` | Bayes core: `bayes_route`, `escalate_iff`, `expected_escalation_gain` |
| `lossbench.metrics` | `loss.py`, `coverage.py`, `calibration.py`, `deferral.py`, `sensitivity.py`, `severity_construct.py` | Pure loss math, risk-coverage curves, ECE/Brier, escalation quality, cost-sensitivity/ranking-stability, stored-completion severity-construct sensitivity |
| `lossbench.costs` | `registry.py`, `registry_data.py`, `provenance.py`, `profiles/*.yaml`, `data/registry.yaml`, `data/source_extractions.yaml` | Versioned cost profiles, registry inputs, and strict offline extraction-provenance validation; strict custom YAML loading |
| `lossbench.extensions` | `extensions.py` | Explicit in-process registry for third-party domains, verifier dispatch names and model-runner kinds; custom verifier dispatch is bridged through a process-local synthetic module outside the frozen harness closure, while shipped finance-v1 verifier names keep the frozen lazy-import path unless explicitly replaced |
| `lossbench.generate` | `reconciliation.py`, `payment_repair.py`, `settlement.py`, `taxonomy.py` | Seeded generators with verifier-as-oracle, task signatures |
| `lossbench.contamination` | `monitor.py` | exact, answer-inclusive/content, gold-independent input, and digit-masked template signatures; historical certificate meanings are preserved while input overlap is reported explicitly |
| `lossbench.cache` | `store.py` | Byte-identical response cache (DuckDB), hit-rate accounting |
| `lossbench.calibrate` | `methods.py`, `pipeline.py` | Temperature/Platt/isotonic calibration; ledger-label -> policy fitting |
| `lossbench.features` | `extract.py` | Risk feature extraction (per-event + trajectory aggregates) |
| `lossbench.policy` | `bundle.py`, `engine.py`, `fit.py`, `severity.py` | YAML policy loading, decision engine (5-rule precedence), threshold fitting, replay severity key-presence contract |
| `lossbench.run` | `pricing.py` | Paid-run price parsing, source/date provenance, token-cost schema admission checks, and finite nonnegative price validation; endpoint token spend is distinct from operational loss |
| `lossbench.runners` | `base.py`, `stub.py`, `openai_compat.py`, `register.py`, `baselines.py`, `budget.py` | Model runner protocol; stub; OpenAI-compatible; unpriced placeholder baseline registry; fail-closed paid-run spend ceiling accounting |
| `lossbench.record` | `recorder.py`, `proxy.py` | OTel span recorder, event_from_trace, OpenAI-compatible proxy |
| `lossbench.cli` | `main.py`, `commands.py` | `lossbench` CLI: metrics, costs, decide, simulate, version |
| `lossbench.ledger` | `store.py` | Append-only audit ledger with SHA-256 hash chain and stored-edit verification; truncation/full rewrite requires an external anchor not implemented here |
| `lossbench.scoring` | `tps.py`, `passk.py`, `false_success.py` | Trajectory Proper Score; outcome-verified pass@k/pass^k; false-success rate (claim-then-verify adapters only — n/a for the self-verifying harness) |
| `lossbench.eval` | `harness.py` | Agent-mode evaluation harness with caching and domain verifier dispatch |
| `lossbench.replay` | `simulator.py` | Counterfactual policy replay (deterministic, no LLM calls), fail-closed malformed-severity handling, finite loss inputs, explicit review-miss scenario input |
| `lossbench.hitl` | `review.py` | Review requests/resolutions backed by the ledger |
| `lossbench.adapters` | `langgraph.py`, `dsh/plugin.py` | LangGraph middleware; dsh plugin bridge + manifest |
| `lossbench.report` | `generator.py`, `templates.py`, `frontier.py` | Markdown/HTML report rendering; frontier report assembly |
| `lossbench.server` | `app.py`, `auth.py`, `store.py` | Multitenant FastAPI decision service with constructor-injected bearer authentication and tenant authorization |
| `lossbench.util` | `canonical.py`, `determinism.py`, `yaml_config.py` | Canonical JSON, hashing, seed policy, fail-closed YAML model loading |
| `packaging/hf` | `exporter.py`, `eval.yaml` | HF Community Evals registration + dataset card packaging |
| `packaging/dsh` | `plugin.manifest.json` | dsh plugin manifest template |

## 5. Contract registry (stable interfaces)

| Type | Purpose | Key fields |
|---|---|---|
| `DecisionEvent` | Append-only record of one decision point | `event_id`, `trace_id`, `trajectory_id`, `tenant_id`, `prompt_hash`, `model_id`, `calibrated_probability`, `expected_loss`, `decision`, `policy_id`, `cost_model_id`, `token_usage`, costs, `evidence_hash` |
| `Task` | Benchmark task; must pass its domain verifier | `id`, `domain`, `prompt`, `initial_state`, `gold`, `severity`, `verifier`, `cost_model_ref`, `signature` |
| `DecisionRequest/Response` | Policy point I/O | request: `tenant_id`, `task_type`, `proposed_action`, `risk_features`, `available_models`; response: `decision`, `selected_model`, `requires_human`, `expected_loss` |
| `CostProfile` | Versioned `K(σ)` with source/provenance metadata | `severity_costs[LOW..CRITICAL]`, `escalate_cost`, `judge_cost`, `sources` |
| `PolicyBundle` | Versioned policy | `escalation_threshold`, `model_tiers`, `allowlist`, `deny`, `spend_cap` |

Conventions (ratified):

- Severity of an event lives in `observed_outcome["severity"]` (risk_features
  is float-typed by contract). No severity key is the documented LOW default;
  a present malformed, empty, non-string, explicit-null, or unknown severity is
  invalid rather than silently LOW.
- The canonical calibrated-risk key in `risk_features` is `calibrated_p`.
- Judge cost is subtracted only when conditionally invoked; unconditional
  judge cost cancels in policy comparisons.
- Policy logic lives ONLY in `PolicyEngine`; the CLI and adapters delegate.

**`calibrated_probability` is P(error).** `DecisionEvent.calibrated_probability`
and `risk_features["calibrated_p"]` both mean the probability that the decision
is wrong, in `[0, 1]`. Every consumer reads it that way: `ReplayLab` escalates
when it is `>=` the threshold, `PolicyEngine` multiplies it by `K(severity)`,
the trajectory score uses `q = 1 - p`. The eval harness is the one producer
that starts from a model's stated confidence (P(correct)); it stores
`1 - confidence` in the field and keeps the raw statement in
`observed_outcome["confidence"]`. When the model states no usable confidence
the field is `None` and `observed_outcome["confidence_source"]` is
`"fallback"`; nothing is derived from whether the answer was right. `None`
means unknown, not zero: the policy engine escalates HIGH and CRITICAL cases
with unknown risk, and ECE is reported as not measured.

The same rule holds outside the harness, through one helper
(`schema.p_error_or_none`: a finite number in `[0, 1]`, otherwise `None`):

- `features.extract` publishes the field as `p_error` (it was named
  `confidence`); a missing estimate is `None` in the feature dicts, NaN in
  `feature_matrix`, counted in `p_error_missing_count`, and left out of the
  mean / max / std.
- `ReplayLab` applies the engine's unknown-risk rule: a HIGH or CRITICAL
  event with no estimate is escalated at any threshold, a LOW or MEDIUM one
  is not.
- The LangGraph and dsh adapters omit `calibrated_p` when the caller gives no
  usable value, and record `None`. The LangGraph adapter records the P(error)
  it sent to the engine, not `DecisionResponse.confidence`.
- `DriftMonitor` runs KS and realized ECE over events that carry an estimate
  and reports the change in the share that do not as `calibrated_p_missing`.

## 6. Cost model flow

```text
data/registry.yaml + data/source_extractions.yaml
(cost anchors plus explicit extraction/context/assumption provenance)
        |
        v
registry_data.py -> profile_from_registry(event_type, scale)
        |
        v
profiles/*.yaml (flat, reconciliation, principal_risk, review_heavy)
        |
        v
CostProfile -> metrics (loss, coverage, sensitivity) -> DecisionEngine
        |
        v
cost-sensitivity curves: conclusions shown ACROSS a K range (never one K)
```

## 7. Deployment modes

| Mode | Surface | When |
|---|---|---|
| Embedded | `PolicyEngine` + `LossGuardMiddleware` in-process | Inside LangGraph/Deep Agents apps |
| CLI | `lossbench costs/decide/metrics/simulate/version` | Inspect cost profiles, decide one request, compute stream metrics, and simulate a recorded JSONL workload; no `lossbench record`, `evaluate`, `report`, or `proxy` command exists |
| Capture | `TrajectoryRecorder` / `event_from_trace` / `run_proxy` (OpenAI-compatible library function) | Library-assisted recording and OpenAI-compatible call capture; not a zero-code CLI proxy |
| Service | FastAPI `/v1/decide`, `/v1/tenants/{id}/...` | Multitenant, policy-isolated decisioning behind constructor-injected bearer authentication and tenant authorization; local reference boundary only |
| Plugin | `lossbench-dsh` bridge + manifest | DeepSeek Harness (via JS shim -> HTTP bridge) |
| Review | `ReviewService` on the audit ledger | HITL with SLA, durable, audit-able |

## 8. Reproducibility & integrity

- Seeded generation; same seed => byte-identical suites (tested per domain).
- Canonical JSON + SHA-256 everywhere (evidence, prompts, inputs, chain).
- Contamination monitor: overlap 0 on clean, 1.0 detection on injected leaks.
- Hash-chained audit ledger with stored-edit verification (`verify()`); truncation or full rewrite is not detected without an external head anchor.
- Policy-only counterfactuals: deterministic, zero LLM calls.
- Paired seeded trials; per-seed envelopes; honest-limits sections.
- H0 theorem test (flat K => loss ranking == accuracy ranking) is executable.

## 9. Known gaps (tracked in IMPLEMENTATION.md)

- P2.9 Drift monitor (design C4: loss-distribution drift + online
  recalibration triggers) — specced in the design, not yet built.
- Buzz collaboration projection (design spec §10.5) — optional, week-11+,
  outbox + verified resolution callback.
- P3 release artifacts: leaderboard Space, interactive demo, model
  fine-tune runs, blog post, arXiv paper.
