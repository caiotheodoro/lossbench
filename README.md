<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/mark-dark.svg">
    <img src="docs/assets/mark-light.svg" alt="" width="48" height="72" align="absmiddle">
  </picture>
  &nbsp;LossBench
</h1>

<p align="center"><strong>Expected-loss evaluation and control for agents that touch money.</strong></p>

<p align="center">
  <a href="https://github.com/caiotheodoro/lossbench/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/caiotheodoro/lossbench/ci.yml?branch=main&amp;label=CI&amp;style=flat-square&amp;labelColor=111111" alt="CI workflow status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-666660?style=flat-square&amp;labelColor=111111" alt="license: Apache 2.0"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.11%2B-666660?style=flat-square&amp;labelColor=111111" alt="python 3.11 or newer"></a>
</p>

<p align="center"><a href="#quick-start"><strong>Quick start</strong></a> · <a href="#results">Results</a> · <a href="#limits">Limits</a> · <a href="#architecture--docs">Docs</a></p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
    <img src="docs/assets/hero-light.svg" alt="Four blocks of eight squares joined by equals signs: a tall green column labelled rare, severe, then two by four, four by two, and a flat row labelled frequent, mild. The same expected loss in four shapes." width="880">
  </picture>
</p>

Expected loss is the probability of an error times the cost of its severity.
A rare, severe error and a frequent, mild one can carry the same expected loss.
A pass rate counts each of them as one error.

The hypothesis under test is that accuracy and token cost are the wrong
objectives for production agents, and that expected operational loss —
severity-weighted, calibrated, auditable — is the useful objective. LossBench
is the open benchmark built to test that hypothesis and the control plane that
acts on it, with the same trajectory contracts on both sides. The first
pre-registered real-model measurement did **not** observe the hypothesized
accuracy/loss divergence; see the H1 status below before citing the claim.

- **Evaluation half**: seeded finance back-office benchmarks (reconciliation,
  payment repair, settlement risk) with input-blind verifier-as-oracle ground
  truth (internal deterministic self-verification, not independently implemented
  or externally supplied labels), severity-weighted loss, cost-sensitivity
  analysis, and outcome-verified
  pass@k/pass^k scoring. Trajectory Proper Score and false-success detection are
  implemented control-plane/adapter components, not measurements in the
  committed flagship benchmark artifact; false success is structurally not
  applicable to that self-verifying harness.
- **Control half**: record -> calibrate -> decide -> escalate -> replay.
  Library, CLI, HTTP service, LangGraph middleware, and DeepSeek Harness
  plugin bridge, all over an append-only, hash-chained audit ledger.

Control-plane qualification: in the committed offline seed-7 workload, loss-aware routing is worse
than cost-only routing under all three tested profiles (`loss_aware_beats_cost_only` is false for
reconciliation, principal-risk, and USD back-office). That is workload-specific offline evidence,
not live routing evidence, not broad superiority evidence, and not evidence that loss-aware routing
cannot help under another workload.

> [!WARNING]
> Not for production use. Tenant HTTP surfaces now fail closed unless the app
> uses constructor-injected bearer authentication and receives a valid credential
> for the requested tenant; health is public by default unless configured
> otherwise. That is only a local reference boundary correction: the ledger
> detects a naive edit but not a truncation or a full rewrite, and nothing is
> redacted. See [SECURITY.md](SECURITY.md).

## Results

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig-pass-rate-dark.svg">
    <img src="docs/assets/fig-pass-rate-light.svg" alt="Bar chart of pass rate on the seed-7 suite for two local models and three arms that call no model. The figures are the ones in the table below." width="720">
  </picture>
</p>

Pass rate on the seed-7 suite, single shot, one generation per task. Every number is read from
`artifacts/2026-12-05T003713-openai_compat-seed7-steps1/h1_validity.json` by `python3 scripts/make_readme_figure.py`.

| Arm | Calls a model | Pass | Reconciliation loss | Principal-risk loss |
|---|---|---|---|---|
| rule oracle | no | 1.0000 | 0.0 | 0.0 |
| cheap lookup | no | 0.7350 | 3,277.6 | 303,393.0 |
| phi-4-mini | yes | 0.6890 | 2,890.8 | 245,544.0 |
| qwen2.5-7b | yes | 0.6467 | 3,465.4 | 303,397.0 |
| modal constant | no | 0.2477 | 23,474.8 | 31,617,079.0 |

The cheap lookup passes **0.7350**, above phi-4-mini **0.6890** and qwen2.5-7b **0.6467**.
Those published model pass values depend on the existing extraction-lenient parser and are not raw strict-JSON compliance: all 3,000 Phi stored completions are Markdown-fenced and bare strict JSON parses 0/3,000 of them;
all 3,000 Qwen stored completions are bare JSON. The committed validity annex's strict and lenient
pass/fail readings nevertheless agree exactly on this run (`format_robust` is true and no format-only
rescues exist); that agreement does not make the raw Phi texts strict JSON.

The canonical parser-sensitivity documentation,
`derived-artifacts/output-contract-sensitivity-seed7/output_contract_sensitivity.md` and its machine
source `derived-artifacts/output-contract-sensitivity-seed7/output_contract_sensitivity.json`, is
zero-inference documentation over the stored logical decoded completion texts, not endpoint bytes and
not a measurement. It labels both seed-7 model rows immutable `legacy_understamped_replay` evidence
with `pass1_eligible` false and `headline_eligible` false; that labeling does not erase, replace, or
regrade the committed historical H1 verdict **`not_observed`**. Under the post hoc
`raw_exact_whole_text_json_v1_posthoc` reading, Phi parses and admits 0 of its 3,000 stored logical
texts, with `unschema_verifier_correct` count 0 and rate 0.0; Qwen parses and admits 3,000 of its
3,000 stored logical texts, with `unschema_verifier_correct` count 1,940 and rate 0.6466666666666666.
Those are verifier-correctness consequences over stored logical text under that post hoc reading, not
current-regime `pass@1`, not raw endpoint-byte behavior, and not model-capability evidence. For either
post hoc strict reading, the Phi count of 0 does not strictly exceed the committed modal-floor pass
count of 743, so the artifact emits only `diagnostic_ineligible_at_modal_floor_no_h1_test`: no H1
test, verdict, rescue, bootstrap, interval, p-value, statistical reanalysis, or regrade occurred, and
the only actual H1 result remains the copied historical **`not_observed`** verdict. The cheap lookup
already passes above both model arms; the eval split prices 309 CRITICAL tasks in theory, yet both
committed model arms have zero CRITICAL errors in the stored-outcome replay, so the CRITICAL
error-loss tail is unexercised rather than validated. None of this is new inference, endpoint-byte
custody, robustness, paraphrase, or adversarial evidence, current-regime `pass@1` or headline
evidence, proof that either model generally can or cannot emit valid JSON, or a justification for
retry, repair, schema recovery, parser replacement, or output-admission integration.

The lookup table has no parameters and passes more tasks than either model. Of the
two models, the more accurate one also has the lower loss under both cost profiles,
so the pre-registered verdict is **`not_observed`**. The loss ranking did not diverge
from the accuracy ranking.

`rule oracle` applies the published domain rules to the prompt and is the ceiling.
`modal constant` never reads the input and is the chance floor. `cheap lookup` is the
validity annex's comparator and not a reference arm of the run.

Not measured: any stronger model, or a second suite seed. The full status of the
claim follows.

Control-plane result boundary: on the same stored seed-7 workload, the offline related-work
head-to-head finds loss-aware routing worse than cost-only routing under all three tested profiles.
That result is workload-specific offline evidence, not live routing evidence, broad superiority
evidence, or evidence that loss-aware routing cannot help under another workload.

## The core claim (tested once on two local models; not observed)

> Severity-weighted expected loss over agent trajectories ranks models and
> policies differently from accuracy — and the divergence grows with cost
> asymmetry. When severity is flat, loss ranking reduces to accuracy ranking
> (an executable theorem test). Cost models are versioned, swappable inputs
> with explicit extraction provenance; every conclusion is shown across a K range.

Status: the flat-cost half (H0) is an identity and is tested. The divergence
half (H1) has one pre-registered real-model measurement: two small quantised
local open-weight models, one suite seed, one generation per task. The verdict
is **`not_observed`** (supported 0, not observed 1): under the frozen
finance-v1 severity assignment, the more accurate arm was also lower-loss under
both cost profiles, and a lookup table with no parameters passed more tasks
than either model. This negative measurement is conditional on loss using the
stored `task.severity` labels. A deterministic post hoc re-score of the same
stored completions, generated in
`derived-artifacts/severity-construct-seed7/severity_construct.json` and rendered in
`derived-artifacts/severity-construct-seed7/severity_construct.md`, shows that aligning settlement loss severity to the
state-derived `exposure_class` reverses the pair's loss ordering under both H1
cost profiles. That sensitivity is published beside H1 as construct fragility;
it is not new inference, not a new H1 verdict, and not evidence that H1 is true.
A constructed positive control shows the instrument detects a rank flip when
one is built in (`tests/test_bootstrap.py`). See `docs/SEVERITY.md`,
`docs/CLAIMS.md` and `docs/DECISIONS.md` D016/D037.

### Who uses this answer

A payments-operations or reconciliation team that must choose which model,
or which rule, works its exception queue. H1 decides how they should choose:
by pass rate, or by expected loss. If the two orders disagree and the team
picks by pass rate, the cost is the loss gap between the two picks. On the
seed-7 suite that gap is $74,767.83 per 1,000 tasks (95% interval
[$28,230.95, $122,705.55]) under the USD profile
`usd_back_office_v1` (whose registry inputs carry machine-readable extraction
provenance rather than uniform empirical support), between the lookup table
(highest pass rate among the
deployable candidates) and phi-4-mini (lowest loss)
(`derived-artifacts/stakes-usd-seed7/stakes.json`,
`profiles.usd_back_office_v1.pick_by_accuracy_vs_loss`). The same artifact's post hoc exposure-aligned
severity construct sensitivity collapses that exact gap to $0 with CI [0, 0]; the relabeling is not
a correction, not new inference, and not a new H1 verdict. It is construct-sensitivity evidence
bounding the stakes interpretation. That pair includes a
model-free arm, so it is outside the H1 rule, and the figure is post hoc.

### After the measurement

| Run | Outcome | Not evidence of |
|---|---|---|
| Hidden-state v0 floor, control only (D017, C18) | All four registered gates pass on 600 fixed synthetic tasks with zero model calls. The strongest trivial control passes 0.2867. | H1 |
| First model pilot of that extension (D030, C19) | **`INCOMPLETE_NO_MODEL_EVIDENCE`**. The CPU-generation stop fired after 402 of 600 first evaluation rows. No accuracy scorer ran. | model capability, H1 |
| Amended successor (D034, C20) | **`INFEASIBLE_ENVIRONMENT`**. The screen requires 110,149.48775 generation CPU-seconds against the 100,800-second hard cap, so no generation call was authorized. | model capability, H1, a validated harness |
| HSR-micro corrective generation run (`D038`-`D040`) | **`VALIDATION_FAILED_NO_CONFIRMATIONAL_RESULT`**. Generation completed, but validation fails `wire_response_hash_and_session_crosscheck` on repeat cache fields. | model capability, incapacity, hidden-state reasoning, H1 |

<details>
<summary>The hidden-state outcomes in full</summary>

That lookup-table defeat is now being made interpretable rather than hidden:
D017 registered a bounded hidden-state v0 extension with noisy witness
evidence, multi-step amendment reconstruction and consensus reconciliation.
Its control-only measurement (`experiments/vnext_hidden/results/floor_measurement_v0.json`,
600 fixed synthetic tasks, zero model calls) passes all four registered
gates: the strongest trivial lookup/shallow-copy control passes 0.2867, the
train-fitted constant 0.1000, schema-only 0.0000, noise-blind latest-write
reading 0.5300, and the self-oracle ceiling 1.0000. This is not H1 evidence
and does not change D016; it is a synthetic construct-validity floor for the
next benchmark revision. See `experiments/vnext_hidden/README.md` and C18 in
`docs/CLAIMS.md`.


The first model pilot of that extension has also been run under the frozen
D030 fixed-artifact protocol. It ended as **`INCOMPLETE_NO_MODEL_EVIDENCE`**:
the exact CPU-generation stop fired after 402 of 600 ordered first evaluation
completion rows were mirrored as evidence (403 raw eval responses exist in
server/cache logs when the terminal cap-crossing response at suite position 402 is
counted), before any repeat generation, so no accuracy scorer ran and the
partial completions are preserved only as raw incomplete-run evidence. The CPU
cap was enforced after an indivisible terminal response: suite position 402
completed in the server/cache logs and pushed observed CPU 57.7900 seconds
over the nominal 41,400-second cap, but the frozen driver did not append it to
`completions_eval.jsonl` and it was never scored or rescued. This is an
operational feasibility outcome for the exact quantized CPU serving
configuration and hard budgets. It is not evidence that Phi or language models
cannot reconstruct hidden state, not a comparator result, not H1 evidence, and
not external validity. Corrected replay validation and the supplementary audit
fail closed on the disclosed CPU-cap exceedance while confirming terminal-row-aware
artifact integrity. See C19 in `docs/CLAIMS.md` and
`experiments/vnext_hidden/results/model_pilot_v0_phi4mini/pilot_card.md`.

The amended D034 successor was then frozen with stronger non-oracle comparator,
exact output/calibration semantics, opaque permuted generation rows, binding
D030 quarantine, independent read-only validation, artifact mutation gates, and
conservative heavy-tailed CPU accounting. Its first governed execution ended
before generation as **`INFEASIBLE_ENVIRONMENT`**: the registered conservative
screen requires 110,149.48775 generation CPU-seconds against the 100,800-second
hard cap, so the driver never authorized health, evaluation, or repeat calls.
Weights/hash, tokenizer context, comparator, conformance, blinding, and cache
pre-inference gates passed, and the original sealed validation bundle passed the
21 consistency checks then implemented. Later adversarial verification showed
that those checks did not prove generation-cap accounting, repeat/session/cache
ordering, or complete independent rescoring. The preserved artifact therefore
supports exact negative feasibility and limited pre-inference harness evidence
only; it is not a validated successor-ready measurement harness. Post hoc
structural repairs in this branch are prototype successor-harness evidence
pending a future freeze, not a D034 amendment or measurement. No model capability
or incapacity result, comparator separation, H1 evidence, or external-validity
evidence exists. See C20 in `docs/CLAIMS.md` and
`experiments/vnext_hidden_v1/README.md`.

The later HSR-micro corrective line is separate from those stopped pilots. Under
`D038`-`D040`, generation completed blinded and strict scoring ran. The committed
summary artifact's strict parse, strict schema-valid, and strict correct counts are all
zero, but the governing validation report does not pass:
`wire_response_hash_and_session_crosscheck` reports repeat-phase cache-field
mismatches. Under the frozen protocol the outcome is exactly
**`VALIDATION_FAILED_NO_CONFIRMATIONAL_RESULT`**. The validation failure is
surfaced as governance fact only; it is not a repair, resumption, capability or
incapacity result, hidden-state-reasoning result, or H1 result. The boundary is
also noted in `docs/CLAIMS.md`; see
`experiments/hsr_micro_v1/results/model_hsr_micro_v1_qwen15_r45_corrective/summary.json`
and
`experiments/hsr_micro_v1/validation/model_hsr_micro_v1_qwen15_r45_corrective/validation_report.json`.

</details>

## Install

```sh
make install          # uv sync + env fixes (see Makefile)
make validate         # ruff + the full test suite
make reproduce        # replay the committed headline artifact; zero model calls
```

`make install`, `make validate` and `make reproduce` run on Linux and macOS.
The hidden-state and HSR experiment drivers (`experiments/hsr_micro_v1/`,
`experiments/vnext_hidden_v1/`, `experiments/vnext_hidden/preflight_pilot.py`)
read Linux `/proc` and run on Linux only. On other hosts their two procfs tests
are skipped with a reason (`tests/conftest.py`).

## Quick start

```python
from lossbench.generate import generate_suite
from lossbench.costs.registry import load_cost_profile
from lossbench.schema import PolicyBundle, DecisionRequest
from lossbench.policy import PolicyEngine

tasks = generate_suite("reconciliation", seed=7, n_tasks=500)  # deterministic
profile = load_cost_profile("principal_risk")
policy = PolicyBundle(id="p1", cost_model_id="principal_risk", escalation_threshold=0.6)
engine = PolicyEngine(policy, profile)

decision = engine.decide(DecisionRequest(
    tenant_id="acme-bank",
    task_type="reconciliation",
    proposed_action={"tool": "post_settlement"},
    risk_features={"calibrated_p": 0.91},
    available_models=["reconforge-1.7b", "qwen3.8-27b"],
    policy_ref="p1",
))
# decision: ESCALATE, requires_human=True
```

## CLI

```sh
lossbench version
lossbench costs list
lossbench metrics check < results.jsonl          # pooled loss + explicit-coverage ECE
lossbench decide --request req.json --policy pol.yaml --cost-model reconciliation
lossbench decide --request req.json --policy pol.yaml --cost-model-file custom_costs.yaml
lossbench simulate --trace traces.jsonl --policy pol.yaml --cost-model reconciliation
# Successful metrics/simulate output is one schema-labelled v2 JSON object.
# Simulate is full-population and reports total_loss_before/total_loss_after;
# exact-shape consumers should gate on the schema field.
```

```
LossBench Control exposes five integration surfaces:
  CLI        lossbench costs/decide/metrics/simulate/version
  Library    from lossbench import PolicyEngine, LossGuardMiddleware
  OTel/proxy OpenAI-compatible capture, zero code change
  Service    POST /v1/decide (constructor-injected bearer auth; development reference only)
  Adapters   lossbench-langgraph middleware, lossbench-dsh plugin
```

## Extending LossBench

Third-party domains and model-runner kinds can be registered explicitly in
process through `register_domain` / `register_runner_kind`, checked with
`validate_domain`, and run through the existing harness. Custom cost profiles
are strict YAML inputs. See [docs/AUTHORING.md](docs/AUTHORING.md) and the
network-free executable fixture in `examples/minimal-third-party/`. This is an
interface mechanism only; it does not validate a domain scientifically.

## The flagship demo

**"Re-run last month under a different risk policy."**

1. Every decision lands in the audit ledger as a `DecisionEvent`
   (model, prompt hash, calibrated risk, expected loss, policy revision, cost).
2. `ReplayLab.simulate(events, policy, new_threshold)` re-decides the whole
   workload deterministically — zero LLM calls. Missing severity keys keep the
   documented LOW default; present malformed or explicit-null severity fails
   closed instead of being priced as LOW.
3. Read the counterfactual: total loss, review load, per-case diffs with
   evidence bundles. The default zero missed-review rate is an explicit perfect
   review assumption; `review_miss_rate` is only a bounded sensitivity-scenario
   input, not measured human-review effectiveness.

```python
from lossbench.ledger import AuditLedger
from lossbench.replay import ReplayLab
from lossbench.costs.registry import load_cost_profile

ledger = AuditLedger("workload.duckdb")
lab = ReplayLab(load_cost_profile("reconciliation"))
outcome = lab.simulate_with_ledger(ledger, policy, new_threshold=0.4)
print(outcome.total_before, outcome.total_after, len(outcome.per_case_diff))
```

## Limits

- One real-model measurement: two small quantised local open-weight models, one suite
  seed, one generation per task. It says nothing about stronger models.
- The tasks are synthetic, generated from a seed.
- The negative verdict depends on the stored `task.severity` labels. A post hoc
  re-score with exposure-aligned severity reverses the pair's loss ordering. That is
  construct fragility, not H1 evidence (`docs/SEVERITY.md`).
- No hidden-state model result exists. The pilot is incomplete and the successor was
  infeasible under its CPU cap.
- Tag `v0.1.0` is a lightweight source tag at commit `6dd23ed762f6ff99c0da30b7ea1ff0d446b5de6f`
  (2026-08-27); it predates the December seed-7 measurement and is not a results
  or current-publication tag. `docs/CLAIMS.md` lists what is and is not measured;
  `docs/PLAN-STATUS.md` lists open delivery commitments and their exact triggers.
- The control plane is not for production use. See [SECURITY.md](SECURITY.md).

## Artifacts

<details>
<summary>What a run writes, the reference arms and the artifact check</summary>

Each `scripts/full_run.py` invocation writes a self-contained evidence tree to
`artifacts/<run_id>/` (`run_id` = date + runner + seed + max_steps): its own
`leaderboard.json` (models plus a `floors` block; metric version two rows carry
mean-loss-per-trial plus clearly separated raw-sum provenance under the
same-sample contract in `metrics/definitions.md`), `intervals.json` (paired
task-bootstrap intervals for every pair of arms under every cost profile;
Holm-adjusted within two families fixed by arm role, with the resample count
scaled to the family so the `separated` flag stays reachable at any roster
size, and `null` where a comparison is not a measurement), `report.md`, `contamination_certificate.json`, `model_cards/`
and `runconfig.json` (seed / runner / models / full git SHA / dirty flag /
`uv.lock` hash; for a real run also the endpoint, sampling parameters,
prices and their offline source/date attestations, spend and provider-reported
model ids, with every completion kept in
`completions.jsonl`). A real run also writes `artifact_manifest.json` for the
files emitted at that point; external annexes added later require a manifest
rewrite before commit. The run also writes a `workload.duckdb` ledger next to them;
it is gitignored and not part of the committed evidence. Stub runs carry an
unmissable banner in every file.

Every run, with or without an API key, scores three key-free reference arms on
the same suite: `modal_constant` and `blind_enumerator` (never read the input:
the chance floor) and `rule_oracle` (applies the published domain rules to the
prompt: the ceiling). A model number is only meaningful between them.

The scored configuration is **oracle-free single-shot** (`--max-steps 1`, the
default): the verifier scores after the call and never feeds its verdict back.
The frozen legacy corrective harness did tell the arm its last answer failed
the verifier; an arm that never reads the input passes about one quarter of the
seed-7 suite in one step and more than four fifths in eight under that legacy
mode (`tests/test_benchmark_validity.py`). That mode is explicit legacy replay
or byte-reproduction machinery only, and its corrective multi-step evidence is
oracle-contaminated retry-assisted non-evidence for pass-at-one. A new multi-step
oracle-free run is schema recovery only: feedback may name published output
contract failures, a contract-valid semantic miss stops after one call, and
the artifact reports no pass-at-one result. Regime, harness, feedback-scope and
eligibility stamps are defined in `metrics/definitions.md`.

Quantitative prose digit literals in this README are either generated with the
results table, bound to exact JSON pointers in `docs/readme-number-bindings.json`,
or explicitly declared there as identifiers/metadata; `scripts/check_readme_numbers.py`
fails on an unbound literal.

`make artifact-check` reruns the committed stub artifact's configuration and
re-scores the committed real-run completions; it fails if the output differs
or if a recorded git revision is not an ancestor of HEAD. Before that replay
it verifies the real artifact's `artifact_manifest.json`: exact file set,
byte counts and SHA-256 for every committed regular evidence file, including
`server_calls.jsonl`, model cards, reports, certificates, logs and annexes.
A missing, extra or mutated covered file fails closed. The manifest cannot
hash itself, so in a git checkout the gate also compares it byte-for-byte
with HEAD; outside git it is internal consistency only. The gitignored binary
`workload.duckdb`/WAL ledger remains outside committed manifest coverage.
Tag `v0.1.0` is a lightweight source tag at commit
`6dd23ed762f6ff99c0da30b7ea1ff0d446b5de6f` (2026-08-27), before the December
seed-7 measurement; it is not a results or current-publication tag. What is and
is not measured is listed in `docs/CLAIMS.md`.

</details>

## Architecture & docs

| Doc | Contents |
|---|---|
| `docs/ARCHITECTURE.md` | System diagrams (Mermaid), data flows, module map, contracts, deployment modes |
| `docs/CLAIMS.md` | Every claim, its status (measured / control only / unmeasured) and where the evidence is |
| `docs/IMPLEMENTATION.md` | Staged build plan P0->P3, status log, contract amendments |
| `metrics/definitions.md` | Same-sample metric contract: `pass^k` reliability paired only with mean severity-weighted loss per trial |
| `docs/AUTHORING.md` | Exact third-party domain, runner, and custom cost-YAML authoring contract |
| `docs/PLAN-STATUS.md` | Honest delivery status: delivered, partial, open, or tested-not-met, with triggers |
| `docs/DECISIONS-INDEX.md` | Generated index of the dated decision log |
| `docs/RED-TEAM.md` | Attacks on this repository's claims with the exact checks run |
| `docs/superpowers/specs/2026-08-14-regretbench-design.md` | Full design: thesis, formal model, cost registry, HF release package; filename retains historical working title `regretbench` (D048) |
| `packaging/hf/README.md` | HF dataset publication procedure, current publication status and the exact external block on republishing |
| `packaging/dsh/README.md` | DeepSeek Harness plugin publication |

## License

Apache 2.0. See `LICENSE`.