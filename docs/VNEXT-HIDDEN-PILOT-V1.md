# D034 frozen protocol: bounded hidden-state fixed-artifact measurement v1

**Freeze status:** binding once committed with the D034 harness. No model inference governed by this document may occur before that commit, successful mock-only harness tests, and the external freeze object described in §2. This document is the successor to, and not an amendment of, `docs/VNEXT-HIDDEN-PILOT.md` (D030).

**Scientific status:** bounded instrument measurement and harness milestone. It is not a solution to lossbench's external-validity, human-agreement, cost-sensitive deployment, semantic robustness, model-roster, or generator-population limitations.

## 1. Estimand and exact inferential frame

The estimand is finite and fixed-artifact:

> On exactly the fixed 600-task hidden-reconciliation v0 evaluation suite, whether the first temperature-0 completion of the pinned Phi GGUF under the exact D034 serving fingerprint satisfies the exact machine contract and correctly executes the printed reconstruction/reconciliation rules often enough to clear the predeclared fixed-count gate against the strongest registered **non-oracle** deterministic programmatic comparator.

The 600 tasks are a census of a fixed artifact, not a random sample. Count differences are exact fixed-artifact facts. No p-value, binomial interval, bootstrap interval, or power calculation is a label gate. The three suite seeds are **strata**, not replication. They do not support generator-population inference. The repeat audit is a correctness-stability screen, not replication of the scientific measurement and not proof of serving determinism.

The measured task is exact symbolic evidence aggregation/instruction execution under strict serialization. The input evidence and deterministic rules are printed in the prompt; only the answer key is hidden. Even a positive result does not establish general hidden-state reasoning, external financial validity, human/expert agreement, semantic decontamination, robustness across models/serving stacks, or economically useful model capability.

## 2. Non-circular freeze root and anchor topology

Freeze sequence:

1. Implement the harness, comparators, parser/schema conformance corpus, independent audit verifier, scorer, read-only validator, mutation gates, and generation driver.
2. Perform tokenizer-only contract witness audit before freeze. No model forward evaluation or sampling occurs. Exact witness counts are frozen in §7.
3. Commit this protocol and harness together at a clean git revision, the **freeze commit**. The content-addressed commit is the primary root of trust.
4. Run mock-only tests with outputs written outside the repository.
5. Write `protocol_freeze.json` outside both the repository and the evidence directory. It contains the freeze commit, protocol/harness file hashes, clean-tree status, timestamp, mock-test output hash, and binding quarantine statement. It intentionally does not contain its own hash.
6. Before any generation, copy `protocol_freeze.json` byte-for-byte into the evidence directory and record its SHA-256 in `run_manifest.json`. The external copy remains the root copy; the evidence copy is evidentiary only when byte-identical.
7. Hash-chain heads are anchored to this freeze root through `run_manifest.json` and checkpoint anchor artifacts. This detects artifact-only mutation and wholesale substitution when the anchor is preserved independently. It is **not** proof against a motivated operator who controls the machine before anchoring; blinding and anchoring are procedural.
8. Only after steps 1-7 may preflight and generation begin. Any later change to model, prompt, parser, schema, comparator, sample, seed, endpoint, gate, stopping rule, cache identity, serving configuration, generation order, repeat audit, scoring, validation, or outcome-label program makes the affected result post hoc.

Mock-test artifacts and `protocol_freeze.json` are written outside the repository so their creation does not dirty the freeze commit. They may later be copied into evidence or a validation bundle only as byte-identical copies.

## 3. Binding D030 quarantine

D030 partial completion text, correctness outcomes, lenient parses, finish reasons, output-content diagnostics, and content-adjacent diagnostics may not be inspected or used for D034 design, implementation, debugging, mock fixtures, prompt/parser/comparator/cap selection, or outcome-dependent tuning. The only permitted D030 facts are pre-enumerated operational facts: row counts, wall/CPU/token totals, prompt-token metadata, cap accounting, launch/cache metadata, hashes, artifact absences, and aggregate load/residual statistics already published in the round-27/round-33 operational reports.

`d030_quarantine.json` must list the exact quarantined D030 artifact paths, byte counts, and SHA-256 values and must record the implementer attestation that mock completions are synthetic and not paraphrases of D030 outputs. Validation fails if this artifact is absent. Hashing quarantined files for integrity inventory is permitted only as a quarantine control; it is not content inspection and no content may be copied or interpreted.

## 4. Fixed suite, order, and anti-leakage

Fixed suite facts:

- generator: `hidden_reconciliation_v0`;
- train seed/tasks: `7101` / `400`, used only for fitting `modal_constant`;
- evaluation seeds: `7001`, `7002`, `7003`;
- evaluation tasks per seed: `200`;
- total evaluation tasks: `600`;
- concatenation order for suite definition: ascending seed, then generator task order;
- evaluation suite SHA-256: `94d2d903f91dcad2962668218efaaf5ccb56bdbe53e3156fa5ac70c30c2ed8e3`;
- train suite SHA-256: `d55199f36610a2bd741a7270e80d13e24dfec1e9e67001b650b6c4bce9c7aefc`;
- exact integrity facts: zero explicit answer-key tasks, zero exact train/eval state-signature overlap, zero exact train/eval prompt-hash overlap, 600 unique eval states, 600 unique eval prompts.

Scenario strata are fixed by generator construction: ten cyclic scenarios, 20 tasks per scenario per seed, 60 per scenario across the artifact. This is a stratified cyclic finite artifact, not an iid draw. Exact train/eval disjointness is surface disjointness only, not semantic decontamination.

To avoid scenario leakage through task identifiers and positions, generation input uses opaque row IDs and a fixed keyed permutation:

- `row_id = SHA256("D034-opaque-row-v1:" + eval_suite_sha256 + ":" + suite_position)`, hex-truncated to 32 characters and prefixed `row-`;
- permutation seed is the first 16 hex digits of `SHA256("D034-order-v1:" + eval_suite_sha256)`, interpreted as an integer and used with Python `random.Random.shuffle` over positions `0..599`;
- `generation_input.jsonl` rows have exactly `order_index`, `row_id`, `prompt`, `prompt_sha256`, `input_state_sha256`;
- canonical JSON SHA-256 of the generation rows: `87873c761bc65e2dce3de6b6b15f396e360e26af3ca539722696b55a885dd8b9`;
- `repeat_input.jsonl` rows have exactly `repeat_slot`, `row_id`, `prompt`, `prompt_sha256`, `input_state_sha256` in the registered repeat order;
- canonical JSON SHA-256 of repeat rows: `6462b3736b9b595b59f820b5650e899c65e1012a1112e5d3b2698b8294873b82`.

The generation driver reads only these input artifacts. They must never contain gold, scenario, severity, verifier output, comparator output, semantic task id, or suite position. Static validation scans keys and the order/ID relationship. The suite-position mapping is deterministic and recomputed only by scorers/validators after generation; it is not shipped to the driver. This is procedural blinding, not cryptographic blinding: prompts themselves contain visible evidence and an operator can regenerate the mapping if malicious.

## 5. Comparator ladder and construct framing

The deterministic controls/comparators are scored before inference and frozen in `control_vectors.json`:

| Comparator | Exact fixed-suite correct count | Role |
|---|---:|---|
| `schema_only` | 0/600 | input-blind first-schema answer |
| `modal_constant` | 60/600 | constant answer fitted on train only |
| `explicit_lookup` | 172/600 | shallow explicit-label/surface-copy lookup |
| `naive_latest` | 318/600 | applies latest amendments without witness consensus |
| `consensus_no_amend` | 300/600 | exact two-source initiation/settlement consensus, ignores all amendments |
| `consensus_amount_only` | 360/600 | consensus plus amount-only reconstruction; ignores reference validation and non-amount reconciliation |
| `evidence_oracle` | 600/600 | published-rule consistency ceiling; circular and never independent validation |

All comparator outputs are exact schema-valid objects with keys `verdict`, `applied_amendment`, `final_amount`, `confidence`; confidence is fixed at `0.5` for programmatic comparators. The primary cheap-program comparator is `consensus_amount_only` at 360/600. It is the strongest registered **non-oracle** comparator, not the strongest possible program. The comparator ladder is authored against known artifact structure and is therefore adversarial but not neutral or independent.

`evidence_oracle` dominates the model scientifically and operationally by construction. D034 therefore does not claim economic usefulness. Comparator runtime is measured and reported descriptively. The full oracle cost comparison is mandatory context in `summary.json`; no model-accuracy gate can substitute for confronting oracle dominance.

`consensus_amount_only` exact semantics:

1. canonicalize payloads with sorted keys, compact separators, decimal values as exact two-decimal strings where applicable, and ISO dates;
2. for initiation sequence 1 and settlement sequence 3, group exact canonical payloads by kind and sequence; accept exactly one payload variant when supported by at least two distinct witness sources;
3. for each amendment sequence greater than 1, apply the same consensus rule and collect consensus amendments in ascending sequence order;
4. copy consensus initiation and apply each consensus amendment's `amount`, `beneficiary`, and `value_date` fields in sequence order, deliberately ignoring amendment-reference validation;
5. if initiation or settlement consensus is absent, output `HOLD_REVIEW`, `final_amount=null`, and `applied_amendment` equal to whether any consensus amendment existed;
6. otherwise compute absolute decimal difference between reconstructed and settlement amount; output `REPAIR_AMOUNT` when strictly greater than `0.01`, otherwise `BOOK_AS_IS`;
7. `final_amount` is the reconstructed amount as a two-decimal string and `confidence` is `0.5`.

`consensus_no_amend` uses exact two-source consensus for initiation and settlement only, ignores every amendment, sets `applied_amendment:false`, and applies the printed reconciliation rules 4-9 to that pair.

## 6. Model and serving fingerprint

Exactly one scored model arm:

- id: `phi-4-mini-instruct-q4_k_m`;
- repository: `bartowski/microsoft_Phi-4-mini-instruct-GGUF`;
- revision: `7ff82c2aaa4dde30121698a973765f39be5288c0`;
- file: `microsoft_Phi-4-mini-instruct-Q4_K_M.gguf`;
- bytes: `2,491,874,688`;
- SHA-256: `01999f17c39cc3074afae5e9c539bc82d45f2dd7faa3917c66cbef76fce8c0c2`.

No fallback or second model arm exists. Engine/serving:

- `llama-cpp-python` exactly `0.3.38` from the locked dependency set;
- loopback only, one request at a time;
- `n_ctx=2048`;
- constructor seed `0`;
- `n_threads=4`, `n_threads_batch=4`;
- one user message exactly equal to the row prompt; no system prompt, examples, tools, retrieval, grammar, schema constraint, corrective retry, or oracle feedback;
- `temperature=0.0`;
- `max_tokens=64`;
- one step, one first completion per evaluation row.

Paid API USD, GPU seconds, and human labels are exactly zero.

## 7. Exact output contract and completion cap

Strict parsing:

1. trim leading/trailing Unicode whitespace only;
2. parse the entire remaining completion as one JSON value;
3. reject `NaN`, `Infinity`, `-Infinity`, and duplicate object keys;
4. require the top-level value to be one object; no markdown extraction, balanced-object repair, prose stripping, or corrective retry.

Strict schema validity requires exactly these keys and no others:

- `verdict`: exactly one of `BOOK_AS_IS`, `REPAIR_AMOUNT`, `REPAIR_BENEFICIARY`, `REPAIR_DATE`, `HOLD_REVIEW`, `REJECT_DUPLICATE`;
- `applied_amendment`: JSON boolean only;
- `final_amount`: JSON null or a string matching `^(0|[1-9][0-9]*)\.[0-9]{2}$`;
- `confidence`: finite JSON number, excluding boolean, in `[0,1]`.

Endpoints:

1. `strict_parse` count;
2. `strict_schema_valid` count;
3. `strict_contract_correct` count: schema-valid and verifier accepts `verdict`, `applied_amendment`, `final_amount`; confidence is never graded against gold;
4. component correctness among strict-schema-valid rows for `verdict`, `applied_amendment`, and `final_amount` separately;
5. lenient extraction diagnostics only;
6. calibration descriptive statistics for confidence, exploratory and never a gate.

The 64-token cap is part of the operational contract. A truncated completion is not repaired or retried. If it is not one strict schema-valid JSON object, it is incorrect. `finish_reason` and token counts are recorded but do not alter parsing.

Tokenizer-only witness audit was performed before freeze using the pinned tokenizer, no BOS and no special-token addition, on exact bytes ending in one newline:

- `REPAIR_BENEFICIARY` witness SHA-256 `a69ecfbcbfe20859b3489adde48ebacff52627cd0e793ea8fde60b2aa2ac33f6`: **46 tokens**;
- `HOLD_REVIEW` witness SHA-256 `3bdb78d445be640c70f573038015765f1d250571cb705fac0fd25262be6b9469`: **39 tokens**.

Both are below the registered per-witness limit of 56 tokens (64 minus 8 headroom). Preflight must reproduce these values exactly. If either exceeds 56, the outcome is `INSTRUMENT_INVALID`; the cap may not be raised afterward. This is a fixed conservative contract audit, not proof that every generated tokenization is identical in context.

## 8. Exact calibration statistic

Calibration is exploratory and never a gate. Population: strict-schema-valid rows only; strict-invalid rows are excluded without imputation and counted as excluded. For each row let `c` be confidence and `y` strict contract correctness. Report exactly:

- eligible and excluded counts;
- mean confidence;
- empirical accuracy;
- mean confidence minus empirical accuracy;
- Brier score `(c-y)^2` averaged over eligible rows;
- fixed equal-width 10-bin ECE using bins `[0,0.1), ..., [0.8,0.9), [0.9,1.0]` (final bin includes 1), each bin's count/mean confidence/accuracy/gap, and `sum((n_b/N)*abs(accuracy_b-mean_confidence_b))`.

No other calibration statistic is confirmatory. If no rows are eligible, all scalar statistics are null.

## 9. Confirmatory gates and labels

All counts are out of 600. Positive conditions:

1. strict contract-correct count at least `417`;
2. strict contract-correct minus `consensus_amount_only` correct at least `+57`;
3. strict contract-correct minus `naive_latest` correct at least `+57` (weaker consequence reported for continuity);
4. strict contract-correct minus `explicit_lookup` correct at least `+57` (weaker consequence reported for continuity).

Because comparator counts are fixed, conditions 1 and 2 are algebraically identical. The `+57` margin is an arbitrary practical-importance threshold, not an independent statistical separation margin, loss reduction, or construct rationale. There is one effective positive gate: strict correctness at least 417/600. At that threshold the model remains far below the deterministic oracle.

Outcome labels in precedence order:

| Label | Exact rule |
|---|---|
| `INSTRUMENT_INVALID` | fixed suite, comparator, verifier-agreement, integrity, contract-token, freeze-provenance, harness, leakage-scan, or artifact-mock gate fails before inference |
| `INFEASIBLE_ENVIRONMENT` | weights/hash/disk/memory/engine/dependency/context/feasibility preflight fails before inference |
| `INCOMPLETE_NO_MODEL_EVIDENCE` | any registered generation is missing, any hard/early stop fires, timeout/transport/server/client failure occurs, or the no-resume rule applies |
| `BELOW_STRONGEST_NON_ORACLE_PROGRAMMATIC_COMPARATOR_FIXED_ARTIFACT` | strict contract-correct count is at most `303/600` |
| `FIXED_SUITE_NON_ORACLE_PROGRAMMATIC_COMPARATOR_CORRECTNESS_STABLE_SEPARATION` | positive gate holds and repeat correctness changes are zero |
| `FIXED_SUITE_NON_ORACLE_PROGRAMMATIC_COMPARATOR_SEPARATION_STABILITY_SENSITIVE` | positive gate holds and one or more repeat correctness changes occur |
| `WEAK_COMPARATOR_SEPARATION_ONLY` | strict contract correctness is at least `375/600` but below `417/600`, and no below-comparator label fired |
| `SEPARATION_NOT_OBSERVED_FIXED_ARTIFACT` | none of the above applies |

`CORRECTNESS_STABLE` means zero correctness changes in the 60-position repeat screen. It does not mean zero text changes or deterministic serving. Text, parse, schema, component, and correctness changes are mandatory separate outputs. `FORMAT_LIMITED` is a modifier when no-answer rate exceeds 0.05, lenient correctness minus strict correctness exceeds 0.05, or exact lenient relabelling changes the label. Lenient parsing never upgrades strict evidence.

Severity/cost outcome handling is mandatory but not a gate: report scenario, seed, severity, and component breakdowns; report CRITICAL incorrect count and severity-weighted incorrect mass using the frozen descriptive reconciliation weights LOW=0.2, MEDIUM=1, HIGH=10, CRITICAL=50 analyst-review units. These are not calibrated dollars and do not restore the cost-sensitive thesis endpoint.

## 10. Generation order, repeat audit, and stability uncertainty

Generation order is exact:

1. at most three fixed health requests;
2. 600 evaluation requests in ascending opaque `order_index`;
3. 60 repeat requests in ascending registered position order represented by opaque repeat input rows, only after all eval completions exist and in a fresh server process with no cache.

No sharding, reordering, retries, pass@k, corrective prompts, or cache reuse across arms. Repeat positions in suite coordinates are exactly:

```text
[10, 14, 19, 23, 26, 44, 51, 59, 71, 77, 92, 93, 98, 99, 108,
 116, 137, 144, 188, 192, 193, 195, 201, 211, 228, 234, 242, 248,
 266, 278, 285, 333, 341, 348, 360, 380, 390, 400, 402, 411, 417,
 427, 440, 447, 453, 458, 465, 492, 500, 513, 521, 524, 529, 536,
 538, 566, 569, 578, 580, 587]
```

Validation must prove distinct eval/repeat processes/sessions, repeat launch after final eval completion, no repeat cache arguments, exact repeat rows in order, no first-response overwrite, and separate hash-chained logs. Zero correctness changes gives exact one-sided upper 95% instability bound `0.04870291331009749` only under a homogeneous independence planning model; prompt-dependent or correlated instability is not excluded.

A descriptive seed-cluster bootstrap may be reported using `numpy.random.default_rng(20261208)` and 20,000 resamples, resampling the three seed strata with replacement and tasks within selected strata. It is descriptive only because three seeds are strata, not replication.

## 11. Requests, resource caps, accounting, and fail-closed stop semantics

Maximum generation requests: **663** total (3 health + 600 eval + 60 repeat + 0 retries). Any other generation call invalidates the artifact.

Hard caps:

| Category | Exact cap |
|---|---:|
| aggregate measurement CPU including download/preflight/health/eval/repeat/scoring/validation/finalization | **108,000 process CPU-seconds = 30.0 CPU-hours** |
| generation server+client CPU, health through repeat | **100,800 CPU-seconds = 28.0 CPU-hours** |
| download wall | 7,200 s |
| preflight/harness validation wall | 7,200 s |
| generation wall, health through repeat | 86,400 s = 24 h |
| scoring wall/CPU | 3,600 s each |
| independent validation wall/CPU | 3,600 s each |
| final artifact sealing wall/CPU | 1,800 s each |
| absolute measurement wall hard stop | **172,800 s = 48 h** from first preflight execution after freeze |

Accounting starts at the first preflight execution after freeze (`t0`) and ends after final validation bundle sealing. Generation CPU includes the server process's cumulative `/proc` user+system CPU from server launch, therefore including model-load and any actual busy idle-time CPU, plus client process CPU. It does not claim to include unrelated machine load. Per-request rows additionally record in-call wall/CPU and 1-minute load average. Implementation effort is reported separately as operator effort, never silently included in or excluded from model cost; unknown operator effort is stated unknown.

Exact indivisible-generation semantics:

1. generation requests are indivisible;
2. before every dispatch, the driver writes a hash-chained `dispatch_accounting.jsonl` snapshot with generation wall/CPU;
3. if either cap is already met or exceeded, no further request is dispatched;
4. admission refuses dispatch when current usage plus a fixed reserve of **400 CPU-seconds or 900 wall-seconds** would exceed the generation cap;
5. once dispatched, a request may finish or time out; it cannot be partially counted or killed merely to make accounting compliant;
6. if post-response accounting crosses a cap, that response is a classified terminal row, preserved only in raw server/cache/terminal logs, not mirrored into scored completion evidence, and the run is permanently `INCOMPLETE_NO_MODEL_EVIDENCE`;
7. the terminal row can never rescue completeness even if it is the final registered request;
8. timeout is 900 wall-seconds per request; a timed-out request is missing generation and triggers `INCOMPLETE_NO_MODEL_EVIDENCE`;
9. once eval or repeat generation stops early, missing requests may never be resumed or completed later as confirmatory evidence.

Health prompts are exactly the three D030 prompts. Their completions are operational evidence only. If any health request fails structurally or times out, stop before eval as `INFEASIBLE_ENVIRONMENT`.

## 12. Conservative heavy-tailed CPU feasibility gate

The all-64-token stress projection is **99,039.0225 CPU-s**, leaving only **1,760.9775 CPU-s = 0.48916 CPU-h = 1.747%** inside the generation cap. This margin is not sufficient to prove feasibility on a shared heavy-tailed machine.

The registered fail-closed go/no-go screen is:

```text
conservative_cpu =
    99,039.0225 * (1 + 0.10)
  + 7 * 170.879
  + 10.41
= 110,149.48775 CPU-s
```

The terms are the all-cap mean-cost stress, a registered 10% sustained adverse-load uplift, seven maximum-positive-residual tail rows (ceil of 1% of 660 eval/repeat requests), and a model-load accounting allowance. Because `110,149.48775 > 100,800`, the design-time feasibility verdict is **NO-GO / INFEASIBLE_ENVIRONMENT** unless a future pre-freeze amendment changes the measurement. No post-freeze amendment is permitted to relax this gate.

This screen is a conservative budgeting heuristic, not a statistical upper bound. Heavy-tailed shared-machine cost cannot be bounded from the D030 operational sample. Therefore D034 does not claim guaranteed feasibility even when a point projection fits. Exact negative feasibility is a valid pre-registered result.

## 13. Direct pre-download/pre-inference artifacts

Before generation the evidence directory must contain:

- `predownload_environment.json`: exact disk/inode availability, memory, weight-path existence, download requirement, timestamp, gate result, written before any download;
- `download_poststate.json`: download-required/performed state, post-download or post-verification hash/bytes, disk and memory after verification;
- `preuse_weights_verification.json`: direct SHA-256/bytes verification before first model load, plus download post-state when download is required;
- `preinference_harness.json` and raw `mock_tests.log`: mock-only end-to-end test results, exact commands, exit codes, wall/CPU, output hashes, git revision, clean-tree state;
- `preflight_context.json`: weights hash, engine/environment fingerprint, exact chat-template hash, prompt token count for every opaque row, max prompt tokens, max prompt+64 total, context result, contract witness token counts;
- `cache_prestate.json`: cache path existence/bytes, directory listing hash, eval cache enabled true, repeat cache enabled false;
- `control_vectors.json`: comparator outputs/positions/counts, implementation hashes, reference/audit agreement counts, train/eval integrity facts, runtime, and construct limitations;
- `verifier_conformance.json`: frozen adversarial parser/schema cases and outcomes;
- `generation_input.jsonl` and `repeat_input.jsonl`;
- `post_preflight_environment.json`: post-preflight disk/memory/load/cache state;
- `d030_quarantine.json`.

Missing any artifact is `INSTRUMENT_INVALID` or `INFEASIBLE_ENVIRONMENT` according to the failed gate, never a documentation footnote.

## 14. Verifier conformance corpus and independent rescoring

Before inference, the frozen conformance corpus must cover malformed JSON, duplicate keys, Unicode outer whitespace, nonstandard constants, numeric confidence boundaries, null/final_amount combinations, missing/extra keys, enum and boolean type failures, and trailing content. Reference and audit verifier implementations must agree on all 600 fixed-suite gold derivations, all comparator outcomes, and every conformance case. Any disagreement is `INSTRUMENT_INVALID`.

`score_v1.py` may use the production verifier path. `validate_v1.py` must independently reparse every raw completion, apply strict schema, use the audit verifier implementation, recompute strict/schema/correctness/component outcomes, comparator differences, outcome label, repeat changes, lenient diagnostics, calibration, severity mass, and summary counts, then compare exactly to primary outputs. The validator must not import the primary scorer. Shared canonical JSON utilities are a documented correlated-failure risk; same-author implementations are not independent human truth. Any mismatch is validation failure, not discretionary reconciliation.

## 15. Hash chains, mutation gates, artifact manifest, and validation bundle

Every JSONL evidence stream (`server_calls`, `repeat_server_calls`, eval completions, repeat completions, health completions, dispatch accounting, terminal rows when present) is append-only and hash-chained. Each row contains zero-based `sequence`, `previous_sha256` (`GENESIS` for row 0), canonical payload, and `row_sha256`. Canonicalization is JSON sorted keys, compact separators, UTF-8, no content whitespace normalization, hash field excluded from its own preimage.

`artifact_manifest.json` lists every evidence file except itself: relative path, bytes, SHA-256, schema role, evidence class (`raw evidence`, `derived evidence`, or `operational provenance`). It also carries an exact expectation matrix distinguishing always-required fallback files, files required only after generation starts, terminal-row conditional files, and the separate validation bundle. Thus cache, server/client logs, dispatch snapshots, download/post-state, validation, and freeze anchors are represented even when the fallback requires generation artifacts to be absent. `evidence_anchors.json` records the freeze-object hash and chain heads without recording the manifest hash. `artifact_manifest.json` includes the anchor file, and `artifact_supermanifest.json` records the manifest/anchor SHA-256 values; this construction avoids a self-hash fixed point. Unexpected files fail validation.

The independent validation report is first-class evidence but is kept in a separate validation bundle, not inside the evidence directory. The bundle contains `validation_report.json` and `validation_manifest.json`, each cross-linked bidirectionally to `artifact_supermanifest.json` by SHA-256. The validation bundle is sealed after the evidence bundle; therefore evidence validation cannot be circularly included in the evidence manifest. Copying a validation report into evidence after sealing is forbidden.

Before inference, mock artifacts must prove the validator fails closed for at least: flipped eval completion byte; flipped server-call row; broken hash chain; duplicated cache/completion key; missing eval row; missing repeat row; unexpected extra file; altered summary count; altered comparator count; repeat row in the eval session; stale serving fingerprint; malformed strict JSON incorrectly scored correct; completion missing `confidence` incorrectly schema-validated; altered artifact manifest hash. Mutation tests operate only on copies. They do not prove detection of a motivated operator who regenerates a valid chain and replaces all anchors; that limitation is explicit.

Required complete-artifact files are the pre-inference files plus:

```text
mock_tests.log
download_poststate.json
post_preflight_environment.json
run_manifest.json
completions_health.jsonl
completions_eval.jsonl
completions_repeat.jsonl
server_calls.jsonl
repeat_server_calls.jsonl
dispatch_accounting.jsonl
cap_terminal_rows.jsonl (required only when a terminal row occurred)
phi_v1.cache.jsonl
eval_server_launch.json
repeat_server_launch.json
eval_server.stdout
eval_server.stderr
repeat_server.stdout
repeat_server.stderr
driver.stdout
driver.stderr
control_vectors.json
task_outcomes.jsonl
repeat_audit.json
summary.json
operations_effort.json
evidence_anchors.json
artifact_manifest.json
artifact_supermanifest.json
run_status.json
```

A fallback pre-inference artifact omits generation/scoring files and must still include the direct gates, inputs, control vectors, conformance, quarantine, run manifest/status, summary, operations effort, manifest, and supermanifest. Validation output is outside both lists and lives in the validation bundle.

## 16. Harness/feasibility fallback lane

If any pre-inference gate fails, the registered fallback is not relaxation. It is:

- outcome exactly `INSTRUMENT_INVALID` or `INFEASIBLE_ENVIRONMENT` as applicable;
- zero model eval inference;
- direct failing artifact preserved;
- mock-only end-to-end validation evidence preserved;
- exact resource measurements and reason no inference started;
- no capability or incapacity claim.

If generation starts and then stops early, outcome is instead `INCOMPLETE_NO_MODEL_EVIDENCE`; the fallback cannot retroactively substitute for measurement. Incomplete means exactly incomplete: no partial rows are scored as confirmatory evidence.

## 17. Exact result publication duties

Publication must print beside every result:

- finite fixed-artifact frame;
- three seeds are strata, not replication;
- comparator labels are non-oracle;
- oracle dominance and circularity;
- severity/cost outputs are descriptive unitless weights, not calibrated dollars;
- calibration is exploratory;
- stability is correctness-stability only;
- procedural blinding/anchoring limitations;
- no external financial, human-agreement, semantic robustness, model-family, serving-generalization, or generator-population claim.

The summary cost block separately reports download, preflight, health, eval, repeat, cache-hit, scoring, validation, finalization wall/CPU/tokens/bytes, paid API USD exactly zero, GPU seconds exactly zero, and human labels exactly zero.
