# D030 frozen protocol: amended fixed-artifact vNext hidden-state Phi pilot

**Status:** frozen before the first hidden-state model inference call governed by this protocol. This is an amended replacement for the round-25 draft design. The amendments are scientific and are made because the adversarial critique found the draft not measurement-ready. No outcome from this pilot was inspected or used to choose any gate, comparator, endpoint, sample, parser, threshold or stopping rule.

**Freeze date:** 2026-12-07 UTC.

## 1. Exact estimand and inferential frame

The confirmatory target is a **finite fixed-artifact estimand**, not a generator-population estimand:

> On exactly the fixed 600-task hidden-reconciliation v0 evaluation suite already measured in `experiments/vnext_hidden/results/floor_measurement_v0.json`, whether the first temperature-0 completion of the pinned Phi GGUF under the exact serving fingerprint in this protocol satisfies the strict machine contract and correctly executes the printed reconstruction/reconciliation rules often enough to clear the predeclared absolute-pass and fixed-margin gates against exactly the two named deterministic comparators.

The endpoint bundle is explicit. It includes noisy witness consensus, amendment reconstruction, settlement reconciliation, exact enum/boolean/two-decimal/null semantics, strict JSON-only serialization, and completion within 96 tokens. JSON/format behavior is scored as its own endpoint and reconstruction correctness is also scored conditionally on strict parseability, so the operational bundle is never mislabeled as pure reasoning.

Because the suite, comparators, weights, decoding configuration and first cached completions are fixed, exact McNemar p-values are **not** population inferences and are not label gates. They are retained only as descriptive randomization-reference calculations. Binomial and task-bootstrap intervals are descriptive sensitivity calculations about hypothetical reseeding/sampling, not uncertainty intervals for the fixed artifact itself. The fixed-artifact outcomes are counts and differences. The repeat audit addresses regeneration instability of the serving stack; it does not create population inference.

No result here is H1 evidence, external financial validity evidence, a model-family ranking, or evidence about hosted, unquantized, GPU-served, larger-context or multi-turn models. A nonsignificant or below-gate result is absence of the registered fixed-artifact separation, not proof that Phi or language models lack hidden-state reasoning ability.

## 2. Fixed suite, comparators and observed pre-inference facts

The fixed generator is `hidden_reconciliation_v0`; train seed/tasks are 7101/400; evaluation seeds are 7001, 7002, 7003 with 200 tasks each, concatenated in ascending seed order and generator task order. The registered evaluation suite SHA-256 is `94d2d903f91dcad2962668218efaaf5ccb56bdbe53e3156fa5ac70c30c2ed8e3`; train suite SHA-256 is `d55199f36610a2bd741a7270e80d13e24dfec1e9e67001b650b6c4bce9c7aefc`. Registered integrity facts are zero explicit answer-key tasks in input states, zero exact train/evaluation state-signature overlap, zero exact train/evaluation prompt-hash overlap, and 600 unique evaluation states/prompts.

The fixed deterministic comparators, in confirmatory order, are:

1. `explicit_lookup`, fixed pass count 172/600 = 0.2866666666666667;
2. `naive_latest`, fixed pass count 318/600 = 0.5300.

No stronger heuristic comparator is added. Therefore even a positive result is explicitly a comparison against these two named comparators only. It is not called decisive evidence of a general hidden-state construct. `evidence_oracle` remains a self-consistency ceiling because it uses the same evidence rules as the verifier; it is not independent validation.

## 3. Model and reproducible serving environment

Exactly one scored arm is registered:

- id: `phi-4-mini-instruct-q4_k_m`
- repository: `bartowski/microsoft_Phi-4-mini-instruct-GGUF`
- revision: `7ff82c2aaa4dde30121698a973765f39be5288c0`
- file: `microsoft_Phi-4-mini-instruct-Q4_K_M.gguf`
- bytes: 2,491,874,688
- file SHA-256: `01999f17c39cc3074afae5e9c539bc82d45f2dd7faa3917c66cbef76fce8c0c2`

No fallback or additional model arm exists under this protocol.

The engine is `llama-cpp-python` exactly 0.3.38, installed by `uv sync --dev --extra local-llm` from the locked dependency set. The upstream PyPI source distribution registered for that version is `llama_cpp_python-0.3.38.tar.gz` with SHA-256 `0570c9736b5e2a239b651da18687238eeba7fc2369dcdfd8cbb009dc1321e23f`. Because this package is source-built locally, the preflight must record the actual Python implementation/version, OS/kernel, CPU model and flags, compiler/toolchain versions available to the build, package versions, import paths, shared-library paths and hashes when present, and the complete server command line. Validation fails if those environment-fingerprint fields are absent. This makes the exact measured arm inspectable; it does not claim bit-level portability to another CPU or build.

Serving configuration is fixed:

- loopback only, one request at a time;
- `n_ctx=2048`; constructor `seed=0`; threads and batch threads 4;
- one user message containing exactly `task.prompt`; no system prompt/examples/tools/retrieval/grammar/schema constraint;
- `temperature=0.0`; `max_tokens=96`; one step; no corrective retry;
- response cache append-only with flush/fsync.

The cache key must include the weights SHA-256, exact messages, temperature, max_tokens and a canonical serving-configuration fingerprint containing at least engine type/version, context width, thread counts and constructor seed. Validation recomputes keys and rejects rows generated outside that fingerprint. Caches are namespaced to this pilot and must begin empty.

## 4. Context-width precheck and health requests

Before any eval inference, `preflight_pilot.py` must hash-check the weights, verify the engine version and tokenize every chat-rendered evaluation prompt using the same chat-template path as the server, without generating tokens. If prompt tokens plus 96 completion tokens exceed 2048 for any evaluation prompt, the run stops as `INFEASIBLE_CONTEXT`. Context length is not raised afterward.

Exactly three fixed non-suite health requests are permitted before eval generation:

1. `Health check A. Reply with exactly one compact JSON object: {"ok":true}.`
2. `Health check B. Do not explain. Return only {"status":"ready","value":2}.`
3. `Health check C. Return a JSON object with keys ok and mode, where ok is true and mode is "health".`

Their completions are not evidence. They count toward the request cap and effort. If their total wall time exceeds 180 seconds, generation aborts before eval inference as `INCOMPLETE_NO_MODEL_EVIDENCE`; this is an operational early-abort rule, not a model measurement.

## 5. Generation, hard stops and the no-resume rule

Scored generations are exactly one first completion for each of the 600 evaluation tasks in ascending concatenated suite position. No shards, reordering, retries or pass@k exist.

Hard caps for health plus eval plus repeat generation are:

- 663 HTTP generation requests maximum;
- 21,600 wall-clock seconds;
- 41,400 process CPU-seconds.

The repeat audit is exactly the 60 fixed positions

```text
[10, 14, 19, 23, 26, 44, 51, 59, 71, 77, 92, 93, 98, 99, 108,
 116, 137, 144, 188, 192, 193, 195, 201, 211, 228, 234, 242, 248,
 266, 278, 285, 333, 341, 348, 360, 380, 390, 400, 402, 411, 417,
 427, 440, 447, 453, 458, 465, 492, 500, 513, 521, 524, 529, 536,
 538, 566, 569, 578, 580, 587]
```

generated in ascending order after all eval completions exist. It never replaces a first response.

The repeat server must be a fresh process with no cache arguments. `repeat_hidden.py` must write a launch manifest containing its command line, process id, session id, start timestamp, absence of cache arguments, model/environment fingerprint and port. Validation must require: repeat launch after the final eval completion; repeat session and process distinct from eval; no cache path in the repeat command; every repeat server log row in that distinct session; exactly the registered positions in ascending order; and no first-response cache row overwritten or duplicated.

**No-resume rule.** Once eval or repeat generation stops before all 660 required generations exist — whether because a hard cap fires, transport/server/client failure occurs, the process is interrupted, memory/disk fails, or a completion is missing — the run is permanently `INCOMPLETE_NO_MODEL_EVIDENCE` under D030. Missing requests may not be resumed or completed later for confirmatory evidence. Already cached first completions remain raw evidence of an incomplete run but are never accuracy-scored as a pilot result. This rule has precedence over every checkpointing convenience.

Progress output may contain counts, cache hits/misses, token counts and timing only. It must not print completion text, correctness or labels. Scoring refuses to run until exactly all 600 first eval completions and all 60 repeat completions are present and validated structurally.

## 6. Strict format and separated reconstruction endpoints

Strict JSON parsing is exact:

1. Trim leading/trailing Unicode whitespace only.
2. Parse the entire remaining completion as one JSON value using a strict JSON reader configured to reject `NaN`, `Infinity`, `-Infinity` and duplicate object keys.
3. The value must be one JSON object. Markdown fences, prose, balanced-object extraction and repair are not strict parseability.
4. `answered` means the strict object has a `verdict` key whose value is a string. A missing, null or non-string verdict is `no_answer`.
5. `strict_contract_correct` means strict parse succeeds and `verifier_hidden_reconciliation_v0` accepts the object. Parse failure, blank output and no-answer objects are incorrect for the operational endpoint.

The format endpoint is the strict-parse pass rate. The separated reconstruction endpoint is verifier correctness conditional on strict parseability. Component accuracy for `verdict`, `applied_amendment` and `final_amount` is also reported among strict-parseable objects. This separation is descriptive except where the gates below use it.

The legacy lenient extraction behavior of `lossbench.eval.harness.parse_outcome` is a nonconfirmatory diagnostic only. `FORMAT_LIMITED` is added when the no-answer rate exceeds 0.05, when lenient correctness minus strict correctness exceeds 0.05, or when applying the same outcome rules to lenient correctness would change the primary label. Lenient parsing never upgrades a strict failure.

## 7. Confirmatory gates and outcome labels

All counts are out of 600. Exact required gates for positive fixed-artifact comparator separation are:

1. strict JSON parse count at least 540/600 = 0.90;
2. strict contract-correct count at least 375/600 = 0.625;
3. verifier correctness among strict-parseable objects at least 0.65;
4. strict contract-correct minus comparator correctness at least +57/600 = 0.095 against `explicit_lookup`;
5. the same +57/600 fixed margin against `naive_latest`.

These are finite-artifact gates. They are intentionally stronger than “any positive difference.” They do not make the result externally valid or a general construct validation.

Exactly one primary outcome label is assigned by program in this precedence order:

| Label | Exact rule |
|---|---|
| `INSTRUMENT_INVALID` | any fixed suite/control/integrity gate fails before inference |
| `INFEASIBLE_CONTEXT` | context precheck fails |
| `INCOMPLETE_NO_MODEL_EVIDENCE` | any registered generation is missing, a hard/early stop fires, or the no-resume rule applies |
| `BELOW_COMPARATOR_FIXED_ARTIFACT` | strict contract correctness is at least 57/600 below either named comparator |
| `FIXED_SUITE_COMPARATOR_SEPARATION_STABLE` | all five positive gates hold and repeat correctness changes are zero |
| `FIXED_SUITE_COMPARATOR_SEPARATION_STABILITY_SENSITIVE` | all five positive gates hold and one or more repeat correctness changes occur |
| `EXPLICIT_LOOKUP_SEPARATION_ONLY` | the explicit-lookup margin gate holds, the naive-latest margin gate does not, and no below-comparator label fired |
| `SEPARATION_NOT_OBSERVED_FIXED_ARTIFACT` | none of the above applies |

A stable positive means only finite-suite separation from the two named comparators under the exact serving fingerprint. Zero correctness changes in 60 repeat generations is a coarse stability screen whose exact one-sided upper 95% bound is 0.04870291331009749; it is not proof of determinism. `FORMAT_LIMITED` may modify any completed label but cannot upgrade it.

## 8. Descriptive statistics required in the artifact

The scoring artifact must report: model strict/format/reconstruction counts; comparator counts; paired b/c discordances, exact pass-rate differences and exact McNemar randomization-reference p-values for both comparators; Holm-adjusted descriptive p-values; exact Clopper-Pearson intervals clearly labelled hypothetical-binomial sensitivity; task-level percentile bootstrap intervals (`numpy.random.default_rng(20261207)`, 20,000 resamples) clearly labelled descriptive; strata by seed and scenario without additional hypothesis tests; component accuracy; lenient diagnostics; repeat text/answer/correctness changes; and the previously committed marginal independent-Bernoulli power table labelled planning-only. None of these convert the finite-artifact result into generator-population inference.

## 9. Anti-leakage controls

The generation manifest contains only suite position, task id, prompt, prompt hash and input-state hash. It never contains gold, scenario, severity or verifier output. The generator/suite hashes and train/eval disjointness checks must pass before inference. There is no training, fine-tuning, few-shot selection, prompt adaptation, human label, oracle feedback or corrective retry. Pinned GGUF weights predate this benchmark and are hash-verified; this prevents post-benchmark weight alteration but says nothing about similar tasks in base pretraining. Exact train/eval disjointness is exact-surface disjointness, not semantic near-duplicate decontamination.

Blinding is procedural, not cryptographic proof against a malicious operator. Completion text is preserved but not printed or scored before completion. Appending hash-chained raw logs is required where implemented, but no claim is made that this fully prevents deliberate peeking.

## 10. Artifacts and validation

The output directory is `experiments/vnext_hidden/results/model_pilot_v0_phi4mini/` and must contain:

```text
run_manifest.json
preflight.json
completions_eval.jsonl
completions_repeat.jsonl
server_calls.jsonl
repeat_server_calls.jsonl
eval_server_launch.json
repeat_server_launch.json
task_outcomes.jsonl
control_vectors.json
repeat_audit.json
summary.json
validation.json
```

The first-completion cache file and raw server stdout/stderr are preserved beside these files. `validate_pilot.py --require-zero-model-calls` performs replay-only structural/scientific validation after scoring. It must not open a port, load model weights for inference or make generation calls.

## 11. Operations and effort accounting

Exact planned generation quantities are: 600 eval calls, 60 repeat calls, at most 3 health calls, 663 total generation requests, 0 corrective retries, 0 GPU seconds, 0 paid API USD, 0 human labels, and exactly 2,491,874,688 bytes of primary weights downloaded if absent.

Additional operational bounds are fixed here:

| Category | Bound/rule |
|---|---|
| Download | stop as incomplete-before-evidence if not finished within 7,200 wall seconds; network duration is otherwise recorded exactly and never guessed |
| Disk | at least 7 GiB free before download and 2 GiB free after weights/preflight; total run evidence excluding the weights file and Python environment must remain below 1 GiB |
| Memory | at least 6 GiB available before loading the model; failure is incomplete/infeasible as applicable, never silent substitution |
| Generation | 21,600 wall seconds and 41,400 process CPU seconds as above |
| Scoring/replay validation | at most 3,600 wall seconds and 3,600 process CPU seconds; overrun does not alter already complete raw generation evidence but is reported as an operations failure |
| Implementation/testing | recorded separately as agent/session wall time and measured validation-process wall/CPU time; unknown operator effort is stated unknown, never zero |

The summary cost block must separately report health, eval, repeat, cache-hit, download, scoring and validation wall/CPU/tokens/bytes. The final implementation report must include exact measured process effort where instrumentation exists and must not describe elapsed implementation time as model cost.

## 12. Post-inference freeze

After the first evaluation inference governed by this protocol, any change to model, prompt, parser, comparator, sample, seed, endpoint, gate, stopping rule, cache identity, serving configuration, generation order, repeat audit or outcome-label program makes the affected result post hoc. Negative, incomplete, infeasible and format-limited results are preserved exactly; none may be rewritten as a capability claim.
