# HSR-micro-v1.2 corrective frozen protocol: strict printed-rule machine-contract micro measurement

**Freeze status:** binding once committed with the corrected HSR-micro harness. No model inference governed by this document may occur before that freeze commit, successful mock-only harness tests, and the procedural external freeze object in §2. This v1.2 corrective freeze follows the round-41 zero-generation `INSTRUMENT_INVALID` artifact and the first round-45 v1.1 corrective freeze. Both contain zero generation/outcome bytes. This is therefore a legitimate pre-inference repair, not a reinterpretation or overwrite of round-41 evidence or of the nonterminal v1.1 preflight executability probe. It remains a new measurement, not an amendment of D030 or D034 and not a reuse of their completion evidence.

**Scientific status:** narrow fixed-artifact instrument measurement. It is not general hidden-state validation, external financial validity, human agreement, semantic robustness, model-family ordering, production utility, or evidence that a model is preferable to the deterministic program.

## 1. Exact estimand and inferential frame

The estimand is finite and fixed-artifact:

> On exactly the frozen 180-task compact hidden-reconciliation evaluation artifact, whether the first temperature-0 completion of the pinned Qwen2.5-1.5B GGUF under the exact serving fingerprint satisfies the strict machine contract and correctly executes the printed witness-consensus/amendment/reconciliation algorithm often enough to clear the predeclared format, aggregate fixed-count, margin, and worst-scenario gates against the strongest registered non-oracle deterministic comparator.

The honest name of the construct is **strict printed-rule machine-contract execution on a narrow synthetic artifact**. The input evidence and rules are printed; only the answer key is hidden. Strict serialization, truncation, quantization, serving stability, witness comparison, simple state updating, and reconciliation are bundled in the primary endpoint. Component endpoints are diagnostic and do not separate those causes.

The 180 rows are a census of one fixed artifact, not a random sample. Count differences are exact finite-artifact facts. The three seeds are strata, not replication. Repeat rows are a correctness-stability screen, not replication and not proof of determinism. Power values in §13 are planning artifacts only and are never label gates, uncertainty intervals, or evidence that a positive result is likely.

A positive result means only that this one small quantized local model, under this exact serving fingerprint, beat one fixed non-oracle programmatic comparator ladder on this fixed compact synthetic artifact. It remains far below the deterministic oracle. A negative result is absence of the registered fixed-artifact separation, not proof of incapacity.

## 2. Freeze root, procedural external anchor, and harness closure

Freeze sequence:

1. Implement generator adaptation, compact renderer, comparators, parser/schema conformance corpus, audit verifier, scorer, read-only validator, mutation gates, generation driver, cap/RAM accounting, artifact sealing, and cost closure.
2. Perform no model forward evaluation. Tokenizer-only witness/context audits occur only in preflight after this freeze and are intercepted before forward evaluation.
3. Commit this protocol and harness together at a clean git revision, the **freeze commit**.
4. Run mock-only tests with outputs outside the repository.
5. Write `protocol_freeze.json` outside both the repository and evidence directory. It binds the freeze commit, protocol hash, canonical harness-file closure, clean-tree state, timestamp, mock report/log hashes, zero-inference attestation, and D030/D034 quarantine statement. It does not contain its own hash.
6. Copy it byte-for-byte into evidence before preflight and record its SHA-256 in `run_manifest.json`.
7. Only then may download/preflight/health/eval/repeat begin.

This is a **procedural external copy/anchor**, not an immutable independent timestamping authority. The git commit is content-addressed evidence of committed bytes; clean-tree state, zero-inference mock evidence, and the external copy are operator self-reports unless independently verified. Hash chains are tamper evidence, not proof against a motivated pre-anchor operator.

The canonical harness-file closure is the exact `HARNESS_FILES` list in `experiments/hsr_micro_v1/write_freeze.py`. It must include this protocol; the hidden-state generator and comparator dependencies; the HSR renderer/measurement module; audit verifier; conformance module; serving script; preflight, generation, scoring, validation, sealing, validation-sealing, cost-closure, mock-test, freeze-writing scripts; and mock tests. A missing file makes the freeze invalid. The freeze object hashes every listed file byte-for-byte.

After the freeze commit, any change to model, prompt, renderer, parser, schema, comparator, sample, seed, endpoint, gate, stopping rule, cache identity, serving configuration, generation order, repeat derivation/audit, scoring, validation, or outcome-label program makes the affected result post hoc.

## 3. Binding D030/D034 quarantine

D030/D034 completion text, correctness outcomes, lenient parses, finish reasons, output-content diagnostics, and content-adjacent diagnostics may not be inspected or used for HSR-micro design, implementation, debugging, mock fixtures, prompt/parser/comparator/cap selection, or outcome-dependent tuning.

The only permitted facts are pre-enumerated operational facts: row counts, wall/CPU/token totals, prompt-token metadata, cap accounting, launch/cache metadata, hashes, artifact absences, aggregate load/residual statistics, and facts already present in protocols/reports. `d030_d034_quarantine.json` uses schema `d030-d034-quarantine-v2` and must inventory the full D030 and D034 filename surface whose schemas can contain completion text, correctness outcomes, lenient parses, finish reasons, output-content diagnostics, or content-adjacent diagnostics. It lists paths, bytes, SHA-256 values, and binding categories as an integrity control and attests that mock completions are synthetic, not paraphrases. Hashing quarantined files for inventory is permitted; semantic content inspection is not.

The 64-token output cap is justified independently by exact schema witnesses plus budget constraints. It is not justified by D030 completion-length diagnostics.

## 4. Model, weights provenance, and serving fingerprint

Exactly one scored arm:

- id: `qwen2.5-1.5b-instruct-q4_k_m`;
- repository: `Qwen/Qwen2.5-1.5B-Instruct-GGUF`;
- revision: `91cad51170dc346986eccefdc2dd33a9da36ead9`;
- file: `qwen2.5-1.5b-instruct-q4_k_m.gguf`;
- exact resolve URL: `https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf`;
- bytes: `1,117,320,736`;
- SHA-256: `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`;
- license: Apache-2.0 as published with the repository.

The SHA-256 and byte count are binding content identity. Preflight must record resolved public revision/URL, download or pre-existing-path state, post-verification hash/bytes, license source/text or exact license-file hash when available, and environment fingerprint. If exact revision/byte/hash provenance cannot be established before inference, outcome is `INFEASIBLE_ENVIRONMENT`; no fallback model exists.

Serving:

- `llama-cpp-python` exactly `0.3.38` from the locked environment;
- loopback only; one request at a time;
- `n_ctx=1024`; constructor seed `0`;
- `n_threads=2`, `n_threads_batch=2`;
- one user message exactly equal to the compact row prompt;
- no system prompt, examples, tools, retrieval, grammar, schema constraint, corrective retry, oracle feedback, cache reuse across repeat, or human intervention;
- `temperature=0.0`; `max_tokens=64`; one first completion per evaluation row.

Paid API USD, GPU seconds, and human labels are exactly zero.

## 5. Fixed suite, compact rendering, and exact consensus semantics

State generation uses deterministic hidden-reconciliation v0 state semantics, but this is a new suite with new seeds, compact rendering, opaque order, and output cap. D030/D034 artifacts are not reused.

- train seed/tasks: `8101` / `240`, used only to fit `modal_constant`;
- evaluation seeds: `8001`, `8002`, `8003`; 60 tasks per seed; total 180;
- concatenation: ascending seed, then generator task order;
- exact state canonicalization: JSON sorted keys, compact separators, UTF-8, over `initial_state` values in concatenation order;
- train state SHA-256: `5898bd1dbddbfd3aa990a452cd4a04bc2134eb74cbeb8f09c0d8989a3a7ce0a5`;
- eval state SHA-256: `db66eb722ddee3545d88f38167706d0c354b1685323bc9048fea5437c3db052b`.

Pre-inference integrity requirements include exact train/eval state SHA-256 values; zero train/eval state-signature, compact-prompt-hash, and case-reference overlap; 180 unique eval states/prompts/case references/witness-multiset signatures; and zero explicit answer-key material in generation inputs. Each fact is an independent executable gate in preflight and is independently recomputed by validation. Any mismatch is `INSTRUMENT_INVALID`.

Exact gold/severity mixture for the fixed state artifact:

| verdict | count |
|---|---:|
| `BOOK_AS_IS` | 72 |
| `HOLD_REVIEW` | 39 |
| `REPAIR_AMOUNT` | 18 |
| `REPAIR_DATE` | 18 |
| `REJECT_DUPLICATE` | 18 |
| `REPAIR_BENEFICIARY` | 15 |

Severity counts: LOW 72, MEDIUM 57, HIGH 33, CRITICAL 18. Severity is descriptive and uncalibrated.

### 5.1 Byte-exact compact rendering

The renderer is `render_compact_prompt` in `src/lossbench/vnext/hsr_micro.py`; its source bytes are part of the freeze. Exact properties:

1. output is UTF-8 text lines joined by `\n` and ends in exactly one trailing newline;
2. witness kinds are exactly `I` for initiation, `A` for amendment, `S` for settlement;
3. columns are exactly `source|kind|seq|ref|amount|ccy|beneficiary|value_date|booking_date`;
4. row order is the generator's shuffled witness order;
5. amount is the generator's exact two-decimal string; `value_date` is the payment value date; `booking_date` is the payment booking date and is part of consensus even though never amended;
6. absent payload fields are exactly `-`; source/kind/sequence are metadata and are not payment-payload consensus fields;
7. `PRIOR` is `PRIOR -` when empty, otherwise `PRIOR ` plus comma-separated references with no spaces;
8. no gold, scenario, severity, case identifier, verifier output, comparator output, or suite position appears in the prompt.

The printed consensus rule is exact equality over the rendered payment-field tuple `(ref, amount, ccy, beneficiary, value_date, booking_date)`, including dash entries, for the same kind+sequence. Because booking date is rendered, the prompt does not tell the model to compare hidden fields. The verifier uses the same projected semantics.

The beneficiary-overlap rule is exact: replace commas with spaces, uppercase, whitespace-split into sets `A` and `B`, compute `|A ∩ B| / |A ∪ B|` (Jaccard), or 0 if either set is empty; `overlap >= 0.5` is inclusive. Conformance cases pin overlaps 0.4, 0.5, normalization, and empty inputs.

Token gates:

- hard prompt-token ceiling: 640 per row under pinned chat preprocessing/tokenizer;
- completion cap: 64;
- maximum prompt+completion total 704, below `n_ctx=1024`;
- correct-output witness token limit: 56.

The exact minified witnesses ending in one newline are:

```json
{"verdict":"REPAIR_BENEFICIARY","applied_amendment":true,"final_amount":"999999.99","confidence":0.5}
{"verdict":"HOLD_REVIEW","applied_amendment":false,"final_amount":null,"confidence":0.5}
```

Tokenizer-only preflight must tokenize every chat-rendered prompt and both witnesses without forward evaluation. Any prompt over 640, prompt+64 over 1024, or witness over 56 is `INSTRUMENT_INVALID`; neither prompt nor cap may be relaxed after freeze.

### 5.2 Opaque order and keyed repeat derivation

`row_id = "row-" + first32hex(SHA256("HSR-micro-row-v1:" + eval_state_sha256 + ":" + suite_position))`.

Generation order is a fixed keyed permutation of positions `0..179` using `random.Random(seed).shuffle`, where the seed is the first 16 hex digits of `SHA256("HSR-micro-order-v1:" + eval_state_sha256)` interpreted as an integer.

`generation_input.jsonl` rows have exactly `order_index`, `row_id`, `prompt`, `prompt_sha256`, `input_state_sha256` and no other key.

Repeat positions are derived, not arbitrary: take the first 16 hex digits of `SHA256("HSR-micro-repeat-v1:" + eval_state_sha256)` as an integer seed, shuffle positions `0..179` with `random.Random(seed).shuffle`, take the first 36 shuffled positions, then sort them ascending. The exact positions are:

```text
[0, 2, 3, 20, 30, 31, 33, 44, 45, 46, 51, 56, 59, 60, 71, 74, 86, 88,
 90, 97, 111, 113, 115, 117, 124, 125, 129, 131, 132, 133, 137, 147,
 169, 170, 174, 178]
```

`repeat_input.jsonl` rows have exactly `repeat_slot`, `row_id`, `prompt`, `prompt_sha256`, `input_state_sha256` and no other key. Repeat rows do not carry `order_index`. Mock and real byte shape must agree exactly on keys; validation enforces this.

## 6. Scenario structure and deliberate missing hard structure

Scenario families remain ten cyclic strata, 18 tasks per family across the census. Exact structural facts that must be computed and published are:

- no multi-amendment chain exists;
- 108 tasks have one amendment sequence and 72 have none;
- settlement consensus exists in all 180 tasks;
- initiation consensus fails only in the 18 unsupported-conflict tasks;
- only three fixed witness sources exist;
- there are no competing valid amendments, no amendment-order conflict, no settlement-consensus failure, and no adversarial beneficiary/reference alphabet;
- ordinary noise preserves majority consensus except in the registered conflict construction.

These absences are not hidden. They limit construct breadth and are mandatory limitations in every result. HSR-micro is small partly because hard structure is absent; it is not a repair of hidden-state construct validity.

## 7. Comparator ladder, gates, and claim wording

Deterministic comparators are computed before inference and frozen in `control_vectors.json`:

| comparator | correct /180 | role |
|---|---:|---|
| `schema_only` | 0 | input-blind first-schema answer |
| `modal_constant` | 18 | train-only constant |
| `explicit_lookup` | 52 | shallow explicit/surface lookup |
| `naive_latest` | 89 | latest amendments without proper consensus |
| `consensus_no_amend` | 90 | consensus but ignores amendments |
| `consensus_amount_only` | 108 | strongest registered non-oracle comparator |
| `evidence_oracle` | 180 | circular consistency ceiling |

All comparator outputs are strict-schema objects; confidence is not correctness-graded. `evidence_oracle` dominates accuracy and marginal dollar cost by construction and must be printed beside every result. Comparator runtime is measured but is not a gate. The comparator ladder is adversarial but not neutral or independent.

Positive fixed-artifact gates:

1. strict schema-valid count at least 162/180;
2. strict contract-correct count at least 126/180;
3. strict contract-correct minus `consensus_amount_only` correct at least +18/180;
4. worst-scenario strict contract-correct count at least 1/18 in every scenario family.

Because the comparator count is fixed at 108, gates 2 and 3 are algebraically identical. This duplication is descriptive continuity, not an independent statistical test. The +18 margin is an arbitrary practical-importance threshold. The worst-family gate prevents a positive label from hiding one entirely unsolved scenario family, but a positive remains only aggregate strict machine-contract separation on this fixed artifact.

## 8. Strict/lenient scoring, components, calibration, and severity

Strict parsing: trim Unicode outer whitespace only; parse the entire remaining completion as one JSON value; reject NaN/Infinity/-Infinity and duplicate keys; require one object; no Markdown extraction, repair, or retry.

Strict schema requires exactly `verdict`, `applied_amendment`, `final_amount`, `confidence` with enum/boolean/null-or-two-decimal-string/finite-number-in-[0,1] types. Endpoints: strict parse, strict schema-valid, strict contract-correct, component correctness among schema-valid rows, lenient diagnostics only, repeat text/parse/schema/component/correctness changes separately, calibration descriptive statistics, scenario/seed/severity/component breakdowns.

Lenient parsing never upgrades strict evidence. `FORMAT_LIMITED` is a modifier when no-answer rate exceeds 0.05, lenient-minus-strict correctness exceeds 0.05, or lenient relabelling would change the outcome label. Exact lenient-relabelling semantics are frozen here: the counterfactual lenient label replaces strict parse/schema/correctness, the schema-valid count, and worst-family correct count with their lenient counterparts; strict repeat correctness changes remain the stability input. The primary strict label is never changed by this diagnostic.

Calibration population is strict-schema-valid rows only. Report eligible/excluded counts, mean confidence, empirical accuracy, mean confidence minus accuracy, Brier score, and fixed equal-width 10-bin ECE. Calibration is exploratory and never a gate.

Severity output is descriptive only. Report incorrect count and severity-weighted incorrect mass using frozen unitless weights LOW=0.2, MEDIUM=1, HIGH=10, CRITICAL=50. These are not calibrated dollars and do not restore the cost-sensitive thesis endpoint.

## 9. Requests, resource caps, RAM enforcement, and stop semantics

Exact generation plan: 3 health + 180 evaluation + 36 repeat = **219 generation requests maximum**; zero retries, shards, pass@k, corrective prompts, or resumes.

Hard resource caps:

| category | cap |
|---|---:|
| generation server+client CPU, health through repeat | 21,600 CPU-s |
| generation wall, health through repeat | 18,000 s |
| aggregate measurement CPU including download/preflight/health/eval/repeat/scoring/validation/finalization | 24,000 CPU-s |
| absolute measurement wall from first post-freeze preflight execution | 28,800 s |
| download wall | 3,600 s |
| preflight wall | 1,800 s |
| scoring wall/CPU | 900 s each |
| independent validation wall/CPU | 900 s each |
| final sealing wall/CPU | 600 s each |
| per-request timeout | 600 s |
| dispatch admission CPU reserve | **1,260 CPU-s** = 600 timeout × 2 threads + 60 client allowance |
| dispatch admission wall reserve | 610 s |
| server address-space hard rlimit | 8 GiB |
| server RSS tripwire | 6 GiB |
| total measurement process-tree RSS tripwire | 8 GiB |
| disk free before download | at least 6 GiB |
| disk free after weights/preflight | at least 2 GiB |
| evidence excluding weights/Python environment | below 512 MiB |

The phase wall maxima sum to 25,800 s and therefore fit inside the 28,800 s absolute cap with 3,000 s slack. They are maxima, not expected durations.

RAM enforcement has two distinct mechanisms. The server must be launched with a hard `RLIMIT_AS` address-space cap of 8 GiB; preflight must prove this rlimit can be set in a child without elevated privileges. RSS tripwires are independent polling measurements at a fixed one-second interval. A tripwire crossing is a classified terminal failure and `INCOMPLETE_NO_MODEL_EVIDENCE`; polling is not represented as hard containment. Total process-tree RSS is not a hard cap because cgroup enforcement is not available without elevated privileges. This boundary must be printed exactly.

Indivisible request semantics:

1. requests are indivisible;
2. before dispatch, write a hash-chained accounting snapshot containing generation wall/CPU, aggregate CPU, absolute wall, server PID/session, cumulative request count, reserve decision, RSS, and load average;
3. if any cap is met/exceeded or current usage plus reserve would cross it, dispatch is refused;
4. once dispatched, a request may finish or time out and is never partially counted or killed merely to make accounting compliant;
5. post-response cap crossing is a classified terminal row preserved only in raw/terminal logs, never mirrored into scored completion evidence, and outcome is permanently `INCOMPLETE_NO_MODEL_EVIDENCE`;
6. timeout, transport failure, server failure, missing row, cache inconsistency, early stop, or RSS tripwire is `INCOMPLETE_NO_MODEL_EVIDENCE`;
7. missing generation may never be resumed or completed later as confirmatory evidence.

Health completions are operational evidence only. If any fails structurally or times out, stop before evaluation as `INFEASIBLE_ENVIRONMENT`. Scoring refuses unless all 180 first eval completions and all 36 repeat completions exist and pass structural/cache/order validation. Incomplete means incomplete: no partial accuracy result.

## 10. Cost basis, feasibility uncertainty, and go/no-go

Exactly one cost basis is used: the 114-call low-thread Qwen smoke session `2026-12-02T215602Z-pid2584657`, filtered to exact model and cache misses. Mixed-shape rows, including six unlike high-cost launch rows, are excluded everywhere. The basis has 73,527 prompt tokens, 4,478 completion tokens, 3,470.53 CPU-s, 3,238.4582 wall-s, and mean 1-minute load about 15.43 on an 8-core VM. Rows do not themselves carry a threads key; the two-thread match is inferred from launch chronology/prose and is disclosed as uncertain.

The primary screen is a separate prefill/decode no-intercept fit, not a blended token ratio:

```text
CPU seconds/request  = 0.02592542*prompt_tokens + 0.34620971*completion_tokens
wall seconds/request = 0.00685314*prompt_tokens + 0.60564659*completion_tokens
```

At the 640/64 envelope: point projections are 8,486.18216256 CPU-s and 9,449.27870784 wall-s for 219 requests. The transparent stress screen applies a 25% adverse-load uplift, adds the observed p95 positive residual for every request (9.265152718048613 CPU-s and 12.496704960202871 wall-s per request), and adds heuristic model-load allowances of 10.41 CPU-s and 23.0089221 wall-s:

```text
stress_cpu  = 12,647.206148452646 CPU-s
stress_wall = 14,571.38569318443 wall-s
```

Preflight recomputes this exact separate-term screen using measured maximum prompt tokens. Go requires both stress values not to exceed their generation caps. This is a budgeting screen, not a statistical upper bound. Positive feasibility is therefore worded exactly as **feasibility uncertain; the transparent stress screen fits the caps**. Failure is `INFEASIBLE_ENVIRONMENT` with zero health/eval/repeat inference. Heavy-tailed shared-machine cost cannot be guaranteed.

## 11. Immutable artifact lifecycle

Artifacts are split into immutable pre-inference evidence, generation-phase raw mutable evidence, postrun completion files, and final sealed manifests. No preliminary manifest is mutated into a final manifest, and no `*_preinference` file is ever rewritten.

Pre-inference immutable files are exactly:

```text
protocol_freeze.json
predownload_environment.json
download_poststate.json
preuse_weights_verification.json
preinference_harness.json
mock_tests.log
preflight_context.json
cache_prestate.json
control_vectors.json
verifier_conformance.json
generation_input.jsonl
repeat_input.jsonl
post_preflight_environment.json
d030_d034_quarantine.json
run_manifest.json
run_status_preinference.json
summary_preinference.json
operations_effort_preinference.json
evidence_anchors_preinference.json
artifact_manifest_preinference.json
artifact_supermanifest_preinference.json
```

`summary_preinference.json` is provisional operational evidence only. Preflight writes none of the postrun/final names. A terminal no-generation fallback consists exactly of the immutable pre-inference files above; postrun and final names are absent rather than duplicated.

Raw mutable-until-generation-completion files are exactly the health/eval/repeat completion chains, server-call chains, dispatch accounting, terminal rows when present, cache, launch manifests, server/client logs, and `operations_effort_working.json`. After generation completion they are never edited except launch-manifest terminal metadata written before scoring.

Postrun completion files are exactly `run_status.json`, `operations_effort.json`, `summary.json`, `task_outcomes.jsonl`, and `repeat_audit.json`. The working operations file is the mutable generation-phase account; final `operations_effort.json` is written once from it when the run reaches a terminal postrun state. Final `summary.json` is written by the scorer for complete generation or by terminal incomplete handling; neither is a mutated pre-inference file.

Final sealed files are written once after scoring and before independent validation, then never edited:

```text
evidence_anchors.json
artifact_manifest.json
artifact_supermanifest.json
```

`evidence_anchors.json` records freeze-object and chain-head hashes but not its own or the final manifest hash. `artifact_supermanifest.json` must record both `artifact_manifest_sha256` and `evidence_anchors_sha256`; validation must enforce both. Validation output is never inside evidence. The validation bundle is separately sealed and contains exactly `validation_report.json` and `validation_manifest.json`. Evidence-sealing and validation-sealing cost sidecars are outside their sealed bundles, and final `cost_closure.json` is an external post-seal artifact; none is retroactively inserted into a sealed bundle.

Terminal lifecycle sealing is exact: in a terminal no-generation fallback, the immutable pre-inference supermanifest is already the terminal evidence seal, no postrun evidence-sealing stage exists, and validation-bundle sealing cross-links `artifact_supermanifest_preinference.json`; evidence-sealing cost is exactly not-applicable/zero while validation and validation-bundle sealing remain measured. In complete generation evidence, validation-bundle sealing cross-links final `artifact_supermanifest.json` and both evidence-sealing and validation-sealing costs are measured. Mixed/interrupted shapes fail closed rather than inventing a hybrid seal.

The validator expectation matrix has exactly two terminal evidence shapes: (1) terminal no-generation fallback, exactly the immutable pre-inference list; and (2) complete sealed generation evidence, the immutable list plus all registered raw mutable files, postrun completion files, final sealed files, and conditional terminal rows only when present. Artifact-manifest path coverage must exactly match the applicable terminal shape after excluding only the active manifest and supermanifest fixed-point artifacts themselves. Mixed/interrupted shapes are not complete confirmational evidence and fail closed rather than being silently coerced into either shape. Unexpected files fail validation according to that explicit matrix.

## 12. Validation, CPU accounting, mutation gates, and outcome failure

The validator is read-only with respect to evidence: it writes only a separate validation bundle. It independently reparses every raw completion, applies strict schema, uses the audit verifier implementation, recomputes endpoints/comparators/labels/repeat changes/calibration/severity/cost aggregates, and compares exactly to primary outputs. It must not import the primary scorer. Same-author/shared-Python correlated failure is an explicit limitation.

Mandatory additional checks:

1. dispatch generation CPU and wall are nondecreasing within eval and repeat;
2. initial repeat cumulative CPU/wall is at least final eval carry values, with exact reconciliation of server launch/reap accounting;
3. zeroed or downward-reset eval/repeat cumulative CPU fails validation;
4. eval/repeat final pre-reap CPU fields are nonzero/plausible and reconcile with dispatch/operations;
5. final supermanifest contains and matches both artifact-manifest and evidence-anchor hashes;
6. repeat rows exactly match the repeat-input schema and omit `order_index`;
7. evidence hashes before and after validation are identical;
8. validation failure after generation prevents every scientific label and yields exactly `VALIDATION_FAILED_NO_CONFIRMATIONAL_RESULT`.

Mock mutation gates must fail closed for at least: flipped completion byte, flipped server-call row, broken/reordered/wholesale-replaced chain with stale anchors, duplicate cache/completion key, missing eval row, missing repeat row, unexpected extra file, altered summary/comparator/calibration/severity counts, repeat/eval session confusion, stale serving fingerprint, malformed strict JSON scored correct, missing-confidence object schema-validated, altered artifact manifest, missing evidence-anchor hash in supermanifest, downward CPU reset, eval/repeat carry inconsistency, nonmonotonic wall/CPU, repeat cache use, incorrect repeat-row shape, postrun filenames appearing in terminal pre-inference fallback evidence, corrupt suite-integrity gate evidence, marker-only or incorrect overlap-conformance audit evidence, and narrowed D030/D034 quarantine inventory. Cap constants/arithmetic, real-preflight conformance handling of no-`text` overlap rows, exact fixture lifecycle shape, and frozen lenient-relabelling semantics are explicit regression tests. Mutation tests operate only on copies and do not prove detection of a motivated operator who regenerates all anchors.

Reference and audit implementations must agree on all 180 gold derivations, all comparator outputs, and a frozen conformance corpus covering malformed JSON, duplicate keys, Unicode whitespace, nonstandard constants, confidence boundaries, null/final_amount combinations, missing/extra keys, enum/type failures, amount-format failures, trailing content, valid boundary objects, and beneficiary-overlap normalization/boundary cases. Beneficiary-overlap conformance rows are arithmetic vectors with no `text` key; preflight and validation must independently recompute their overlap values rather than trusting a marker.

Full-scale mock artifacts must use 180 eval rows and 36 repeat rows with real file shapes, hash-chain lengths, accounting rows, cache rows, server rows, completion key shapes, and realistic positive/negative fixtures. Mock completions are synthetic and are not model evidence.

## 13. Planning-only power artifact

Exact binomial values from the round-36 design are retained solely as a planning artifact: at hypothetical homogeneous independent correctness probabilities p=0.60, 0.65, 0.70, 0.75, 0.80, 0.85, power for `X>=126` is approximately 0.003436149, 0.090931224, 0.536683468, 0.946748922, 0.999490485, 0.999999900. At schema-validity q=0.95, probability of at least 162/180 is 0.9981790643045848. Dependence is unknown; Fréchet joint lower bounds are planning-only. The artifact is cyclic and heterogeneous, correctness varies by scenario, and no exact joint power point is claimed. These values do not make a positive outcome likely and are never a gate.

If all 36 repeat correctness outcomes are unchanged, the exact one-sided 95% upper instability bound under a homogeneous independence planning model is `1 - 0.05^(1/36) = 0.07984650951989436`. This does not exclude prompt-dependent or correlated instability.

## 14. Exact outcome labels and precedence

| label | rule |
|---|---|
| `INSTRUMENT_INVALID` | fixed suite, comparator count, verifier agreement, integrity, token-contract, freeze-provenance, harness, leakage-scan, mock/mutation, repeat-schema, or artifact-schema gate fails before inference |
| `INFEASIBLE_ENVIRONMENT` | weights/hash/revision/disk/memory/engine/dependency/context/cost/RAM preflight fails before inference, or health generation fails structurally |
| `INCOMPLETE_NO_MODEL_EVIDENCE` | any registered generation is missing, timeout/transport/server/client failure occurs, cap/RSS/early stop fires, no-resume applies, or complete first-response provenance cannot be established |
| `VALIDATION_FAILED_NO_CONFIRMATIONAL_RESULT` | mandatory independent validation mismatches or cannot validate a completed artifact |
| `BELOW_STRONGEST_NON_ORACLE_PROGRAMMATIC_COMPARATOR_FIXED_ARTIFACT` | strict correct count is at most 90/180 |
| `FIXED_ARTIFACT_STRICT_MACHINE_CONTRACT_COMPARATOR_SEPARATION_STABLE` | positive gates hold and repeat correctness changes are zero |
| `FIXED_ARTIFACT_STRICT_MACHINE_CONTRACT_COMPARATOR_SEPARATION_STABILITY_SENSITIVE` | positive gates hold and one or more repeat correctness changes occur |
| `SEPARATION_NOT_OBSERVED_FIXED_ARTIFACT` | none of the above applies |

`STABLE` means zero correctness changes in the 36-row repeat screen only. It does not mean byte-identical text, deterministic serving, or population stability. Lenient diagnostics never rescue a failed validation or negative feasibility lane.

## 15. Fallback lane and publication duties

If any pre-inference gate fails, the registered fallback is exact `INSTRUMENT_INVALID` or `INFEASIBLE_ENVIRONMENT`, zero model eval inference, direct failing artifacts preserved, mock-only validation evidence preserved, exact resource measurements and reason inference did not start, and no capability or incapacity claim. If generation starts and stops early, outcome is `INCOMPLETE_NO_MODEL_EVIDENCE` and the fallback cannot retroactively substitute for measurement.

Every published result must print finite fixed-artifact scope; seeds as strata; non-oracle comparator labels; oracle dominance/circularity; worst-family gate; missing hard scenario structure; descriptive severity; exploratory calibration; correctness-only stability; planning-only power; cost uncertainty; procedural anchoring/blinding; RAM enforcement boundaries; no external financial, human-agreement, semantic robustness, model-family, serving-generalization, generator-population, or economic-usefulness claim; exact paid API/GPU/human-label zero costs; exact wall/CPU/token/byte costs and measurement boundaries.

Final cost closure must state exactly what self-measurement cannot include. Cache hits and phase rows are subaccounts, not additive totals. The final sidecar-writing act itself and unobservable short-lived OS child CPU are named residual exclusions rather than falsely claimed as exact. Unknown effort is null or explicit unknown, never zero.
