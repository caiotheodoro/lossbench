# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### 2026-12-13: consumer CLI metrics/simulate contract v2

- **The `metrics check` and `simulate` CLI outputs are deliberately breaking
  schema-labelled v2 contracts.** `metrics check` treats one element of an
  input `errors` array as one decision case, pools loss over all flattened
  cases, and emits exactly the eleven `lossbench-cli-metrics-output-v2` keys.
  It never substitutes constant confidence for missing confidence: complete
  explicit confidence/correctness coverage is required for numeric ECE, while
  absent or incomplete coverage is reported through `ece: null` and
  `ece_status`. `simulate` admits rows atomically, copies one validated
  calibrated-probability representation into the in-memory event, includes
  otherwise valid rows with no estimate under the canonical unknown-risk
  semantics, and emits exactly the seventeen
  `lossbench-cli-simulate-output-v2` keys.
- **Migration.** Use `n_input_lines` only when input line packaging was
  intended; use `n_decision_cases` for elementary cases. Use
  `severity_weighted_loss_mean_per_case` or `severity_weighted_loss_raw_sum`
  instead of legacy `severity_weighted_loss`. Numeric v1 fallback ECE has no
  measured-ECE migration. Use `total_loss_before` and `total_loss_after`
  instead of `before` and `after`. Exact-shape consumers must gate on
  `schema`. There is no dual v1/v2 output mode and there are no silent
  aliases. Because v1 metrics output depended on line packaging and v1
  simulate output could depend on silent deletion or zero injection,
  historical ad hoc outputs are not numerically migrated; recompute them from
  original inputs under v2 when comparison is needed. This consumer CLI
  correction changes no stored measurement, scientific result, claim status,
  release state, endpoint behavior, or benchmark evidence.

### 2026-12-13: proxy capture-recording hygiene

- **Proxy capture no longer fabricates token usage or hidden retries.** The
  OpenAI-compatible recording proxy now constructs its client with
  `max_retries=0` and copies provider prompt/completion token counts only
  when both are genuine non-negative integers. Missing, malformed,
  wrong-typed, negative, boolean, or failure-path usage is recorded as an
  empty `token_usage` object rather than character-derived estimates. This
  is capture-recording hygiene only: it changes no stored measurement,
  completion, scoring rule, H1/pass@1 evidence, claim status, or endpoint
  eligibility, and the separately adjudicated CLI metrics/simulate defects
  remain unresolved.

### 2026-12-12: publication metadata and dataset-card contract

- **Package publication metadata is explicit.** `pyproject.toml` now wires
  the readme, Apache-2.0 license expression and license file, authors,
  maintainers, classifiers, keywords, and source/issue/changelog URLs.
  `CITATION.cff` records software citation metadata consistent with version
  `0.1.0`, and `CONTRIBUTING.md` records validation, immutable-evidence, and
  no-unauthorized-publication boundaries. This is metadata machinery only:
  it does not claim a package-index upload, a new release tag, or live Hub
  state.
- **The Hugging Face dataset card is a stricter render contract.** The card
  now carries a pinned-source Quick Start using
  `load_dataset("caiotheodoro/lossbench-finance-v1")`, a type-accurate scoring
  example, field-by-field exported-row documentation including nested object
  variants, programmatic curation/no-human-annotation disclosure, numbered
  bias and limitation boundaries, and retained contamination, severity,
  cost-model, coverage, evidence, privacy, and human-override caveats.
- **Shared metric definitions ship in the local payload.** The publisher
  validates package/citation/changelog/contributing/metric-definition
  consistency and copies exact `CHANGELOG.md`, `CITATION.cff`,
  `CONTRIBUTING.md`, and `metrics/definitions.md` bytes into the staged
  payload before fail-closed governance scanning. Changelog inclusion is
  provenance wiring, not release evidence. Missing files, inconsistent
  metadata, strict-template failures, a dirty tracked source tree, malformed
  source revision, or scanner findings abort before replacement or upload.
  No external publication was performed (`docs/DECISIONS.md` D070).

### 2026-12-09: HSR frozen-closure correction

- **The frozen harness bytes are restored exactly.** `src/lossbench/eval/harness.py`
  again matches the HSR-micro r45 `protocol_freeze.json` record (16,400 bytes,
  SHA-256 `d4b58448ca31d1d6a3cf798aa0e22a1ad864055a21687f640a9e230e90e9a8ae`).
  Extension dispatch is preserved outside that frozen closure: registration
  installs custom verifiers on a process-local synthetic module and uses the
  harness's existing mutable module-name seam, while shipped finance-v1
  verifiers keep the original lazy-import path unless explicitly replaced.
  `docs/post-freeze-divergences.json` is empty and any future undeclared or
  incorrectly decision-bound frozen-closure drift fails closed. No measurement
  evidence or `protocol_freeze.json` byte was edited.

### 2026-12-09: domain and runner reusability hardening

- **One explicit extension seam.** `lossbench.extensions` now provides the
  supported in-process `register_domain` / `validate_domain` and
  `register_runner_kind` APIs. The canonical `DOMAINS` tuple remains frozen
  for measurement compatibility; `registered_domains()` and
  `registered_runner_kinds()` expose deterministic extension-aware ordering.
  `EvalHarness` resolves custom verifier names through the registration-owned
  process-local dispatch bridge described above. Shipped finance-v1
  domain/verifier ownership is initialized before any
  public registration call, and the lazy vNext verifier name is reserved, so
  verifier-name collision behavior is independent of `lossbench.generate`
  import order. Registering over a shipped finance-v1 domain requires explicit
  `replace=True`; results across such a replacement are not comparable. This
  is a deliberate breaking correction to the initially introduced extension
  behavior, in which a verifier-only registration could claim a shipped
  verifier name before `lossbench.generate` was imported.
- **Custom YAML is strict.** Cost-profile and policy YAML loading rejects
  missing files, malformed or multi-document YAML, duplicate keys, unknown
  top-level/nested fields, schema errors and invalid severity-cost mappings;
  paths are exact rather than implicitly appending `.yaml`. Diagnostics are
  path-bearing and fail-closed. `decide` and `simulate` accept
  exactly one of `--cost-model` or `--cost-model-file`.
- **Executable third-party fixture.** `examples/minimal-third-party/` adds a
  deterministic network-free toy domain, rule-runner adapter and cost YAML;
  its test proves registration, validation, generation, harness execution and
  YAML loading without network access or model inference. The fixture is an
  interface check only, not a model-quality or external-validity result.

### 2026-12-09: real-artifact manifest gate

- **The real-inference artifact gate now covers the complete committed annex
  set.** `artifact_manifest.json` binds the exact regular-file set, byte
  counts and SHA-256 of `server_calls.jsonl`, `completions.jsonl`, model
  cards, `report.md`, certificates, logs, `format_audit.json`,
  `h1_validity.json`, `intervals.json`, `leaderboard.json` and
  `runconfig.json` for the canonical seed-7 artifact and the four committed
  local real-inference smoke/H1 artifacts. New real runs write an initial
  manifest for the files `full_run` itself emits; later external annexes must
  be followed by an explicit manifest rewrite before commit. `make
  artifact-check` verifies the manifest before replay and fails closed on a
  missing, extra, mutated or malformed covered file.
  `scripts/artifact_manifest.py` writes/checks the additive manifest metadata.
- **The manifest boundary is explicit.** A manifest cannot hash itself, so in
  a git checkout the gate anchors `artifact_manifest.json` byte-for-byte
  against HEAD; outside git it can check internal consistency only. The
  gitignored binary `workload.duckdb`/WAL ledgers remain runtime artifacts
  outside committed manifest coverage. No frozen measurement byte was edited:
  the manifest files are additive integrity metadata, and regression tests
  mutate only temporary copies.

### 2026-12-09: redistribution governance

- **The HF payload builder now fails closed on redistribution hygiene.**
  `packaging/hf/artifact_governance.py` scans every redistributed filename and
  UTF-8 file in the complete staged payload for secret-shaped and PII-shaped
  content, parses JSONL rows so malformed rows and Unicode-escape-obfuscated
  values cannot bypass the raw scan, and rejects symlinks, non-regular files
  and unscannable binary input. Any hit aborts before the staging tree can
  replace the output or upload; messages carry rule and location but never the
  matched bytes. This is a conservative tripwire, not a proof that every
  possible form of personal data is absent.
- **The redistribution contract is executable.** Every payload now carries
  `artifact_governance.json` with row and result-artifact SHA-256 provenance,
  CC-BY-4.0/Apache-2.0 license boundaries, synthetic-fixture provenance, and
  exact human-override/no-autonomous-money-movement requirements; serialization
  is validated before the scan. The dataset card is checked for the same use
  boundary before publication.
  Negative controls cover secret assignments, bearer/cloud/private-key shapes,
  email/phone/SSN/IBAN/test-PAN/address/personal-key shapes, non-fixture
  natural-person-shaped finance entity values, filename leakage,
  malformed JSONL, Unicode escapes, symlink/binary artifacts, and tampering
  with the money-movement, license, and provenance contract.

### Round 13 of the quality campaign (2026-12-05): publication-path repair

- **The HF publisher now finds the real run.** `packaging/hf/publish.py`
  discovers the most recent complete real-inference run under
  `artifacts/<run_id>/` instead of reading a flat `artifacts/leaderboard.json`
  that no run writes; the dry-run payload now carries the seed-7 measurement
  (both model rows, coverage of all 3,000 shipped eval tasks) instead of
  "no model results published". `--run-dir` overrides the choice
  (`docs/DECISIONS.md` D021).
- **The published split is the measured split.** Eval rows regenerate from
  seed 7 at 1,000 tasks per domain (the D002 layout) rather than seed 777,
  which no run was ever scored on. Train rows are seed 101 at 500 per domain.
  `results/` ships the run's `leaderboard.json`, `runconfig.json` and
  `report.md` byte-for-byte; the card carries a dated erratum for the
  archived report's prompt-v1 limitation line instead of editing the
  immutable artifact.
- **The payload is byte-deterministic and tested.**
  `tests/test_publication.py` proves byte-identical rebuilds, the real-artifact
  discovery, the v2 prompt contract in shipped rows, the absence of retracted
  divergence language, and seed-mismatch disclosure.
- **Run-input validation.** `scripts/full_run.py` refuses non-positive or
  non-domain-divisible `--n-tasks` and non-positive `--trials` before any
  output exists; previously a non-divisible count silently scored fewer tasks
  than the metadata recorded. Nearest-valid hints never suggest invalid zero.
  `make determinism` moves from `--n-tasks 100` (not divisible by 3) to 99.
- **Publication-size validation.** `--per-domain` must be positive and is
  documented as a test/debug override. The publisher validates the selected
  leaderboard before writing the payload and refuses when its `n_tasks` is
  larger than the shipped eval row count, rather than emitting coverage
  arithmetic such as "the first 3000 of 3". Artifact discovery ranks only an
  explicit `partial: false` as complete, uses `leaderboard.json` rather than
  contradictory runconfig metadata as the scored artifact of record, and all
  three shipped result files are tested byte-for-byte against their source.
  `make lint` now covers `scripts/` and `packaging/` as well as `src/` and
  `tests/`.
- **Round-13 corrective exactness.** Partial-run coverage now identifies the
  actual stratified per-domain row ranges rather than falsely calling them a
  contiguous first-`n` prefix, uses exact fractions rather than rounded-only
  percentages, and marks missing/wrong-seed coverage unknown even when the
  task count equals the shipped row count. Real-results publication now
  requires all three provenance files, content-matches them to the
  leaderboard, and never uses filesystem mtimes; missing or mismatched
  provenance fails before output generation. Leaderboard shape metadata is
  validated, an explicit missing `--run-dir` fails fast, and a malformed
  empty newer real board cannot suppress an older publishable one. Accepted
  residual: ordering among equally publishable runs still uses the
  timestamp-prefixed directory name, and report matching uses its recorded
  `generated_at`/`cost_model` because the report schema has no run-id field;
  runconfig has no `generated_at`, so its report association is transitive
  through leaderboard metadata rather than a direct timestamp comparison.
- **Round-13 publication corrective-3.** Published metric values are validated
  semantically before publication: rate-like fields must be finite and inside
  [0, 1], expected loss and recorded nonnegative measurements must be finite
  and nonnegative, and non-strict JSON constants (`NaN`/`Infinity`) are rejected
  rather than printed as measurements. Payloads are built in a temporary
  sibling and replace an existing output tree only
  after the complete build succeeds, so malformed metadata cannot delete the
  previous payload. Discovery's publishability test now includes the mandatory
  provenance match, so a provenance-incomplete newer real board cannot suppress
  an older publishable board and merely fail closed (`docs/DECISIONS.md` D023).
- **Round-13 publication corrective-4.** Publication input handling is total
  for non-regular and unreadable leaderboard/provenance paths: directories,
  permission failures and other filesystem `OSError` states are malformed
  measurement/provenance input rather than discovery tracebacks, and they rank
  below every publishable older board while still failing closed in a controlled
  CLI error when no valid board exists. Metric validation is now joint as well
  as marginal: single-step disjoint parse/error outcomes cannot sum above 1, pass@1/pass^k
  ordering follows the metric definitions, and single-trial rows cannot claim a
  pass rate above their parse rate or unequal single-trial pass quantities
  (`docs/DECISIONS.md` D024).
- **Generated-report correction.** The honest-limits line "the reconciliation
  prompt does not state every rule its verifier applies" is emitted for
  prompt version 1 runs only; version 2 states the rules. The regenerable
  stub artifact was regenerated under the corrected template (scores
  unchanged; the change is prose-only).
- **Documentation reconciled with evidence.** `experiments/h1_control/README.md`
  no longer presents H1 as unmeasured, and its retained pre-run status line is
  explicitly marked historical rather than current;
  `docs/paper/lossbench-draft.md` section 5 now says which metrics the report
  emits and which are specified-but-unemitted instead of claiming all are
  emitted; `packaging/hf/README.md` records the corrected layout, the working
  invocation, the exact external block on republishing (no HF write token in
  any automation environment) and the release procedure without claiming a
  release; the leaderboard Space README records that the data-side publish
  gate is now satisfied and what still blocks publication. The broken
  `python -m packaging.hf.publish` invocation is documented as broken with
  the reason (PyPI `packaging` shadows the directory).


### Round 10 of the quality campaign (2026-12-05)

- **The pre-registered seed-7 H1 run finished** (`docs/DECISIONS.md` D016):
  3,000 tasks, two local open-weight arms, one generation per task. The frozen
  H1 block is `tested` with **supported 0, not observed 1**. The Phi arm is
  both more accurate (0.6890 against 0.6467) and lower-loss under both cost
  profiles, so H1 is measured and not supported on this pair. The lookup table
  passes 0.735, above both models.
- **The final evidence is committed.** Canonical run artifact:
  `artifacts/2026-12-05T003713-openai_compat-seed7-steps1/`; local-model
  mirror and server logs:
  `experiments/local_llm/results/h1-seed7-attempt2-2026-12-05/`; repeat
  evidence: `experiments/local_llm/results/repeat-check-h1-seed7-2026-12-05/`.
  The repeat check regenerated 60 requests through fresh servers with new
  empty cache files; all 60 texts matched.
- **Verifier corrections are in D016.** D015's smoke "medians" are corrected;
  Phi's parse rate is disclosed as Markdown-fenced JSON accepted by the
  pre-existing parser; the stale `/tmp` checkpoint pointer is replaced by
  committed artifact references.
- H1 is no longer `unmeasured`. `docs/CLAIMS.md`, the README, the paper draft
  and the blog now say what the measurement is and do not call it support.

### Round 6 of the quality campaign (2026-12-03)

- **Second H1 attempt declared** (`docs/DECISIONS.md` D014): arms
  `qwen2.5-7b-instruct-q4_k_m` and `phi-4-mini-instruct-q4_k_m`, alternate
  `qwen2.5-3b-instruct-q4_k_m`, with file hashes, before any call. The
  server log records the thread count of each call.
- **Both arms pass the smoke gate** (D015, C17). Train seed 101, 120
  tasks, one draw: the 7B arm parses 1.000 and passes 0.617, the 3.8B arm
  parses 1.000 and passes 0.683, the floor is 0.208 and the lookup table
  0.625. Evidence:
  `experiments/local_llm/results/smoke-seed101-attempt2-2026-12-03/`.
  The smoke cost 240 generated calls and 56,908 CPU-seconds, 0 USD.
- **H1 stays `unmeasured`.** The gate permits the seed-7 run (6,000
  calls); D015 replaces D014's cost figure with about 5 days of wall time
  at the smoke's rates (estimate). No seed-7 result exists.

### Round 3 of the quality campaign (2026-12-02)

- **Prompt version 2** (`docs/DECISIONS.md` D011). The reconciliation prompt
  now prints the verifier's checks in order, with the 0.01 amount tolerance
  and the value-date rule, and every answer template shows enum values in
  double quotes. Version 1 is still rendered byte for byte with
  `LOSSBENCH_PROMPT_VERSION=1`; `runconfig.json` records `prompt_version`.
  The scorer is unchanged.
- **Power figure corrected.** C14 and the power README said "four accuracy
  points"; the gap is 2.43 points of overall pass rate. A test derives it.
- **Replacement arm declared** for the failed Qwen 3B arm:
  `llama-3.2-3b-instruct-q4_k_m` (D011).
- **Checkpointed local runs.** `experiments/local_llm/serve.py --cache`
  stores temperature-0 responses; `prefetch.py` fills the cache and can be
  stopped and restarted; `repeat_check.py` regenerates a fixed sample.
- **The H1 attempt with local models ended at the smoke gate** (D012).
  Under prompt version 2 the 1.5B arm passes 0.158, below the floor, and
  the replacement Llama 3.2 3B arm parses 0.908. No seed-7 call was made;
  H1 stays `unmeasured`. Evidence:
  `experiments/local_llm/results/smoke-seed101-v2-2026-12-02/` (C16).
- **H1 validity annex** (`python -m lossbench.scoring.h1_validity RUN_DIR`):
  strict and representation-lenient readings side by side, the D002 rule on
  both, and the lookup comparator in the same table. Never the verdict.

### Corrections to round 3 after independent verification (2026-12-03)

- **D013** (`docs/DECISIONS.md`), post hoc, three corrections; D009, D011
  and D012 are not edited and no reported figure changes.
  - D011 said contamination signatures do not change under prompt version
    2. `task_signature`, the default of the verbatim-copy check, changes
    for every task; the content and template signatures do not. A test
    now holds this.
  - D009's reason for temperature 0, that it makes a trial repeatable from
    the weights, is withdrawn. A repeat check on the version 2 smoke (30
    tasks per arm, fresh servers) changed 5 of 60 texts and no pass or
    no-answer. C15 and C16 are single draws and say so. Evidence:
    `experiments/local_llm/results/repeat-check-smoke-v2-2026-12-03/`;
    `experiments/local_llm/repeat_compare.py` reads it.
  - D012's "neither resource exists in this environment" is replaced by
    what was and was not measured. A 7B-class arm on CPU was not tried and
    is not ruled out; its cost is estimated at 264,000 to 438,000
    CPU-seconds per arm for the seed-7 run (extrapolated, not run).
- H1 stays `unmeasured`. No seed-7 call was made and no arm was added.

### Round 1 of the quality campaign (2026-12-02)

- **The policy engine no longer reads an unknown severity as LOW.**
  `PolicyEngine.decide` used to turn any unrecognised
  `trajectory_state["severity"]` (`"critical"`, `"SEV1"`, `4`) into LOW and
  route to the cheapest model. A supplied severity is now read in any letter
  case, and one that is still not a band is escalated to a human. A request
  with no severity key is LOW as before (`SECURITY.md`).
- **`make artifact-check` compares every file.** It used to compare four
  files, so an edited model card passed. It now fails on a different file
  set, any differing model card, a differing non-runtime `runconfig.json`
  key, and a `uv.lock` whose hash is not the one the artifact records.
- **README interface block matches the code.** The CLI verbs listed are the
  ones that exist; `from lossbench import PolicyEngine, LossGuardMiddleware`
  works; the service is labelled development-only. A test reads the block.
- **Blog no longer states a measured divergence.** A test reads the blog.
- **`SECURITY.md`** lists what the service and ledger do not protect.
- **Cheap lookup comparator** (`lossbench.runners.comparators`,
  `experiments/baselines/`): a table lookup with no arithmetic passes 0.72 to
  0.74 of tasks with no CRITICAL error. Post hoc; not a reference arm.
- **Format audit** (`python -m lossbench.scoring.format_audit RUN_DIR`):
  splits an arm's failures into wrong content and right content in a form
  the frozen scorer rejects. Diagnostic only; the scorer is unchanged.
- **Power simulation** (`experiments/h1_control/power.py`), post hoc.
- **D009, D010**: two local open-weight arms were declared and the D005
  smoke was run on them. H1 is still `unmeasured`; see D010 for the outcome.

### Fixed (instrument validity; these change numbers)

- **A failing call was nine HTTP requests, three of them charged.** The
  `openai` client retried twice by itself inside each of the wrapper's three
  attempts. It is now built with `max_retries=0`: a call that keeps failing
  is three requests (one for a 4xx that is not 408/409/429), each charged
  as D007's table says (`docs/DECISIONS.md` D008).
- **A provider that failed with HTTP 200 could decide H1.** A completion
  with null or blank content, or with an error message instead of an
  answer, was a parse failure and counted as the model's own error. Null or
  blank content is now a provider failure (`runner_error_rate`). A task
  without an answer (failed call, no JSON object, or no `verdict` field)
  is counted per arm; a pair gets `no_verdict` when either arm's
  `no_answer_rate` is above 0.05, and the verdict must also hold with those
  tasks counted as ties (`no_answer_sensitivity`). The H1 block and the
  stub artifact gain these fields; no verdict in the stub changes (D008).
- **The claims gate passed a NaN error rate and an H1 block whose counts
  did not match its pair rows.** Rates must be finite, in [0, 1] and equal
  to the count of completions rows; the verdict counts are recounted from
  `pairs`, which must hold exactly the one pair of the declared arms.
- **Provider failures could decide H1.** A call that fails after its retries
  scores as an error, and nothing stopped a pattern of provider failures
  from producing `supported` with `evidence: model`. A pair now gets
  `no_verdict` when either arm's runner error rate is above 0.01, and the
  verdict must also hold with every task on which a provider call failed
  counted as a tie (`runner_error_sensitivity` on the pair row). The claims
  gate rejects an artifact with an arm above the threshold
  (`docs/DECISIONS.md` D007, which supersedes D006's "reported and not
  gated on").
- **A `principal_risk` flip could rest on a CRITICAL band the cheaper arm
  was never seen to err in.** The task bootstrap gives such a band zero
  variance. With an arm expecting one CRITICAL error, the rule called a
  false flip in 574 of 2,000 simulated runs. A flip under a profile now
  counts only if the loss interval clears zero by the cost of the exact 95%
  upper bound on the cheaper arm's error count in every band where it made
  none; a withheld flip is `no_verdict`. With the guard: 0 of 2,000, and 2
  of 2,000 at three expected CRITICAL errors
  (`experiments/h1_control/results/null_sim_n3000_draws2000.json`). The
  positive control stays `supported` under `reconciliation`; its
  `principal_risk` cell is now withheld.
- **A completion without `usage` was thrown away, sent three times, scored
  as an error and charged nothing.** It is now kept, sent once, and charged
  an upper bound (prompt bytes + 64 prompt tokens, `max_tokens` completion
  tokens), so `--max-cost` fires. Failed attempts that may have been billed
  (timeout, dropped connection, 5xx) are charged the same bound; a 4xx
  rejection is charged nothing and, except 408/409/429, is not retried.
  `runconfig.endpoint` records `spend_upper_bound_part_usd`,
  `n_completions_without_usage` and `n_possibly_billed_failures`. Spend
  figures for a run with failed calls are higher than before.
- **The claims gate did not count completions and read the arm declaration
  from the working tree.** It now requires 3,000 rows per arm in
  `completions.jsonl`, no duplicates, the recorded call count and the H1
  block's failure counts to agree with the rows, and the `H1-RUN-MODELS:`
  line to name the arms at the revision the run recorded.
- **`make artifact-check` raised when `artifacts/` held more than one run
  directory, and its replay did not compare H1 pair verdicts.** It now
  checks every run directory and, for a model-evidence artifact, compares
  every pair row with a re-score of the stored completions.
- **`--max-cost` never fired for a model without a registry price, and the
  registry prices were 1,000 times too high.** An unpriced model id was
  charged 0, so a 1,800-call probe under `--max-cost 0.01` reported $0.00
  spent. The registry held per-million figures under per-1k keys, so a
  priced model stopped a 1 USD run after about 16 calls. A real run now
  takes prices from `--price MODEL=IN,OUT` (USD per 1M tokens) and refuses
  to start when `--max-cost` is set and a model has no price; with no
  ceiling it needs `--unmetered`. It must name `--models` and an endpoint.
  The registry values are corrected and marked unverified placeholders, and
  `full_run` no longer reads them (`docs/DECISIONS.md` D006).
- **The claims gate accepted any OpenAI-compatible artifact as H1
  evidence.** A 300-task run against a scripted endpoint passed. The gate
  now requires the D005 run (`lossbench.eval.h1_protocol`): size, trials,
  single-shot, two arms declared in `docs/DECISIONS.md`, a verdict,
  endpoint provenance and stored completions matching their hash.
- **A retry-assisted run produced an H1 block marked as model evidence.**
  Its model arms now have class `llm_endpoint_retry_assisted` and the block
  tests nothing.
- **The engine, the replay and the threshold fit carried three copies of
  the escalation rule.** There is now one,
  `lossbench.policy.escalation.escalation_verdict`. P(error) and "no
  estimate" are read identically by all three; the engine no longer treats
  NaN or an out-of-range value as a number, and `p_error_or_none` accepts
  NumPy real scalars instead of reading them as "no estimate". The engine's
  expected-loss guard (`p * K > escalate_cost`) is an explicit argument:
  always on in the engine, opt-in for `ReplayLab` and
  `fit_escalation_threshold` (`expected_loss_guard=True`), whose defaults
  and numbers are unchanged. With defaults the replay still differs from the
  engine on the cases the guard alone escalates; see `docs/DECISIONS.md`
  D001. The fit now also applies the unknown-risk fail-safe to cases with
  no estimate.
- **A budget stop was recorded as a failed trial.** `EvalHarness.run_task`
  caught `BudgetExceeded` with every other exception, so a run that hit
  `--max-cost` kept going and scored the rest as model errors. It now
  propagates. A completion that is not a string (a provider returning
  `content: null`) is a parse failure instead of a crash, and is not cached.
  The severity stored on an event always comes from the task; a model that
  put `"severity"` in its answer could previously set it.

- **Retries leaked the answer key.** `EvalHarness` and `scripts/full_run.py`
  defaulted to `max_steps=8`. Each corrective retry says the last answer
  failed the verifier, so an arm that never reads the input passed 0.92 of the
  seed-7 suite at 8 steps against 0.2533 at 1. The scored default is now
  `max_steps=1`. `--max-steps > 1` still works, is labelled
  `retry_assisted`, reports `retry_assisted_pass` and a null `pass_at_1`, and
  `packaging/hf/publish.py` refuses to publish it (or any leaderboard that
  does not record `max_steps`).
- **`calibrated_probability` had opposite meanings.** The harness wrote
  P(correct); replay, policy, TPS and calibration read P(error). The harness
  now stores `1 - confidence` and keeps the raw confidence in
  `observed_outcome["confidence"]`. With no usable stated confidence the field
  is `None` (it used to be 0.9 if right / 0.1 if wrong, which made every ECE
  exactly 0.1). ECE is computed from stated confidence or reported as not
  measured. `PolicyEngine` escalates HIGH/CRITICAL requests that carry no
  `calibrated_p` instead of treating unknown risk as zero.
- **The contamination certificate could not fail.** It compared seed 101 with
  seed 777 whatever suite the run scored. It now compares train with the
  scored suite, adds a prompt-independent content signature and a
  digit-masked template-twin rate, and is invalid when run on the train seed.
  `monitor_report`: `false_fire` renamed `clean` (alias kept one release);
  `detection` is `None` without a leak set (was 1.0); a leak counts as
  detected only when found in train (was: in train or eval).
- **Sensitivity curves were one synthetic pattern for every model.** They are
  now computed from each arm's own errors at the real task severities.

- **The `separated` flag could not fire at 12 or more arms.** The bootstrap
  p-value has a floor of 2/(n+1) and Holm multiplies it by the family size.
  With a fixed 10,000 resamples and one family over every pair and cost
  profile, 12 arms gave 264 comparisons and a best attainable adjusted p of
  0.0528, so nothing was flagged, the chance floor against the rule oracle
  included. Now: (a) the family is split by arm role, fixed before data is
  seen (`models`: any comparison involving a model arm; `reference_controls`:
  reference arms against each other), with Holm within each; (b) the resample
  count scales with the largest family so the best attainable adjusted p is
  at most alpha/5 (`required_resamples`), capped at 100,000; (c) if the cap
  still leaves the flag out of reach, `separated` is `null` with a reason.
  Identical arms are not dropped from a family on the strength of their
  observed zero difference. `intervals.json` gains `families`,
  `min_attainable_p_holm`, `kind`, `family`, `measurement` and the unadjusted
  `loss_ci_excludes_zero`. Family-wise error is controlled per family, not
  across both.
- **`intervals.json` had no stub marker and flagged gold-keyed rows.** A stub
  run now writes `banner`, `stub_note`, `stub_model_arms` and `runner` into
  the file; every comparison involving a stub model arm has
  `measurement: false`, no family, a `null` adjusted p and a `null`
  `separated`. `report.md` shows them as "n/a (stub arm, not a measurement)".
- **P(error) / `None` outside the main path.** `features.extract` named the
  field `confidence` and mapped `None` to 0.0: it is now `p_error`, `None`
  when absent (NaN in `feature_matrix`), with `p_error_mean/max/std` over the
  events that have an estimate and a `p_error_missing_count`. This also makes
  the calibration pipeline's "events with no estimate are excluded from the
  fit" true (the 0.0 default had defeated it). `ReplayLab` now escalates a
  HIGH/CRITICAL event with no estimate, as `PolicyEngine` does. The LangGraph
  adapter no longer defaults a missing `calibrated_p` to 0.0 and records the
  P(error) it was given instead of `response.confidence`. Both adapters treat
  a NaN or out-of-range value as no estimate. `DriftMonitor` no longer enters
  a missing estimate as 0.5; it reports `calibrated_p_missing` instead.
  Breaking: the feature keys `confidence*` are renamed `p_error*`.

### Added

- **Paid-run provenance.** `runconfig.json` records the endpoint (no
  credentials), temperature, `max_tokens`, prices, ceiling, spend and the
  model ids the provider reported. Every completion is written to
  `completions.jsonl` as returned. `full_run --replay-completions` re-scores
  a run from that file with zero calls (labelled `replay`, never H1
  evidence), and `make artifact-check` uses it for a real-inference
  artifact. New flags: `--price`, `--unmetered`, `--temperature`,
  `--max-tokens`, `--replay-completions`.
- **Runner error rate in the H1 block.** Each arm row carries
  `runner_error_rate`, `runner_errored_trials` and `parse_rate`; provider
  failures are scored as errors and were not visible there.
- **H1 verdict block in `intervals.json`** (`lossbench.metrics.h1`,
  `docs/DECISIONS.md` D002). One rule, one family: for every pair of
  language-model arms and the `reconciliation` and `principal_risk` profiles,
  `p_flip` is the larger of the two-sided loss and error-rate p-values when
  the point differences have opposite signs; Holm over the family; gates on
  the modal floor and on 20 erring tasks per arm. Floors, the ceiling and the
  stub are `ineligible`, so a stub run reports "H1 is not tested by this
  run". In simulation with equal-accuracy arms the rule (as amended by
  D007) called a flip in at most 0.8% of runs (Wilson upper bound 1.30%)
  where the flag it replaces did so in 13.1% with five arms
  (`experiments/h1_control/results/null_sim_n3000_draws2000.json`).
- **Trained-local positive control** (`experiments/h1_control`, D003). Two
  scikit-learn arms scored through `EvalHarness`; the H1 rule returns
  `supported` on a pair known to flip. Bannered "NOT MODEL EVIDENCE"; H1
  stays `unmeasured` and `tests/test_claims.py` refuses to let this
  directory back a model claim. Also fits the escalation threshold on train
  data and prices it against four comparators: it beats all four in 3 of 16
  cells. Effort (wall, CPU, peak RSS, rows, bytes, model size) is written
  next to each result.
- `docs/DECISIONS.md`: D001 to D005, including the protocol for the first
  real-model run.

- `lossbench.runners.floors`: `modal_constant`, `blind_enumerator`,
  `rule_oracle`, run in every `full_run` into `leaderboard.json["floors"]`.
- `lossbench.metrics.bootstrap`: paired, task-clustered, domain-stratified
  bootstrap with Holm adjustment; `intervals.json` and a report table for
  every pair of arms under every cost profile.
- `tests/test_benchmark_validity.py`, `tests/test_probability_semantics.py`,
  `tests/test_bootstrap.py`; `tests/test_flat_cost_theorem.py` rewritten so it
  can fail (asserted with `pytest.raises` against non-flat profiles).
- `docs/CLAIMS.md` and `tests/test_claims.py`; `make artifact-check`;
  `runconfig.json` records full SHA, dirty flag and `uv.lock` hash.
- `make determinism` uses private temp dirs passed as arguments.

### Changed

- **HF dataset card honesty (Fixes #1).** The published card is now an honest
  description of an open reference benchmark:
  - The contamination section no longer claims the eval set "cannot be
    fingerprinted from this dataset alone." That claim was false: `gold` and
    `severity` ship in plaintext in `data/eval.jsonl`. The section now states
    that the labels are public, that this is an open reference benchmark rather
    than a hidden-answer-key one, that the signature check detects training-set
    overlap and not evaluation gaming, and that third-party leaderboard
    submissions are self-reported.
  - New **Coverage** section on the card discloses that the published
    leaderboard is scored on only the first `n_tasks=60` prefix subset
    (20/domain, seed 777, trials 2, `max_steps=1`, `partial: true`) of the 1200
    shipped eval tasks (~5%), and quotes the run's `partial_note` verbatim.

### Removed

- `packaging/hf/publish.py` no longer emits `eval.yaml`. The manifest shape the
  repo produced (`id`/`dataset`/`task_types`/`metric`/`license`/`paper`) is the
  exact shape HF rejects at push-time validation (hf-publication-specs.md 4.2).
  `eval.yaml` is held until blocker B-3 (adding `lossbench` to HF's
  `evaluation_framework` enum) clears. `build_eval_yaml` / `validate_eval_yaml`
  remain for that future work.
