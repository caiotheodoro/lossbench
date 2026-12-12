# Claims and their evidence

One row per claim the README, paper draft or blog makes. Status is one of:

- `measured`: a number produced by code in this repository, with the file that
  holds it or the test that pins it.
- `control only`: shown on a constructed input. It demonstrates that the
  instrument works, not that models behave this way.
- `unmeasured`: no evidence in this repository.

`tests/test_claims.py` fails if a `measured` or `control only` row names an
evidence path that does not exist, if a model row is marked `measured` while
no committed artifact comes from a complete real-inference run, or if the H1
row is marked `measured` without an artifact that is the pre-registered run:
seed 7, 3,000 tasks, 1 trial, single-shot, two model arms declared in
`docs/DECISIONS.md` before the run, an H1 verdict on them, and recorded
endpoint, provider model ids and completions (`docs/DECISIONS.md` D002, D005,
D006; `src/lossbench/eval/h1_protocol.py`). The gate cannot prove that an
endpoint is a language model; a reviewer reads the recorded provenance for
that. The trained-local control under `experiments/h1_control` can only back
`control only` rows.

| ID | Claim | Status | Evidence |
|---|---|---|---|
| H0 | Under a flat cost profile, severity-weighted loss is K x errors, so loss ranking equals accuracy ranking. | measured | `tests/test_flat_cost_theorem.py` |
| H1 | For real models, loss ranking diverges from accuracy ranking as cost asymmetry grows. | measured | `artifacts/2026-12-05T003713-openai_compat-seed7-steps1/intervals.json`, `artifacts/2026-12-05T003713-openai_compat-seed7-steps1/completions.jsonl`, `experiments/local_llm/results/repeat-check-h1-seed7-2026-12-05/summary.json`, `tests/test_local_smoke_evidence.py`. The pre-registered seed-7 measurement on the two D014 local open-weight arms is not_observed: supported 0, not observed 1, no verdict 0, ineligible 0. That negative verdict is conditional on finance-v1 loss using the stored task.severity labels. Under it, the more accurate arm was also lower-loss under both profiles, and the lookup table passed more tasks than either model. Measured does not mean supported (D016); the exposure-aligned sensitivity is C21/D037 and is not H1 support |
| C1 | The instrument detects a loss/accuracy rank flip when one exists, with an interval that excludes zero, and reports none under flat cost or between identical arms. | control only | `tests/test_bootstrap.py` |
| C2 | The scored oracle-free single-shot configuration sends no verifier feedback to the arm; the frozen legacy corrective mode is oracle-contaminated retry-assisted non-evidence, where an input-blind enumerator scores the modal-constant floor at `max_steps=1` and above 0.8 at `max_steps=8`. | measured | `tests/test_oracle_free_harness.py`, `tests/test_benchmark_validity.py`, `artifacts/*/leaderboard.json` |
| C3 | The suite has a chance floor near 0.25 pass@1 and a rule-oracle ceiling of 1.0, reported in every run with paired intervals. | measured | `artifacts/*/leaderboard.json`, `artifacts/*/intervals.json` |
| C4 | Replaying a recorded workload at a lower escalation threshold sends the errors, not the correct cases, to review and lowers loss. | control only | `tests/test_probability_semantics.py` |
| C5 | The contamination certificate covers the suite that was scored, catches exact and whitespace-edited answer-bearing copies under the stated signatures, and fails on the train seed. Its historical answer-inclusive content/`clean` meanings are preserved. The exact input-only audit reports no gold-independent input overlap for the run/floor train split it measures, while altered-gold and absent-gold copied-input controls are detected by the input signature. Near-duplication is bounded separately rather than claimed absent: the committed MinHash artifact measures nearest input-state similarity for the shipped split and reports its own synthetic false-fire, numeric-jitter and paraphrase controls; partial paraphrases in that control family evade the detector, so neither semantic decontamination nor robust paraphrase detection is claimed. | measured | `tests/test_p1_02_contamination.py`, `tests/test_contamination_minhash.py`, `tests/test_p3_03_finetune_and_run.py`, `artifacts/*/contamination_certificate.json`, `derived-artifacts/contamination-input-only-seed7/contamination_input_only.json`, `tests/test_contamination_input_only_audit.py`, `derived-artifacts/contamination-minhash-shipped-seed7/contamination_minhash.json`, `tests/test_contamination_minhash_audit.py` |
| C6 | Model calibration (ECE) on this benchmark. | measured | `artifacts/2026-12-05T003713-openai_compat-seed7-steps1/leaderboard.json`: 0.3298 for the 7B Qwen arm and 0.3060 for the 3.8B Phi arm on the seed-7 run; one generation per task, one suite seed |
| C7 | Model pass rates, losses or rankings on this benchmark. | measured | `artifacts/2026-12-05T003713-openai_compat-seed7-steps1/leaderboard.json`, `artifacts/2026-12-05T003713-openai_compat-seed7-steps1/intervals.json`: seed-7 pass 0.6467 and reconciliation loss 3,465.4 (7B Qwen); pass 0.6890 and loss 2,890.8 (3.8B Phi), all under the frozen stored-severity assignment. The smaller arm is ahead on both under that assignment; the lookup comparator passes 0.735, above both (D016). C21 bounds how fragile the loss ordering is to the severity construct |
| C8 | The H1 rule returns `supported` on a pair of trained input-reading arms where a flip is known to be present, when they are scored through the same harness a model run uses. Classifiers, chosen post hoc because they flip; not models. | control only | `experiments/h1_control/results/control_seed7_n3000.json`, `tests/test_h1_control.py` |
| C9 | When no flip is true, the H1 rule says `supported` for any pair in at most 5% of simulated runs (Wilson 95% upper bound). Five scenarios: three with no accuracy difference between arms, including when the losses differ, and two where the more accurate arm is also cheaper in expectation but the other arm's `principal_risk` loss sits in 1 or 3 expected CRITICAL errors (D007). Zero-observed tail only. | control only | `experiments/h1_control/results/null_sim_n3000_draws2000.json`, `tests/test_h1_rule.py` |
| C10 | The engine, the replay and the threshold fit share one reading of P(error), including "no estimate", and one escalation rule when the replay and fit are run with `expected_loss_guard=True`. With default arguments they differ from the engine only on cases the expected-loss guard alone escalates. | measured | `tests/test_escalation_predicate.py` |
| C11 | A lookup table from the signal named in the input to an answer, with no arithmetic and no fitted parameter, passes 0.72 to 0.74 of tasks with no error on a CRITICAL task (four seeds, 1,000 tasks per domain). Post hoc comparator; not a reference arm of the D005 run. | measured | `experiments/baselines/results/cheap_lookup_n3000.json`, `tests/test_cheap_lookup_comparator.py` |
| C12 | The policy engine escalates to a human when the supplied severity is not a recognised band, and reads a band in any letter case. A request with no severity key is still LOW. | measured | `tests/test_engine_fail_closed.py` |
| C13 | The artifact gate fails when the regenerable stub artifact's model cards, file set, non-runtime `runconfig.json` keys or recorded lock hash differ from what HEAD produces. For a real-inference artifact it also fails closed when its manifest is absent/invalid, when a manifested file such as `server_calls.jsonl`, a model card, report, certificate, log or annex is missing or mutated, or when an unmanifested regular file is present; in a git checkout a consistently rewritten `artifact_manifest.json` is anchored against its HEAD bytes. The manifest cannot hash itself, so outside git only internal consistency is checked, and the gitignored binary `workload.duckdb`/WAL ledger remains outside committed coverage. | measured | `tests/test_artifact_gate_coverage.py`, `tests/test_real_artifact_manifest.py`, `artifacts/2026-12-05T003713-openai_compat-seed7-steps1/artifact_manifest.json` |
| C14 | At the D005 size the H1 rule finds a true flip between two independent constructed arms in 70 to 79 of 100 draws when the arms differ by 2.43 points of overall pass rate with a strong concentration of errors on HIGH tasks, in at most 27 of 100 at 1.21 points or less, and in 0 of 300 with a mild concentration. Post hoc simulation; not model evidence. | control only | `experiments/h1_control/results/power_n3000_draws100.json`, `tests/test_h1_power.py` |
| C15 | On the D005 smoke under prompt version 1 (train seed 101, 120 tasks, temperature 0) the 1.5B local arm parses 1.000 and passes 0.333 against a modal floor of 0.208; the 3B local arm parses 0.542 and fails the smoke gate. No seed-7 call was made. One generation per task, not regenerated; temperature-0 output is not repeatable from the weights on this machine (D013). This is not H1 evidence (D010). | measured | `experiments/local_llm/results/smoke-seed101-2026-12-02/leaderboard.json`, `experiments/local_llm/results/smoke-seed101-2026-12-02/completions.jsonl`, `tests/test_local_smoke_evidence.py` |
| C16 | On the smoke under prompt version 2 (D011; same 120 tasks) the 1.5B local arm parses 1.000 and passes 0.158, below the modal floor of 0.208; the replacement 3B arm (Llama 3.2) parses 0.908 and passes 0.317; both fail the smoke gate. The lookup table passes 0.625 on the same tasks. Neither arm wrote a bare enum, and strict and lenient readings agree. The H1 attempt ended here; no seed-7 call was made. Every figure is a single draw: temperature-0 output is not repeatable from the weights on this machine. Regenerating 30 of the 120 tasks per arm changed 5 of 60 texts and no pass or no-answer; whether the 3B arm's parse rate would stay below 0.95 on a full regeneration is not established (D013, post hoc). This is not H1 evidence (D012). | measured | `experiments/local_llm/results/smoke-seed101-v2-2026-12-02/leaderboard.json`, `experiments/local_llm/results/smoke-seed101-v2-2026-12-02/h1_validity.json`, `experiments/local_llm/results/repeat-check-smoke-v2-2026-12-03/summary.json`, `tests/test_local_smoke_evidence.py` |
| C17 | On the second attempt's smoke (D014 arms, prompt version 2, train seed 101, the same 120 tasks, temperature 0) the 7B Qwen arm parses 1.000 and passes 0.617 (74/120) and the 3.8B Phi arm parses 1.000 and passes 0.683 (82/120), against a modal floor of 0.208; both pass the smoke gate. The lookup table passes 0.625 on the same tasks, one task more than the 7B arm. Neither arm errs on a CRITICAL task or gives a no-answer, and strict and lenient readings agree. Every figure is a single draw: temperature-0 output is not repeatable from the weights on this machine (D013), and this smoke was not regenerated. This is not H1 evidence (D015): it is the train seed. No seed-7 result existed when D015 was written; the finished seed-7 measurement is H1/D016, not this smoke. | measured | `experiments/local_llm/results/smoke-seed101-attempt2-2026-12-03/leaderboard.json`, `experiments/local_llm/results/smoke-seed101-attempt2-2026-12-03/h1_validity.json`, `experiments/local_llm/results/smoke-seed101-attempt2-2026-12-03/completions.jsonl`, `tests/test_local_smoke_evidence.py` |
| C18 | The D017 hidden-state v0 extension has low trivial floors on its fixed 600-task evaluation set: schema-only 0.0000, train-fitted modal constant 0.1000, explicit lookup/shallow surface copy 0.2867 with exact upper 95% bound 0.3186, while noise-blind latest-write control passes 0.5300 and the evidence oracle passes 1.0000. All four registered gates pass; no model inference was run. This is synthetic control evidence about lookup resistance, not H1 evidence, not external validity, and not independent label validation. | measured | `experiments/vnext_hidden/results/floor_measurement_v0.json`, `experiments/vnext_hidden/README.md`, `tests/test_vnext_hidden_state.py` |
| C19 | The first D030 fixed-artifact Phi pilot is an incomplete no-model-evidence operational result: weights and context preflight were hash/token validated, the three fixed health calls completed in 145.9261 wall seconds, 402 of 600 ordered first evaluation completion rows were mirrored (with one additional terminal cap-crossing position-402 response preserved only in server/cache logs), cumulative generation CPU reached 41457.7900 seconds (57.7900 over the nominal cap because the terminal indivisible response completed before the post-response stop check), and the frozen hard stop fired before all 660 required generations. That cap-crossing position-402 response remains only in server/cache logs and was not appended to the completion evidence or scored. No repeat audit or accuracy scoring ran. This is not capability, comparator, H1 or external-validity evidence. | measured | `experiments/vnext_hidden/results/model_pilot_v0_phi4mini/summary.json`, `experiments/vnext_hidden/results/model_pilot_v0_phi4mini/validation.json`, `experiments/vnext_hidden/results/model_pilot_v0_phi4mini/pilot_card.md` |
| C20 | The amended D034 fixed-artifact successor reached a pre-inference feasibility fallback, not a model measurement: pinned weight bytes/hash matched; tokenizer-only context passed (maximum prompt+64 total 1,480 under `n_ctx=2048`); comparator counts recomputed exactly, including consensus-amount-only 360/600; audit/reference verifier agreement was 600/600; opaque-input key and semantic value scans passed; and the conservative heavy-tailed generation-CPU screen was 110,149.48775 seconds against the 100,800-second cap. The outcome is therefore `INFEASIBLE_ENVIRONMENT` with zero health/eval/repeat generation requests, zero scored completions, zero paid API USD, zero GPU seconds, and zero human labels. The original validation bundle passed only the 21 consistency checks then implemented; later review found those checks did not validate generation-cap accounting, repeat/session/cache ordering, or complete independent rescoring, so the harness is not validated or successor-ready. Post hoc structural repairs are prototype feasibility evidence pending a future freeze. This is exact negative feasibility and limited harness evidence only, not capability, incapacity, comparator separation, H1, or external-validity evidence. | measured | `experiments/vnext_hidden_v1/results/model_pilot_v1_phi4mini/summary.json`, `experiments/vnext_hidden_v1/results/model_pilot_v1_phi4mini/run_status.json`, `experiments/vnext_hidden_v1/validation/model_pilot_v1_phi4mini/validation_report.json`, `experiments/vnext_hidden_v1/README.md` |
| C21 | The finance-v1 severity construct is fragile: on the same stored seed-7 completions, a post hoc settlement exposure-aligned severity sensitivity reverses the Qwen-minus-Phi loss ordering under both H1 cost profiles, with review-threshold-crossing and strict label/exposure mismatch counts generated from the artifact. This is construct-fragility evidence only, not a confirmatory severity correction, not new inference, and not H1 support. | measured | `derived-artifacts/severity-construct-seed7/severity_construct.json`, `derived-artifacts/severity-construct-seed7/severity_construct.md`, `tests/test_severity_construct.py`, `docs/SEVERITY.md` |
| C22 | Amended HSR v1.3 is terminally stopped before implementation/inference as underpowered and self-defeating: explicit exact arithmetic derives consensus_latest correctness on at least 165/180 rows, hence Cmax >= 165 and T >= 183 > 180; even the charitable T=168 stress case has exact marginal planning power about 0.08 at p=0.90. This is zero-inference protocol arithmetic only, not capability, incapacity, hidden-state-reasoning, external-validity, or general comparator-sufficiency evidence, and it does not overwrite HSR-micro or prior frozen evidence. | measured | `derived-artifacts/hsr-v13-terminal/terminal_power.json`, `derived-artifacts/hsr-v13-terminal/terminal_power.md`, `scripts/hsr_v13_terminal_power.py`, `tests/test_hsr_v13_terminal_power.py`, `docs/HSR-V13-TERMINAL.md` |
| C23 | On the committed seed-7 completions, picking the highest-pass deployable candidate instead of the lowest-USD-loss candidate changes expected operational loss by the amount recorded per 1,000 tasks under usd_back_office_v1, with a paired task bootstrap interval. The comparison includes a model-free lookup arm and is post hoc descriptive stakes evidence, not H1 evidence. | measured | `derived-artifacts/stakes-usd-seed7/stakes.json`, `derived-artifacts/stakes-usd-seed7/stakes.md`, `tests/test_stakes_usd.py` |
| C24 | W1 of the committed offline related-work head-to-head prices LossBench, a matched-load Chow-style reject comparator, conformal-risk-control lambda rules, and a fixed-budget cost-only router on the same stored seed-7 model completions. It reports Holm-controlled paired bootstrap verdicts across three cost profiles and exact comparator provenance. Escalation is mixed by arm/profile, while the fixed-budget routing criterion is not met: `loss_aware_beats_cost_only` is false for reconciliation, principal-risk, and USD back-office profiles. It is a workload-specific comparison, not external validity, live routing evidence, or a broad superiority claim. W2 of the same experiment is control-only and is bounded separately as C25. | measured | `experiments/related_work_h2h/results/h2h_seed7_llm.json`, `experiments/related_work_h2h/README.md`, `tests/test_related_work_h2h.py` |
| C25 | W2 of the committed offline related-work head-to-head is an incomplete, non-protocol escalation-only control artifact using committed frozen outputs of the D003 trained-local classifier arms (tfidf_lr, flat_tree) on the same seed-7 suite, with zero model calls and zero classifier retraining during reproduction. No W2 routing surface is run or claimed because the registered protocol scopes routing arms to W1 only. The arms are scikit-learn classifiers over generator classes, so every W2 escalation number is control-only evidence about the measurement path and comparator behaviour; it says nothing about language models and is not H1 evidence. | control only | `experiments/related_work_h2h/results/h2h_seed7_control.json`, `experiments/related_work_h2h/README.md`, `tests/test_related_work_h2h.py` |

## Known gaps that bound these claims

- The rule oracle scores 1.0 from the prompt's INPUT block alone, so the suite
  is solvable by a short rule program. A model's score measures whether it
  applies stated and unstated rules, not open-ended judgement.
- Until D011 the reconciliation prompt did not state every rule its verifier
  applies (amount tolerance, value-date rule, order of the checks) and the
  answer template listed enum values without quotes. Prompt version 2
  (`src/lossbench/generate/prompt.py`, `tests/test_prompt_v2.py`) states the
  rules and quotes the values. Prompt version 3
  (`src/lossbench/generate/prompt.py`, `tests/test_prompt_v3_exact_ladder.py`)
  restates the reconciliation ladder's exact surface conventions for future
  runs; versions 1 and 2 remain immutable historical prompt conditions and
  are not like-for-like prompt-v3 measurements. Prompt hashes and every task's
  `task_signature` changed with version 2 (D013 corrects D011 on this); the
  content and template signatures did not. Any dataset published before
  D011 carries version 1 prompts, and a verbatim-copy check between it and
  a version 2 suite finds nothing: use the content signature. C15 was
  measured on version 1.
- Temperature-0 generation by the local server is not repeatable from the
  weights on this machine (D013: 5 of 60 regenerated smoke completions
  differ). C15, C16 and C17 are single draws. Stored completions replay exactly.
- Intervals resample tasks inside one suite seed. Across eval seeds 7, 101,
  777 and 2024 the modal floor moved between 0.2367 and 0.2933 (100 tasks per
  domain), which the intervals do not include.
- C1 and C4 use constructed error patterns. They say nothing about how often
  real models err on high-severity tasks.
- C19's pilot artifact is an incomplete operational measurement only. Its
  partial first completions are preserved, but no strict-parse, correctness,
  comparator, repeat-stability or capability claim is made from them. The CPU
  hard-stop result does not generalize to GPU-hosted, unquantized,
  multi-turn, larger-context or otherwise configured models. Its post-response
  CPU stop also allowed one terminal indivisible generation to finish after
  the nominal cap; that row is accounted for in server/cache logs but excluded
  from completion evidence. The corrected audit is terminal-row aware: artifact
  integrity passes, while protocol exactness and registered replay validation
  fail closed on the 57.790000000015425 CPU-second cap exceedance rather than
  hiding it.

- C18's hidden-state extension is still synthetic and self-oracled: the
  evidence oracle is the published rule implementation, not an independent
  label source. Its richer output contract also means its pass rates are not
  numerically comparable with the canonical seed-7 suite. The result bounds
  trivial lookup and noise-blind reading; it does not establish open-ended
  operational judgement or human/external validity.
- C20 is a pre-inference feasibility result only. It shows that the registered
  conservative CPU gate fails closed on this shared 8-core VM and that several
  pre-inference instrument checks passed, but it does not validate the complete
  amended harness: later review found frozen gaps in eval/repeat CPU accounting,
  aggregate/absolute cap enforcement, repeat/session/cache proof, artifact-role
  expectations, exact cost closure, raw endpoint cross-validation, and complete
  independent rescoring. The post hoc repaired code is only prototype successor
  evidence until a new freeze. The artifact contains no model completions and
  therefore no strict-parse, calibration, correctness, severity-mass,
  repeat-stability or comparator-separation evidence. Its hash-chain anchoring
  remains procedural, its comparator ladder is author-written against a known
  synthetic artifact, and the deterministic oracle still dominates any model
  economically and scientifically by construction.
- The HSR-micro corrective artifacts are a validation boundary, not a model
  result. Because the validation report fails
  `wire_response_hash_and_session_crosscheck`, the completed generation and
  strict scoring artifacts cannot be upgraded into confirmatory evidence in
  either direction; they remain frozen artifacts whose only surfaced fact here
  is the validation failure itself. The bounding artifacts are
  `experiments/hsr_micro_v1/results/model_hsr_micro_v1_qwen15_r45_corrective/summary.json`,
  `experiments/hsr_micro_v1/results/model_hsr_micro_v1_qwen15_r45_corrective/run_status.json`,
  and
  `experiments/hsr_micro_v1/validation/model_hsr_micro_v1_qwen15_r45_corrective/validation_report.json`.
