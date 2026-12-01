# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Fixed (instrument validity; these change numbers)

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
