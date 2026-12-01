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
