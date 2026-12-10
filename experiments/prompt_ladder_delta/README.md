# prompt_ladder_delta — issue #15 residual, zero-inference half

Re-scores the committed prompt-v1 and prompt-v2 seed-101 smoke completions
through the frozen parser and verifier — a replay, never new inference — and
reports the per-domain delta for the one arm present in both runs
(`qwen2.5-1.5b-instruct-q4_k_m`).

**Status: post hoc stored-completion replay. Single draws. Not a registered
measurement, not H1 evidence, and not the Wave-4 pre/post delta.** Issue #15
task 4 folds the registered pre/post per-domain delta into the Wave-4 real
run; that run is blocked-owner and this artifact does not discharge it. C15
and C16 record that temperature-0 output is not repeatable from the weights
on this machine, so the stored completions are frozen evidence and this
replay is the only legitimate re-measurement of them.

## Run

```sh
python -m experiments.prompt_ladder_delta.run          # writes results/
python -m experiments.prompt_ladder_delta.run --check  # byte-exact rebuild gate
```

No model calls, no network, no seeds spent. The suite is the regenerated
seed-101 smoke suite (train seed, 40 tasks per domain); the analysis verifies
before scoring that the v1/v2 suites are identical except for prompt text and
that every stored `prompt_sha256` matches the regenerated prompt at the run's
own prompt version.

## Files

- `run.py` — analysis, renderer, and `--check` gate.
- `results/prompt_ladder_delta.json` — the data artifact.
- `results/prompt_ladder_delta.md` — the rendered report.
- `tests/test_prompt_ladder_delta.py` (repo `tests/`) — focused tests.
- `tests/test_settlement_on_time_resolution.py` (repo `tests/`) — pins the
  settlement ON_TIME schema resolution of issue #15 task 2.

## Reading the result

The v1 smoke shipped the same payment_repair and settlement rules text as v2;
only the reconciliation ladder and the answer-template quoting changed. A
delta in reconciliation is a candidate ladder effect; a delta in the other
two domains is at most a formatting effect on a single draw, and any of the
deltas can be generation noise — the completions are single non-repeatable
draws, so the report describes what changed and never claims why.
