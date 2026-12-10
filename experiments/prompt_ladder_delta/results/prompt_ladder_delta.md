# Prompt v1/v2 stored-completion delta (issue #15 residual)

**Status: post hoc stored-completion replay of the committed seed-101 smoke runs; zero inference; single draws only; not a registered measurement, not H1 evidence, and not the Wave-4 pre/post delta promised for the real run.**

Prompt version 2 states the reconciliation grading ladder and quotes every
enum value in the answer template; version 1 did not (D011). Both smoke runs
scored the same 120 seed-101 tasks with one trial each. This report re-scores
the stored completion texts through the frozen parser and verifier — a replay,
never new inference — and pairs the one arm present in both runs.

## Inputs and provenance

| input | run | prompt version | completions sha256 |
|---|---|---|---|
| v1 | `experiments/local_llm/results/smoke-seed101-2026-12-02` | 1 | `c99a3c4a13b15657…` |
| v2 | `experiments/local_llm/results/smoke-seed101-v2-2026-12-02` | 2 | `42d36c99b0f81bf4…` |

- paired arm: `qwen2.5-1.5b-instruct-q4_k_m` (the paired arm is the only model present in both runs; the 3B arms differ across versions (qwen2.5-3b under v1, llama-3.2-3b under v2) and are context only, never a prompt delta)
- declared pairing-field equality: True for exactly these fields: `id`, `domain`, `initial_state`, `available_tools`, `policy_id`, `gold`, `severity`, `verifier`, `cost_model_ref`, `difficulty`, `seed`; 120 of 120 prompts differ
- derived `Task.signature` differs for 120 of 120 tasks; this is the D013 prompt-derived signature change, not a pairing-input mismatch
- stored prompt hashes match regenerated v1 prompts: 240 matched, 0 mismatched
- stored prompt hashes match regenerated v2 prompts: 240 matched, 0 mismatched

## Paired arm delta, strict reading

| scope | n | v1 pass | v2 pass | v1 rate | v2 rate | delta (v2-v1) | fail→pass | pass→fail | v1 no-answer | v2 no-answer | discordant binomial p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 120 | 40 | 19 | 0.3333 | 0.1583 | -0.1750 | 2 | 23 | 0 | 0 | 0.0000 |
| reconciliation | 40 | 16 | 16 | 0.4000 | 0.4000 | 0.0000 | 0 | 0 | 0 | 0 | N/A |
| payment_repair | 40 | 10 | 3 | 0.2500 | 0.0750 | -0.1750 | 2 | 9 | 0 | 0 | 0.0654 |
| settlement | 40 | 14 | 0 | 0.3500 | 0.0000 | -0.3500 | 0 | 14 | 0 | 0 | 0.0001 |

## Paired arm delta, lenient reading

| scope | n | v1 pass | v2 pass | v1 rate | v2 rate | delta (v2-v1) | fail→pass | pass→fail | v1 no-answer | v2 no-answer | discordant binomial p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 120 | 40 | 19 | 0.3333 | 0.1583 | -0.1750 | 2 | 23 | 0 | 0 | 0.0000 |
| reconciliation | 40 | 16 | 16 | 0.4000 | 0.4000 | 0.0000 | 0 | 0 | 0 | 0 | N/A |
| payment_repair | 40 | 10 | 3 | 0.2500 | 0.0750 | -0.1750 | 2 | 9 | 0 | 0 | 0.0654 |
| settlement | 40 | 14 | 0 | 0.3500 | 0.0000 | -0.3500 | 0 | 14 | 0 | 0 | 0.0001 |

## Paired arm field-level agreement with the gold key, strict reading

Each cell is the share of the domain's tasks where the parsed answer field
equals the gold field the verifier compares. It is the anatomy behind the
flips above: a verdict-level collapse with stable exception_type agreement
is a different event than a parse or exception_type collapse.

| domain | field | v1 matched/n | v1 rate | v2 matched/n | v2 rate |
|---|---|---:|---:|---:|---:|
| reconciliation | `exception_type` | 16/40 | 0.4000 | 16/40 | 0.4000 |
| reconciliation | `verdict` | 16/40 | 0.4000 | 16/40 | 0.4000 |
| payment_repair | `exception_type` | 39/40 | 0.9750 | 38/40 | 0.9500 |
| payment_repair | `repair` | 12/40 | 0.3000 | 9/40 | 0.2250 |
| payment_repair | `repair_safe` | 23/40 | 0.5750 | 20/40 | 0.5000 |
| payment_repair | `verdict` | 18/40 | 0.4500 | 13/40 | 0.3250 |
| settlement | `exception_type` | 39/40 | 0.9750 | 36/40 | 0.9000 |
| settlement | `exposure_class` | 17/40 | 0.4250 | 20/40 | 0.5000 |
| settlement | `verdict` | 25/40 | 0.6250 | 15/40 | 0.3750 |

The binomial p column is a descriptive exact two-sided test over discordant
pairs only (fail→pass versus pass→fail); it is post hoc, single-draw, and
not a registered hypothesis test.

## Context arms (not a prompt delta)

The 3B arm differs across the two runs, so these rows describe each run and
can never be read as a prompt-version effect.

| arm | run | strict pass | strict pass rate | strict no-answer |
|---|---|---:|---:|---:|
| `qwen2.5-3b-instruct-q4_k_m` | v1 | 31 | 0.2583 | 55 |
| `llama-3.2-3b-instruct-q4_k_m` | v2 | 38 | 0.3167 | 11 |

## Caveats

- Both runs are single draws (trials = 1); C15/C16 record that temperature-0
  output is not repeatable from the weights on this machine, so the completions
  are frozen evidence and this replay is the only legitimate re-measurement.
- The smoke tasks are train-seed tasks (seed 101), not the seed-7/999 test
  evidence; nothing here is H1 evidence in either direction.
- The registered pre/post delta of issue #15 task 4 folds into the Wave-4 real
  run and remains blocked there; this artifact does not discharge it.
- payment_repair and settlement ship the same rules text in both versions;
  only the answer-template quoting changed for them, so any delta in those
  domains is a formatting effect, not a ladder effect.

## Provenance

- generator: `python -m experiments.prompt_ladder_delta.run`
- inputs: `experiments/local_llm/results/smoke-seed101-2026-12-02/completions.jsonl` and `experiments/local_llm/results/smoke-seed101-v2-2026-12-02/completions.jsonl` (committed, frozen)
- scoring: `lossbench.scoring.h1_validity.strict_pass` / `lenient_pass` over the regenerated seed-101 suite
