# H1 positive control and null simulation

**Nothing in this directory is model evidence.** H1 is no longer
`unmeasured`: the pre-registered seed-7 run finished on 2026-12-05 with
verdict `not_observed` (`docs/DECISIONS.md` D016, `docs/CLAIMS.md` row H1).
These two scripts check the instrument that measured it: one shows the H1
rule fires on a flip that is known to be there, the other shows how often
it fires when there is none. (An earlier revision of this paragraph, written
before the run, said H1 was `unmeasured`; corrected 2026-12-05.)

Decisions and the frozen configuration: `docs/DECISIONS.md` D002 to D005.

## Reproduce

```bash
uv run python -m experiments.h1_control.run      --out experiments/h1_control/results
uv run python -m experiments.h1_control.null_sim --out experiments/h1_control/results
```

Both are deterministic. The result files are byte-identical across runs; the
`.effort.json` files hold timings and are not.

## Positive control (`run.py`)

Two scikit-learn classifiers are fitted on train seed 101 (500 tasks per
domain), wrapped as ordinary runners and scored by `EvalHarness` on seed 7
(3,000 tasks, 1 trial, `max_steps=1`) next to the floors and the ceiling.

The pair was picked because an earlier scratch pilot saw it flip. The
control is post hoc and a known positive (D003).

Result, `results/control_seed7_n3000.json`:

| Arm | Class | pass@1 | Erring tasks | LOW / MEDIUM / HIGH / CRITICAL errors | Loss, `reconciliation` | Loss, `principal_risk` |
|---|---|---|---|---|---|---|
| `tfidf_lr` | trained_local | 0.8593 | 422 | 67 / 70 / 285 / 0 | 2,933.4 | 285,767 |
| `flat_tree` | trained_local | 0.8360 | 492 | 230 / 50 / 212 / 0 | 2,216.0 | 212,730 |
| `modal_constant` | reference | 0.2477 | 2,257 | 369 / 871 / 708 / 309 | 23,474.8 | 31,617,079 |
| `blind_enumerator` | reference | 0.2477 | 2,257 | same | same | same |
| `rule_oracle` | reference | 1.0000 | 0 | 0 | 0 | 0 |

`tfidf_lr` minus `flat_tree`:

| Quantity | Point | 95% interval | p (two-sided) |
|---|---|---|---|
| Error rate | -0.0233 | -0.0357 to -0.0107 | 0.0008 |
| Loss, `reconciliation` | +717.4 | 515.6 to 927.6 | 0.0002 |
| Loss, `principal_risk` | +73,037 | 53,014 to 94,019 | 0.0002 |

`p_flip` is 0.0008 under both profiles, 0.0016 after Holm over the family of
2. Verdict: `supported`, under `reconciliation` only. The more accurate arm
makes 163 fewer LOW errors and 73 more HIGH errors, which is the mixed-sign
pattern a flip needs.

Neither arm errs on a CRITICAL task. Since D007 the tail guard applies: the
cheaper arm's 309 error-free CRITICAL tasks bound its expected CRITICAL
errors at 2.98, which is 149 under `reconciliation` and 298,126 under
`principal_risk`. The `reconciliation` interval clears its margin (515.6 >
149) and the flip counts. The `principal_risk` interval does not (53,014 <
298,126) and that cell is withheld (`flip: false`,
`flip_before_tail_guard: true`). Before D007 this control was reported as
`supported` under both profiles; the `principal_risk` half rested on a band
neither arm was observed in.

### Control plane

The escalation threshold is fitted on train-seed out-of-fold predictions
(grid of 41 values; the rule in `lossbench.policy.escalation` with the
expected-loss guard on, as the engine runs it) and
priced on the eval suite against four comparators: never escalate, always
escalate, the same rule with no P(error), and the same rule with P(error)
permuted inside each domain. 2 arms x 4 cost profiles x 2 severity sources
= 16 cells, 64 comparisons, one Holm family, 12,799 resamples.

The fitted threshold beats all four comparators in 3 of 16 cells:

| Arm | Profile | Severity seen by the policy | Fitted threshold | Share escalated | Policy loss | Never | Always | No estimate | Permuted |
|---|---|---|---|---|---|---|---|---|---|
| `tfidf_lr` | `reconciliation` | task | 0.800 | 0.185 | 728.4 | 2,933.4 | 3,000 | 1,265.4 | 1,276.4 |
| `tfidf_lr` | `reconciliation` | predicted | 0.125 | 0.483 | 1,603.0 | 2,933.4 | 3,000 | 3,256.6 | 2,161.8 |
| `tfidf_lr` | `review_heavy` | task | 0.800 | 0.028 | 13,392 | 14,667 | 75,000 | 29,967 | 15,692 |

In the other 13 it does not:

- `flat` (4 cells): never escalating is already optimal, the fitted policy
  escalates nothing and ties two comparators.
- `principal_risk` (4 cells): the expected-loss guard escalates most cases
  whatever the threshold. For `flat_tree` the fitted policy escalates
  everything. For `tfidf_lr` with task severity the policy with permuted
  P(error) is cheaper by 106 (interval 61 to 149): the arm's P(error) did
  not help there.
- `flat_tree` under `reconciliation` and `review_heavy` (4 cells): not
  separated from the permuted comparator after Holm, and with task severity
  under `reconciliation` the no-estimate rule is cheaper by 335.
- `tfidf_lr`, `review_heavy`, predicted severity: 161 worse than never
  escalating, not separated.

"Task" severity is derived from the gold label, so a deployed policy would
not have it. The "predicted" rows are the ones a deployment could act on.
The whole table is for classifiers on generated tasks and does not transfer
to models.

## Null simulation (`null_sim.py`)

Arms for which no flip is true are drawn 2,000 times per scenario on the
seed-7 layout (3,000 tasks) and scored with the pipeline's own resample
indices. In the first three scenarios the arms have equal expected accuracy.
In the two `critical_tail` scenarios (D007) arm A is more accurate and also
cheaper in expectation under both profiles, but arm B's `principal_risk`
loss is carried by an expected 1 or 3 CRITICAL errors; in a draw where B
makes none, B looks cheaper by about 45,000.

Each draw is scored by the current rule, by the same rule without the D007
tail guard, and by the flag the H1 block replaced ("old rule").

Result, `results/null_sim_n3000_draws2000.json`. A draw counts when any
pair is called a flip:

| Scenario | Tests in family | Current rule | Wilson 95% | Without tail guard | Wilson 95% | Old rule |
|---|---|---|---|---|---|---|
| Two identical arms | 2 | 0 / 2,000 | 0 to 0.19% | 0 / 2,000 | 0 to 0.19% | 0 / 2,000 |
| Two arms, equal accuracy, opposite LOW/HIGH mix | 2 | 15 / 2,000 (0.75%) | 0.46% to 1.23% | 15 / 2,000 (0.75%) | 0.46% to 1.23% | 36 / 2,000 (1.80%) |
| Five arms, equal accuracy, graded mix | 20 | 16 / 2,000 (0.80%) | 0.49% to 1.30% | 18 / 2,000 (0.90%) | 0.57% to 1.42% | 262 / 2,000 (13.10%) |
| CRITICAL tail, B expects 1 CRITICAL error | 2 | 0 / 2,000 | 0 to 0.19% | 574 / 2,000 (28.70%) | 26.76% to 30.72% | 574 / 2,000 |
| CRITICAL tail, B expects 3 CRITICAL errors | 2 | 2 / 2,000 (0.10%) | 0.03% to 0.36% | 88 / 2,000 (4.40%) | 3.59% to 5.39% | 88 / 2,000 |

The criterion fixed in D004 (upper bound at most 5%) is met by the current
rule in all five. Without the tail guard it fails in both tail scenarios:
that is the defect D007 closes. The first 20 draws of each scenario were
also run through `h1_report` itself: 0 mismatches in 100.

What the tail guard costs. The guard withheld every `principal_risk` flip
cell in these scenarios (15, 18, 574 and 86 draws had one without the
guard; 0 with it), because in each the cheaper arm had made no CRITICAL
error.
On this layout a `principal_risk` flip counts only if the cheaper arm was
seen to err on a CRITICAL task, or the interval clears about 298,000.
`reconciliation` is unaffected when the gap is above about 149.

Limits: five scenarios, one suite layout, a fixed set of resample indices
(as in a real run), and two tail rates chosen by hand. The tail scenarios
test only the zero-observed case the guard is built for. An arm with one or
two observed CRITICAL errors is not guarded and not simulated. The rule is
conservative here, which costs power; power against a real flip was measured
once, on the control above.

## Effort

Observed on a shared 8-vCPU VM with no GPU, load average 14 to 37 during the
runs. Wall-clock is inflated by contention; CPU-seconds are the comparable
figure. Source: the `.effort.json` files (OS counters).

| Run | Wall | CPU | Peak RSS | Data | Model size |
|---|---|---|---|---|---|
| Positive control | 85.4 s | 316.3 s | 884 MiB | 1,500 train rows (2.81 MB prompts, 0.12 MB labels); 3,000 eval rows (5.61 MB prompts) | `tfidf_lr` 1.53 MB pickled, 141,090 parameters over 3 domains; `flat_tree` 0.17 MB, 285 nodes |
| Null simulation (5 scenarios) | 534.2 s | 2,026.1 s | 738 MiB | none (simulated errors on 3,000 task layouts) | none |

Of the control's CPU time, fitting and 3-fold out-of-fold prediction for the
logistic regression take about 91% (289 of 316 CPU-s). Zero model calls, zero network calls,
0 USD, zero purchased labels, no GPU.

## What the real run needs

> *Corrected 2026-12-05: the run below was executed — on a local
> OpenAI-compatible server with `--unmetered`, not a paid endpoint, and is
> the D016 measurement. This section is kept as the pre-run planning record
> it was; its cost rows are the estimates made before the run, not the
> observed figures, which are in `artifacts/2026-12-05T003713-openai_compat-seed7-steps1/`.*

Protocol: D005. Historical pre-run status: at the time this plan was written, it had not been executed because no key or GPU was available here. That status is retained only as part of the planning record; the correction above and the D016 measurement record the executed run.

| Item | Figure | Status |
|---|---|---|
| Calls | 2 arms x 3,000 tasks x 1 trial = 6,000, after a 240-call smoke | exact |
| Prompt bytes | 5,610,302 per arm (1,870 per prompt; 709,963 whitespace words) | observed (`control_seed7_n3000.json`, `data`) |
| Prompt tokens | about 3.13 M for both arms, at 520.79 tokens per prompt | estimated; the per-prompt figure is from the research notes (Qwen2.5 tokenizer), not re-measured here |
| Completion tokens | at most 0.28 M if the model emits only the JSON; hard ceiling 12 M at the runner's default `max_tokens` of 2,000 | estimated / exact ceiling |
| External cost | 3.13 x price_in + completion_M x price_out; about 4.3 USD at 1 and 4 USD per million | estimated; no price was verified |
| Wall-clock for calls | about 8.3 h sequential at 5 s per call | estimated; the latency is assumed |
| GPU | none for a hosted endpoint; one GPU that can serve the chosen models if self-hosted | not measured |
| Scoring after the calls | 53.9 CPU-s, 44.5 s wall, 753 MiB peak RSS for `scripts/full_run.py` at this size (2 arms + 3 reference arms, 3,000 tasks, 1 trial, 40 comparisons) | observed on a stub run, which makes no calls and keeps no completions; the 3,000-task scripted-endpoint run in `tests/test_paid_run_provenance.py` peaked at 998 MiB for the whole test process, so allow 1 GiB |
| Labels | 0; gold comes from the generator | exact |

The cost row is an example, not a quote. No provider price was read by
anyone, and the in-repo registry (`runners/baselines.py`) holds unverified
placeholders that the run does not use. Prices are passed on the command
line, and the run refuses to start without them (D006):

```
LOSSBENCH_API_KEY=... uv run python -m scripts.full_run --out artifacts \
  --seed 7 --n-tasks 3000 --trials 1 --max-steps 1 \
  --models <id-a>,<id-b> --base-url <endpoint> \
  --max-cost 25 --price <id-a>=<in>,<out> --price <id-b>=<in>,<out>
```

`<in>,<out>` are USD per 1M prompt and completion tokens. A free local
endpoint uses `--unmetered` instead of `--max-cost` and `--price`. Both ids
must first be declared in `docs/DECISIONS.md` (`H1-RUN-MODELS:`), or the
claims gate will not read the artifact for H1. Disk: `completions.jsonl`
took 427 bytes per call in the scripted 600-call test run (256,443 bytes;
`tests/test_paid_run_provenance.py`, observed), so about 2.6 MB for 6,000
short completions (estimated); a model that emits a reasoning trace writes
more.

## Power at the D005 size (post hoc, constructed arms)

`power.py` asks the question the null simulation does not: when a flip is
true, how often does the unmodified rule say `supported` on the seed-7
layout (3,000 tasks, one trial, two arms)? It was written after the arms
were declared (D009) and changes nothing in the rule or the run.

Arm A errs on 12% of LOW+HIGH tasks with a share `skew` of those errors on
HIGH tasks. Arm B errs on `12% + gap` with a share `1 - skew` on HIGH. Errors
are independent across tasks and arms. In every cell B makes more errors in
expectation and A has the higher expected loss under both tested profiles,
so every cell is a true flip. 100 draws per cell, 10,000 resamples per draw.

| Share of A's errors on HIGH | `gap` (on LOW+HIGH tasks) | `supported` | Wilson 95% |
|---|---|---|---|
| 0.90 | 0.01 | 8/100 | 0.04 to 0.15 |
| 0.90 | 0.02 | 16/100 | 0.10 to 0.24 |
| 0.90 | 0.04 | 70/100 | 0.60 to 0.78 |
| 0.75 | 0.01 | 5/100 | 0.02 to 0.11 |
| 0.75 | 0.02 | 27/100 | 0.19 to 0.36 |
| 0.75 | 0.04 | 79/100 | 0.70 to 0.86 |
| 0.60 | 0.01 | 0/100 | 0.00 to 0.04 |
| 0.60 | 0.02 | 0/100 | 0.00 to 0.04 |
| 0.60 | 0.04 | 0/100 | 0.00 to 0.04 |

What this means for the registered run: a true flip is found most of the
time only at the largest gap and when the more accurate arm's errors are
strongly concentrated on HIGH tasks. `gap` applies to LOW and HIGH tasks
only (1,820 of the 3,000), so the three settings are 0.61, 1.21 and 2.43
points of overall pass rate (expected errors 305.5 against 323.7, 341.9 and
378.3; `expected_errors_per_arm` in the result file). An earlier revision
of this paragraph called the largest one "four accuracy points"; corrected
by `docs/DECISIONS.md` D011. At 1.21 points or less the rule finds the flip
at most about a quarter of the time, and with a mild concentration (0.60) it did not find it in 300 draws.
A `not_observed` verdict from the D005 run is therefore weak evidence that
no flip exists. The limiting side is the accuracy difference: the rule needs
the error-rate difference itself to be separated from zero.

Limits: independent errors (real arms share hard tasks, which helps a paired
test); one error budget; no CRITICAL errors in either arm; 100 draws per
cell. Result and observed effort (866.9 CPU-seconds):
`results/power_n3000_draws100.json`, `results/power_n3000_draws100.effort.json`.

    uv run python -m experiments.h1_control.power --out experiments/h1_control/results --draws 100
